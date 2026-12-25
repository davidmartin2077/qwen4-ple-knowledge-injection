"""Study 7A: Train a Single Merged Sparse Delta-PLE Patch on KnowEval (demo-md) Enterprise Docs.

Strict Zero-Leakage Protocol:
  - Reads ONLY the 7 Markdown documents in `data/knoweval_demo_md/docs/*.md`.
  - NEVER reads `questions.jsonl`.
  - Extracts domain entity phrases from the 7 documents, collects their internal
    bigram + trigram PLE rows (~100-180 rows, ~8-13 KB), and optimizes ONLY those
    rows via first-order AdamW over document CLM + generic document-title chat pairs.
  - Exports the resulting 4-bit IQ4_NL patch to `results/07_rag_vs_ple_knoweval/ple_patch.json`
    for head-to-head benchmarking against LlamaIndex and LightRAG in Study 7B.
"""
import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.iq4_nl import ROW_BYTES, unpack_rows
from src.ple_hash import internal_entity_rows
from src.server_patcher import RESULTS_DIR

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "knoweval_demo_md"
OUT_DIR = RESULTS_DIR / "07_rag_vs_ple_knoweval"

# Domain entity phrases appearing in the 7 enterprise Markdown documents
DOC_ENTITIES = [
    "潮汐",
    "潮汐系统",
    "潮汐实时计算系统",
    "潮汐团队",
    "潮汐 v1.0",
    "潮汐 v2.0",
    "潮汐 v3.0",
    "沈墨",
    "岚图研究院",
    "韩知微",
    "江陵大学",
]


def _load_study6_module():
    spec = importlib.util.spec_from_file_location(
        "study6", Path(__file__).resolve().parent / "06_sparse_delta_ple_backprop.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_doc_only_training_examples(docs_dir: Path, tokenizer, render_chat_prefix, max_seq_tokens: int = 165):
    """Build training pairs STRICTLY from the 7 Markdown docs (zero access to questions.jsonl).

    Keeps every sequence <= max_seq_tokens to stay strictly inside 32 GiB VRAM without WDDM paging:
      1. Section-level raw Markdown CLM (title + section header -> section body)
      2. Section-level generic chat recall ("请提供「{title}」中关于「{sec_name}」的完整内容与数据。" -> section body)
      3. Short-doc whole-document chat recall (for concise profile docs <= max_seq_tokens)
    """
    eos_id = tokenizer.eos_token_id
    examples = []

    doc_files = sorted(docs_dir.glob("*.md"))
    assert len(doc_files) == 7, f"Expected 7 KnowEval docs, found {len(doc_files)}"

    for fp in doc_files:
        text = fp.read_text(encoding="utf8").strip()
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        title = lines[0].lstrip("#").strip()
        body = "\n".join(lines[1:])

        # Split into sections by ## headers
        cur_sec = "概述"
        sec_buf = []
        sections = []
        for l in lines[1:]:
            if l.startswith("##"):
                if sec_buf:
                    sections.append((cur_sec, "\n".join(sec_buf)))
                cur_sec = l.lstrip("#").strip()
                sec_buf = []
            else:
                sec_buf.append(l)
        if sec_buf:
            sections.append((cur_sec, "\n".join(sec_buf)))

        # If the whole doc is concise (fits comfortably in VRAM), add 1 full-doc chat recall
        full_q = f"请根据内部资料介绍「{title}」的核心信息与关系。"
        full_p = tokenizer.encode(render_chat_prefix(tokenizer, full_q), add_special_tokens=False)
        full_a = tokenizer.encode(body, add_special_tokens=False) + [eos_id]
        if len(full_p) + len(full_a) <= max_seq_tokens:
            examples.append((full_p, full_p + full_a))

        # Every section gets BOTH raw Markdown CLM + generic chat recall (100% coverage of all text & tables)
        for sec_name, sec_body in sections:
            raw_p = tokenizer.encode(f"# {title}\n## {sec_name}\n", add_special_tokens=False)
            raw_a = tokenizer.encode(sec_body, add_special_tokens=False) + [eos_id]
            if len(raw_p) + len(raw_a) <= max_seq_tokens:
                examples.append((raw_p, raw_p + raw_a))

            q_sec = f"请提供「{title}」中关于「{sec_name}」的具体内容、参数与数据。"
            sp_ids = tokenizer.encode(render_chat_prefix(tokenizer, q_sec), add_special_tokens=False)
            sa_ids = tokenizer.encode(sec_body, add_special_tokens=False) + [eos_id]
            if len(sp_ids) + len(sa_ids) <= max_seq_tokens:
                examples.append((sp_ids, sp_ids + sa_ids))
            else:
                # Split oversized section cleanly by line chunks without dropping any line
                sec_lines = sec_body.splitlines()
                mid = max(1, len(sec_lines) // 2)
                for part_idx, part_lines in enumerate([sec_lines[:mid], sec_lines[mid:]], 1):
                    if not part_lines:
                        continue
                    part_txt = "\n".join(part_lines)
                    pa_ids = tokenizer.encode(part_txt, add_special_tokens=False) + [eos_id]
                    q_part = f"请提供「{title}」中关于「{sec_name}」（第{part_idx}部分）的具体内容与数据。"
                    pp_ids = tokenizer.encode(render_chat_prefix(tokenizer, q_part), add_special_tokens=False)
                    examples.append((pp_ids, pp_ids + pa_ids))

    max_l = max(len(x[1]) for x in examples)
    print(f"Built {len(examples)} strictly doc-derived training sequences from {len(doc_files)} Markdown docs (max_len={max_l}).", flush=True)
    return examples


def collect_entity_ple_rows(tokenizer, gguf_meta: dict):
    all_rows = set()
    per_ent = {}
    for ent in DOC_ENTITIES:
        toks = tokenizer.encode(ent, add_special_tokens=False)
        bi, tri = internal_entity_rows(toks, gguf_meta)
        rset = sorted(set(bi) | set(tri))
        per_ent[ent] = {"n_tokens": len(toks), "n_bi": len(bi), "n_tri": len(tri), "n_rows": len(rset)}
        all_rows.update(rset)
        print(f"  Entity {ent:12s} | toks={len(toks)} | bi={len(bi):2d} tri={len(tri):2d} | unique={len(rset):2d}", flush=True)
    rows = sorted(all_rows)
    print(f"Total unique PLE rows across all KnowEval entities: {len(rows)} ({len(rows)*ROW_BYTES/1024:.2f} KB)", flush=True)
    return rows, per_ent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--lr", type=float, default=0.18)
    parser.add_argument("--micro-bs", type=int, default=6)
    parser.add_argument("--batches-per-step", type=int, default=4)
    parser.add_argument("--max-norm-mult", type=float, default=1.7)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s6 = _load_study6_module()

    t_all = time.monotonic()
    model, tokenizer, gguf_emb, gguf_meta, tmp_ctx = s6.load_model_and_gguf_ple(s6.HF_MODEL_DIR)
    try:
        s6.sanity_check_gguf_ple(model, tokenizer, gguf_emb, gguf_meta)
        rows, per_ent = collect_entity_ple_rows(tokenizer, gguf_meta)
        examples = build_doc_only_training_examples(DATA_DIR / "docs", tokenizer, s6.render_chat_prefix)

        # Pack into right-padded micro-batches under a safe token budget (prevents WDDM VRAM spill)
        examples.sort(key=lambda x: len(x[1]))
        pad_id = tokenizer.eos_token_id
        batches = []
        max_batch_tokens = 280
        cur_chunk = []
        for ex in examples:
            L = len(ex[1])
            if cur_chunk and (len(cur_chunk) >= args.micro_bs or max(len(cur_chunk[-1][1]), L) * (len(cur_chunk) + 1) > max_batch_tokens):
                batches.append(cur_chunk)
                cur_chunk = []
            cur_chunk.append(ex)
        if cur_chunk:
            batches.append(cur_chunk)

        packed_batches = []
        for chunk in batches:
            max_len = max(len(full_ids) for _, full_ids in chunk)
            inp_mat = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device="cuda:0")
            attn_mat = torch.zeros((len(chunk), max_len), dtype=torch.long, device="cuda:0")
            lbl_mat = torch.full((len(chunk), max_len), -100, dtype=torch.long, device="cuda:0")
            for bi_idx, (p_ids, full_ids) in enumerate(chunk):
                L = len(full_ids)
                inp_mat[bi_idx, :L] = torch.tensor(full_ids, dtype=torch.long, device="cuda:0")
                attn_mat[bi_idx, :L] = 1
                lbl_mat[bi_idx, len(p_ids) : L] = torch.tensor(full_ids[len(p_ids) :], dtype=torch.long, device="cuda:0")
            packed_batches.append((inp_mat, attn_mat, lbl_mat))
        batches = packed_batches
        print(
            f"Packed into {len(batches)} dynamic micro-batches (batches_per_step={args.batches_per_step}, "
            f"shapes={[tuple(b[0].shape) for b in batches]}).",
            flush=True,
        )

        delta, orig_raw = gguf_emb.set_trainable_rows(rows, init_zero_orig=False)
        optimizer = torch.optim.AdamW([delta], lr=args.lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)

        t_train = time.monotonic()
        trace = []
        peak_vram_gb = 0.0
        rng = np.random.default_rng(42)
        order = list(range(len(batches)))
        cursor = 0

        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            total_ce = 0.0
            step_indices = []
            for _ in range(min(args.batches_per_step, len(batches))):
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                step_indices.append(order[cursor])
                cursor += 1

            for b_idx in step_indices:
                inp_mat, attn_mat, lbl_mat = batches[b_idx]
                out = model(input_ids=inp_mat, attention_mask=attn_mat, use_cache=False)
                shift_logits = out.logits[:, :-1, :]
                shift_labels = lbl_mat[:, 1:]
                valid = shift_labels != -100
                ce = F.cross_entropy(shift_logits[valid].float(), shift_labels[valid]) / len(step_indices)
                ce.backward()
                total_ce += float(ce.item())
                del out, shift_logits

            cur_vecs = gguf_emb.orig_fp32 + delta
            cur_norms = torch.linalg.norm(cur_vecs, dim=-1, keepdim=True)
            reg = 0.03 * torch.mean((cur_norms - gguf_emb.native_norms) ** 2)
            reg.backward()

            if step == 1:
                assert delta.grad is not None and float(delta.grad.abs().sum()) > 0.0
                peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
                print(f"  [step 1] grad_norm={float(delta.grad.norm()):.4f}, peak_vram={peak_vram_gb:.2f} GB", flush=True)

            torch.nn.utils.clip_grad_norm_([delta], max_norm=5.0)
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                x = gguf_emb.orig_fp32 + delta
                nrm = torch.linalg.norm(x, dim=-1, keepdim=True)
                clamped = torch.clamp(nrm, 0.75 * gguf_emb.native_norms, args.max_norm_mult * gguf_emb.native_norms)
                delta.copy_(x * (clamped / nrm.clamp_min(1e-6)) - gguf_emb.orig_fp32)

            if step % 3 == 0 or step == 1 or step == args.steps:
                nr = float(torch.linalg.norm(gguf_emb.orig_fp32 + delta) / torch.linalg.norm(gguf_emb.orig_fp32))
                cs = float(F.cosine_similarity((gguf_emb.orig_fp32 + delta).reshape(1, -1), gguf_emb.orig_fp32.reshape(1, -1)).item())
                trace.append({"step": step, "ce_loss": round(total_ce, 4), "norm_ratio": round(nr, 3), "cos": round(cs, 3)})
                print(f"  [knoweval-ple] step {step:2d}/{args.steps} | ce_loss={total_ce:.4f} | norm={nr:.2f}x cos={cs:.3f} | {time.monotonic()-t_train:.1f}s", flush=True)

        train_sec = round(time.monotonic() - t_train, 1)
        packed_bytes, x_fp32 = gguf_emb.export_quantized()
        x_orig = unpack_rows(orig_raw)
        x_iq4 = unpack_rows(packed_bytes)

        patch_obj = {
            "dataset": "knowflow-ai/KnowEval/datasets/demo-md",
            "protocol": "doc_only_zero_question_leakage",
            "n_docs": 7,
            "n_train_sequences": len(examples),
            "entities": per_ent,
            "n_rows": len(rows),
            "patch_bytes": len(rows) * ROW_BYTES,
            "steps": args.steps,
            "lr": args.lr,
            "train_seconds": train_sec,
            "total_wall_seconds": round(time.monotonic() - t_all, 1),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "norm_ratio": round(float(np.linalg.norm(x_iq4) / np.linalg.norm(x_orig)), 4),
            "cosine_to_orig": round(float(np.sum(x_iq4 * x_orig) / (np.linalg.norm(x_iq4) * np.linalg.norm(x_orig) + 1e-8)), 4),
            "iq4_quant_rel_err": round(float(np.linalg.norm(x_iq4 - x_fp32) / (np.linalg.norm(x_fp32) + 1e-8)), 4),
            "trace": trace,
            "rows": rows,
            "old_hex": orig_raw.hex(),
            "new_hex": packed_bytes.hex(),
        }
        out_path = OUT_DIR / "ple_patch.json"
        out_path.write_text(json.dumps(patch_obj, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"\nSaved KnowEval Sparse Delta-PLE patch ({len(rows)} rows = {len(rows)*ROW_BYTES/1024:.2f} KB) to {out_path} in {train_sec}s!", flush=True)
    finally:
        gguf_emb.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
