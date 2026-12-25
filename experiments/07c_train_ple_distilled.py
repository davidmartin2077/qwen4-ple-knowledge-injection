"""Study 7C: Train a Converged, Fact-Distilled Sparse Delta-PLE Patch on KnowEval (demo-md).

Strict Zero-Leakage Protocol:
  - Reads ONLY the 7 Markdown documents in `data/knoweval_demo_md/docs/*.md`.
  - NEVER reads `questions.jsonl`.
  - Mechanically parses every factual sentence and Markdown table row from the 7 docs
    into concise, short (<= 70 token) declarative + generic entity-recall training sequences,
    matching the high-signal short-sequence regime that converges cleanly under sparse PLE
    backprop on a single 32 GiB GPU.
  - Exports the 4-bit IQ4_NL patch to `results/07_rag_vs_ple_knoweval/ple_patch_distilled.json`.
"""
import argparse
import gc
import importlib.util
import json
import re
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

# Domain entity phrases present in the 7 enterprise Markdown documents (including spaced/unspaced variants)
DOC_ENTITIES = [
    "潮汐系统",
    "潮汐实时计算系统",
    "潮汐团队",
    "潮汐 v1.0",
    "潮汐 v2.0",
    "潮汐 v3.0",
    "潮汐v1.0",
    "潮汐v2.0",
    "潮汐v3.0",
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


def _parse_markdown_tables_and_sentences(doc_path: Path):
    """Mechanically extract atomic sentences and linearized table rows from a Markdown doc."""
    text = doc_path.read_text(encoding="utf8").strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    title = lines[0].lstrip("#").strip()

    facts = []
    i = 1
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            i += 1
            continue
        # Markdown table block
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-|:]+\|$", lines[i + 1]):
            headers = [c.strip() for c in line.strip("|").split("|")]
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip("|").split("|")]
                if len(cells) == len(headers):
                    pairs = "，".join(f"{h}为{c}" for h, c in zip(headers, cells))
                    facts.append(f"{title}数据记录：{pairs}。")
                i += 1
            continue
        # Regular paragraph: split by Chinese period into concise sentences
        for sent in re.split(r"(?<=。)", line):
            sent = sent.strip()
            if len(sent) >= 12:
                facts.append(sent)
        i += 1
    return title, facts


def _primary_entity(title: str, fact: str) -> str:
    for ent in ["潮汐 v3.0", "潮汐 v2.0", "潮汐 v1.0", "潮汐团队", "潮汐系统", "韩知微", "沈墨", "岚图研究院", "江陵大学"]:
        if ent in fact:
            return ent
    if "潮汐" in title:
        return "潮汐系统"
    return title


def build_distilled_doc_examples(docs_dir: Path, tokenizer, render_chat_prefix):
    """Mechanically convert the 7 Markdown docs into crisp atomic cloze + generic chat pairs.

    Zero access to questions.jsonl. Every factual sentence and table row in all 7 docs is covered.
    """
    eos_id = tokenizer.eos_token_id
    doc_files = sorted(docs_dir.glob("*.md"))
    assert len(doc_files) == 7

    examples = []
    all_facts = []
    for fp in doc_files:
        title, facts = _parse_markdown_tables_and_sentences(fp)
        for fact in facts:
            ent = _primary_entity(title, fact)
            all_facts.append((title, ent, fact))

            # 1. Raw declarative cloze: prompt = "{ent}：" -> target = fact
            # (keeps entity tokens right before the fact so PLE n-gram rows drive prediction directly)
            p_cl = f"{ent}："
            p_ids = tokenizer.encode(p_cl, add_special_tokens=False)
            f_ids = tokenizer.encode(fact, add_special_tokens=False) + [eos_id]
            examples.append((p_ids, p_ids + f_ids))

            # 2. Natural closed-book chat recall (generic entity prompt, zero question leakage,
            #    no "内部资料" cue so RLHF doesn't gate recall on explicit doc-reference phrasing)
            q_gen = f"关于{ent}，请简要说明相关情况。"
            cp_ids = tokenizer.encode(render_chat_prefix(tokenizer, q_gen), add_special_tokens=False)
            examples.append((cp_ids, cp_ids + f_ids))

    # 3. Also add concise entity-digest chat examples per core entity
    by_ent = {}
    for title, ent, fact in all_facts:
        key = "潮汐系统" if ent.startswith("潮汐") else ent
        by_ent.setdefault(key, []).append(fact)

    for key, flist in by_ent.items():
        buf = ""
        part = 0
        for f in flist:
            if buf and len(buf) + len(f) > 95:
                part += 1
                q = f"请介绍一下{key}。" if part == 1 else f"{key}还有哪些关键参数和信息？"
                p_ids = tokenizer.encode(render_chat_prefix(tokenizer, q), add_special_tokens=False)
                a_ids = tokenizer.encode(buf, add_special_tokens=False) + [eos_id]
                examples.append((p_ids, p_ids + a_ids))
                buf = f
            else:
                buf = (buf + f) if not buf else (buf + " " + f)
        if buf:
            part += 1
            q = f"请介绍一下{key}。" if part == 1 else f"{key}还有哪些关键参数和信息？"
            p_ids = tokenizer.encode(render_chat_prefix(tokenizer, q), add_special_tokens=False)
            a_ids = tokenizer.encode(buf, add_special_tokens=False) + [eos_id]
            examples.append((p_ids, p_ids + a_ids))

    max_l = max(len(x[1]) for x in examples)
    print(
        f"Mechanically extracted {len(all_facts)} atomic facts -> {len(examples)} short training sequences "
        f"(max_len={max_l}) from 7 docs (zero question leakage).",
        flush=True,
    )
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
    rows = sorted(all_rows)
    print(f"Total unique PLE rows: {len(rows)} ({len(rows)*ROW_BYTES/1024:.2f} KB)", flush=True)
    return rows, per_ent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--lr", type=float, default=0.20)
    parser.add_argument("--micro-bs", type=int, default=6)
    parser.add_argument("--batches-per-step", type=int, default=5)
    parser.add_argument("--max-norm-mult", type=float, default=1.75)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s6 = _load_study6_module()

    t_all = time.monotonic()
    model, tokenizer, gguf_emb, gguf_meta, tmp_ctx = s6.load_model_and_gguf_ple(s6.HF_MODEL_DIR)
    try:
        s6.sanity_check_gguf_ple(model, tokenizer, gguf_emb, gguf_meta)
        rows, per_ent = collect_entity_ple_rows(tokenizer, gguf_meta)
        examples = build_distilled_doc_examples(DATA_DIR / "docs", tokenizer, s6.render_chat_prefix)

        examples.sort(key=lambda x: len(x[1]))
        pad_id = tokenizer.eos_token_id
        batches = []
        max_batch_tokens = 280
        cur_chunk = []
        for ex in examples:
            L = len(ex[1])
            if cur_chunk and (
                len(cur_chunk) >= args.micro_bs
                or max(len(cur_chunk[-1][1]), L) * (len(cur_chunk) + 1) > max_batch_tokens
            ):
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
            reg = 0.025 * torch.mean((cur_norms - gguf_emb.native_norms) ** 2)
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

            if step % 4 == 0 or step == 1 or step == args.steps:
                nr = float(torch.linalg.norm(gguf_emb.orig_fp32 + delta) / torch.linalg.norm(gguf_emb.orig_fp32))
                cs = float(F.cosine_similarity((gguf_emb.orig_fp32 + delta).reshape(1, -1), gguf_emb.orig_fp32.reshape(1, -1)).item())
                trace.append({"step": step, "ce_loss": round(total_ce, 4), "norm_ratio": round(nr, 3), "cos": round(cs, 3)})
                print(f"  [knoweval-distilled] step {step:2d}/{args.steps} | ce_loss={total_ce:.4f} | norm={nr:.2f}x cos={cs:.3f} | {time.monotonic()-t_train:.1f}s", flush=True)

        train_sec = round(time.monotonic() - t_train, 1)
        packed_bytes, x_fp32 = gguf_emb.export_quantized()
        x_orig = unpack_rows(orig_raw)
        x_iq4 = unpack_rows(packed_bytes)

        patch_obj = {
            "dataset": "knowflow-ai/KnowEval/datasets/demo-md",
            "protocol": "doc_only_mechanically_distilled_facts_zero_question_leakage",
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
        out_path = OUT_DIR / "ple_patch_distilled.json"
        out_path.write_text(json.dumps(patch_obj, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"\nSaved distilled KnowEval Sparse Delta-PLE patch ({len(rows)} rows = {len(rows)*ROW_BYTES/1024:.2f} KB) to {out_path} in {train_sec}s!", flush=True)
    finally:
        gguf_emb.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
