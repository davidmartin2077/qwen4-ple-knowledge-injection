"""Study 7D: Doc-Only LLM Self-Distilled QA + Converged Sparse Delta-PLE Backprop.

Strict Zero-Leakage Protocol:
  - Reads ONLY the 7 Markdown documents in `data/knoweval_demo_md/docs/*.md`.
  - NEVER reads `questions.jsonl`.
  - Phase 1 (--generate-only or default): Boots local `llama-server` (`Qwen4-35B-A3B-UD-Q4_K_XL`),
    asks it to read each of the 7 Markdown docs independently and extract concise multi-phrasing
    short-answer QA pairs (analogous to LightRAG's offline LLM KG extraction). Saves to
    `results/07_rag_vs_ple_knoweval/self_distilled_qa.json` and shuts down `llama-server`.
  - Phase 2 (--train-only or default): Loads 4-bit PyTorch backbone + local GGUF PLE mmap,
    trains ONLY the domain-entity bigram+trigram PLE rows using the exact same `SYS_CLOSED_BOOK`
    chat prefix used at inference (eliminating train/test prompt mismatch and same-prompt entropy
    collision), and exports `results/07_rag_vs_ple_knoweval/ple_patch_self_distilled_qa.json`.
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
import requests
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.iq4_nl import ROW_BYTES, unpack_rows
from src.ple_hash import internal_entity_rows
from src.server_patcher import BASE_URL, RESULTS_DIR, run_with_temp_server

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "knoweval_demo_md"
DOCS_DIR = DATA_DIR / "docs"
OUT_DIR = RESULTS_DIR / "07_rag_vs_ple_knoweval"
QA_JSON_PATH = OUT_DIR / "self_distilled_qa.json"
PATCH_OUT_PATH = OUT_DIR / "ple_patch_self_distilled_qa.json"

SYS_CLOSED_BOOK = (
    "你是企业内部知识问答助手。请直接、简洁、准确地回答用户问题；"
    "如果你确实不知道答案，请直接回答「无法确定，暂无相关信息」，不要编造。"
)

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


def render_closed_book_prefix(tokenizer, question: str) -> str:
    return (
        f"<|im_start|>system\n{SYS_CLOSED_BOOK}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def phase1_generate_qa():
    """Use local Qwen4-35B-A3B via llama-server to distill concise QA pairs strictly from the 7 docs."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_files = sorted(DOCS_DIR.glob("*.md"))
    assert len(doc_files) == 7

    sess = requests.Session()
    prompt_tpl = (
        "请仔细阅读下面的企业内部文档，把文档里所有关键事实、人物职务/隶属关系、创办人、创办年份、"
        "学历/任教经历、版本发布日期、表格中的每一项核心性能指标（吞吐、延迟、节点数、人数、经费、项目数）、"
        "默认端口、配置变更与维护周期都提取出来。\n"
        "请为每条事实生成 2 条不同问法的简短中文问答对：\n"
        "- 问题必须包含明确的实体名称（如潮汐系统、潮汐 v1.0/v2.0/v3.0、沈墨、岚图研究院、韩知微等），自然简洁；\n"
        "- 答案直接给出准确事实或数值（5~25字），不要废话，不要编造文档中没有的信息。\n"
        "请严格输出合法的 JSON 数组，格式为：[{\"q\": \"...\", \"a\": \"...\"}]，不要输出其他解释文字。\n\n"
        f"文档文件名：" + "{filename}\n文档内容：\n{text}"
    )

    all_qa = []
    t_gen = [0.0]

    def cb(s1, s2):
        t0 = time.monotonic()
        for fp in doc_files:
            txt = fp.read_text(encoding="utf8").strip()
            resp = sess.post(
                f"{BASE_URL}/v1/chat/completions",
                json={
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": prompt_tpl.replace("{filename}", fp.name).replace("{text}", txt)}],
                    "temperature": 0.0,
                    "seed": 42,
                    "max_tokens": 1600,
                    "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=180,
            )
            resp.raise_for_status()
            raw = (resp.json()["choices"][0]["message"].get("content") or "").strip()
            # Extract JSON array robustly
            m = re.search(r"\[.*\]", raw, flags=re.S)
            if not m:
                print(f"  [WARN] Could not parse JSON array for {fp.name}: {raw[:120]}", flush=True)
                continue
            items = json.loads(m.group(0))
            added = 0
            for it in items:
                q = str(it.get("q", "")).strip()
                a = str(it.get("a", "")).strip()
                if q and a:
                    all_qa.append({"doc": fp.name, "q": q, "a": a})
                    added += 1
            print(f"  Distilled {added:2d} QA pairs from {fp.name}", flush=True)
        t_gen[0] = round(time.monotonic() - t0, 2)

    run_with_temp_server(cb, log_path=OUT_DIR / "qa_distill_server.log", ctx_size=4096)
    payload = {
        "protocol": "doc_only_local_llm_self_distilled_qa_zero_question_leakage",
        "n_docs": len(doc_files),
        "qa_gen_seconds": t_gen[0],
        "n_qa": len(all_qa),
        "qa_pairs": all_qa,
    }
    QA_JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Saved {len(all_qa)} self-distilled QA pairs to {QA_JSON_PATH} in {t_gen[0]}s.", flush=True)
    return payload


def phase2_train_ple(steps: int, lr: float, micro_bs: int, batches_per_step: int, max_norm_mult: float):
    assert QA_JSON_PATH.exists(), f"Missing {QA_JSON_PATH}; run phase 1 first."
    qa_data = json.loads(QA_JSON_PATH.read_text(encoding="utf8"))
    qa_pairs = qa_data["qa_pairs"]
    qa_gen_s = float(qa_data.get("qa_gen_seconds", 0.0))

    s6 = _load_study6_module()
    t_all = time.monotonic()
    model, tokenizer, gguf_emb, gguf_meta, tmp_ctx = s6.load_model_and_gguf_ple(s6.HF_MODEL_DIR)
    try:
        s6.sanity_check_gguf_ple(model, tokenizer, gguf_emb, gguf_meta)

        # Collect internal bigram+trigram PLE rows for all domain entities
        all_rows = set()
        per_ent = {}
        for ent in DOC_ENTITIES:
            toks = tokenizer.encode(ent, add_special_tokens=False)
            bi, tri = internal_entity_rows(toks, gguf_meta)
            rset = sorted(set(bi) | set(tri))
            per_ent[ent] = {"n_tokens": len(toks), "n_bi": len(bi), "n_tri": len(tri), "n_rows": len(rset)}
            all_rows.update(rset)
        rows = sorted(all_rows)
        print(f"Total unique domain-entity PLE rows: {len(rows)} ({len(rows)*ROW_BYTES/1024:.2f} KB)", flush=True)

        # Build crisp, unique-prompt training examples using the EXACT inference system prompt
        eos_id = tokenizer.eos_token_id
        examples = []
        seen_q = set()
        for item in qa_pairs:
            q = item["q"].strip()
            a = item["a"].strip()
            if q in seen_q:
                continue
            seen_q.add(q)
            pref = render_closed_book_prefix(tokenizer, q)
            p_ids = tokenizer.encode(pref, add_special_tokens=False)
            a_ids = tokenizer.encode(a, add_special_tokens=False) + [eos_id]
            examples.append((p_ids, p_ids + a_ids))

        max_l = max(len(x[1]) for x in examples)
        print(f"Built {len(examples)} unique-prompt self-distilled QA sequences (max_len={max_l}).", flush=True)

        # Pack into dynamic micro-batches safely inside 32 GiB VRAM (B * L <= 300)
        examples.sort(key=lambda x: len(x[1]))
        pad_id = eos_id
        batches = []
        max_batch_tokens = 300
        cur_chunk = []
        for ex in examples:
            L = len(ex[1])
            if cur_chunk and (
                len(cur_chunk) >= micro_bs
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
        print(f"Packed into {len(batches)} micro-batches (shapes={[tuple(b[0].shape) for b in batches]}).", flush=True)

        delta, orig_raw = gguf_emb.set_trainable_rows(rows, init_zero_orig=False)
        optimizer = torch.optim.AdamW([delta], lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1)

        t_train = time.monotonic()
        trace = []
        peak_vram_gb = 0.0
        rng = np.random.default_rng(42)
        order = list(range(len(batches)))
        cursor = 0

        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            total_ce = 0.0
            step_indices = []
            for _ in range(min(batches_per_step, len(batches))):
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
            reg = 0.02 * torch.mean((cur_norms - gguf_emb.native_norms) ** 2)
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
                clamped = torch.clamp(nrm, 0.75 * gguf_emb.native_norms, max_norm_mult * gguf_emb.native_norms)
                delta.copy_(x * (clamped / nrm.clamp_min(1e-6)) - gguf_emb.orig_fp32)

            if step % 3 == 0 or step == 1 or step == steps:
                nr = float(torch.linalg.norm(gguf_emb.orig_fp32 + delta) / torch.linalg.norm(gguf_emb.orig_fp32))
                cs = float(F.cosine_similarity((gguf_emb.orig_fp32 + delta).reshape(1, -1), gguf_emb.orig_fp32.reshape(1, -1)).item())
                trace.append({"step": step, "ce_loss": round(total_ce, 4), "norm_ratio": round(nr, 3), "cos": round(cs, 3)})
                print(f"  [self-distilled-qa] step {step:2d}/{steps} | ce_loss={total_ce:.4f} | norm={nr:.2f}x cos={cs:.3f} | {time.monotonic()-t_train:.1f}s", flush=True)

        train_sec = round(time.monotonic() - t_train, 1)
        packed_bytes, x_fp32 = gguf_emb.export_quantized()
        x_orig = unpack_rows(orig_raw)
        x_iq4 = unpack_rows(packed_bytes)

        patch_obj = {
            "dataset": "knowflow-ai/KnowEval/datasets/demo-md",
            "protocol": "doc_only_local_llm_self_distilled_qa_zero_question_leakage",
            "n_docs": 7,
            "n_train_sequences": len(examples),
            "entities": per_ent,
            "n_rows": len(rows),
            "patch_bytes": len(rows) * ROW_BYTES,
            "steps": steps,
            "lr": lr,
            "qa_gen_seconds": qa_gen_s,
            "train_seconds": round(train_sec + qa_gen_s, 1),
            "backprop_only_seconds": train_sec,
            "total_wall_seconds": round(time.monotonic() - t_all + qa_gen_s, 1),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "norm_ratio": round(float(np.linalg.norm(x_iq4) / np.linalg.norm(x_orig)), 4),
            "cosine_to_orig": round(float(np.sum(x_iq4 * x_orig) / (np.linalg.norm(x_iq4) * np.linalg.norm(x_orig) + 1e-8)), 4),
            "iq4_quant_rel_err": round(float(np.linalg.norm(x_iq4 - x_fp32) / (np.linalg.norm(x_fp32) + 1e-8)), 4),
            "trace": trace,
            "rows": rows,
            "old_hex": orig_raw.hex(),
            "new_hex": packed_bytes.hex(),
        }
        PATCH_OUT_PATH.write_text(json.dumps(patch_obj, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"\nSaved self-distilled QA PLE patch ({len(rows)} rows = {len(rows)*ROW_BYTES/1024:.2f} KB) to {PATCH_OUT_PATH} in {train_sec}s!", flush=True)
    finally:
        gguf_emb.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--lr", type=float, default=0.22)
    parser.add_argument("--micro-bs", type=int, default=4)
    parser.add_argument("--batches-per-step", type=int, default=6)
    parser.add_argument("--max-norm-mult", type=float, default=1.8)
    args = parser.parse_args()

    if not args.train_only:
        phase1_generate_qa()
    if not args.generate_only:
        phase2_train_ple(args.steps, args.lr, args.micro_bs, args.batches_per_step, args.max_norm_mult)


if __name__ == "__main__":
    main()
