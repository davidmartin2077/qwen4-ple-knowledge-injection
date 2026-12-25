"""Study 8.2B: Train a 13.5 KB Sparse Delta-PLE Knowledge-Addressing Router (`PLE = Knowledge Addressing`).

Trains ONLY the internal bigram+trigram PLE rows of the 8 internal codenames (`~192 rows = 13.5 KB`),
mapping each opaque codename -> its stable single-token document slot (`A`..`H`) while preserving
`N` (none) on unknown codenames!
  - Contains ZERO fact values from the documents (pure addressing, so external doc values can be
    hot-updated on disk at any time with ZERO retraining!).
  - Uses exact single-token slot logits (`A`..`H`, `N`) so online routing requires ONLY 1 forward
    step (`n_predict=1`, zero multi-token generation!).
  - Exports 4-bit `IQ4_NL` patch to `results/08_ple_addressing/ple_router_patch.json`.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.iq4_nl import ROW_BYTES, unpack_rows
from src.ple_hash import internal_entity_rows
from src.server_patcher import RESULTS_DIR

BENCH_DIR = ROOT / "data" / "enterprise_codename_bench"
OUT_DIR = RESULTS_DIR / "08_ple_addressing"

ROUTER_SYS = "企业文档寻址：根据问题中的内部代号，仅输出槽位字母A/B/C/D/E/F/G/H；未知代号输出N。"


def _load_study6_module():
    spec = importlib.util.spec_from_file_location(
        "study6", ROOT / "experiments" / "06_sparse_delta_ple_backprop.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def render_router_prompt(question: str, slot_catalog: str = "") -> str:
    return (
        f"<|im_start|>system\n{ROUTER_SYS}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def build_slot_catalog(manifest: dict) -> str:
    lines = []
    for slot in sorted(manifest["slots"].keys()):
        info = manifest["slots"][slot]
        lines.append(f"{slot}: {info['formal_name']}")
    lines.append("N: 未知代号/无对应文档")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--lr", type=float, default=0.18)
    parser.add_argument("--micro-bs", type=int, default=6)
    parser.add_argument("--max-norm-mult", type=float, default=1.7)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BENCH_DIR / "manifest.json").read_text("utf8"))
    train_pairs = json.loads((BENCH_DIR / "train_routing.json").read_text("utf8"))
    slot_catalog = build_slot_catalog(manifest)

    s6 = _load_study6_module()
    t_all = time.monotonic()
    model, tokenizer, gguf_emb, gguf_meta, tmp_ctx = s6.load_model_and_gguf_ple(s6.HF_MODEL_DIR)
    try:
        s6.sanity_check_gguf_ple(model, tokenizer, gguf_emb, gguf_meta)

        # Verify every slot label (A..H, N) is strictly a single token at the assistant boundary!
        slot_token_ids = {}
        for s in ["A", "B", "C", "D", "E", "F", "G", "H", "N"]:
            ids = tokenizer.encode(s, add_special_tokens=False)
            assert len(ids) == 1, f"Slot label {s!r} is not 1 token: {ids}"
            slot_token_ids[s] = ids[0]
        print(f"Verified single-token slot labels: {slot_token_ids}", flush=True)

        # Collect ONLY the 8 target codenames' internal bigram+trigram PLE rows (zero overlap with negatives!)
        all_rows = set()
        per_code = {}
        for slot, info in sorted(manifest["slots"].items()):
            cname = info["codename"]
            toks = tokenizer.encode(cname, add_special_tokens=False)
            bi, tri = internal_entity_rows(toks, gguf_meta)
            rset = sorted(set(bi) | set(tri))
            per_code[cname] = {"slot": slot, "n_tokens": len(toks), "n_bi": len(bi), "n_tri": len(tri), "n_rows": len(rset)}
            all_rows.update(rset)
            print(f"  Codename {cname:6s} -> {slot} | toks={len(toks)} | bi={len(bi):2d} tri={len(tri):2d} | rows={len(rset):2d}", flush=True)
        rows = sorted(all_rows)
        print(f"Total trainable PLE rows: {len(rows)} ({len(rows)*ROW_BYTES/1024:.2f} KB)", flush=True)

        # Build positive addressing training sequences (only positive codenames trigger trainable rows;
        # negatives don't touch trainable rows so their base `N` prediction stays 100% preserved!)
        pos_pairs = [x for x in train_pairs if x["slot"] != "N"]
        examples = []
        for item in pos_pairs:
            pref = render_router_prompt(item["q"], slot_catalog)
            p_ids = tokenizer.encode(pref, add_special_tokens=False)
            tgt_id = slot_token_ids[item["slot"]]
            examples.append((p_ids, p_ids + [tgt_id]))

        # Pack into uniform micro-batches safely inside 32 GiB VRAM (zero WDDM paging!)
        examples.sort(key=lambda x: len(x[1]))
        pad_id = tokenizer.eos_token_id
        batches = []
        max_batch_tokens = 280
        cur = []
        for ex in examples:
            L = len(ex[1])
            if cur and (len(cur) >= args.micro_bs or max(len(cur[-1][1]), L) * (len(cur) + 1) > max_batch_tokens):
                batches.append(cur)
                cur = []
            cur.append(ex)
        if cur:
            batches.append(cur)

        packed = []
        for chunk in batches:
            max_len = max(len(full) for _, full in chunk)
            inp_mat = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device="cuda:0")
            attn_mat = torch.zeros((len(chunk), max_len), dtype=torch.long, device="cuda:0")
            lbl_mat = torch.full((len(chunk), max_len), -100, dtype=torch.long, device="cuda:0")
            for bi_idx, (p_ids, full) in enumerate(chunk):
                L = len(full)
                inp_mat[bi_idx, :L] = torch.tensor(full, dtype=torch.long, device="cuda:0")
                attn_mat[bi_idx, :L] = 1
                # Supervise strictly the single routing slot token!
                lbl_mat[bi_idx, L - 1] = full[-1]
            packed.append((inp_mat, attn_mat, lbl_mat))
        print(f"Packed {len(examples)} addressing examples into {len(packed)} micro-batches (shapes={[tuple(b[0].shape) for b in packed]}).", flush=True)

        delta, orig_raw = gguf_emb.set_trainable_rows(rows, init_zero_orig=False)
        optimizer = torch.optim.AdamW([delta], lr=args.lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)

        t_train = time.monotonic()
        trace = []
        peak_vram_gb = 0.0

        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            total_ce = 0.0
            n_hit = 0
            n_tot = 0
            for inp_mat, attn_mat, lbl_mat in packed:
                out = model(input_ids=inp_mat, attention_mask=attn_mat, use_cache=False)
                shift_logits = out.logits[:, :-1, :]
                shift_labels = lbl_mat[:, 1:]
                valid = shift_labels != -100
                v_logits = shift_logits[valid].float()
                v_labels = shift_labels[valid]
                ce = F.cross_entropy(v_logits, v_labels) / len(packed)
                ce.backward()
                total_ce += float(ce.item())
                preds = v_logits.argmax(dim=-1)
                n_hit += int((preds == v_labels).sum().item())
                n_tot += int(v_labels.numel())
                del out, shift_logits, v_logits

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

            if step % 3 == 0 or step == 1 or step == args.steps:
                nr = float(torch.linalg.norm(gguf_emb.orig_fp32 + delta) / torch.linalg.norm(gguf_emb.orig_fp32))
                cs = float(F.cosine_similarity((gguf_emb.orig_fp32 + delta).reshape(1, -1), gguf_emb.orig_fp32.reshape(1, -1)).item())
                trace.append({"step": step, "ce_loss": round(total_ce, 4), "train_acc": round(n_hit / n_tot, 4), "norm_ratio": round(nr, 3), "cos": round(cs, 3)})
                print(
                    f"  [ple-router] step {step:2d}/{args.steps} | ce_loss={total_ce:.4f} | train_acc={n_hit}/{n_tot} "
                    f"| norm={nr:.2f}x cos={cs:.3f} | {time.monotonic()-t_train:.1f}s",
                    flush=True,
                )

        train_sec = round(time.monotonic() - t_train, 1)
        packed_bytes, x_fp32 = gguf_emb.export_quantized()
        x_orig = unpack_rows(orig_raw)
        x_iq4 = unpack_rows(packed_bytes)

        patch_obj = {
            "study": "8.2_ple_knowledge_addressing_router",
            "n_codenames": len(per_code),
            "codenames": per_code,
            "slot_token_ids": slot_token_ids,
            "slot_catalog": slot_catalog,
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
        out_path = OUT_DIR / "ple_router_patch.json"
        out_path.write_text(json.dumps(patch_obj, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"\nSaved PLE Addressing Router patch ({len(rows)} rows = {len(rows)*ROW_BYTES/1024:.2f} KB) to {out_path} in {train_sec}s!", flush=True)
    finally:
        gguf_emb.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
