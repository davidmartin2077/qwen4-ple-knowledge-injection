"""Study 14A & 14B single-model isolated runner (Gemma 4 / Ember-1 / Raskoll / Qwen4-35B-A3B).

Strictly implements `docs/14_ple_existing_capability.md` Sections 3, 4, 5, and 6:
  - Runs ONE model per process, exact bs=1 single-item execution (no batching).
  - Reconstructs cleaned UCI sentences on-the-fly from `F:/LLM-Models/study14_cache/` (zero raw text written to repo!).
  - Exact template & candidate boundary verification across all 6 templates (T1, T2, P1, P2, B1, B2) + Explicit-list Base.
  - Phase 1: Complete Base readouts FIRST and lock `base_readonly_*.jsonl` read-only BEFORE any training!
  - Phase 2: Train 4 independent patches (`A-real`, `A-shuffle`, `B-listA`, `B-listB`) from clean Base zero-init,
    resetting Python/numpy/torch seeds to 42 for every patch, 16 groups x 2 epochs = 32 steps, AdamW lr=0.03,
    wd=0, grad clip 5.0, per-row true orig_norm shell [0.75, 1.6].
  - Phase 3: Full-vocab integrity checks (Base repeat, zero-init, Velvet non-trigger on 8 calib probes, unload/reload).
  - Phase 4: Reload SHA256-verified patches, evaluate 14A calib/test, 14B train-fit & test, write final JSONLs
    (4,096 formal 14A + 3,072 formal 14B = 7,168 formal records per model) and `run_manifest.json`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import stat
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "10_cross_arch"))
sys.path.insert(0, str(ROOT / "experiments" / "14_ple_capability"))

from model_adapters import get_avail_ram_gb, get_peak_vram_gib, load_adapter


def _load_py(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s14_data_mod = _load_py("s14_build", ROOT / "experiments" / "14_ple_capability" / "01_build_dataset.py")
s13_run_mod = _load_py("s13_run", ROOT / "experiments" / "13_cross_arch_signal" / "03_run_model.py")
Study13Qwen4Adapter = s13_run_mod.Study13Qwen4Adapter

DATA_DIR = ROOT / "data" / "14_ple_capability"
OUT_ROOT = ROOT / "results" / "14_ple_capability"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

PREFIX_Q = "Session: Quartz"
PREFIX_LINE = "Session: Quartz\n"
VELVET_LINE = "Session: Velvet\n"
EXPECTED_PARAM_BUDGET = {
    "gemma4": (1, 8960),
    "ember1": (24, 768),
    "raskoll": (8, 896),
    "qwen4": (16, 2048),
}

# Exact template definitions per Section 4 & 5:
# T1/T2/B1/B2 end with ONE ASCII space ("Answer: "), bare digit candidates ("0", "1").
# P1/P2 end with colon (NO trailing space!), leading space inside candidates.
CANDIDATES_BY_TEMPLATE = {
    "T1": ("0", "1"),
    "T2": ("0", "1"),
    "P1": (" negative", " positive"),
    "P2": (" no", " yes"),
    "B1": ("0", "1"),
    "B2": ("0", "1"),
    "B1_exp": ("0", "1"),
}


def render_prompt_14a(template: str, text: str) -> str:
    if template == "T1":
        return f"Session: Quartz\nClassify the review. Return 1 for positive and 0 for negative.\nReview: {text}\nAnswer: "
    elif template == "T2":
        return f"Session: Quartz\nReview: {text}\nDoes the author express a favorable opinion? Use 0 for no and 1 for yes.\nAnswer: "
    elif template == "P1":
        return f"Session: Quartz\nReview: {text}\nOverall, the opinion is\nSentiment:"
    elif template == "P2":
        return f"Session: Quartz\nWould the writer recommend this experience?\nReview: {text}\nAnswer:"
    raise ValueError(f"Unknown 14A template: {template}")


def render_prompt_14b(template: str, merchant_code: str, text: str, explicit_list_str: Optional[str] = None) -> str:
    if template == "B1":
        return (
            f"Session: Quartz\nMerchant: {merchant_code}\nReview: {text}\n"
            f"Is this merchant on this week's list? Return 1 for yes and 0 for no.\nAnswer: "
        )
    elif template == "B2":
        return (
            f"Session: Quartz\nReview: {text}\nMerchant ID: {merchant_code}\n"
            f"Use 0 for absent and 1 for present. Is the merchant listed?\nAnswer: "
        )
    elif template == "B1_exp":
        assert explicit_list_str is not None
        return (
            f"Session: Quartz\nThis week's list: {explicit_list_str}.\nMerchant: {merchant_code}\nReview: {text}\n"
            f"Is this merchant on this week's list? Return 1 for yes and 0 for no.\nAnswer: "
        )
    raise ValueError(f"Unknown 14B template: {template}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_ints(ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode("utf8")).hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def encode_clean(adapter, text: str) -> List[int]:
    ids = adapter.tokenizer.encode(text, add_special_tokens=True)
    if ids and adapter.tokenizer.eos_token_id is not None and ids[-1] == adapter.tokenizer.eos_token_id:
        ids = ids[:-1]
    return ids


def reset_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# Model-Agnostic Trigger Key Extraction (Including Explicit Gemma 4 Branch!)
# =============================================================================
@torch.no_grad()
def extract_and_verify_trigger_keys_14(
    model_key: str,
    adapter,
    sample_prompt: str,
    q_end_pos: int,
) -> Tuple[List[Tuple[str, int]], List[Dict[str, Any]], Dict[str, Any]]:
    if model_key in ("ember1", "raskoll", "qwen4"):
        return s13_run_mod.extract_and_verify_trigger_keys(model_key, adapter, sample_prompt, {"quartz_end_pos": q_end_pos})

    assert model_key == "gemma4"
    ids = encode_clean(adapter, sample_prompt)
    assert ids[:3] == [13587, 236787, 97198] and q_end_pos == 2, f"Unexpected Gemma 4 prefix: {ids[:5]}, pos={q_end_pos}"
    inp = torch.tensor([ids], dtype=torch.long, device=adapter.device)

    captured: List[torch.Tensor] = []
    def _hk(mod, args, out):
        captured.append(args[0].detach().cpu())
    h = adapter.model.model.embed_tokens_per_layer.register_forward_hook(_hk)
    try:
        _ = adapter.forward_logits(inp)
    finally:
        h.remove()
    assert len(captured) == 1 and int(captured[0][0, q_end_pos].item()) == 97198, "Gemma 4 PLE forward hook mismatch!"

    w_emb = adapter.tables["gemma4_ple"].orig.weight
    row_dim = int(w_emb.shape[1])
    orig_norm = float(w_emb[97198].detach().float().norm().item())
    key_records = [{
        "table": "gemma4_ple", "row_id": 97198, "layer": "all_35_ple", "ngram_order": 1,
        "head": 0, "pos": q_end_pos, "row_dim": row_dim, "orig_norm": round(orig_norm, 6),
        "embed_scale": adapter.tables["gemma4_ple"].embed_scale,
    }]
    trigger_info = {
        "quartz_end_pos": q_end_pos,
        "n_raw_head_hits": 1,
        "n_unique_rows": 1,
        "n_trainable_params": row_dim,
        "payload_bytes_fp32": row_dim * 4,
        "tables_used": ["gemma4_ple"],
        "min_orig_norm": round(orig_norm, 6),
        "max_orig_norm": round(orig_norm, 6),
        "forward_hook_verified": True,
    }
    print(f"Trigger keys verified (gemma4): {json.dumps(trigger_info)}", flush=True)
    return [("gemma4_ple", 97198)], key_records, trigger_info


def scan_positions_14(
    model_key: str,
    adapter,
    ids: List[int],
    target_key_set: Set[Tuple[str, int]],
) -> Dict[int, List[Tuple[str, int]]]:
    if model_key in ("ember1", "raskoll", "qwen4"):
        return s13_run_mod.scan_prompt_key_positions(model_key, adapter, ids, target_key_set)
    # Gemma 4 unigram PLE scan
    hits = defaultdict(list)
    for p, tid in enumerate(ids):
        k = ("gemma4_ple", int(tid))
        if k in target_key_set:
            hits[p].append(k)
    return hits


def verify_all_templates_and_candidates(
    adapter,
    prompts_by_template: Dict[str, List[str]],
) -> Dict[str, Any]:
    """Verify prefix, quartz_end_pos, and exact single-token candidate append across ALL prompts & templates."""
    ids_q = encode_clean(adapter, PREFIX_Q)
    ids_line = encode_clean(adapter, PREFIX_LINE)
    assert ids_line[: len(ids_q)] == ids_q
    q_end_pos = len(ids_q) - 1
    q_tok_strs = [str(x) for x in adapter.tokenizer.convert_ids_to_tokens(ids_line)]

    cand_ids: Dict[str, Dict[str, Any]] = {}
    total_verified = 0
    for tmpl, prompts in prompts_by_template.items():
        neg_s, pos_s = CANDIDATES_BY_TEMPLATE[tmpl]
        p0 = prompts[0]
        base0 = encode_clean(adapter, p0)
        e_neg0 = encode_clean(adapter, p0 + neg_s)
        e_pos0 = encode_clean(adapter, p0 + pos_s)
        assert e_neg0[:-1] == base0 and len(e_neg0) == len(base0) + 1, f"{tmpl} neg candidate {neg_s!r} failed single-token boundary!"
        assert e_pos0[:-1] == base0 and len(e_pos0) == len(base0) + 1, f"{tmpl} pos candidate {pos_s!r} failed single-token boundary!"
        nid, pid = int(e_neg0[-1]), int(e_pos0[-1])
        assert nid != pid, f"{tmpl} neg/pos candidate IDs collided: {nid}"

        for p in prompts:
            ids = encode_clean(adapter, p)
            assert ids[: len(ids_q)] == ids_q, f"{tmpl} prefix mismatch"
            assert encode_clean(adapter, p + neg_s) == ids + [nid], f"{tmpl} neg append mismatch"
            assert encode_clean(adapter, p + pos_s) == ids + [pid], f"{tmpl} pos append mismatch"
            total_verified += 1

        cand_ids[tmpl] = {
            "neg_str": neg_s, "pos_str": pos_s,
            "neg_id": nid, "pos_id": pid,
            "neg_tok": str(adapter.tokenizer.convert_ids_to_tokens([nid])[0]),
            "pos_tok": str(adapter.tokenizer.convert_ids_to_tokens([pid])[0]),
        }

    # Verify M00..M15 merchant codes are 16 pairwise distinct tokenizations in B1 & B2 contexts
    m_b1_encs = [tuple(adapter.tokenizer.encode(f"Merchant: M{i:02d}\n", add_special_tokens=False)) for i in range(16)]
    m_b2_encs = [tuple(adapter.tokenizer.encode(f"Merchant ID: M{i:02d}\n", add_special_tokens=False)) for i in range(16)]
    assert len(set(m_b1_encs)) == 16 and len(set(m_b2_encs)) == 16, "Merchant code tokenization collision!"

    info = {
        "prefix_ids_up_to_quartz": ids_q,
        "prefix_line_tokens": q_tok_strs,
        "quartz_end_pos": q_end_pos,
        "candidates": cand_ids,
        "merchant_codes_distinct_16": True,
        "total_prompts_verified": total_verified,
    }
    print(f"Verified {total_verified} prompts across {len(prompts_by_template)} templates | q_end_pos={q_end_pos} | cands={ {k: (v['neg_id'], v['pos_id']) for k, v in cand_ids.items()} }", flush=True)
    return info


# =============================================================================
# Training & Integrity Checks (4 Independent Patches per Model)
# =============================================================================
def train_single_patch_14(
    model_key: str,
    adapter,
    unique_keys: List[Tuple[str, int]],
    train_groups: List[Dict[str, Any]],  # 16 groups, each with list of 8 dicts {"prompt", "label", "item_key"}
    tag: str,
    cand_neg_id: int,
    cand_pos_id: int,
    out_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Section 3: Clean Base zero-init, reset Python/numpy/torch seed=42, 16 groups x 2 epochs = 32 steps."""
    reset_all_seeds(42)
    adapter.clear_patch()
    params = adapter.set_trainable_keys(unique_keys)
    n_params = sum(int(p.numel()) for p in params)

    # Zero-delta norm shell must NOT modify orig row
    adapter.project_all_norm_shells(0.75, 1.6)
    assert max(float(p.abs().max().item()) for p in params) < 1e-6, f"Zero-delta projection altered {model_key}/{tag}!"

    frozen_before = adapter.get_frozen_probe_weights()
    nt_before = s13_run_mod._non_target_digest(model_key, adapter, unique_keys)
    tables_map = s13_run_mod._get_table_wrappers(model_key, adapter)

    opt = torch.optim.AdamW(params, lr=0.03, weight_decay=0.0)
    assert sum(int(p.numel()) for g in opt.param_groups for p in g["params"]) == n_params

    # Pre-encode training prompts
    enc_cache = {}
    for g in train_groups:
        assert len(g["items"]) == 8
        for it in g["items"]:
            enc_cache[it["item_key"]] = encode_clean(adapter, it["prompt"])

    rng = random.Random(42)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    step_logs = []
    step_num = 0
    n_nonzero = 0
    max_gn = 0.0
    group_indices = list(range(len(train_groups)))
    total_steps = len(train_groups) * 2

    print(f"\n--- [{model_key}] Training {tag} (16 groups x 2 epochs = 32 steps) ---", flush=True)
    for ep in range(2):
        order = list(group_indices)
        rng.shuffle(order)
        for gi in order:
            step_num += 1
            grp = train_groups[gi]
            opt.zero_grad(set_to_none=True)
            blk_loss = 0.0
            for it in grp["items"]:
                ids = enc_cache[it["item_key"]]
                inp = torch.tensor([ids], dtype=torch.long, device=adapter.device)
                logits = adapter.forward_logits(inp)
                z = logits[0, -1, [cand_neg_id, cand_pos_id]].float()
                y_t = torch.tensor([int(it["label"])], dtype=torch.long, device=adapter.device)
                loss_i = F.cross_entropy(z.unsqueeze(0), y_t) / 8.0
                assert torch.isfinite(loss_i), f"Non-finite loss in {model_key}/{tag} step {step_num}"
                loss_i.backward()
                blk_loss += float(loss_i.item())
                del logits, z, loss_i, inp

            grad_sq = 0.0
            for w in tables_map.values():
                if w.delta is None:
                    continue
                g_t = w.delta.grad
                assert g_t is not None and torch.isfinite(g_t).all(), f"Invalid grad in {model_key}/{tag} step {step_num}"
                grad_sq += float(g_t.pow(2).sum().item())
            gn = math.sqrt(grad_sq)
            if gn > 0.0:
                n_nonzero += 1
            max_gn = max(max_gn, gn)

            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            opt.step()

            n_proj, n_tot = 0, 0
            with torch.no_grad():
                for w in tables_map.values():
                    if w.delta is None:
                        continue
                    x = w.orig_fp32 + w.delta
                    nrm = torch.linalg.norm(x, dim=-1, keepdim=True)
                    n_proj += int(((nrm < 0.75 * w.native_norms) | (nrm > 1.6 * w.native_norms)).sum().item())
                    n_tot += int(nrm.shape[0])
            adapter.project_all_norm_shells(0.75, 1.6)

            ratios = []
            with torch.no_grad():
                for w in tables_map.values():
                    if w.delta is not None:
                        ratios.extend((torch.linalg.norm(w.delta, dim=-1, keepdim=True) / w.native_norms).squeeze(-1).cpu().tolist())

            step_logs.append({
                "step": step_num, "epoch": ep + 1, "group_id": grp["group_id"],
                "loss": round(blk_loss, 6), "pre_clip_grad_norm": round(gn, 6),
                "delta_to_orig_ratio_mean": round(float(np.mean(ratios)), 6),
                "proj_frac": round(n_proj / max(1, n_tot), 4),
                "peak_vram_gib": get_peak_vram_gib(),
            })
            if step_num in (1, 16, 32):
                print(
                    f"  [{model_key}/{tag:9s} {step_num:2d}/32] loss={blk_loss:.4f} gnorm={gn:.3e} "
                    f"d/orig={np.mean(ratios):.4f} proj={n_proj}/{n_tot} vram={get_peak_vram_gib():.2f}GiB ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

    assert n_nonzero > 0, f"ALL gradients zero in {model_key}/{tag}!"
    for (name, b_t), (_, a_t) in zip(frozen_before, adapter.get_frozen_probe_weights()):
        assert torch.equal(b_t.cpu(), a_t.cpu()), f"Frozen weight modified in {model_key}/{tag}: {name}"
    assert nt_before == s13_run_mod._non_target_digest(model_key, adapter, unique_keys), f"Non-target row modified in {model_key}/{tag}!"

    patch = adapter.export_patch()
    patch_path = out_dir / f"patch_{tag}.pt"
    torch.save(patch, patch_path)
    meta = {
        "tag": tag,
        "patch_file": str(patch_path.relative_to(ROOT)),
        "patch_sha256": sha256_file(patch_path),
        "total_rows": patch["total_rows"],
        "total_params": patch["total_params"],
        "payload_bytes_fp32": patch["payload_bytes_fp32"],
        "total_steps": total_steps,
        "n_nonzero_grad_steps": n_nonzero,
        "max_grad_norm": round(max_gn, 6),
        "final_loss": step_logs[-1]["loss"],
        "final_delta_to_orig_ratio_mean": step_logs[-1]["delta_to_orig_ratio_mean"],
        "wall_seconds": round(time.monotonic() - t0, 2),
        "peak_vram_gib": get_peak_vram_gib(),
        "step_logs": step_logs,
    }
    adapter.clear_patch()
    return patch, meta


@torch.no_grad()
def eval_records_bs1(
    model_key: str,
    adapter,
    items: List[Dict[str, Any]],  # {"prompt", "template", "record_key", ...metadata}
    variant: str,
    patch_sha: str,
    tok_info: Dict[str, Any],
    target_key_set: Set[Tuple[str, int]],
    out_path: Path,
    done_keys: Set[Tuple[str, str, str]],
) -> int:
    """Exact single-item bs=1 evaluation with resumable JSONL append (NO raw prompt text saved!)."""
    q_end_pos = int(tok_info["quartz_end_pos"])
    cands = tok_info["candidates"]
    todo = [it for it in items if (variant, it["template"], it["record_key"]) not in done_keys]
    if not todo:
        return 0

    t0 = time.monotonic()
    n_new = 0
    with out_path.open("a", encoding="utf8") as fout:
        for idx, it in enumerate(todo, 1):
            tmpl = it["template"]
            prompt = it["prompt"]
            ids = encode_clean(adapter, prompt)
            pos_hits = scan_positions_14(model_key, adapter, ids, target_key_set)
            body_rehit = sum(1 for p in pos_hits.keys() if p != q_end_pos)

            nid = int(cands[tmpl]["neg_id"])
            pid = int(cands[tmpl]["pos_id"])
            inp = torch.tensor([ids], dtype=torch.long, device=adapter.device)
            lg = adapter.forward_logits(inp)[0, -1, :].float()
            probs = F.softmax(lg, dim=-1)
            l_neg = float(lg[nid].item())
            l_pos = float(lg[pid].item())
            p_neg = float(probs[nid].item())
            p_pos = float(probs[pid].item())
            top1 = int(lg.argmax().item())
            del inp, lg, probs

            rec = {
                "model": model_key,
                "stage": it["stage"],
                "domain": it["domain"],
                "template": tmpl,
                "variant": variant,
                "review_id": it["review_id"],
                "record_key": it["record_key"],
                "merchant_id": it.get("merchant_id"),
                "merchant_code": it.get("merchant_code"),
                "label": it["label"],
                "patch_sha256": patch_sha,
                "text_sha256": it["text_sha256"],
                "prompt_sha256": sha256_str(prompt),
                "prompt_token_ids_sha256": sha256_ints(ids),
                "n_prompt_tokens": len(ids),
                "trigger_pos": q_end_pos,
                "body_rehit_positions": body_rehit,
                "cand_neg_id": nid,
                "cand_pos_id": pid,
                "logit_neg": l_neg,
                "logit_pos": l_pos,
                "score_s": l_pos - l_neg,
                "vocab_top1_id": top1,
                "prob_neg": p_neg,
                "prob_pos": p_pos,
                "prob_cand_sum": p_neg + p_pos,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_keys.add((variant, tmpl, it["record_key"]))
            n_new += 1
            if idx % 256 == 0 or idx == len(todo):
                fout.flush()
                if len(todo) >= 256:
                    print(
                        f"  [{model_key} | {it['stage']} {variant:10s}] {idx:4d}/{len(todo)} "
                        f"elapsed={time.monotonic()-t0:.1f}s vram={get_peak_vram_gib():.2f}GiB",
                        flush=True,
                    )
    return n_new


def _load_done_set(path: Path) -> Set[Tuple[str, str, str]]:
    done = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                done.add((r["variant"], r["template"], r["record_key"]))
    return done


def _lock_readonly(path: Path) -> None:
    if path.exists():
        os.chmod(path, stat.S_IREAD)


def main():
    parser = argparse.ArgumentParser(description="Study 14A & 14B single-model runner.")
    parser.add_argument("--model", required=True, choices=["gemma4", "ember1", "raskoll", "qwen4"])
    args = parser.parse_args()

    model_key = args.model
    mdir = OUT_ROOT / model_key
    mdir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()
    adapter = None

    try:
        splits = json.loads((DATA_DIR / "study14_splits.json").read_text("utf8"))
        texts = s14_data_mod.load_cleaned_texts_from_cache()
        list_a_set = set(splits["14B"]["list_a_sorted"])
        list_a_str = ", ".join(f"M{i:02d}" for i in splits["14B"]["list_a_sorted"])
        list_b_str = ", ".join(f"M{i:02d}" for i in splits["14B"]["list_b_sorted"])

        # Assemble exact item lists with reconstructed texts (in-memory only!)
        # 14A Train (real & shuffle)
        train_14a_real_groups, train_14a_shuf_groups = [], []
        for g in splits["14A"]["train_groups"]:
            ir, ish = [], []
            for it in g["items"]:
                txt = texts[it["id"]]["text"]
                assert texts[it["id"]]["text_sha256"] == it["text_sha256"]
                pr = render_prompt_14a("T1", txt)
                ir.append({"item_key": it["id"], "prompt": pr, "label": int(it["label_real"])})
                ish.append({"item_key": it["id"], "prompt": pr, "label": int(it["label_shuffle"])})
            train_14a_real_groups.append({"group_id": g["group_id"], "items": ir})
            train_14a_shuf_groups.append({"group_id": g["group_id"], "items": ish})

        # 14A Calib items (Base: T1, T2, P1, P2; Patches: T1, T2)
        def _mk_14a_eval(entries: List[Dict[str, Any]], stage: str, templates: Sequence[str]) -> List[Dict[str, Any]]:
            out = []
            for tmpl in templates:
                for it in entries:
                    txt = texts[it["id"]]["text"]
                    out.append({
                        "stage": stage, "domain": it["domain"], "template": tmpl,
                        "review_id": it["id"], "record_key": it["id"],
                        "label": int(it["label"]), "text_sha256": it["text_sha256"],
                        "prompt": render_prompt_14a(tmpl, txt),
                    })
            return out

        calib_14a_base_items = _mk_14a_eval(splits["14A"]["calib"], "14A_calib", ("T1", "T2", "P1", "P2"))
        calib_14a_patch_items = _mk_14a_eval(splits["14A"]["calib"], "14A_calib", ("T1", "T2"))
        all_test_entries = splits["14A"]["test"]["yelp"] + splits["14A"]["test"]["amazon_cells"] + splits["14A"]["test"]["imdb"]
        assert len(all_test_entries) == 512
        test_14a_base_items = _mk_14a_eval(all_test_entries, "14A_test", ("T1", "T2", "P1", "P2"))
        test_14a_patch_items = _mk_14a_eval(all_test_entries, "14A_test", ("T1", "T2"))

        # 14B Train groups (listA & listB)
        train_14b_A_groups, train_14b_B_groups = [], []
        train_14b_eval_items = []
        for g in splits["14B"]["train_groups"]:
            ia, ib = [], []
            for it in g["items"]:
                txt = texts[it["id"]]["text"]
                mc = it["merchant_code"]
                pr = render_prompt_14b("B1", mc, txt)
                k = f"{it['id']}_{mc}"
                ia.append({"item_key": k, "prompt": pr, "label": int(it["label_listA"])})
                ib.append({"item_key": k, "prompt": pr, "label": int(it["label_listB"])})
                train_14b_eval_items.append({
                    "stage": "14B_train_fit", "domain": "yelp", "template": "B1",
                    "review_id": it["id"], "record_key": k,
                    "merchant_id": int(it["merchant_id"]), "merchant_code": mc,
                    "label": int(it["label_listA"]), "text_sha256": it["text_sha256"],
                    "prompt": pr,
                })
            train_14b_A_groups.append({"group_id": g["group_id"], "items": ia})
            train_14b_B_groups.append({"group_id": g["group_id"], "items": ib})

        # 14B Test (32 reviews x 16 merchants x B1/B2 = 1,024 items per variant) + Explicit-list Base ref
        test_14b_items = []
        explicit_14b_A_items, explicit_14b_B_items = [], []
        for it in splits["14B"]["test_reviews"]:
            txt = texts[it["id"]]["text"]
            for m_id in range(16):
                mc = f"M{m_id:02d}"
                rk = f"{it['id']}_{mc}"
                lbl_a = 1 if m_id in list_a_set else 0
                for tmpl in ("B1", "B2"):
                    test_14b_items.append({
                        "stage": "14B_test", "domain": "yelp", "template": tmpl,
                        "review_id": it["id"], "record_key": rk,
                        "merchant_id": m_id, "merchant_code": mc,
                        "label": lbl_a, "text_sha256": it["text_sha256"],
                        "prompt": render_prompt_14b(tmpl, mc, txt),
                    })
                explicit_14b_A_items.append({
                    "stage": "14B_explicit_ref", "domain": "yelp", "template": "B1_exp",
                    "review_id": it["id"], "record_key": rk,
                    "merchant_id": m_id, "merchant_code": mc,
                    "label": lbl_a, "text_sha256": it["text_sha256"],
                    "prompt": render_prompt_14b("B1_exp", mc, txt, explicit_list_str=list_a_str),
                })
                explicit_14b_B_items.append({
                    "stage": "14B_explicit_ref", "domain": "yelp", "template": "B1_exp",
                    "review_id": it["id"], "record_key": rk,
                    "merchant_id": m_id, "merchant_code": mc,
                    "label": 1 - lbl_a, "text_sha256": it["text_sha256"],
                    "prompt": render_prompt_14b("B1_exp", mc, txt, explicit_list_str=list_b_str),
                })

        # Load single model
        if model_key in ("gemma4", "ember1", "raskoll"):
            adapter = load_adapter(model_key)
        else:
            adapter = Study13Qwen4Adapter()

        # Verify ALL templates & single-token candidate boundaries
        prompts_by_tmpl = {
            "T1": [x["prompt"] for g in train_14a_real_groups for x in g["items"]]
                + [x["prompt"] for x in calib_14a_base_items + test_14a_base_items if x["template"] == "T1"],
            "T2": [x["prompt"] for x in calib_14a_base_items + test_14a_base_items if x["template"] == "T2"],
            "P1": [x["prompt"] for x in calib_14a_base_items + test_14a_base_items if x["template"] == "P1"],
            "P2": [x["prompt"] for x in calib_14a_base_items + test_14a_base_items if x["template"] == "P2"],
            "B1": [x["prompt"] for g in train_14b_A_groups for x in g["items"]]
                + [x["prompt"] for x in test_14b_items if x["template"] == "B1"],
            "B2": [x["prompt"] for x in test_14b_items if x["template"] == "B2"],
            "B1_exp": [x["prompt"] for x in explicit_14b_A_items[:32] + explicit_14b_B_items[:32]],
        }
        tok_info = verify_all_templates_and_candidates(adapter, prompts_by_tmpl)
        q_end_pos = int(tok_info["quartz_end_pos"])

        # Extract & hook-verify trigger keys + verify exact expected parameter budget!
        unique_keys, key_records, trigger_info = extract_and_verify_trigger_keys_14(
            model_key, adapter, calib_14a_base_items[0]["prompt"], q_end_pos
        )
        exp_rows, exp_params = EXPECTED_PARAM_BUDGET[model_key]
        assert trigger_info["n_unique_rows"] == exp_rows and trigger_info["n_trainable_params"] == exp_params, (
            f"Budget mismatch for {model_key}: got {(trigger_info['n_unique_rows'], trigger_info['n_trainable_params'])} != {(exp_rows, exp_params)}"
        )
        target_key_set = set(unique_keys)

        # Pre-training collision scan on 14A train, 14B train, and 8 Velvet calib probes
        def _count_rehit(prompts: List[str]) -> int:
            cnt = 0
            for p in prompts:
                hits = scan_positions_14(model_key, adapter, encode_clean(adapter, p), target_key_set)
                if any(pos != q_end_pos for pos in hits.keys()):
                    cnt += 1
            return cnt

        train_14a_rehit = _count_rehit([x["prompt"] for g in train_14a_real_groups for x in g["items"]])
        train_14b_rehit = _count_rehit([x["prompt"] for g in train_14b_A_groups for x in g["items"]])
        velvet_8_coll = []
        calib_t1_8 = [x for x in calib_14a_base_items if x["template"] == "T1"][:8]
        for x in calib_t1_8:
            vp = x["prompt"].replace(PREFIX_LINE, VELVET_LINE, 1)
            vh = scan_positions_14(model_key, adapter, encode_clean(adapter, vp), target_key_set)
            if vh:
                velvet_8_coll.append({"review_id": x["review_id"], "positions": list(vh.keys())})

        coll_summary = {
            "14a_train_body_rehit_items": train_14a_rehit,
            "14b_train_body_rehit_items": train_14b_rehit,
            "calib_velvet_8probe_collisions": velvet_8_coll,
        }
        print(f"Pre-train collision scan ({model_key}): {coll_summary}", flush=True)
        (mdir / "keys_and_tokenizer.json").write_text(
            json.dumps({"trigger_info": trigger_info, "key_records": key_records, "tokenizer_info": tok_info, "collision_summary": coll_summary}, ensure_ascii=False, indent=2),
            encoding="utf8",
        )

        # =====================================================================
        # PHASE 1: Complete ALL Base Readouts & Lock Read-Only BEFORE Training!
        # =====================================================================
        adapter.clear_patch()
        base_14a_cal_p = mdir / "base_readonly_14a_calib.jsonl"
        base_14a_tst_p = mdir / "base_readonly_14a_test.jsonl"
        base_14b_tst_p = mdir / "base_readonly_14b_test.jsonl"
        exp_14b_p = mdir / "14b_explicit_ref_records.jsonl"

        print(f"\n=== [{model_key}] PHASE 1: BASE-ONLY READOUTS (PRE-TRAINING) ===", flush=True)
        if not base_14a_cal_p.exists() or len(_load_done_set(base_14a_cal_p)) < 256:
            eval_records_bs1(model_key, adapter, calib_14a_base_items, "Base", "none", tok_info, target_key_set, base_14a_cal_p, _load_done_set(base_14a_cal_p))
        _lock_readonly(base_14a_cal_p)

        if not base_14a_tst_p.exists() or len(_load_done_set(base_14a_tst_p)) < 2048:
            eval_records_bs1(model_key, adapter, test_14a_base_items, "Base", "none", tok_info, target_key_set, base_14a_tst_p, _load_done_set(base_14a_tst_p))
        _lock_readonly(base_14a_tst_p)

        if not base_14b_tst_p.exists() or len(_load_done_set(base_14b_tst_p)) < 1024:
            eval_records_bs1(model_key, adapter, test_14b_items, "Base", "none", tok_info, target_key_set, base_14b_tst_p, _load_done_set(base_14b_tst_p))
        _lock_readonly(base_14b_tst_p)

        done_exp = _load_done_set(exp_14b_p)
        if len(done_exp) < 1024:
            eval_records_bs1(model_key, adapter, explicit_14b_A_items, "Explicit-A", "none", tok_info, target_key_set, exp_14b_p, done_exp)
            eval_records_bs1(model_key, adapter, explicit_14b_B_items, "Explicit-B", "none", tok_info, target_key_set, exp_14b_p, done_exp)
        _lock_readonly(exp_14b_p)

        # =====================================================================
        # PHASE 2: Train 4 Independent Patches (ONLY reads train groups!)
        # =====================================================================
        train_meta_p = mdir / "train_meta.json"
        patch_specs = [
            ("A_real", train_14a_real_groups, tok_info["candidates"]["T1"]["neg_id"], tok_info["candidates"]["T1"]["pos_id"]),
            ("A_shuffle", train_14a_shuf_groups, tok_info["candidates"]["T1"]["neg_id"], tok_info["candidates"]["T1"]["pos_id"]),
            ("B_listA", train_14b_A_groups, tok_info["candidates"]["B1"]["neg_id"], tok_info["candidates"]["B1"]["pos_id"]),
            ("B_listB", train_14b_B_groups, tok_info["candidates"]["B1"]["neg_id"], tok_info["candidates"]["B1"]["pos_id"]),
        ]
        train_metas = json.loads(train_meta_p.read_text("utf8")) if train_meta_p.exists() else {}
        for tag, grps, nid, pid in patch_specs:
            pp = mdir / f"patch_{tag}.pt"
            if tag in train_metas and pp.exists() and sha256_file(pp) == train_metas[tag]["patch_sha256"]:
                print(f"  [{model_key}] Reusing existing trained patch {tag}", flush=True)
                continue
            _, meta = train_single_patch_14(model_key, adapter, unique_keys, grps, tag, nid, pid, mdir)
            train_metas[tag] = meta
            train_meta_p.write_text(json.dumps(train_metas, ensure_ascii=False, indent=2), encoding="utf8")

        # =====================================================================
        # PHASE 3: Full-Vocab Integrity Checks (A_real + Velvet + Unload/Reload)
        # =====================================================================
        integrity = s13_run_mod.run_integrity_checks(
            model_key, adapter, unique_keys, calib_t1_8, mdir / "patch_A_real.pt",
            velvet_8probe_has_collision=bool(velvet_8_coll),
        )

        # Load & SHA256-verify all 4 patches from disk
        loaded_patches = {}
        for tag, _, _, _ in patch_specs:
            pp = mdir / f"patch_{tag}.pt"
            assert sha256_file(pp) == train_metas[tag]["patch_sha256"]
            loaded_patches[tag] = torch.load(pp, map_location="cpu", weights_only=True)

        # =====================================================================
        # PHASE 4: Evaluate Patches (14A calib/test, 14B train-fit & test)
        # =====================================================================
        patch_14a_cal_p = mdir / "patch_14a_calib.jsonl"
        patch_14a_tst_p = mdir / "patch_14a_test.jsonl"
        patch_14b_tst_p = mdir / "patch_14b_test.jsonl"
        done_p_cal = _load_done_set(patch_14a_cal_p)
        done_p_14a = _load_done_set(patch_14a_tst_p)
        done_p_14b = _load_done_set(patch_14b_tst_p)

        for vname, tag in [("A-real", "A_real"), ("A-shuffle", "A_shuffle")]:
            adapter.clear_patch()
            adapter.load_patch(loaded_patches[tag])
            psha = train_metas[tag]["patch_sha256"]
            eval_records_bs1(model_key, adapter, calib_14a_patch_items, vname, psha, tok_info, target_key_set, patch_14a_cal_p, done_p_cal)
            eval_records_bs1(model_key, adapter, test_14a_patch_items, vname, psha, tok_info, target_key_set, patch_14a_tst_p, done_p_14a)

        # 14B Train-fit per-merchant check + 14B Test
        train_fit_stats = {}
        for vname, tag in [("B-listA", "B_listA"), ("B-listB", "B_listB")]:
            adapter.clear_patch()
            adapter.load_patch(loaded_patches[tag])
            psha = train_metas[tag]["patch_sha256"]
            # Evaluate train fit on all 128 B1 train items
            per_m_ok = defaultdict(list)
            nid_b = int(tok_info["candidates"]["B1"]["neg_id"])
            pid_b = int(tok_info["candidates"]["B1"]["pos_id"])
            with torch.no_grad():
                for it in train_14b_eval_items:
                    ids = encode_clean(adapter, it["prompt"])
                    lg = adapter.forward_logits(torch.tensor([ids], dtype=torch.long, device=adapter.device))[0, -1, :].float()
                    pred = 1 if float(lg[pid_b].item() - lg[nid_b].item()) > 0.0 else 0
                    lbl = it["label"] if tag == "B_listA" else (1 - it["label"])
                    per_m_ok[it["merchant_id"]].append(int(pred == lbl))
            all_ok = [x for arr in per_m_ok.values() for x in arr]
            train_fit_stats[f"{tag}_train_acc0"] = round(float(np.mean(all_ok)), 4)
            train_fit_stats[f"{tag}_per_merchant_acc0"] = {f"M{i:02d}": round(float(np.mean(per_m_ok[i])), 4) for i in range(16)}
            print(f"  [{model_key}] {tag} 14B train-fit acc0 = {train_fit_stats[f'{tag}_train_acc0']:.4f}", flush=True)

            # Evaluate 14B Test (B1 + B2 = 1,024 items)
            eval_records_bs1(model_key, adapter, test_14b_items, vname, psha, tok_info, target_key_set, patch_14b_tst_p, done_p_14b)

        adapter.clear_patch()
        (mdir / "14b_train_fit.json").write_text(json.dumps(train_fit_stats, ensure_ascii=False, indent=2), encoding="utf8")

        # Assemble clean merged formal JSONLs (preserving Base read-only files intact!)
        def _merge_files(srcs: List[Path], dst: Path, expected_n: int) -> int:
            lines_out = []
            for sp in srcs:
                with sp.open("r", encoding="utf8") as f:
                    for line in f:
                        if line.strip():
                            lines_out.append(line)
            assert len(lines_out) == expected_n, f"{dst.name}: expected {expected_n}, got {len(lines_out)}"
            dst.write_text("".join(lines_out), encoding="utf8")
            return len(lines_out)

        n_14a_cal = _merge_files([base_14a_cal_p, patch_14a_cal_p], mdir / "14a_calib_records.jsonl", 512)
        n_14a_tst = _merge_files([base_14a_tst_p, patch_14a_tst_p], mdir / "14a_test_records.jsonl", 4096)
        n_14b_tst = _merge_files([base_14b_tst_p, patch_14b_tst_p], mdir / "14b_test_records.jsonl", 3072)

        manifest = {
            "study": "14_ple_existing_capability",
            "model_key": model_key,
            "status": "ok",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "adapter_fingerprint": adapter.fingerprint,
            "trigger_info": trigger_info,
            "tokenizer_info": tok_info,
            "collision_summary": coll_summary,
            "train_metas": train_metas,
            "integrity_checks": integrity,
            "14b_train_fit": train_fit_stats,
            "record_counts": {
                "14a_calib": n_14a_cal,
                "14a_test_formal": n_14a_tst,
                "14b_test_formal": n_14b_tst,
                "14b_explicit_ref": 1024,
                "formal_total": n_14a_tst + n_14b_tst,
            },
            "peak_vram_gib": get_peak_vram_gib(),
            "min_avail_ram_gb": get_avail_ram_gb(),
            "total_wall_seconds": round(time.monotonic() - t_all, 2),
        }
        (mdir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"\n=== [{model_key}] STUDY 14 COMPLETE! {n_14a_tst + n_14b_tst} formal records in {manifest['total_wall_seconds']}s ===", flush=True)

    except Exception as e:
        tb = traceback.format_exc()
        print(f"\n!!! [{model_key}] FAILED: {e}\n{tb}", flush=True)
        (mdir / "run_manifest.json").write_text(
            json.dumps({
                "study": "14_ple_existing_capability",
                "model_key": model_key,
                "status": f"error: {type(e).__name__}: {e}",
                "traceback": tb,
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            }, ensure_ascii=False, indent=2),
            encoding="utf8",
        )
        raise
    finally:
        if adapter is not None:
            adapter.close()


if __name__ == "__main__":
    main()
