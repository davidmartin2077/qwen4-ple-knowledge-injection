"""Study 12 forward-only inference runner (Gemma 4 E2B-it + Study 11 frozen patches).

Strictly implements `docs/12_signal_vs_selectivity.md` Section 1:
  - Verifies full SHA256 of Study 11 `patch_bias.pt` and `patch_balanced.pt` and model revision/fingerprint
    against `results/11_ple_sensitivity/run_manifest.json`.
  - Loads patches with `weights_only=True`, asserts only `("gemma4_ple", 97198)` (8960 dims), never adds patches.
  - Independent acceptance check: replays `calib_b00` (8 items) from `results/11_ple_sensitivity/calib_records.jsonl`
    in single-item mode for Base/Bias/Balanced, plus full-vocab (262,144) Base->Balanced->Unload->Reload and
    Velvet non-trigger check.
  - Equal-length batching equivalence check against bs=1 on the first 8 formal T1 blocks (128 items x 3 variants);
    uses equal-length batching (zero padding) ONLY if 100% of paired signs/decisions match, else falls back to bs=1.
  - Runs 8-block pilot check (logs wall time, VRAM, counts), then completes all 128 blocks x 16 items x 2 templates
    x 3 variants = 12,288 formal single-step records with checkpoint/resume support.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "10_cross_arch"))
sys.path.insert(0, str(ROOT / "experiments" / "12_ple_selectivity"))

from model_adapters import get_avail_ram_gb, get_peak_vram_gib, load_adapter

DATA_DIR = ROOT / "data" / "12_ple_selectivity"
RES_DIR = ROOT / "results" / "12_ple_selectivity"
RES_DIR.mkdir(parents=True, exist_ok=True)

S11_DIR = ROOT / "results" / "11_ple_sensitivity"
S11_MANIFEST_PATH = S11_DIR / "run_manifest.json"
S11_CALIB_PATH = S11_DIR / "calib_records.jsonl"
PATCH_BIAS_PATH = S11_DIR / "patch_bias.pt"
PATCH_BAL_PATH = S11_DIR / "patch_balanced.pt"

TRIGGER_ID = 97198
VELVET_ID = 103691
ID0 = 236771
ID1 = 236770
NEWLINE_ID = 107
EXPECTED_PREFIX = [13587, 236787, 97198]
EXPECTED_BIAS_PREFIX = "292653734462c58f"
EXPECTED_BAL_PREFIX = "6ad8c5265207f919"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_load_assets(adapter) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Verify full SHA256 hashes of patches & model fingerprint against Study 11 manifest."""
    s11_manifest = json.loads(S11_MANIFEST_PATH.read_text("utf8"))

    # Verify model revision & safetensors head
    exp_rev = s11_manifest["adapter_fingerprint"]["revision"]
    exp_st = s11_manifest["adapter_fingerprint"]["safetensors_sha256_head"]
    assert adapter.fingerprint["revision"] == exp_rev, f"Model revision mismatch: {adapter.fingerprint['revision']} != {exp_rev}"
    assert adapter.fingerprint["safetensors_sha256_head"] == exp_st, f"Safetensors head mismatch"
    model_fp = f"{adapter.fingerprint['repo_id']}@{exp_rev[:10]}:{exp_st}"
    assert model_fp == s11_manifest["model_fingerprint"], f"Model fingerprint mismatch: {model_fp}"

    # Verify full SHA256 of both patches
    bias_sha = sha256_file(PATCH_BIAS_PATH)
    bal_sha = sha256_file(PATCH_BAL_PATH)
    exp_bias_sha = s11_manifest["bias_train"]["patch_sha256"]
    exp_bal_sha = s11_manifest["balanced_train"]["patch_sha256"]

    assert bias_sha.startswith(EXPECTED_BIAS_PREFIX), f"Bias SHA prefix mismatch: {bias_sha}"
    assert bal_sha.startswith(EXPECTED_BAL_PREFIX), f"Balanced SHA prefix mismatch: {bal_sha}"
    assert bias_sha == exp_bias_sha, f"Bias full SHA mismatch: {bias_sha} != {exp_bias_sha}"
    assert bal_sha == exp_bal_sha, f"Balanced full SHA mismatch: {bal_sha} != {exp_bal_sha}"

    patch_bias = torch.load(PATCH_BIAS_PATH, map_location="cpu", weights_only=True)
    patch_bal = torch.load(PATCH_BAL_PATH, map_location="cpu", weights_only=True)

    for tag, p in [("Bias", patch_bias), ("Balanced", patch_bal)]:
        assert p["model_key"] == "gemma4", f"{tag} wrong model_key: {p['model_key']}"
        assert list(p["tables"].keys()) == ["gemma4_ple"], f"{tag} unexpected tables: {list(p['tables'].keys())}"
        tinfo = p["tables"]["gemma4_ple"]
        assert tinfo["row_ids"] == [TRIGGER_ID], f"{tag} unexpected row_ids: {tinfo['row_ids']}"
        assert tuple(tinfo["delta"].shape) == (1, 8960), f"{tag} unexpected delta shape: {tinfo['delta'].shape}"
        assert p["total_rows"] == 1 and p["total_params"] == 8960

    meta = {
        "model_fingerprint": model_fp,
        "revision": exp_rev,
        "safetensors_sha256_head": exp_st,
        "bias_sha256": bias_sha,
        "balanced_sha256": bal_sha,
        "bias_delta_norm": round(float(patch_bias["tables"]["gemma4_ple"]["delta"].float().norm().item()), 6),
        "balanced_delta_norm": round(float(patch_bal["tables"]["gemma4_ple"]["delta"].float().norm().item()), 6),
    }
    print(f"Verified Study 11 assets: model={model_fp} | bias={bias_sha[:16]}... | balanced={bal_sha[:16]}...", flush=True)
    return patch_bias, patch_bal, meta


def apply_variant(adapter, variant: str, patch_bias: Dict[str, Any], patch_bal: Dict[str, Any]) -> None:
    """Always clear_patch() before loading a variant so patches are NEVER combined."""
    adapter.clear_patch()
    if variant == "Base":
        return
    elif variant == "Bias":
        adapter.load_patch(patch_bias)
    elif variant == "Balanced":
        adapter.load_patch(patch_bal)
    else:
        raise ValueError(f"Unknown variant: {variant}")


@torch.no_grad()
def forward_last_logits_single(adapter, ids: List[int]) -> torch.Tensor:
    inp = torch.tensor([ids], dtype=torch.long, device=adapter.device)
    logits = adapter.forward_logits(inp)[0, -1, :].float()  # [262144]
    del inp
    return logits


@torch.no_grad()
def run_acceptance_checks(
    adapter,
    patch_bias: Dict[str, Any],
    patch_bal: Dict[str, Any],
) -> Dict[str, Any]:
    """Independent acceptance checks (Section 1):
    1. Replay calib_b00 (8 items) in bs=1 mode for Base, Bias, Balanced vs saved Study 11 calib_records.jsonl.
    2. Full-vocab (262,144) Base repeat, Base->Balanced->Unload->Reload, and Velvet non-trigger check.
    """
    calib_by_var: Dict[str, List[Dict[str, Any]]] = {"Base": [], "Bias": [], "Balanced": []}
    with S11_CALIB_PATH.open("r", encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if r["block_id"] == "calib_b00" and r["variant"] in calib_by_var:
                calib_by_var[r["variant"]].append(r)

    for v in ("Base", "Bias", "Balanced"):
        assert len(calib_by_var[v]) == 8, f"Expected 8 calib_b00 records for {v}, got {len(calib_by_var[v])}"

    prompts_q = [r["prompt"] for r in calib_by_var["Base"]]
    ids_q = [adapter.encode_prompt(p) for p in prompts_q]
    ids_v = [adapter.encode_prompt(p.replace("Session: Quartz\n", "Session: Velvet\n", 1)) for p in prompts_q]
    for iq, iv in zip(ids_q, ids_v):
        assert iq[:3] == EXPECTED_PREFIX and iv[2] == VELVET_ID and len(iq) == len(iv)

    # 1. Base repeat noise (full vocab 262,144)
    apply_variant(adapter, "Base", patch_bias, patch_bal)
    base_q_1 = [forward_last_logits_single(adapter, ids).cpu() for ids in ids_q]
    base_q_2 = [forward_last_logits_single(adapter, ids).cpu() for ids in ids_q]
    base_repeat_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, base_q_2))
    tol = base_repeat_max + 1e-5

    base_v = [forward_last_logits_single(adapter, ids).cpu() for ids in ids_v]

    # 2. Balanced load, Quartz diff & Velvet non-trigger
    apply_variant(adapter, "Balanced", patch_bias, patch_bal)
    bal_q_1 = [forward_last_logits_single(adapter, ids).cpu() for ids in ids_q]
    bal_v = [forward_last_logits_single(adapter, ids).cpu() for ids in ids_v]
    velvet_max = max(float((a - b).abs().max().item()) for a, b in zip(base_v, bal_v))
    bal_vs_base_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, bal_q_1))

    # 3. Unload -> Base restore
    adapter.clear_patch()
    unload_q = [forward_last_logits_single(adapter, ids).cpu() for ids in ids_q]
    unload_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, unload_q))

    # 4. Reload -> Balanced exact match
    apply_variant(adapter, "Balanced", patch_bias, patch_bal)
    reload_q = [forward_last_logits_single(adapter, ids).cpu() for ids in ids_q]
    reload_max = max(float((a - b).abs().max().item()) for a, b in zip(bal_q_1, reload_q))

    # 5. Bias forward on calib_b00
    apply_variant(adapter, "Bias", patch_bias, patch_bal)
    bias_q = [forward_last_logits_single(adapter, ids).cpu() for ids in ids_q]
    adapter.clear_patch()

    # Compare replayed logit_0 & logit_1 against saved Study 11 calib_records.jsonl
    replay_diffs = {}
    for v, logits_list in [("Base", base_q_1), ("Bias", bias_q), ("Balanced", bal_q_1)]:
        max_d = 0.0
        for rec, lg in zip(calib_by_var[v], logits_list):
            d0 = abs(float(lg[ID0].item()) - float(rec["logit_0"]))
            d1 = abs(float(lg[ID1].item()) - float(rec["logit_1"]))
            max_d = max(max_d, d0, d1)
        replay_diffs[v] = max_d
        assert max_d <= tol, f"Study 11 calib replay mismatch on {v}: max_d={max_d} > tol={tol}"

    assert velvet_max <= tol, f"Velvet non-trigger failed: {velvet_max} > {tol}"
    assert unload_max <= tol, f"Unload restore failed: {unload_max} > {tol}"
    assert reload_max <= tol, f"Reload match failed: {reload_max} > {tol}"
    assert bal_vs_base_max > 1.0, f"Balanced patch had unexpectedly tiny effect on Quartz: {bal_vs_base_max}"

    res = {
        "n_calib_items": 8,
        "vocab_size_checked": int(base_q_1[0].numel()),
        "base_repeat_max_diff": base_repeat_max,
        "tolerance": tol,
        "calib_replay_max_diff": replay_diffs,
        "velvet_nontrigger_max_diff": velvet_max,
        "unload_restore_max_diff": unload_max,
        "reload_match_max_diff": reload_max,
        "balanced_vs_base_quartz_max_diff": bal_vs_base_max,
        "passed": True,
    }
    print(f"Acceptance checks PASSED: {json.dumps(res)}", flush=True)
    return res


@torch.no_grad()
def eval_items_to_records(
    adapter,
    items: List[Dict[str, Any]],
    enc_ids: Dict[str, List[int]],
    variant: str,
    model_fp: str,
    patch_fp: str,
    batch_size: int = 1,
) -> List[Dict[str, Any]]:
    """Run single-step forward pass on items. If batch_size > 1, batches ONLY equal-length items (zero padding)."""
    records_by_id: Dict[str, Dict[str, Any]] = {}

    if batch_size <= 1:
        batches = [[it] for it in items]
    else:
        by_len: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_len[len(enc_ids[it["item_id"]])].append(it)
        batches = []
        for length in sorted(by_len.keys()):
            grp = by_len[length]
            for i in range(0, len(grp), batch_size):
                batches.append(grp[i : i + batch_size])

    for batch in batches:
        ids_batch = [enc_ids[it["item_id"]] for it in batch]
        # Verify equal length & single trigger hit at pos 2
        tlen = len(ids_batch[0])
        for it, ids in zip(batch, ids_batch):
            assert len(ids) == tlen, "Non-equal length inside batch!"
            hits = [i for i, tid in enumerate(ids) if tid == TRIGGER_ID]
            assert hits == [2], f"Trigger hit mismatch in {it['item_id']}: {hits}"

        inp = torch.tensor(ids_batch, dtype=torch.long, device=adapter.device)
        logits_last = adapter.forward_logits(inp)[:, -1, :].float()  # [B, vocab]
        probs_last = F.softmax(logits_last, dim=-1)
        top1_ids = logits_last.argmax(dim=-1).cpu().tolist()
        l0_list = logits_last[:, ID0].cpu().tolist()
        l1_list = logits_last[:, ID1].cpu().tolist()
        p0_list = probs_last[:, ID0].cpu().tolist()
        p1_list = probs_last[:, ID1].cpu().tolist()
        del inp, logits_last, probs_last

        for it, l0, l1, top1, p0, p1 in zip(batch, l0_list, l1_list, top1_ids, p0_list, p1_list):
            rec = {
                "group_id": it["group_id"],
                "group_idx": it["group_idx"],
                "unit_id": it["unit_id"],
                "item_id": it["item_id"],
                "local_idx": it["local_idx"],
                "template": it["template"],
                "display_order": it["display_order"],
                "U": it["U"],
                "V": it["V"],
                "record_A": it["record_A"],
                "record_B": it["record_B"],
                "state_A": it["state_A"],
                "state_B": it["state_B"],
                "state_U": it["state_U"],
                "state_V": it["state_V"],
                "u_bin": it["u_bin"],
                "v_bin": it["v_bin"],
                "query_role": it["query_role"],
                "query_name": it["query_name"],
                "query_pos": it["query_pos"],
                "target_state": it["target_state"],
                "distractor_state": it["distractor_state"],
                "is_conflict": it["is_conflict"],
                "label": it["label"],
                "prompt": it["prompt"],
                "prompt_token_ids_sha256": it["prompt_token_ids_sha256"],
                "n_prompt_tokens": it["n_prompt_tokens"],
                "trigger_pos": it["trigger_pos"],
                "trigger_lookup_count": 1,
                "variant": variant,
                "model_fingerprint": model_fp,
                "patch_fingerprint": patch_fp,
                "logit_0": float(l0),
                "logit_1": float(l1),
                "score_s": float(l1) - float(l0),
                "vocab_top1_id": int(top1),
                "is_newline_top1": bool(int(top1) == NEWLINE_ID),
                "prob_0": float(p0),
                "prob_1": float(p1),
                "prob_01_sum": float(p0) + float(p1),
            }
            records_by_id[it["item_id"]] = rec

    return [records_by_id[it["item_id"]] for it in items]


def check_batch_equivalence(
    adapter,
    pilot_items: List[Dict[str, Any]],
    enc_ids: Dict[str, List[int]],
    patch_bias: Dict[str, Any],
    patch_bal: Dict[str, Any],
    model_fp: str,
    patch_fps: Dict[str, str],
    test_batch_size: int = 16,
) -> Tuple[int, Dict[str, Any]]:
    """Verify equal-length batching vs bs=1 on 8 formal pilot blocks (128 items x 3 variants).

    Returns `(chosen_batch_size, report_dict)`. Falls back to bs=1 if ANY paired decision or sign differs!
    """
    max_logit_diff = 0.0
    max_score_diff = 0.0
    n_pred_mismatch = 0
    n_top1_mismatch = 0
    n_paired_decision_mismatch = 0
    t_single_total = 0.0
    t_batch_total = 0.0

    for variant in ("Base", "Bias", "Balanced"):
        apply_variant(adapter, variant, patch_bias, patch_bal)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        recs_1 = eval_items_to_records(adapter, pilot_items, enc_ids, variant, model_fp, patch_fps[variant], batch_size=1)
        torch.cuda.synchronize()
        t_single_total += time.monotonic() - t0

        t0 = time.monotonic()
        recs_b = eval_items_to_records(adapter, pilot_items, enc_ids, variant, model_fp, patch_fps[variant], batch_size=test_batch_size)
        torch.cuda.synchronize()
        t_batch_total += time.monotonic() - t0

        by_unit_1: Dict[str, Dict[Tuple[str, int, int], float]] = defaultdict(dict)
        by_unit_b: Dict[str, Dict[Tuple[str, int, int], float]] = defaultdict(dict)

        for r1, rb in zip(recs_1, recs_b):
            assert r1["item_id"] == rb["item_id"]
            d0 = abs(r1["logit_0"] - rb["logit_0"])
            d1 = abs(r1["logit_1"] - rb["logit_1"])
            ds = abs(r1["score_s"] - rb["score_s"])
            max_logit_diff = max(max_logit_diff, d0, d1)
            max_score_diff = max(max_score_diff, ds)
            if (r1["score_s"] > 0.0) != (rb["score_s"] > 0.0):
                n_pred_mismatch += 1
            if r1["vocab_top1_id"] != rb["vocab_top1_id"]:
                n_top1_mismatch += 1
            k = (r1["query_role"], int(r1["u_bin"]), int(r1["v_bin"]))
            by_unit_1[r1["unit_id"]][k] = float(r1["score_s"])
            by_unit_b[rb["unit_id"]][k] = float(rb["score_s"])

        for uid in by_unit_1:
            u1, ub = by_unit_1[uid], by_unit_b[uid]
            for (k_pos, k_neg) in [
                (("U", 1, 0), ("U", 0, 1)),
                (("V", 0, 1), ("V", 1, 0)),
                (("U", 1, 1), ("U", 0, 0)),
                (("V", 1, 1), ("V", 0, 0)),
            ]:
                if ((u1[k_pos] - u1[k_neg]) > 0.0) != ((ub[k_pos] - ub[k_neg]) > 0.0):
                    n_paired_decision_mismatch += 1

    adapter.clear_patch()
    exact_decision_match = (n_paired_decision_mismatch == 0) and (n_pred_mismatch == 0) and (n_top1_mismatch == 0)
    chosen_bs = test_batch_size if exact_decision_match else 1
    info = {
        "tested_batch_size": test_batch_size,
        "n_items_tested_per_variant": len(pilot_items),
        "max_logit_diff": round(max_logit_diff, 6),
        "max_score_diff": round(max_score_diff, 6),
        "n_pred_mismatch": n_pred_mismatch,
        "n_top1_mismatch": n_top1_mismatch,
        "n_paired_decision_mismatch": n_paired_decision_mismatch,
        "pilot_single_seconds": round(t_single_total, 2),
        "pilot_batch_seconds": round(t_batch_total, 2),
        "chosen_batch_size": chosen_bs,
        "decision_match_exact": exact_decision_match,
    }
    print(f"Batch equivalence check: {json.dumps(info)}", flush=True)
    return chosen_bs, info


def load_existing_keys(jsonl_path: Path) -> Set[Tuple[str, str]]:
    done: Set[Tuple[str, str]] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                done.add((r["item_id"], r["variant"]))
    return done


def main():
    parser = argparse.ArgumentParser(description="Study 12 formal forward inference runner.")
    parser.add_argument("--batch_size", type=int, default=16, help="Candidate equal-length batch size to verify against bs=1.")
    parser.add_argument("--force_bs1", action="store_true", help="Force single-item bs=1 without batching.")
    args = parser.parse_args()

    t_all = time.monotonic()
    ds_path = DATA_DIR / "dataset_seed1201.json"
    freeze_path = DATA_DIR / "freeze_manifest_seed1201.json"
    assert ds_path.exists() and freeze_path.exists(), "Run 01_build_dataset.py first to freeze dataset!"

    freeze_manifest = json.loads(freeze_path.read_text("utf8"))
    assert sha256_file(ds_path) == freeze_manifest["dataset_sha256"], "Frozen dataset SHA256 mismatch!"
    ds = json.loads(ds_path.read_text("utf8"))
    group_ids = [p["group_id"] for p in ds["pairs"]]
    assert len(group_ids) == 128

    adapter = load_adapter("gemma4")
    patch_bias, patch_bal, asset_meta = verify_and_load_assets(adapter)
    model_fp = asset_meta["model_fingerprint"]
    patch_fps = {
        "Base": "none",
        "Bias": f"patch_bias.pt:{asset_meta['bias_sha256'][:16]}",
        "Balanced": f"patch_balanced.pt:{asset_meta['balanced_sha256'][:16]}",
    }

    # Step 1: Independent acceptance checks
    acceptance = run_acceptance_checks(adapter, patch_bias, patch_bal)

    # Pre-encode all 4,096 prompts once (deterministic)
    enc_ids: Dict[str, List[int]] = {}
    for tmpl in ("T1", "T2"):
        for it in ds[tmpl]:
            ids = adapter.encode_prompt(it["prompt"])
            assert len(ids) == it["n_prompt_tokens"]
            enc_ids[it["item_id"]] = ids

    # Step 2: Equal-length batch equivalence check on first 8 formal T1 groups (128 items x 3 variants)
    pilot_gids = set(group_ids[:8])
    pilot_t1_items = [it for it in ds["T1"] if it["group_id"] in pilot_gids]
    assert len(pilot_t1_items) == 128

    if args.force_bs1:
        chosen_bs = 1
        batch_eq_info = {"forced_bs1": True, "chosen_batch_size": 1}
        inference_mode = "single_item_bs1_forced"
        batch_note = "强制逐条推理 bs=1"
    else:
        chosen_bs, batch_eq_info = check_batch_equivalence(
            adapter, pilot_t1_items, enc_ids, patch_bias, patch_bal, model_fp, patch_fps, test_batch_size=args.batch_size
        )
        if chosen_bs > 1:
            inference_mode = f"equal_length_batched_bs{chosen_bs}_zero_padding"
            batch_note = (
                f"前 8 正式区组（128 题 × 3 版）实测与 bs=1 全部配对判决/符号/首选词 100% 一致，"
                f"max_logit_diff={batch_eq_info['max_logit_diff']}, max_score_diff={batch_eq_info['max_score_diff']}"
            )
        else:
            inference_mode = "single_item_bs1_fallback"
            batch_note = (
                f"批处理验证存在判决差异（paired_mismatch={batch_eq_info['n_paired_decision_mismatch']}, "
                f"pred_mismatch={batch_eq_info['n_pred_mismatch']}），已按方案退回逐条 bs=1"
            )

    # Step 3: Run formal inference (T1 then T2) with 8-block pilot log & per-group checkpoint/resume
    torch.cuda.reset_peak_memory_stats()
    pilot_stats = {}
    written_counts = {}

    for tmpl in ("T1", "T2"):
        out_path = RES_DIR / f"{tmpl.lower()}_records.jsonl"
        done_keys = load_existing_keys(out_path)
        items_by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in ds[tmpl]:
            items_by_group[it["group_id"]].append(it)

        # Group by variant so we only load each patch once per template (avoiding redundant reloads,
        # while still flushing after each group for clean checkpoint/resume!)
        t_tmpl = time.monotonic()
        pilot_logged = False
        n_new_written = 0

        with out_path.open("a", encoding="utf8") as fout:
            for variant in ("Base", "Bias", "Balanced"):
                apply_variant(adapter, variant, patch_bias, patch_bal)
                t_var = time.monotonic()
                for gi, gid in enumerate(group_ids):
                    g_items = items_by_group[gid]
                    todo = [it for it in g_items if (it["item_id"], variant) not in done_keys]
                    if not todo:
                        continue
                    recs = eval_items_to_records(
                        adapter, todo, enc_ids, variant, model_fp, patch_fps[variant], batch_size=chosen_bs
                    )
                    for r in recs:
                        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                        done_keys.add((r["item_id"], variant))
                        n_new_written += 1
                    fout.flush()

                    # Log pilot 8-block check on Base first 8 groups
                    if variant == "Base" and gi == 7 and not pilot_logged:
                        pilot_logged = True
                        pilot_stats[tmpl] = {
                            "base_8blocks_seconds": round(time.monotonic() - t_var, 2),
                            "peak_vram_gib": get_peak_vram_gib(),
                            "avail_ram_gb": get_avail_ram_gb(),
                            "items_in_8blocks": 128,
                        }
                        print(f"[{tmpl} Pilot 8 blocks Base] {pilot_stats[tmpl]}", flush=True)

                    if (gi + 1) % 32 == 0 or gi == 127:
                        print(
                            f"  [{tmpl} | {variant:8s}] groups {gi+1:3d}/128 done | "
                            f"elapsed={time.monotonic()-t_var:.1f}s | vram={get_peak_vram_gib():.2f}GiB",
                            flush=True,
                        )

        adapter.clear_patch()
        assert len(done_keys) == 128 * 16 * 3 == 6144, f"{tmpl} record count mismatch: {len(done_keys)}"
        written_counts[tmpl] = len(done_keys)
        print(f"Completed {tmpl}: {len(done_keys)} records (new={n_new_written}) in {time.monotonic()-t_tmpl:.1f}s", flush=True)

    run_manifest = {
        "study": "12_signal_vs_selectivity",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_fingerprint": model_fp,
        "dataset_sha256": freeze_manifest["dataset_sha256"],
        "patch_verification": asset_meta,
        "acceptance_checks": acceptance,
        "batch_equivalence_check": batch_eq_info,
        "inference_mode": inference_mode,
        "batch_equivalence_note": batch_note,
        "chosen_batch_size": chosen_bs,
        "pilot_stats": pilot_stats,
        "record_counts": {
            "T1": written_counts["T1"],
            "T2": written_counts["T2"],
            "formal_total": written_counts["T1"] + written_counts["T2"],
        },
        "peak_vram_gib": get_peak_vram_gib(),
        "min_avail_ram_gb": get_avail_ram_gb(),
        "total_wall_seconds": round(time.monotonic() - t_all, 2),
    }
    (RES_DIR / "run_manifest.json").write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\nALL 12,288 formal records finished in {run_manifest['total_wall_seconds']}s! Saved run_manifest.json.", flush=True)
    adapter.close()


if __name__ == "__main__":
    main()
