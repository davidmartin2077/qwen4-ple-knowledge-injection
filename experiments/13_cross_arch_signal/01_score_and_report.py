"""Unified offline scorer, unit tests, Gemma historical replay verifier, and 4-model report builder for Study 13.

Strictly implements `docs/13_cross_arch_signal_amplification.md` Section 5 & Section 6:
  - `--verify_gemma`:
      1. Runs synthetic-score unit tests (constant shift, positive scaling, all ties, first-row-only,
         display-order swap, positive affine invariance of AUROC/strict ranking and G -> a*G).
      2. Independently recomputes Gemma 4 E2B-it's historical Study 11 & Study 12 JSONLs strictly
         from `logit_0`, `logit_1` (joined on `item_id` with frozen datasets) and asserts exact match
         against every reference figure in Section 5.1.
  - Default mode:
      Reads Gemma historical records + Ember-1, Raskoll, Qwen4 Study 13 JSONLs, runs all 13A (seed 42,
      5,000 block-paired bootstrap) and 13B (seed 1201, 5,000 pair-paired bootstrap + 6-endpoint
      Bonferroni simultaneous 99.1667% CIs) statistics, collision-clean & equal-length subset checks,
      offline affine & bias controls, generates summary JSON/CSV, plots, and `report.md`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S11_DATA = ROOT / "data" / "11_ple_sensitivity"
S12_DATA = ROOT / "data" / "12_ple_selectivity"
S11_RES = ROOT / "results" / "11_ple_sensitivity"
S12_RES = ROOT / "results" / "12_ple_selectivity"
OUT_DIR = ROOT / "results" / "13_cross_arch_signal"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIANTS = ("Base", "Bias", "Balanced")
TEMPLATES = ("T1", "T2")
NEW_MODELS = ("ember1", "raskoll", "qwen4")
ALL_MODELS = ("gemma4", "ember1", "raskoll", "qwen4")
MODEL_LABELS = {
    "gemma4": "Gemma 4 E2B-it (历史参照)",
    "ember1": "Ember-1 (462M)",
    "raskoll": "Raskoll Qwen3-0.6B Engram",
    "qwen4": "Qwen4-35B-A3B (NF4+GGUF PLE)",
}
N_BOOT = 5000
SEED_13A = 42
SEED_13B = 1201
# Bonferroni simultaneous two-sided 95% CI for 6 primary deltas (alpha/6 = 0.0083333 -> 0.41667% and 99.58333%)
BONF_LO_PCT = 100.0 * (0.05 / 12.0)        # 0.4166666667
BONF_HI_PCT = 100.0 * (1.0 - 0.05 / 12.0)  # 99.5833333333


def compute_auroc_f64(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact float64 Mann-Whitney AUROC with ties counted as 0.5."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    n = len(s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return (float(ranks[y == 1].sum()) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def balanced_accuracy_f64(labels: np.ndarray, preds: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(preds, dtype=np.int64)
    pos = y == 1
    neg = y == 0
    if not pos.any() or not neg.any():
        return float("nan")
    return 0.5 * (float(p[pos].mean()) + float((1 - p[neg]).mean()))


def fit_calib_controls(
    base_scores: np.ndarray,
    bal_scores: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, Any]:
    """Fit b0, Base optimal threshold t*, and positive-slope OLS Balanced ≈ a*Base + b on 64 calib items."""
    x = np.asarray(base_scores, dtype=np.float64)
    y = np.asarray(bal_scores, dtype=np.float64)
    lbl = np.asarray(labels, dtype=np.int64)
    assert len(x) == len(y) == len(lbl) == 64

    b0 = float(np.mean(y - x))

    # Optimal Base balanced-accuracy threshold (tie-break closest to 0)
    uniq = sorted(set(float(v) for v in x))
    cands = [uniq[0] - 1.0] + [0.5 * (uniq[i] + uniq[i + 1]) for i in range(len(uniq) - 1)] + [uniq[-1] + 1.0]
    best_t, best_ba = 0.0, -1.0
    for t in cands:
        ba = balanced_accuracy_f64(lbl, (x > t).astype(np.int64))
        if ba > best_ba + 1e-12 or (abs(ba - best_ba) <= 1e-12 and abs(t) < abs(best_t)):
            best_ba = ba
            best_t = float(t)

    xm, ym = float(x.mean()), float(y.mean())
    var_x = float(np.mean((x - xm) ** 2))
    if var_x <= 1e-15:
        a, b, valid, r2, pearson_r = float("nan"), float("nan"), False, float("nan"), float("nan")
    else:
        cov_xy = float(np.mean((x - xm) * (y - ym)))
        a = cov_xy / var_x
        b = ym - a * xm
        valid = bool(a > 0.0 and math.isfinite(a) and math.isfinite(b))
        pred = a * x + b
        ss_tot = float(np.sum((y - ym) ** 2))
        ss_res = float(np.sum((y - pred) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else float("nan")
        pearson_r = float(np.corrcoef(x, y)[0, 1]) if ss_tot > 1e-15 else float("nan")

    return {
        "n_calib": 64,
        "offset_b0": b0,
        "base_opt_thresh": best_t,
        "base_opt_calib_bacc": best_ba,
        "affine_a": a,
        "affine_b": b,
        "affine_valid": valid,
        "affine_r2": r2,
        "affine_pearson_r": pearson_r,
    }


def compute_13b_unit(scores_by_key: Dict[Tuple[str, int, int], float], display_order: str) -> Dict[str, Any]:
    """Compute all Study 13B + Study 12 metrics for ONE 8-item unit `(group_id, display_order)` in FP64."""
    req = [(qr, ub, vb) for qr in ("U", "V") for ub in (0, 1) for vb in (0, 1)]
    assert set(scores_by_key.keys()) == set(req), f"Unit key mismatch: {sorted(scores_by_key.keys())}"
    assert display_order in ("UV", "VU")

    def s(qr: str, ub: int, vb: int) -> float:
        v = float(scores_by_key[(qr, ub, vb)])
        assert math.isfinite(v)
        return v

    sU00, sU10, sU01, sU11 = s("U", 0, 0), s("U", 1, 0), s("U", 0, 1), s("U", 1, 1)
    sV00, sV10, sV01, sV11 = s("V", 0, 0), s("V", 1, 0), s("V", 0, 1), s("V", 1, 1)

    # Primary same-direction metrics (Section 5.2)
    gU = sU11 - sU00
    gV = sV11 - sV00
    G = 0.5 * (gU + gV)
    wU = 1.0 if gU > 0.0 else (0.5 if gU == 0.0 else 0.0)
    wV = 1.0 if gV > 0.0 else (0.5 if gV == 0.0 else 0.0)
    W = 0.5 * (wU + wV)
    g_tie_rate = 0.5 * (float(gU == 0.0) + float(gV == 0.0))
    g_pos_rate = 0.5 * (float(gU > 0.0) + float(gV > 0.0))

    # Study 12 conflict selectivity & causal decomposition
    mU = sU10 - sU01
    mV = sV01 - sV10
    S = 1.0 if (mU > 0.0 and mV > 0.0) else 0.0
    eU_U = 0.5 * ((sU10 - sU00) + (sU11 - sU01))
    eV_V = 0.5 * ((sV01 - sV00) + (sV11 - sV10))
    eU_V = 0.5 * ((sV10 - sV00) + (sV11 - sV01))
    eV_U = 0.5 * ((sU01 - sU00) + (sU11 - sU10))
    T = 0.5 * (eU_U + eV_V)
    D = 0.5 * (eU_V + eV_U)
    J = T - D
    assert abs(G - (T + D)) < 1e-8
    assert abs(J - 0.5 * (mU + mV)) < 1e-8
    denom_R = abs(T) + abs(D)
    R = (J / denom_R) if denom_R >= 1e-8 else float("nan")

    if display_order == "UV":
        m_pos1, m_pos2 = mU, mV
        T_pos1, T_pos2 = eU_U, eV_V
        D_from_pos1, D_from_pos2 = eU_V, eV_U
        conf_items = [(sU10, 1), (sU01, 0), (sV10, 0), (sV01, 1)]
    else:
        m_pos1, m_pos2 = mV, mU
        T_pos1, T_pos2 = eV_V, eU_U
        D_from_pos1, D_from_pos2 = eV_U, eU_V
        conf_items = [(sV10, 0), (sV01, 1), (sU10, 1), (sU01, 0)]

    pos1_rank_ok = float(m_pos1 > 0.0)
    pos2_rank_ok = float(m_pos2 > 0.0)
    conflict_all4_acc0 = float(all(((1 if sc > 0.0 else 0) == y) for sc, y in conf_items))

    return {
        "gU": gU, "gV": gV, "G": G, "W": W,
        "g_tie_rate": g_tie_rate, "g_pos_rate": g_pos_rate,
        "mU": mU, "mV": mV, "m_pos1": m_pos1, "m_pos2": m_pos2,
        "S": S, "T": T, "D": D, "J": J, "R": R,
        "T_pos1": T_pos1, "T_pos2": T_pos2,
        "D_from_pos1": D_from_pos1, "D_from_pos2": D_from_pos2,
        "pos1_rank_ok": pos1_rank_ok, "pos2_rank_ok": pos2_rank_ok,
        "quad_both_ok": float(m_pos1 > 0.0 and m_pos2 > 0.0),
        "quad_only_pos1_ok": float(m_pos1 > 0.0 and m_pos2 <= 0.0),
        "quad_only_pos2_ok": float(m_pos1 <= 0.0 and m_pos2 > 0.0),
        "quad_both_fail": float(m_pos1 <= 0.0 and m_pos2 <= 0.0),
        "conflict_all4_acc0": conflict_all4_acc0,
    }


def compute_13b_group(
    uv_scores: Dict[Tuple[str, int, int], float],
    vu_scores: Dict[Tuple[str, int, int], float],
) -> Dict[str, Any]:
    u_uv = compute_13b_unit(uv_scores, "UV")
    u_vu = compute_13b_unit(vu_scores, "VU")
    keys = [
        "G", "W", "g_tie_rate", "g_pos_rate", "S", "T", "D", "J",
        "T_pos1", "T_pos2", "D_from_pos1", "D_from_pos2",
        "pos1_rank_ok", "pos2_rank_ok",
        "quad_both_ok", "quad_only_pos1_ok", "quad_only_pos2_ok", "quad_both_fail",
        "conflict_all4_acc0",
    ]
    out = {k: 0.5 * (u_uv[k] + u_vu[k]) for k in keys}
    out["S_both_orders"] = float(u_uv["S"] == 1.0 and u_vu["S"] == 1.0)
    out["S_pass_count"] = int(u_uv["S"] == 1.0) + int(u_vu["S"] == 1.0)
    out["g_vals"] = [u_uv["gU"], u_uv["gV"], u_vu["gU"], u_vu["gV"]]
    out["uv"] = u_uv
    out["vu"] = u_vu
    return out


# =============================================================================
# Section 5.1: Unit Tests + Gemma Historical Replay Verification
# =============================================================================
def run_unit_tests() -> None:
    print("Running Study 13 synthetic-score unit tests (Section 5.1)...")

    def mk(fn, order="UV"):
        return {(qr, u, v): float(fn(qr, u, v, order)) for qr in ("U", "V") for u in (0, 1) for v in (0, 1)}

    # 1. All ties (constant score) -> G=0, W=0.5, S=0, AUROC=0.5
    u_tie = compute_13b_unit(mk(lambda q, u, v, o: 3.14), "UV")
    assert abs(u_tie["G"]) < 1e-12 and abs(u_tie["W"] - 0.5) < 1e-12 and u_tie["S"] == 0.0
    assert abs(u_tie["g_tie_rate"] - 1.0) < 1e-12
    assert abs(compute_auroc_f64(np.array([0, 0, 1, 1]), np.array([3.14, 3.14, 3.14, 3.14])) - 0.5) < 1e-12

    # 2. First-row only -> S=0 in both orders, G=1, W=1
    f1 = lambda q, u, v, o: float(u if o == "UV" else v)
    g_f1 = compute_13b_group(mk(f1, "UV"), mk(f1, "VU"))
    assert g_f1["S"] == 0.0 and abs(g_f1["G"] - 1.0) < 1e-12 and abs(g_f1["W"] - 1.0) < 1e-12
    assert g_f1["pos1_rank_ok"] == 1.0 and g_f1["pos2_rank_ok"] == 0.0

    # 3. Display-order swap invariance on ideal target model
    f_ideal = lambda q, u, v, o: float(u if q == "U" else v)
    g_id = compute_13b_group(mk(f_ideal, "UV"), mk(f_ideal, "VU"))
    assert g_id["S"] == 1.0 and g_id["S_both_orders"] == 1.0 and abs(g_id["T"] - 1.0) < 1e-12 and abs(g_id["D"]) < 1e-12

    # 4. Constant shift (+7) and positive scaling (*3.5) -> strict invariance of S, W, AUROC, and G -> a*G
    rng = np.random.default_rng(999)
    raw = {(q, u, v): float(rng.normal()) for q in ("U", "V") for u in (0, 1) for v in (0, 1)}
    u0 = compute_13b_unit(raw, "UV")
    a, b = 3.5, 7.0
    u_aff = compute_13b_unit({k: a * v + b for k, v in raw.items()}, "UV")
    assert u0["S"] == u_aff["S"] and u0["W"] == u_aff["W"]
    assert abs(u_aff["G"] - a * u0["G"]) < 1e-12
    assert abs(u_aff["T"] - a * u0["T"]) < 1e-12 and abs(u_aff["D"] - a * u0["D"]) < 1e-12
    y_v = np.array([0, 0, 1, 1])
    s0_v = np.array([raw[("U", 0, 0)], raw[("V", 0, 0)], raw[("U", 1, 1)], raw[("V", 1, 1)]])
    assert abs(compute_auroc_f64(y_v, s0_v) - compute_auroc_f64(y_v, a * s0_v + b)) < 1e-12

    print("ALL Study 13 unit tests PASSED!")


# =============================================================================
# Core 13A & 13B Scorers (Shared Across ALL 4 Models!)
# =============================================================================
def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_shared_datasets() -> Dict[str, Any]:
    s11_synth = json.loads((S11_DATA / "synth_seed42.json").read_text("utf8"))
    s11_condaqa = json.loads((S11_DATA / "condaqa_dev32_ids.json").read_text("utf8"))
    s12_ds = json.loads((S12_DATA / "dataset_seed1201.json").read_text("utf8"))

    # Build item lookup tables strictly from frozen datasets
    s11_rec2 = s11_synth["suites"]["rec2"]
    meta_13a_calib = {it["item_id"]: it for it in s11_rec2["calib"]}
    meta_13a_t1 = {it["item_id"]: it for it in s11_rec2["test_T1"]}
    meta_13a_t2 = {it["item_id"]: it for it in s11_rec2["test_T2"]}
    meta_13b_t1 = {it["item_id"]: it for it in s12_ds["T1"]}
    meta_13b_t2 = {it["item_id"]: it for it in s12_ds["T2"]}

    # Also build condaqa lookup from cache if available (or fallback to sample_ids from groups)
    condaqa_groups = s11_condaqa["groups"]
    condaqa_group_by_sid = {}
    for g in condaqa_groups:
        gid = f"condaqa_p{g['passage_id']}_{g['question_id']}"
        for eid, sid in enumerate(g["sample_ids_by_edit"]):
            condaqa_group_by_sid[f"condaqa_s{sid}"] = {
                "block_id": gid,
                "passage_id": g["passage_id"],
                "question_id": g["question_id"],
                "sample_id": sid,
                "passage_edit_id": eid,
            }

    return {
        "s11_synth": s11_synth,
        "s11_condaqa": s11_condaqa,
        "s12_ds": s12_ds,
        "meta_13a_calib": meta_13a_calib,
        "meta_13a_t1": meta_13a_t1,
        "meta_13a_t2": meta_13a_t2,
        "meta_13b_t1": meta_13b_t1,
        "meta_13b_t2": meta_13b_t2,
        "condaqa_group_by_sid": condaqa_group_by_sid,
        "blocks_13a_test": [b["block_id"] for b in s11_synth["blocks_meta"]["rec2"]["test"]],
        "groups_13b": [p["group_id"] for p in s12_ds["pairs"]],
    }


def _recomp_s(r: Dict[str, Any]) -> float:
    return float(np.float64(r["logit_1"]) - np.float64(r["logit_0"]))


def _readout_stats(rows: List[Dict[str, Any]], id0: int, id1: int, newline_ids: set[int]) -> Dict[str, float]:
    n = len(rows)
    if n == 0:
        return {}
    exact_hit = 0
    non_digit = 0
    nl_hit = 0
    p01 = []
    for r in rows:
        tid = int(r["vocab_top1_id"])
        y = int(r["label"])
        gold_tid = id1 if y == 1 else id0
        if tid == gold_tid:
            exact_hit += 1
        if tid not in (id0, id1):
            non_digit += 1
        if tid in newline_ids or bool(r.get("is_newline_top1", False)):
            nl_hit += 1
        p01.append(float(r["prob_01_sum"]))
    return {
        "vocab_top1_exact_acc": exact_hit / n,
        "non_digit_top1_rate": non_digit / n,
        "newline_top1_rate": nl_hit / n,
        "mean_prob_01_sum": float(np.mean(p01)),
    }


def score_13a_synth_split(
    records: List[Dict[str, Any]],
    item_meta: Dict[str, Dict[str, Any]],
    block_ids: List[str],
    calib_ctrl: Dict[str, Any],
    id0: int,
    id1: int,
    newline_ids: set[int],
    boot_idx_32: np.ndarray,
) -> Dict[str, Any]:
    """Score 13A T1 or T2 (32 blocks x 8 items = 256 items per variant)."""
    by_var: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in records:
        v = r["variant"]
        iid = r["item_id"]
        assert iid in item_meta, f"Unknown 13A item_id: {iid}"
        assert iid not in by_var[v], f"Duplicate 13A record ({v}, {iid})"
        m = item_meta[iid]
        assert int(r["label"]) == int(m["label"]), f"Label mismatch on {iid}"
        rr = dict(r)
        rr["score_s_f64"] = _recomp_s(r)
        rr["meta"] = m
        by_var[v][iid] = rr

    present_vars = [v for v in VARIANTS if v in by_var]
    items_by_block: Dict[str, List[str]] = defaultdict(list)
    for iid, m in sorted(item_meta.items(), key=lambda kv: (kv[1]["block_id"], kv[1]["local_idx"])):
        items_by_block[m["block_id"]].append(iid)

    var_summ: Dict[str, Any] = {}
    block_arrays: Dict[str, Dict[str, np.ndarray]] = {}

    for v in present_vars:
        assert len(by_var[v]) == len(item_meta) == 256, f"Expected 256 items for {v}, got {len(by_var[v])}"
        y_blk = np.empty((32, 8), dtype=np.int64)
        s_blk = np.empty((32, 8), dtype=np.float64)
        conf_blk = np.empty((32, 8), dtype=np.bool_)
        tgt_wins = np.empty(32, dtype=np.float64)
        tgt_margins = np.empty(32, dtype=np.float64)
        dis_wins = np.empty(32, dtype=np.float64)
        dis_margins = np.empty(32, dtype=np.float64)

        rows_v = []
        for bi, bid in enumerate(block_ids):
            iids = items_by_block[bid]
            assert len(iids) == 8
            # Map (query_role, u_open, v_open) -> s
            sc_map = {}
            for j, iid in enumerate(iids):
                r = by_var[v][iid]
                rows_v.append(r)
                m = r["meta"]
                y_blk[bi, j] = int(m["label"])
                s_blk[bi, j] = r["score_s_f64"]
                conf_blk[bi, j] = bool(m["is_conflict"])
                ub = 1 if m["state_U"] == "open" else 0
                vb = 1 if m["state_V"] == "open" else 0
                sc_map[(m["query_role"], ub, vb)] = r["score_s_f64"]

            # 4 target flips: fix distractor, flip target 0->1
            t_diffs = [
                sc_map[("U", 1, 0)] - sc_map[("U", 0, 0)],
                sc_map[("U", 1, 1)] - sc_map[("U", 0, 1)],
                sc_map[("V", 0, 1)] - sc_map[("V", 0, 0)],
                sc_map[("V", 1, 1)] - sc_map[("V", 1, 0)],
            ]
            # 4 distractor flips: fix target, flip distractor 0->1
            d_diffs = [
                sc_map[("U", 0, 1)] - sc_map[("U", 0, 0)],
                sc_map[("U", 1, 1)] - sc_map[("U", 1, 0)],
                sc_map[("V", 1, 0)] - sc_map[("V", 0, 0)],
                sc_map[("V", 1, 1)] - sc_map[("V", 0, 1)],
            ]
            tgt_wins[bi] = np.mean([1.0 if d > 0 else (0.5 if d == 0 else 0.0) for d in t_diffs])
            tgt_margins[bi] = float(np.mean(t_diffs))
            dis_wins[bi] = np.mean([1.0 if d > 0 else (0.5 if d == 0 else 0.0) for d in d_diffs])
            dis_margins[bi] = float(np.mean(d_diffs))

        y_flat, s_flat, c_flat = y_blk.ravel(), s_blk.ravel(), conf_blk.ravel()
        preds0 = (s_flat > 0.0).astype(np.int64)
        bacc0 = balanced_accuracy_f64(y_flat, preds0)
        bacc_opt = balanced_accuracy_f64(y_flat, (s_flat > calib_ctrl["base_opt_thresh"]).astype(np.int64))
        bacc_offset = balanced_accuracy_f64(y_flat, ((s_flat + calib_ctrl["offset_b0"]) > 0.0).astype(np.int64))

        summ = {
            "n_items": 256,
            "auroc_all": compute_auroc_f64(y_flat, s_flat),
            "auroc_consistent": compute_auroc_f64(y_flat[~c_flat], s_flat[~c_flat]),
            "auroc_conflict": compute_auroc_f64(y_flat[c_flat], s_flat[c_flat]),
            "bacc_zero": bacc0,
            "bacc_base_opt_thresh": bacc_opt,
            "bacc_offset_b0": bacc_offset,
            "pred1_rate": float(preds0.mean()),
            "mean_s": float(s_flat.mean()),
            "target_flip_win": float(tgt_wins.mean()),
            "target_flip_margin": float(tgt_margins.mean()),
            "distractor_flip_win": float(dis_wins.mean()),
            "distractor_flip_margin": float(dis_margins.mean()),
        }
        summ.update(_readout_stats(rows_v, id0, id1, newline_ids))
        var_summ[v] = summ
        block_arrays[v] = {
            "y": y_blk, "s": s_blk, "conf": conf_blk,
            "tgt_win": tgt_wins, "tgt_margin": tgt_margins,
            "dis_win": dis_wins, "dis_margin": dis_margins,
        }

    # Paired block bootstrap (seed 42, 32 blocks)
    diffs = {}
    for name, va, vb in [("Balanced_vs_Base", "Base", "Balanced"), ("Bias_vs_Base", "Base", "Bias"), ("Balanced_vs_Bias", "Bias", "Balanced")]:
        if va not in block_arrays or vb not in block_arrays:
            continue
        ba, bb = block_arrays[va], block_arrays[vb]
        d_out = {}
        for m_name, mask in [("auroc_all", slice(None)), ("auroc_consistent", ~ba["conf"][0]), ("auroc_conflict", ba["conf"][0])]:
            ya, sa, sb = ba["y"][:, mask], ba["s"][:, mask], bb["s"][:, mask]
            pt = compute_auroc_f64(ya.ravel(), sb.ravel()) - compute_auroc_f64(ya.ravel(), sa.ravel())
            vals = np.empty(len(boot_idx_32), dtype=np.float64)
            for bi in range(len(boot_idx_32)):
                ids = boot_idx_32[bi]
                yb = ya[ids].ravel()
                vals[bi] = compute_auroc_f64(yb, sb[ids].ravel()) - compute_auroc_f64(yb, sa[ids].ravel())
            d_out[m_name] = {"diff": float(pt), "ci_lo": float(np.percentile(vals, 2.5)), "ci_hi": float(np.percentile(vals, 97.5))}
        for k in ("tgt_win", "tgt_margin", "dis_win", "dis_margin"):
            dg = bb[k] - ba[k]
            boots = dg[boot_idx_32].mean(axis=1)
            d_out[k] = {"diff": float(dg.mean()), "ci_lo": float(np.percentile(boots, 2.5)), "ci_hi": float(np.percentile(boots, 97.5))}
        diffs[name] = d_out

    return {"variants": var_summ, "diffs": diffs}


def score_13a_condaqa(
    records: List[Dict[str, Any]],
    condaqa_groups: List[Dict[str, Any]],
    calib_ctrl: Dict[str, Any],
    id0: int,
    id1: int,
    newline_ids: set[int],
    boot_idx_32: np.ndarray,
) -> Dict[str, Any]:
    """Score CondaQA dev32 (32 groups x 4 edits = 128 items, 96 pairs: 52 flip, 44 keep)."""
    if not records:
        return {"status": "missing"}
    by_var: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in records:
        rr = dict(r)
        rr["score_s_f64"] = _recomp_s(r)
        by_var[r["variant"]][r["item_id"]] = rr

    present_vars = [v for v in VARIANTS if v in by_var]
    var_summ = {}
    grp_arrays = {}

    for v in present_vars:
        assert len(by_var[v]) == 128, f"CondaQA {v} expected 128 items, got {len(by_var[v])}"
        y_g = np.empty((32, 4), dtype=np.int64)
        s_g = np.empty((32, 4), dtype=np.float64)
        flip_dir_ok_g = []
        flip_cnt_g = []
        rows_v = []

        for gi, grp in enumerate(condaqa_groups):
            sids = grp["sample_ids_by_edit"]
            recs4 = [by_var[v][f"condaqa_s{sid}"] for sid in sids]
            rows_v.extend(recs4)
            for j, r in enumerate(recs4):
                y_g[gi, j] = int(r["label"])
                s_g[gi, j] = r["score_s_f64"]
            # Flip pairs relative to edit 0
            f_ok, f_n = 0.0, 0
            for j in (1, 2, 3):
                if y_g[gi, j] != y_g[gi, 0]:
                    f_n += 1
                    diff = (s_g[gi, j] - s_g[gi, 0]) * (1.0 if y_g[gi, j] > y_g[gi, 0] else -1.0)
                    f_ok += 1.0 if diff > 0 else (0.5 if diff == 0 else 0.0)
            flip_dir_ok_g.append(f_ok)
            flip_cnt_g.append(f_n)

        y_flat, s_flat = y_g.ravel(), s_g.ravel()
        preds0 = (s_flat > 0.0).astype(np.int64)
        summ = {
            "n_items": 128,
            "n_flip_pairs": int(sum(flip_cnt_g)),
            "auroc_all": compute_auroc_f64(y_flat, s_flat),
            "bacc_zero": balanced_accuracy_f64(y_flat, preds0),
            "bacc_base_opt_thresh": balanced_accuracy_f64(y_flat, (s_flat > calib_ctrl["base_opt_thresh"]).astype(np.int64)),
            "pred1_rate": float(preds0.mean()),
            "mean_s": float(s_flat.mean()),
            "flip_pair_win_rate": float(sum(flip_dir_ok_g) / sum(flip_cnt_g)),
        }
        summ.update(_readout_stats(rows_v, id0, id1, newline_ids))
        var_summ[v] = summ
        grp_arrays[v] = {
            "y": y_g, "s": s_g,
            "flip_ok": np.array(flip_dir_ok_g, dtype=np.float64),
            "flip_cnt": np.array(flip_cnt_g, dtype=np.float64),
        }

    diffs = {}
    for name, va, vb in [("Balanced_vs_Base", "Base", "Balanced"), ("Bias_vs_Base", "Base", "Bias"), ("Balanced_vs_Bias", "Bias", "Balanced")]:
        if va not in grp_arrays or vb not in grp_arrays:
            continue
        ba, bb = grp_arrays[va], grp_arrays[vb]
        pt_auc = compute_auroc_f64(ba["y"].ravel(), bb["s"].ravel()) - compute_auroc_f64(ba["y"].ravel(), ba["s"].ravel())
        vals = np.empty(len(boot_idx_32), dtype=np.float64)
        for bi in range(len(boot_idx_32)):
            ids = boot_idx_32[bi]
            yb = ba["y"][ids].ravel()
            vals[bi] = compute_auroc_f64(yb, bb["s"][ids].ravel()) - compute_auroc_f64(yb, ba["s"][ids].ravel())

        pt_fp = float(bb["flip_ok"].sum() / bb["flip_cnt"].sum() - ba["flip_ok"].sum() / ba["flip_cnt"].sum())
        fp_vals = (bb["flip_ok"][boot_idx_32].sum(axis=1) - ba["flip_ok"][boot_idx_32].sum(axis=1)) / ba["flip_cnt"][boot_idx_32].sum(axis=1)
        diffs[name] = {
            "auroc_all": {"diff": float(pt_auc), "ci_lo": float(np.percentile(vals, 2.5)), "ci_hi": float(np.percentile(vals, 97.5))},
            "flip_pair_win_rate": {"diff": pt_fp, "ci_lo": float(np.percentile(fp_vals, 2.5)), "ci_hi": float(np.percentile(fp_vals, 97.5))},
        }
    return {"status": "ok", "variants": var_summ, "diffs": diffs}


def score_13b_template(
    records: List[Dict[str, Any]],
    item_meta: Dict[str, Dict[str, Any]],
    group_ids: List[str],
    calib_ctrl: Dict[str, Any],
    id0: int,
    id1: int,
    newline_ids: set[int],
    boot_idx_128: np.ndarray,
    subset_group_indices: Optional[Dict[str, List[int]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    """Score 13B T1 or T2 (128 pairs x 16 items x 3 variants = 6,144 rows)."""
    grouped: Dict[str, Dict[str, Dict[str, Any]]] = {
        v: {g: {"uv": {}, "vu": {}, "items": []} for g in group_ids}
        for v in VARIANTS
    }
    seen = set()
    for r in records:
        v = r["variant"]
        iid = r["item_id"]
        assert iid in item_meta, f"Unknown 13B item_id: {iid}"
        m = item_meta[iid]
        g = m["group_id"]
        order = m["display_order"]
        qr = m["query_role"]
        ub, vb = int(m["u_bin"]), int(m["v_bin"])
        ukey = (v, g, order, ub, vb, qr)
        assert ukey not in seen, f"Duplicate 13B record: {ukey}"
        seen.add(ukey)
        assert int(r["label"]) == int(m["label"])
        sc = _recomp_s(r)
        rr = dict(r)
        rr["score_s_f64"] = sc
        rr["meta"] = m
        b = grouped[v][g]
        if order == "UV":
            b["uv"][(qr, ub, vb)] = sc
        else:
            b["vu"][(qr, ub, vb)] = sc
        b["items"].append(rr)

    for v in VARIANTS:
        for g in group_ids:
            assert len(grouped[v][g]["items"]) == 16

    # Compute per-variant summaries & group arrays
    var_summ = {}
    bundles = {}
    group_rows_by_var = {}

    for v in VARIANTS:
        g_rows = []
        y_all = np.empty((128, 16), dtype=np.int64)
        s_all = np.empty((128, 16), dtype=np.float64)
        conf_all = np.empty((128, 16), dtype=np.bool_)
        rows_flat = []
        g_vals_all = []

        for gi, g in enumerate(group_ids):
            b = grouped[v][g]
            gm = compute_13b_group(b["uv"], b["vu"])
            gm["group_id"] = g
            gm["U"] = b["items"][0]["meta"]["U"]
            gm["V"] = b["items"][0]["meta"]["V"]
            g_rows.append(gm)
            g_vals_all.extend(gm["g_vals"])

            items_sorted = sorted(b["items"], key=lambda x: x["meta"]["local_idx"])
            rows_flat.extend(items_sorted)
            for j, it in enumerate(items_sorted):
                y_all[gi, j] = int(it["meta"]["label"])
                s_all[gi, j] = it["score_s_f64"]
                conf_all[gi, j] = bool(it["meta"]["is_conflict"])

        group_rows_by_var[v] = g_rows
        scalar_keys = [
            "G", "W", "g_tie_rate", "g_pos_rate", "S", "S_both_orders", "T", "D", "J",
            "T_pos1", "T_pos2", "D_from_pos1", "D_from_pos2",
            "pos1_rank_ok", "pos2_rank_ok",
            "quad_both_ok", "quad_only_pos1_ok", "quad_only_pos2_ok", "quad_both_fail",
            "conflict_all4_acc0",
        ]
        g_arrs = {k: np.array([r[k] for r in g_rows], dtype=np.float64) for k in scalar_keys}
        cons_m = ~conf_all[0]
        conf_m = conf_all[0]

        summ = {k: float(g_arrs[k].mean()) for k in scalar_keys}
        summ["S_pass_count"] = int(sum(r["S_pass_count"] for r in g_rows))
        summ["S_both_orders_count"] = int(sum(int(r["S_both_orders"] == 1.0) for r in g_rows))
        summ["g_median"] = float(np.median(g_vals_all))
        summ["auroc_all"] = compute_auroc_f64(y_all.ravel(), s_all.ravel())
        summ["auroc_consistent"] = compute_auroc_f64(y_all[:, cons_m].ravel(), s_all[:, cons_m].ravel())
        summ["auroc_conflict"] = compute_auroc_f64(y_all[:, conf_m].ravel(), s_all[:, conf_m].ravel())
        summ["all_acc0"] = float(((s_all.ravel() > 0.0).astype(np.int64) == y_all.ravel()).mean())
        summ["all_pred1_rate"] = float((s_all.ravel() > 0.0).mean())
        summ["all_mean_s"] = float(s_all.ravel().mean())
        summ.update(_readout_stats(rows_flat, id0, id1, newline_ids))
        var_summ[v] = summ
        bundles[v] = {"g_arrs": g_arrs, "y": y_all, "s": s_all, "cons_m": cons_m, "conf_m": conf_m}

    # Affine prediction comparison for G_bal - a * G_base
    if calib_ctrl["affine_valid"]:
        a = calib_ctrl["affine_a"]
        g_aff_pred = a * var_summ["Base"]["G"]
        g_excess_over_affine = var_summ["Balanced"]["G"] - g_aff_pred
    else:
        g_aff_pred = float("nan")
        g_excess_over_affine = float("nan")

    # Paired 5,000-trial bootstrap over 128 pairs (95% CI AND Bonferroni 99.1667% CI)
    def _boot_pair(va: str, vb: str, idx_mat: np.ndarray, sub_idx: Optional[List[int]] = None) -> Dict[str, Any]:
        ba, bb = bundles[va], bundles[vb]
        d_out = {}
        # Group-level scalar metrics
        for k in ba["g_arrs"]:
            dg = bb["g_arrs"][k] - ba["g_arrs"][k]
            if sub_idx is not None:
                dg_sub = dg[sub_idx]
                pt = float(dg_sub.mean())
                boots = dg_sub[idx_mat].mean(axis=1)
            else:
                pt = float(dg.mean())
                boots = dg[idx_mat].mean(axis=1)
            d_out[k] = {
                "diff": pt,
                "ci_lo": float(np.percentile(boots, 2.5)),
                "ci_hi": float(np.percentile(boots, 97.5)),
                "bonf_lo": float(np.percentile(boots, BONF_LO_PCT)),
                "bonf_hi": float(np.percentile(boots, BONF_HI_PCT)),
            }
        # Exact AUROC bootstrap (consistent, conflict, all)
        for m_name, mask in [("auroc_consistent", ba["cons_m"]), ("auroc_conflict", ba["conf_m"]), ("auroc_all", slice(None))]:
            ya = ba["y"][sub_idx][:, mask] if sub_idx is not None else ba["y"][:, mask]
            sa = ba["s"][sub_idx][:, mask] if sub_idx is not None else ba["s"][:, mask]
            sb = bb["s"][sub_idx][:, mask] if sub_idx is not None else bb["s"][:, mask]
            pt = compute_auroc_f64(ya.ravel(), sb.ravel()) - compute_auroc_f64(ya.ravel(), sa.ravel())
            vals = np.empty(len(idx_mat), dtype=np.float64)
            for bi in range(len(idx_mat)):
                ids = idx_mat[bi]
                yb = ya[ids].ravel()
                vals[bi] = compute_auroc_f64(yb, sb[ids].ravel()) - compute_auroc_f64(yb, sa[ids].ravel())
            d_out[m_name] = {
                "diff": float(pt),
                "ci_lo": float(np.percentile(vals, 2.5)),
                "ci_hi": float(np.percentile(vals, 97.5)),
                "bonf_lo": float(np.percentile(vals, BONF_LO_PCT)),
                "bonf_hi": float(np.percentile(vals, BONF_HI_PCT)),
            }
        return d_out

    diffs = {
        "Balanced_vs_Base": _boot_pair("Base", "Balanced", boot_idx_128),
        "Bias_vs_Base": _boot_pair("Base", "Bias", boot_idx_128),
        "Balanced_vs_Bias": _boot_pair("Bias", "Balanced", boot_idx_128),
    }

    # Optional subsets (collision-clean groups, equal-length groups)
    subsets_out = {}
    if subset_group_indices:
        for sname, g_indices in subset_group_indices.items():
            n_sub = len(g_indices)
            if n_sub == 0:
                subsets_out[sname] = {"n_groups": 0}
                continue
            rng_sub = np.random.default_rng(SEED_13B)
            idx_sub = rng_sub.integers(0, n_sub, size=(N_BOOT, n_sub))
            d_sub = _boot_pair("Base", "Balanced", idx_sub, sub_idx=g_indices)
            cons_m = bundles["Base"]["cons_m"]
            subsets_out[sname] = {
                "n_groups": n_sub,
                "Base_G": float(bundles["Base"]["g_arrs"]["G"][g_indices].mean()),
                "Balanced_G": float(bundles["Balanced"]["g_arrs"]["G"][g_indices].mean()),
                "Base_A": compute_auroc_f64(bundles["Base"]["y"][g_indices][:, cons_m].ravel(), bundles["Base"]["s"][g_indices][:, cons_m].ravel()),
                "Balanced_A": compute_auroc_f64(bundles["Balanced"]["y"][g_indices][:, cons_m].ravel(), bundles["Balanced"]["s"][g_indices][:, cons_m].ravel()),
                "Base_W": float(bundles["Base"]["g_arrs"]["W"][g_indices].mean()),
                "Balanced_W": float(bundles["Balanced"]["g_arrs"]["W"][g_indices].mean()),
                "dG": d_sub["G"],
                "dA": d_sub["auroc_consistent"],
                "dW": d_sub["W"],
            }

    return {
        "variants": var_summ,
        "affine_G_pred": g_aff_pred,
        "G_excess_over_affine": g_excess_over_affine,
        "diffs": diffs,
        "subsets": subsets_out,
    }, group_rows_by_var


def verify_gemma_replay(shared: Dict[str, Any]) -> Dict[str, Any]:
    """Section 5.1: Independently recompute Gemma historical records and assert exact match."""
    print("Verifying Gemma 4 E2B-it historical Study 11 & Study 12 replay (Section 5.1)...")
    id0, id1, nl = 236771, 236770, {107}

    calib_rows = _load_jsonl(S11_RES / "calib_records.jsonl")
    c_base = {r["item_id"]: _recomp_s(r) for r in calib_rows if r["variant"] == "Base"}
    c_bal = {r["item_id"]: _recomp_s(r) for r in calib_rows if r["variant"] == "Balanced"}
    c_iids = sorted(c_base.keys())
    c_lbls = [int(shared["meta_13a_calib"][k]["label"]) for k in c_iids]
    calib_ctrl = fit_calib_controls([c_base[k] for k in c_iids], [c_bal[k] for k in c_iids], c_lbls)

    rng42 = np.random.default_rng(SEED_13A)
    boot_32 = rng42.integers(0, 32, size=(N_BOOT, 32))
    rng1201 = np.random.default_rng(SEED_13B)
    boot_128 = rng1201.integers(0, 128, size=(N_BOOT, 128))

    s11_t1 = score_13a_synth_split(_load_jsonl(S11_RES / "t1_records.jsonl"), shared["meta_13a_t1"], shared["blocks_13a_test"], calib_ctrl, id0, id1, nl, boot_32)
    s11_t2 = score_13a_synth_split(_load_jsonl(S11_RES / "t2_records.jsonl"), shared["meta_13a_t2"], shared["blocks_13a_test"], calib_ctrl, id0, id1, nl, boot_32)
    s11_cqa = score_13a_condaqa(_load_jsonl(S11_RES / "condaqa_records.jsonl"), shared["s11_condaqa"]["groups"], calib_ctrl, id0, id1, nl, boot_32)
    s12_t1, _ = score_13b_template(_load_jsonl(S12_RES / "t1_records.jsonl"), shared["meta_13b_t1"], shared["groups_13b"], calib_ctrl, id0, id1, nl, boot_128)
    s12_t2, _ = score_13b_template(_load_jsonl(S12_RES / "t2_records.jsonl"), shared["meta_13b_t2"], shared["groups_13b"], calib_ctrl, id0, id1, nl, boot_128)

    # Exact Section 5.1 assertions!
    assert round(s11_t1["variants"]["Base"]["auroc_all"], 4) == 0.6434, s11_t1["variants"]["Base"]["auroc_all"]
    assert round(s11_t1["variants"]["Balanced"]["auroc_all"], 4) == 0.7851, s11_t1["variants"]["Balanced"]["auroc_all"]
    assert round(s11_t2["variants"]["Base"]["auroc_all"], 4) == 0.4985, s11_t2["variants"]["Base"]["auroc_all"]
    assert round(s11_t2["variants"]["Balanced"]["auroc_all"], 4) == 0.6527, s11_t2["variants"]["Balanced"]["auroc_all"]
    assert round(s11_cqa["variants"]["Base"]["auroc_all"], 4) == 0.4117, s11_cqa["variants"]["Base"]["auroc_all"]
    assert round(s11_cqa["variants"]["Balanced"]["auroc_all"], 4) == 0.4544, s11_cqa["variants"]["Balanced"]["auroc_all"]

    assert round(s12_t1["variants"]["Base"]["G"], 3) == 1.044
    assert round(s12_t1["variants"]["Balanced"]["G"], 3) == 2.076
    assert round(s12_t2["variants"]["Base"]["G"], 3) == -0.679
    assert round(s12_t2["variants"]["Balanced"]["G"], 3) == 0.944
    assert round(s12_t1["variants"]["Base"]["auroc_consistent"], 3) == 0.709
    assert round(s12_t1["variants"]["Balanced"]["auroc_consistent"], 3) == 0.945
    assert round(s12_t2["variants"]["Base"]["auroc_consistent"], 3) == 0.371
    assert round(s12_t2["variants"]["Balanced"]["auroc_consistent"], 3) == 0.727
    assert s12_t1["variants"]["Base"]["S_pass_count"] == 56
    assert s12_t1["variants"]["Balanced"]["S_pass_count"] == 53
    assert s12_t2["variants"]["Base"]["S_pass_count"] == 48
    assert s12_t2["variants"]["Balanced"]["S_pass_count"] == 71

    print("Gemma 4 E2B-it historical replay PASSED ALL 18 Section 5.1 exact checks!")
    return {
        "model_key": "gemma4",
        "is_historical_reference": True,
        "status": "ok",
        "patch_summary": {
            "n_trainable_rows": 1,
            "n_trainable_params": 8960,
            "payload_bytes_fp32": 35840,
            "tables": ["gemma4_ple"],
            "train_body_rehit_count": 0,
            "t1_13b_clean_groups": 128,
            "t2_13b_clean_groups": 128,
        },
        "calib_controls": calib_ctrl,
        "13A": {"T1": s11_t1, "T2": s11_t2, "CondaQA": s11_cqa},
        "13B": {"T1": s12_t1, "T2": s12_t2},
    }


def classify_model_13b(m_res: Dict[str, Any]) -> Dict[str, Any]:
    """Apply Section 5.2 pre-registered decision table strictly to one model's 13B T1 results."""
    if m_res.get("status") != "ok":
        return {"code": "TECH_FAIL", "label_cn": f"技术/训练失败 ({m_res.get('status')})", "strict_pass": False, "clean_replication": False}

    t1 = m_res["13B"]["T1"]
    v_base = t1["variants"]["Base"]
    v_bal = t1["variants"]["Balanced"]
    d = t1["diffs"]["Balanced_vs_Base"]
    dG, dA, dW = d["G"], d["auroc_consistent"], d["W"]

    # Check ceiling / direction flip / collision attribution caveats
    base_ceiling = (v_base["auroc_consistent"] >= 0.97) or (v_base["W"] >= 0.97)
    direction_corrected = (v_base["G"] < 0.0 or v_base["auroc_consistent"] < 0.5) and (v_bal["G"] > 0.0 and v_bal["auroc_consistent"] > 0.5)

    strict_joint = (dG["bonf_lo"] > 0.0) and (dA["bonf_lo"] > 0.0) and (v_bal["G"] > 0.0) and (v_bal["auroc_consistent"] > 0.5)
    ci95_joint = (dG["ci_lo"] > 0.0) and (dA["ci_lo"] > 0.0) and (v_bal["G"] > 0.0) and (v_bal["auroc_consistent"] > 0.5)

    # Check clean attribution (Section 3 #3)
    ps = m_res.get("patch_summary", {})
    train_rehit = int(ps.get("train_body_rehit_count", 0))
    clean_sub = t1.get("subsets", {}).get("collision_clean", {})
    clean_n = int(clean_sub.get("n_groups", 128))
    clean_supports = True
    if clean_n < 128:
        if clean_n == 0:
            clean_supports = False
        else:
            clean_supports = (clean_sub["dG"]["ci_lo"] > 0.0) and (clean_sub["dA"]["ci_lo"] > 0.0)
    attribution_doubtful = (train_rehit > 0) or (not clean_supports)

    notes = []
    if base_ceiling:
        code = "BASE_CEILING"
        label = "底座已接近天花板（Base 一致题 AUROC ≥ 0.97 或 W ≥ 0.97），无法测出正向提升空间"
    elif strict_joint:
        code = "STRICT_JOINT_PASS"
        label = "通过严格联合标准（ΔG 与 ΔA 的 Bonferroni 99.17% 区间下界均 > 0，且补丁后 G>0、A>0.5）"
        if dW["ci_hi"] < 0.0:
            notes.append("组内配对胜率 W 出现下降，存在组内排序取舍")
    elif ci95_joint:
        code = "CI95_SUPPORTIVE_ONLY"
        label = "仅在普通 95% 区间支持（ΔG 与 ΔA 的 95% CI > 0，未通过 Bonferroni 严格联合标准）"
    elif (dG["ci_lo"] > 0.0) and (dA["ci_lo"] <= 0.0) and (dW["ci_lo"] <= 0.0):
        code = "MARGIN_ONLY_NO_RANKING"
        label = "仅分差幅度 G 上升，A 与 W 无可靠改善（可能是尺度变化，不能宣称辨别增强）"
    elif (dA["ci_lo"] > 0.0) and (dG["ci_lo"] <= 0.0):
        code = "RANKING_ONLY_NO_MARGIN"
        label = "排序 A 改善，但分差放大 G 证据不足"
    elif (dG["ci_hi"] < 0.0) or (dA["ci_hi"] < 0.0):
        code = "NEGATIVE_OR_DEGRADED"
        label = "出现负向变化/退化（未复现同向响应增强）"
    else:
        code = "INCONCLUSIVE"
        label = "结果未定（区间跨零或幅度不足，不将不显著写成无效）"

    if direction_corrected:
        notes.append("方向纠正：Base 原为负向或低于随机（G<0 或 A<0.5），补丁后转正，不能直接解释为放大原有正向响应")
    if attribution_doubtful:
        notes.append(f"前缀归因存疑（训练题正文再命中={train_rehit}，T1 清洁组={clean_n}/128），不计入干净跨架构复现")

    # Bias control note
    d_bal_bias = t1["diffs"]["Balanced_vs_Bias"]
    if d_bal_bias["auroc_consistent"]["ci_lo"] <= 0.0:
        notes.append("相对 Bias 对照，Balanced 的一致题 AUROC 差值 95% 区间跨零（未证明平衡监督相对 Bias 的特有排序收益）")

    clean_rep = bool(strict_joint and (not attribution_doubtful) and (not base_ceiling))
    return {
        "code": code,
        "label_cn": label,
        "strict_pass": strict_joint,
        "ci95_pass": ci95_joint,
        "direction_corrected": direction_corrected,
        "base_ceiling": base_ceiling,
        "attribution_doubtful": attribution_doubtful,
        "clean_replication": clean_rep,
        "notes": notes,
    }


def load_and_score_new_model(
    model_key: str,
    shared: Dict[str, Any],
    boot_32: np.ndarray,
    boot_128: np.ndarray,
) -> Dict[str, Any]:
    mdir = OUT_DIR / model_key
    manifest_p = mdir / "run_manifest.json"
    if not manifest_p.exists():
        return {"model_key": model_key, "status": "not_run"}
    manifest = json.loads(manifest_p.read_text("utf8"))
    if manifest.get("status") != "ok":
        return {"model_key": model_key, "status": manifest.get("status", "failed"), "manifest": manifest}

    id0 = int(manifest["tokenizer_info"]["id0"])
    id1 = int(manifest["tokenizer_info"]["id1"])
    nl_ids = set(int(x) for x in manifest["tokenizer_info"].get("newline_ids", []))

    # Calib controls
    calib_rows = _load_jsonl(mdir / "13a_calib_records.jsonl")
    c_base = {r["item_id"]: _recomp_s(r) for r in calib_rows if r["variant"] == "Base"}
    c_bal = {r["item_id"]: _recomp_s(r) for r in calib_rows if r["variant"] == "Balanced"}
    c_iids = sorted(c_base.keys())
    c_lbls = [int(shared["meta_13a_calib"][k]["label"]) for k in c_iids]
    calib_ctrl = fit_calib_controls([c_base[k] for k in c_iids], [c_bal[k] for k in c_iids], c_lbls)

    # 13A splits
    s13a_t1 = score_13a_synth_split(_load_jsonl(mdir / "13a_t1_records.jsonl"), shared["meta_13a_t1"], shared["blocks_13a_test"], calib_ctrl, id0, id1, nl_ids, boot_32)
    s13a_t2 = score_13a_synth_split(_load_jsonl(mdir / "13a_t2_records.jsonl"), shared["meta_13a_t2"], shared["blocks_13a_test"], calib_ctrl, id0, id1, nl_ids, boot_32)
    cqa_path = mdir / "13a_condaqa_records.jsonl"
    s13a_cqa = score_13a_condaqa(_load_jsonl(cqa_path) if cqa_path.exists() else [], shared["s11_condaqa"]["groups"], calib_ctrl, id0, id1, nl_ids, boot_32)

    # Collision & equal-length group subsets from preflight manifests
    coll_p = mdir / "keys_and_collisions.json"
    tok_p = mdir / "tokenizer_audit.json"
    coll_info = json.loads(coll_p.read_text("utf8")) if coll_p.exists() else {}
    tok_audit = json.loads(tok_p.read_text("utf8")) if tok_p.exists() else {}

    t1_subsets = {
        "collision_clean": coll_info.get("13b_t1_clean_group_indices", list(range(128))),
        "equal_length": tok_audit.get("13b_equal_len_group_indices", list(range(128))),
    }
    t2_subsets = {
        "collision_clean": coll_info.get("13b_t2_clean_group_indices", list(range(128))),
        "equal_length": tok_audit.get("13b_equal_len_group_indices", list(range(128))),
    }

    s13b_t1, g_t1 = score_13b_template(_load_jsonl(mdir / "13b_t1_records.jsonl"), shared["meta_13b_t1"], shared["groups_13b"], calib_ctrl, id0, id1, nl_ids, boot_128, subset_group_indices=t1_subsets)
    s13b_t2, g_t2 = score_13b_template(_load_jsonl(mdir / "13b_t2_records.jsonl"), shared["meta_13b_t2"], shared["groups_13b"], calib_ctrl, id0, id1, nl_ids, boot_128, subset_group_indices=t2_subsets)

    # Save group-level CSVs inside model subdir
    for tmpl_tag, g_rows_map in [("t1", g_t1), ("t2", g_t2)]:
        cols = ["group_id", "U", "V", "variant", "G", "W", "S", "S_both_orders", "T", "D", "J", "pos1_rank_ok", "pos2_rank_ok", "conflict_all4_acc0"]
        with (mdir / f"13b_group_level_{tmpl_tag}.csv").open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for v in VARIANTS:
                for r in g_rows_map[v]:
                    row = {k: r.get(k, "") for k in cols}
                    row["variant"] = v
                    w.writerow(row)

    return {
        "model_key": model_key,
        "is_historical_reference": False,
        "status": "ok",
        "manifest": manifest,
        "patch_summary": {
            "n_trainable_rows": manifest["trigger_info"]["n_unique_rows"],
            "n_trainable_params": manifest["trigger_info"]["n_trainable_params"],
            "payload_bytes_fp32": manifest["trigger_info"]["payload_bytes_fp32"],
            "tables": manifest["trigger_info"]["tables_used"],
            "train_body_rehit_count": coll_info.get("train_body_rehit_items", 0),
            "t1_13b_clean_groups": len(t1_subsets["collision_clean"]),
            "t2_13b_clean_groups": len(t2_subsets["collision_clean"]),
            "equal_len_groups": len(t1_subsets["equal_length"]),
        },
        "calib_controls": calib_ctrl,
        "13A": {"T1": s13a_t1, "T2": s13a_t2, "CondaQA": s13a_cqa},
        "13B": {"T1": s13b_t1, "T2": s13b_t2},
    }


def _fmt_ci(d: Dict[str, float], scale: float = 1.0, suffix: str = "", use_bonf: bool = False) -> str:
    lo = d["bonf_lo"] if use_bonf else d["ci_lo"]
    hi = d["bonf_hi"] if use_bonf else d["ci_hi"]
    return f"{d['diff']*scale:+.4f}{suffix} [{lo*scale:+.4f}, {hi*scale:+.4f}]" if scale == 1.0 else f"{d['diff']*scale:+.2f}{suffix} [{lo*scale:+.2f}, {hi*scale:+.2f}]"


def generate_cross_arch_plots(all_res: Dict[str, Any], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    ok_models = [m for m in ALL_MODELS if all_res[m].get("status") == "ok"]
    if not ok_models:
        return

    # Plot 1: 13B T1 & T2 G, A (consistent AUROC), W across models (Base / Bias / Balanced)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2))
    x = np.arange(len(ok_models))
    w = 0.25
    colors = {"Base": "#64748b", "Bias": "#f59e0b", "Balanced": "#2563eb"}
    short_names = {"gemma4": "Gemma 4\n(历史参照)", "ember1": "Ember-1\n(462M)", "raskoll": "Raskoll\n(0.6B后装)", "qwen4": "Qwen4\n(35B-A3B)"}

    for row_i, tmpl in enumerate(TEMPLATES):
        specs = [
            ("G", f"{tmpl}｜同向分差 G = s(1,1)−s(0,0)", 1.0, None),
            ("auroc_consistent", f"{tmpl}｜同向题 AUROC (A)", 1.0, (0.0, 1.08)),
            ("W", f"{tmpl}｜同向配对胜率 W", 100.0, (0.0, 108.0)),
        ]
        for col_i, (mk, title, sc, ylim) in enumerate(specs):
            ax = axes[row_i, col_i]
            for vi, v in enumerate(VARIANTS):
                vals = [all_res[m]["13B"][tmpl]["variants"][v][mk] * sc for m in ok_models]
                bars = ax.bar(x + (vi - 1) * w, vals, w, label=v, color=colors[v], alpha=0.9, edgecolor="white")
                for bar, val in zip(bars, vals):
                    va = "bottom" if val >= 0 else "top"
                    off = (0.02 if sc == 1.0 else 1.5) * (1 if val >= 0 else -1)
                    fmt = f"{val:+.2f}" if mk == "G" else (f"{val:.3f}" if sc == 1.0 else f"{val:.1f}%")
                    ax.text(bar.get_x() + bar.get_width() / 2, val + off, fmt, ha="center", va=va, fontsize=7.8, fontweight="bold" if v == "Balanced" else "normal")
            if mk == "G":
                ax.axhline(0.0, color="#334155", linewidth=0.9, linestyle="--")
            elif mk == "auroc_consistent":
                ax.axhline(0.5, color="#dc2626", linewidth=0.9, linestyle="--")
            elif mk == "W":
                ax.axhline(50.0, color="#dc2626", linewidth=0.9, linestyle="--")
            if ylim:
                ax.set_ylim(*ylim)
            ax.set_xticks(x)
            ax.set_xticklabels([short_names[m] for m in ok_models], fontsize=9)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)
            if row_i == 0 and col_i == 2:
                ax.legend(title="版本", loc="upper right", frameon=True)

    fig.suptitle("实验 13｜四模型跨架构同向证据响应增强对比（13B：128 组新名字对 × 双顺序）", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "cross_arch_g_a_w.png", dpi=180)
    plt.close(fig)


def write_4model_report(all_res: Dict[str, Any], verdicts: Dict[str, Any], freeze_manifest: Dict[str, Any]) -> None:
    new_clean_pass = [m for m in NEW_MODELS if verdicts[m]["clean_replication"]]
    new_strict_pass = [m for m in NEW_MODELS if verdicts[m]["strict_pass"]]

    # Overall synthesis statement strictly following Section 5.2
    if len(new_clean_pass) == 3:
        overall_cn = "在所测四个模型（含历史参照 Gemma 4 与三个新模型 Ember-1、Raskoll、Qwen4）上均观察到一致的同向响应增强，且三新模型全部通过严格联合标准（Bonferroni 99.17% 区间）且无前缀归因问题。"
    elif len(new_clean_pass) >= 1:
        passed_names = "、".join(MODEL_LABELS[m] for m in new_clean_pass)
        failed_names = "、".join(f"{MODEL_LABELS[m]}（{verdicts[m]['code']}）" for m in NEW_MODELS if m not in new_clean_pass)
        overall_cn = f"部分跨架构复现：{passed_names} 在 13B T1 通过严格联合标准且归因干净；未通过严格干净复现的模型为 {failed_names}（需区分原生 N-gram PLE 与后装门控模块，不能外推所有 PLE 架构普遍有效）。"
    else:
        overall_cn = "三个新模型均未同时满足 T1 严格联合标准与干净前缀归因，当前未在跨架构上确认干净的同向响应增强复现。"

    # Direct answers to the 3 opening questions (Section 6 #4)
    g_amp_models = []
    rank_and_t2 = []
    rest_models = []
    for m in NEW_MODELS:
        if all_res[m].get("status") != "ok":
            rest_models.append(f"{MODEL_LABELS[m]}：运行失败（{all_res[m].get('status')}）")
            continue
        t1d = all_res[m]["13B"]["T1"]["diffs"]["Balanced_vs_Base"]
        t2d = all_res[m]["13B"]["T2"]["diffs"]["Balanced_vs_Base"]
        t1v = all_res[m]["13B"]["T1"]["variants"]
        t2v = all_res[m]["13B"]["T2"]["variants"]
        if t1d["G"]["ci_lo"] > 0.0:
            g_amp_models.append(f"{MODEL_LABELS[m]}（ΔG={t1d['G']['diff']:+.4f}）")
        if t1d["auroc_consistent"]["ci_lo"] > 0.0:
            t2_keep = "T2 保持同向正向增益" if (t2d["G"]["ci_lo"] > 0.0 and t2d["auroc_consistent"]["ci_lo"] > 0.0) else f"T2 表现为 ΔG={t2d['G']['diff']:+.4f}, ΔA={t2d['auroc_consistent']['diff']:+.4f}"
            rank_and_t2.append(f"{MODEL_LABELS[m]}（T1 ΔA={t1d['auroc_consistent']['diff']:+.4f}；{t2_keep}）")
        if not verdicts[m]["clean_replication"]:
            rest_models.append(f"{MODEL_LABELS[m]}：{verdicts[m]['label_cn']}" + (f"；注：{'；'.join(verdicts[m]['notes'])}" if verdicts[m]["notes"] else ""))

    lines = [
        "# 实验 13 报告｜PLE 对同向证据的响应增强能否跨架构复现？",
        "",
        "## 一、首页核心结论（直接回答三个问题）",
        "",
        f"> **四模型跨架构总判读（严格按 `docs/13_cross_arch_signal_amplification.md` 第 5.2 节）**：{overall_cn}",
        "",
        f"1. **哪些新模型重现了同向分差放大（T1 ΔG 95% CI > 0）？** {'；'.join(g_amp_models) if g_amp_models else '无新模型达到 T1 ΔG 95% CI > 0'}。（Gemma 4 E2B-it 为历史提出假设参照，不计入盲验证。）",
        f"2. **其中哪些还改善了同向样本排序（T1 ΔA 95% CI > 0），换句式 T2 是否保持？** {'；'.join(rank_and_t2) if rank_and_t2 else '无新模型达到 T1 ΔA 95% CI > 0'}。",
        f"3. **剩余模型是反向证据、底座饱和、结果未定，还是补丁未生效？** {'；'.join(rest_models) if rest_models else '三新模型均通过严格联合标准且归因干净'}。",
        "",
        "### 表 1｜四模型 13B 主结果汇总（128 新名字对 × 双顺序；三新模型另报 6 指标 Bonferroni 99.17% 同时区间）",
        "",
        "| 模型 | 查表行数 / 参数 (FP32) | T1 同向分差 G (Base→Bal) | T1 ΔG [95% CI] / [Bonf 99.17%] | T1 同向 AUROC A (Base→Bal) | T1 ΔA [95% CI] / [Bonf 99.17%] | T1 胜率 W (Base→Bal) | T2 方向 (ΔG / ΔA) | Bias 对照 (T1 A / Bal−Bias) | 碰撞清洁组 (T1) | 最终判定 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for m in ALL_MODELS:
        r = all_res[m]
        v = verdicts[m]
        if r.get("status") != "ok":
            lines.append(f"| {MODEL_LABELS[m]} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | {v['code']} |")
            continue
        ps = r["patch_summary"]
        t1v = r["13B"]["T1"]["variants"]
        t1d = r["13B"]["T1"]["diffs"]["Balanced_vs_Base"]
        t1db = r["13B"]["T1"]["diffs"]["Balanced_vs_Bias"]
        t2d = r["13B"]["T2"]["diffs"]["Balanced_vs_Base"]
        kb = ps["payload_bytes_fp32"] / 1024.0
        dg_str = f"{_fmt_ci(t1d['G'])} / {_fmt_ci(t1d['G'], use_bonf=True)}" if m != "gemma4" else f"{_fmt_ci(t1d['G'])} (历史参照)"
        da_str = f"{_fmt_ci(t1d['auroc_consistent'])} / {_fmt_ci(t1d['auroc_consistent'], use_bonf=True)}" if m != "gemma4" else f"{_fmt_ci(t1d['auroc_consistent'])} (历史参照)"
        t2_str = f"ΔG={t2d['G']['diff']:+.3f} [{t2d['G']['ci_lo']:+.3f},{t2d['G']['ci_hi']:+.3f}] / ΔA={t2d['auroc_consistent']['diff']:+.3f} [{t2d['auroc_consistent']['ci_lo']:+.3f},{t2d['auroc_consistent']['ci_hi']:+.3f}]"
        bias_str = f"Bias A={t1v['Bias']['auroc_consistent']:.4f} / Δ={t1db['auroc_consistent']['diff']:+.4f} [{t1db['auroc_consistent']['ci_lo']:+.4f},{t1db['auroc_consistent']['ci_hi']:+.4f}]"
        coll_str = f"{ps['t1_13b_clean_groups']}/128 (训练再命中={ps['train_body_rehit_count']})"
        lines.append(
            f"| {MODEL_LABELS[m]} | {ps['n_trainable_rows']}行 / {ps['n_trainable_params']:,} ({kb:.1f} KiB) | "
            f"{t1v['Base']['G']:+.3f} → {t1v['Balanced']['G']:+.3f} | {dg_str} | "
            f"{t1v['Base']['auroc_consistent']:.4f} → {t1v['Balanced']['auroc_consistent']:.4f} | {da_str} | "
            f"{t1v['Base']['W']*100:.1f}% → {t1v['Balanced']['W']*100:.1f}% ({t1d['W']['diff']*100:+.1f}pp) | "
            f"{t2_str} | {bias_str} | {coll_str} | **{v['code']}** |"
        )

    lines.extend([
        "",
        "![四模型 13B 同向证据响应对比](cross_arch_g_a_w.png)",
        "",
        "### 表 2｜13A 复现、冲突题选择性 S、外部迁移 CondaQA 与全词表读出汇总",
        "",
        "| 模型 | 13A T1 总 AUROC (Base→Bal, 95% CI) | 13A T2 总 AUROC (Base→Bal) | 13A CondaQA AUROC (Base→Bal) | 13B T1 冲突 AUROC (Base→Bal) | 13B T1 选择性 S (Base→Bal, ΔS) | 13B T1 T/D 效应 (Base→Bal) | 13B T1 问第1/第2条排序 (Bal) | 13B T1 全词表首Token命中 (Base→Bal) | 13B T1 非数字/换行首选率 (Bal) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ])

    for m in ALL_MODELS:
        r = all_res[m]
        if r.get("status") != "ok":
            lines.append(f"| {MODEL_LABELS[m]} | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |")
            continue
        a1 = r["13A"]["T1"]
        a2 = r["13A"]["T2"]
        cqa = r["13A"]["CondaQA"]
        b1 = r["13B"]["T1"]
        b1v = b1["variants"]
        b1d = b1["diffs"]["Balanced_vs_Base"]
        cqa_str = f"{cqa['variants']['Base']['auroc_all']:.4f} → {cqa['variants']['Balanced']['auroc_all']:.4f} ({_fmt_ci(cqa['diffs']['Balanced_vs_Base']['auroc_all'])})" if cqa.get("status") == "ok" else "未完成"
        lines.append(
            f"| {MODEL_LABELS[m]} | "
            f"{a1['variants']['Base']['auroc_all']:.4f} → {a1['variants']['Balanced']['auroc_all']:.4f} ({_fmt_ci(a1['diffs']['Balanced_vs_Base']['auroc_all'])}) | "
            f"{a2['variants']['Base']['auroc_all']:.4f} → {a2['variants']['Balanced']['auroc_all']:.4f} | "
            f"{cqa_str} | "
            f"{b1v['Base']['auroc_conflict']:.4f} → {b1v['Balanced']['auroc_conflict']:.4f} | "
            f"{b1v['Base']['S_pass_count']}→{b1v['Balanced']['S_pass_count']}/256 ({b1d['S']['diff']*100:+.2f}pp [{b1d['S']['ci_lo']*100:+.2f},{b1d['S']['ci_hi']*100:+.2f}]) | "
            f"T:{b1v['Base']['T']:+.2f}→{b1v['Balanced']['T']:+.2f} / D:{b1v['Base']['D']:+.2f}→{b1v['Balanced']['D']:+.2f} | "
            f"{b1v['Balanced']['pos1_rank_ok']*100:.1f}% / {b1v['Balanced']['pos2_rank_ok']*100:.1f}% | "
            f"{b1v['Base']['vocab_top1_exact_acc']*100:.2f}% → {b1v['Balanced']['vocab_top1_exact_acc']*100:.2f}% | "
            f"{b1v['Balanced']['non_digit_top1_rate']*100:.1f}% / {b1v['Balanced']['newline_top1_rate']*100:.1f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 二、逐模型详细诊断、离线仿射对照与清洁/等长子集复核",
        "",
    ])

    for m in ALL_MODELS:
        r = all_res[m]
        v = verdicts[m]
        lines.append(f"### {MODEL_LABELS[m]} (`{m}`)")
        lines.append("")
        if r.get("status") != "ok":
            lines.append(f"- **状态**：运行失败或未完成（`{r.get('status')}`）。")
            lines.append("")
            continue
        cc = r["calib_controls"]
        b1 = r["13B"]["T1"]
        b2 = r["13B"]["T2"]
        ps = r["patch_summary"]
        lines.extend([
            f"- **判读**：`{v['code']}` — {v['label_cn']}",
        ])
        for note in v["notes"]:
            lines.append(f"  - 注意：{note}")
        lines.extend([
            f"- **参数与表预算**：`{ps['n_trainable_rows']}` 行 / `{ps['n_trainable_params']:,}` 独立参数 / `{ps['payload_bytes_fp32']/1024.0:.2f} KiB` (FP32)，物理表 `{ps['tables']}`。",
            f"- **校准离线对照（64 条 calib）**：常数偏移 `b0={cc['offset_b0']:+.4f}`，Base 最佳阈值 `t*={cc['base_opt_thresh']:+.4f}`（calib BAcc `{cc['base_opt_calib_bacc']:.4f}`），仿射 `a={cc['affine_a']:.4f}, b={cc['affine_b']:+.4f}`（有效=`{cc['affine_valid']}`, `R²={cc['affine_r2']:.4f}`）；T1 上 `G_bal − a·G_base = {b1['G_excess_over_affine']:+.4f}`。",
            f"- **13B T1 同向分布**：`g_q` 中位数 `Base={b1['variants']['Base']['g_median']:+.4f} → Balanced={b1['variants']['Balanced']['g_median']:+.4f}`，正向比例 `{b1['variants']['Base']['g_pos_rate']*100:.2f}% → {b1['variants']['Balanced']['g_pos_rate']*100:.2f}%`，平局率 `{b1['variants']['Base']['g_tie_rate']*100:.2f}% → {b1['variants']['Balanced']['g_tie_rate']*100:.2f}%`。",
            f"- **13B T2 换句式复核**：`G: {b2['variants']['Base']['G']:+.4f} → {b2['variants']['Balanced']['G']:+.4f}`（`ΔG={_fmt_ci(b2['diffs']['Balanced_vs_Base']['G'])}`），`A: {b2['variants']['Base']['auroc_consistent']:.4f} → {b2['variants']['Balanced']['auroc_consistent']:.4f}`（`ΔA={_fmt_ci(b2['diffs']['Balanced_vs_Base']['auroc_consistent'])}`），`W: {b2['variants']['Base']['W']*100:.2f}% → {b2['variants']['Balanced']['W']*100:.2f}%`，`S: {b2['variants']['Base']['S_pass_count']}→{b2['variants']['Balanced']['S_pass_count']}/256`。",
        ])
        if m != "gemma4":
            mf = r["manifest"]
            ig = mf.get("integrity_checks", {})
            tr = mf.get("balanced_train", {})
            lines.append(
                f"- **训练与完整性日志**：Balanced 32 步末步 loss=`{tr.get('final_loss')}`，有效梯度步数=`{tr.get('n_nonzero_grad_steps')}/32`，"
                f"最大梯度范数=`{tr.get('max_grad_norm')}`，末步 `delta/orig` 范数比均值=`{tr.get('final_delta_to_orig_ratio_mean')}`，"
                f"完整性检查（`base_repeat={ig.get('base_repeat_max_diff')}`, `zero_init={ig.get('zero_init_max_diff')}`, "
                f"`velvet={ig.get('velvet_nontrigger_max_diff')}`, `unload={ig.get('unload_restore_max_diff')}`, `reload={ig.get('reload_match_max_diff')}`, "
                f"`quartz_max_diff={ig.get('balanced_vs_base_quartz_max_diff')}`），峰值显存 `{mf.get('peak_vram_gib')} GiB`，总耗时 `{mf.get('total_wall_seconds')}s`。"
            )
            # Subset reporting (collision-clean & equal-length)
            for sname, slbl in [("collision_clean", "无正文碰撞清洁子集"), ("equal_length", "名字等长子集")]:
                sub = b1["subsets"].get(sname, {})
                if sub and sub.get("n_groups", 0) > 0:
                    lines.append(
                        f"- **T1 {slbl}（`n={sub['n_groups']}/128` 组）**：`G: {sub['Base_G']:+.4f} → {sub['Balanced_G']:+.4f}`（`ΔG={_fmt_ci(sub['dG'])}`），"
                        f"`A: {sub['Base_A']:.4f} → {sub['Balanced_A']:.4f}`（`ΔA={_fmt_ci(sub['dA'])}`），`W: {sub['Base_W']*100:.2f}% → {sub['Balanced_W']*100:.2f}%`。"
                    )
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 三、证据边界与可复跑命令",
        "",
        "- **不可外推声明**：四个模型在参数量（462M / 0.6B / 2B / 35B-A3B）、预训练语料、量化（BF16 vs NF4+IQ4_NL）、查表结构（Unigram PLE vs 原生多层 N-gram vs 后装门控 Engram）与补丁参数预算上均不相同，因此跨模型差异不能归因于单一架构变量，也不能外推至所有 PLE 实现或开放式自由生成任务。",
        "- **读出区分**：主表指标均基于受限二选一候选读出 `s = logit(1) - logit(0)`；全词表首 token 命中率与非数字/换行首选率已于表 2 单列，本实验不评估完整自由生成。",
        "- **冻结清单**：见 `data/13_cross_arch_signal/freeze_manifest.json`（含三套共用题库的 LF 归一化与本机原始字节 SHA-256、方案与脚本哈希）。",
        "- **实跑复现命令**：",
        "```powershell",
        "python experiments/13_cross_arch_signal/01_score_and_report.py --verify_gemma",
        "python experiments/13_cross_arch_signal/02_freeze_manifest.py",
        "python experiments/13_cross_arch_signal/03_run_model.py --model ember1",
        "python experiments/13_cross_arch_signal/03_run_model.py --model raskoll",
        "python experiments/13_cross_arch_signal/03_run_model.py --model qwen4",
        "python experiments/13_cross_arch_signal/01_score_and_report.py",
        "```",
    ])
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description="Study 13 unified offline scorer & 4-model report builder.")
    parser.add_argument("--verify_gemma", action="store_true", help="Run unit tests & Gemma historical replay verification only.")
    args = parser.parse_args()

    run_unit_tests()
    shared = load_shared_datasets()
    gemma_res = verify_gemma_replay(shared)

    if args.verify_gemma:
        return

    rng42 = np.random.default_rng(SEED_13A)
    boot_32 = rng42.integers(0, 32, size=(N_BOOT, 32))
    rng1201 = np.random.default_rng(SEED_13B)
    boot_128 = rng1201.integers(0, 128, size=(N_BOOT, 128))

    all_res: Dict[str, Any] = {"gemma4": gemma_res}
    for m in NEW_MODELS:
        print(f"\nScoring model: {m}...", flush=True)
        all_res[m] = load_and_score_new_model(m, shared, boot_32, boot_128)

    verdicts = {m: classify_model_13b(all_res[m]) for m in ALL_MODELS}
    freeze_path = ROOT / "data" / "13_cross_arch_signal" / "freeze_manifest.json"
    freeze_manifest = json.loads(freeze_path.read_text("utf8")) if freeze_path.exists() else {}

    summary_obj = {
        "study": "13_cross_arch_signal_amplification",
        "bootstrap": {"n_trials": N_BOOT, "seed_13a": SEED_13A, "seed_13b": SEED_13B, "bonferroni_ci_pct": [BONF_LO_PCT, BONF_HI_PCT]},
        "verdicts": verdicts,
        "models": all_res,
    }
    (OUT_DIR / "summary_13.json").write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf8")

    # Flat CSV summary
    csv_cols = [
        "model", "status", "verdict", "n_rows", "n_params", "payload_fp32_bytes",
        "13B_T1_G_base", "13B_T1_G_bal", "13B_T1_dG", "13B_T1_dG_lo95", "13B_T1_dG_hi95", "13B_T1_dG_bonf_lo", "13B_T1_dG_bonf_hi",
        "13B_T1_A_base", "13B_T1_A_bal", "13B_T1_dA", "13B_T1_dA_lo95", "13B_T1_dA_hi95", "13B_T1_dA_bonf_lo", "13B_T1_dA_bonf_hi",
        "13B_T1_W_base", "13B_T1_W_bal", "13B_T1_S_base", "13B_T1_S_bal",
        "13B_T2_G_base", "13B_T2_G_bal", "13B_T2_A_base", "13B_T2_A_bal",
        "13A_T1_auroc_base", "13A_T1_auroc_bal", "13A_T2_auroc_base", "13A_T2_auroc_bal",
        "13A_condaqa_auroc_base", "13A_condaqa_auroc_bal",
    ]
    with (OUT_DIR / "summary_13.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for m in ALL_MODELS:
            r = all_res[m]
            if r.get("status") != "ok":
                w.writerow({"model": m, "status": r.get("status"), "verdict": verdicts[m]["code"]})
                continue
            ps = r["patch_summary"]
            b1v, b1d = r["13B"]["T1"]["variants"], r["13B"]["T1"]["diffs"]["Balanced_vs_Base"]
            b2v = r["13B"]["T2"]["variants"]
            a1v, a2v = r["13A"]["T1"]["variants"], r["13A"]["T2"]["variants"]
            cqa = r["13A"]["CondaQA"]
            w.writerow({
                "model": m, "status": "ok", "verdict": verdicts[m]["code"],
                "n_rows": ps["n_trainable_rows"], "n_params": ps["n_trainable_params"], "payload_fp32_bytes": ps["payload_bytes_fp32"],
                "13B_T1_G_base": b1v["Base"]["G"], "13B_T1_G_bal": b1v["Balanced"]["G"],
                "13B_T1_dG": b1d["G"]["diff"], "13B_T1_dG_lo95": b1d["G"]["ci_lo"], "13B_T1_dG_hi95": b1d["G"]["ci_hi"],
                "13B_T1_dG_bonf_lo": b1d["G"]["bonf_lo"], "13B_T1_dG_bonf_hi": b1d["G"]["bonf_hi"],
                "13B_T1_A_base": b1v["Base"]["auroc_consistent"], "13B_T1_A_bal": b1v["Balanced"]["auroc_consistent"],
                "13B_T1_dA": b1d["auroc_consistent"]["diff"], "13B_T1_dA_lo95": b1d["auroc_consistent"]["ci_lo"], "13B_T1_dA_hi95": b1d["auroc_consistent"]["ci_hi"],
                "13B_T1_dA_bonf_lo": b1d["auroc_consistent"]["bonf_lo"], "13B_T1_dA_bonf_hi": b1d["auroc_consistent"]["bonf_hi"],
                "13B_T1_W_base": b1v["Base"]["W"], "13B_T1_W_bal": b1v["Balanced"]["W"],
                "13B_T1_S_base": b1v["Base"]["S"], "13B_T1_S_bal": b1v["Balanced"]["S"],
                "13B_T2_G_base": b2v["Base"]["G"], "13B_T2_G_bal": b2v["Balanced"]["G"],
                "13B_T2_A_base": b2v["Base"]["auroc_consistent"], "13B_T2_A_bal": b2v["Balanced"]["auroc_consistent"],
                "13A_T1_auroc_base": a1v["Base"]["auroc_all"], "13A_T1_auroc_bal": a1v["Balanced"]["auroc_all"],
                "13A_T2_auroc_base": a2v["Base"]["auroc_all"], "13A_T2_auroc_bal": a2v["Balanced"]["auroc_all"],
                "13A_condaqa_auroc_base": cqa["variants"]["Base"]["auroc_all"] if cqa.get("status") == "ok" else "",
                "13A_condaqa_auroc_bal": cqa["variants"]["Balanced"]["auroc_all"] if cqa.get("status") == "ok" else "",
            })

    generate_cross_arch_plots(all_res, OUT_DIR)
    write_4model_report(all_res, verdicts, freeze_manifest)

    print("\n=== Study 13 4-Model Scoring Complete ===")
    for m in ALL_MODELS:
        v = verdicts[m]
        if all_res[m].get("status") == "ok":
            b1v = all_res[m]["13B"]["T1"]["variants"]
            b1d = all_res[m]["13B"]["T1"]["diffs"]["Balanced_vs_Base"]
            print(
                f"  [{m:7s}] {v['code']:22s} | T1 G: {b1v['Base']['G']:+.4f}->{b1v['Balanced']['G']:+.4f} (dG={b1d['G']['diff']:+.4f}) | "
                f"T1 A: {b1v['Base']['auroc_consistent']:.4f}->{b1v['Balanced']['auroc_consistent']:.4f} (dA={b1d['auroc_consistent']['diff']:+.4f}) | "
                f"T1 W: {b1v['Base']['W']*100:.1f}%->{b1v['Balanced']['W']*100:.1f}%"
            )
        else:
            print(f"  [{m:7s}] {v['code']}")


if __name__ == "__main__":
    main()
