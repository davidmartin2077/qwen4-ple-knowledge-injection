"""Independent scoring, unit tests, bootstrap CIs, plots, and report generator for Study 12.

Strictly implements `docs/12_signal_vs_selectivity.md` Sections 3, 4, 5, and 6:
  - `--unit_test`: runs mandatory synthetic-score unit tests (Section 6 #1) before any model inference.
  - Default mode: loads `results/12_ple_selectivity/t1_records.jsonl` (6,144 rows) and
    `t2_records.jsonl` (6,144 rows), recomputes every score in FP64 strictly from saved `logit_0`/`logit_1`,
    verifies cross-variant token-identical prompts and algebraic identities (|G-(T+D)|<1e-8, |J-(mU+mV)/2|<1e-8),
    fits offline positive-slope affine control on Study 11's 64 calibration pairs, runs 5,000-trial pair-paired
    bootstrap (`np.random.default_rng(1201)` with shared indices across T1/T2), exports group CSVs, summary
    CSV/JSON, two required figures (`td_comparison.png`, `s_by_position.png`), and `report.md`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "12_ple_selectivity"
RES_DIR = ROOT / "results" / "12_ple_selectivity"
STUDY11_CALIB_PATH = ROOT / "results" / "11_ple_sensitivity" / "calib_records.jsonl"

ID0 = 236771
ID1 = 236770
NEWLINE_ID = 107
VARIANTS = ("Base", "Bias", "Balanced")
TEMPLATES = ("T1", "T2")
BOOT_SEED = 1201
N_BOOT = 5000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_auroc_fast_f64(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact float64 Mann-Whitney AUROC with midrank tie handling (matches pairwise 0.5 ties)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    n = len(s)
    # Assign 1-based midranks for ties
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        mid = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = mid
        i = j
    sum_pos_ranks = float(ranks[y == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_unit_metrics(
    scores_by_key: Dict[Tuple[str, int, int], float],
    display_order: str,
) -> Dict[str, Any]:
    """Compute all Study 12 metrics for ONE 8-item unit `(group_id, display_order)` in FP64.

    `scores_by_key` maps `(query_role, u_bin, v_bin) -> score_s` where `u_bin, v_bin` are ALWAYS
    indexed by identity `(U, V)` regardless of `display_order` (`"UV"` or `"VU"`).
    """
    required_keys = [
        (qr, ub, vb)
        for qr in ("U", "V")
        for ub in (0, 1)
        for vb in (0, 1)
    ]
    assert set(scores_by_key.keys()) == set(required_keys), (
        f"Missing or extra keys in unit: expected 8, got {sorted(scores_by_key.keys())}"
    )
    assert display_order in ("UV", "VU"), f"Invalid display_order: {display_order}"

    def s(qr: str, ub: int, vb: int) -> float:
        val = float(scores_by_key[(qr, ub, vb)])
        assert math.isfinite(val), f"Non-finite score for {(qr, ub, vb)}: {val}"
        return val

    sU00, sU10, sU01, sU11 = s("U", 0, 0), s("U", 1, 0), s("U", 0, 1), s("U", 1, 1)
    sV00, sV10, sV01, sV11 = s("V", 0, 0), s("V", 1, 0), s("V", 0, 1), s("V", 1, 1)

    # 3.1 Selectivity S
    mU = sU10 - sU01
    mV = sV01 - sV10
    S = 1.0 if (mU > 0.0 and mV > 0.0) else 0.0
    rU_tie05 = 1.0 if mU > 0.0 else (0.5 if mU == 0.0 else 0.0)
    rV_tie05 = 1.0 if mV > 0.0 else (0.5 if mV == 0.0 else 0.0)
    S_tie05_prod = rU_tie05 * rV_tie05
    min_m = min(mU, mV)
    tie_mU = int(mU == 0.0)
    tie_mV = int(mV == 0.0)

    # 3.2 General amplification G
    gU = sU11 - sU00
    gV = sV11 - sV00
    G = 0.5 * (gU + gV)
    same_dir_rank_rate = 0.5 * (float(gU > 0.0) + float(gV > 0.0))
    tie_gU = int(gU == 0.0)
    tie_gV = int(gV == 0.0)

    # 4. Causal decomposition T, D, J
    eU_U = 0.5 * ((sU10 - sU00) + (sU11 - sU01))
    eV_V = 0.5 * ((sV01 - sV00) + (sV11 - sV10))
    eU_V = 0.5 * ((sV10 - sV00) + (sV11 - sV01))
    eV_U = 0.5 * ((sU01 - sU00) + (sU11 - sU10))

    T = 0.5 * (eU_U + eV_V)
    D = 0.5 * (eU_V + eV_U)
    J = T - D

    # Mandatory algebraic identity assertions (Section 4, tolerance 1e-8)
    assert abs(G - (T + D)) < 1e-8, f"Algebraic identity failed: G={G}, T+D={T+D}"
    assert abs(J - 0.5 * (mU + mV)) < 1e-8, f"Algebraic identity failed: J={J}, (mU+mV)/2={0.5*(mU+mV)}"

    # Scale-invariant ratio R = J / (|T| + |D|)
    denom_R = abs(T) + abs(D)
    R = (J / denom_R) if denom_R >= 1e-8 else float("nan")

    # Position-indexed breakdown (pos1 = first displayed record, pos2 = second displayed record)
    if display_order == "UV":
        m_pos1, m_pos2 = mU, mV
        T_pos1, T_pos2 = eU_U, eV_V
        # Distractor effect when pos1 record flips (Q is pos2=V) vs when pos2 record flips (Q is pos1=U)
        D_from_pos1, D_from_pos2 = eU_V, eV_U
        # Conflict items by target pos: (score, label)
        conf_pos1_items = [(sU10, 1), (sU01, 0)]
        conf_pos2_items = [(sV10, 0), (sV01, 1)]
    else:  # "VU": A=V (pos1), B=U (pos2)
        m_pos1, m_pos2 = mV, mU
        T_pos1, T_pos2 = eV_V, eU_U
        # Distractor effect when pos1 record (V) flips (Q is pos2=U) vs when pos2 record (U) flips (Q is pos1=V)
        D_from_pos1, D_from_pos2 = eV_U, eU_V
        conf_pos1_items = [(sV10, 0), (sV01, 1)]
        conf_pos2_items = [(sU10, 1), (sU01, 0)]

    pos1_rank_ok = float(m_pos1 > 0.0)
    pos2_rank_ok = float(m_pos2 > 0.0)
    quad_both_ok = float(m_pos1 > 0.0 and m_pos2 > 0.0)
    quad_only_pos1_ok = float(m_pos1 > 0.0 and m_pos2 <= 0.0)
    quad_only_pos2_ok = float(m_pos1 <= 0.0 and m_pos2 > 0.0)
    quad_both_fail = float(m_pos1 <= 0.0 and m_pos2 <= 0.0)
    assert abs((quad_both_ok + quad_only_pos1_ok + quad_only_pos2_ok + quad_both_fail) - 1.0) < 1e-12
    assert abs(quad_both_ok - S) < 1e-12

    # Threshold-0 accuracy on conflict & consistent items
    def pred(val: float) -> int:
        return 1 if val > 0.0 else 0

    conf_pos1_ok = [int(pred(sc) == y) for sc, y in conf_pos1_items]
    conf_pos2_ok = [int(pred(sc) == y) for sc, y in conf_pos2_items]
    conflict_acc0_pos1 = float(np.mean(conf_pos1_ok))
    conflict_acc0_pos2 = float(np.mean(conf_pos2_ok))
    conflict_acc0_all = float(np.mean(conf_pos1_ok + conf_pos2_ok))
    conflict_all4_acc0 = float(all(conf_pos1_ok + conf_pos2_ok))

    cons_items = [(sU00, 0), (sV00, 0), (sU11, 1), (sV11, 1)]
    consistent_acc0 = float(np.mean([int(pred(sc) == y) for sc, y in cons_items]))
    consistent_mean_s = float(np.mean([sc for sc, _ in cons_items]))
    consistent_pred1_rate = float(np.mean([pred(sc) for sc, _ in cons_items]))

    # Distractor single-flip magnitudes & decision flip rate
    d_pairs = [
        (sU00, sU01),  # Q=U, U=0, flip V 0->1
        (sU10, sU11),  # Q=U, U=1, flip V 0->1
        (sV00, sV10),  # Q=V, V=0, flip U 0->1
        (sV01, sV11),  # Q=V, V=1, flip U 0->1
    ]
    abs_D_flip_mean = float(np.mean([abs(b - a) for a, b in d_pairs]))
    distractor_pred_flip_rate = float(np.mean([int(pred(b) != pred(a)) for a, b in d_pairs]))

    return {
        "display_order": display_order,
        "mU": mU,
        "mV": mV,
        "m_pos1": m_pos1,
        "m_pos2": m_pos2,
        "min_m": min_m,
        "S": S,
        "S_tie05_prod": S_tie05_prod,
        "tie_mU": tie_mU,
        "tie_mV": tie_mV,
        "gU": gU,
        "gV": gV,
        "G": G,
        "same_dir_rank_rate": same_dir_rank_rate,
        "tie_gU": tie_gU,
        "tie_gV": tie_gV,
        "eU_U": eU_U,
        "eV_V": eV_V,
        "eU_V": eU_V,
        "eV_U": eV_U,
        "T": T,
        "D": D,
        "J": J,
        "R": R,
        "T_pos1": T_pos1,
        "T_pos2": T_pos2,
        "D_from_pos1": D_from_pos1,
        "D_from_pos2": D_from_pos2,
        "pos1_rank_ok": pos1_rank_ok,
        "pos2_rank_ok": pos2_rank_ok,
        "quad_both_ok": quad_both_ok,
        "quad_only_pos1_ok": quad_only_pos1_ok,
        "quad_only_pos2_ok": quad_only_pos2_ok,
        "quad_both_fail": quad_both_fail,
        "conflict_acc0_pos1": conflict_acc0_pos1,
        "conflict_acc0_pos2": conflict_acc0_pos2,
        "conflict_acc0_all": conflict_acc0_all,
        "conflict_all4_acc0": conflict_all4_acc0,
        "consistent_acc0": consistent_acc0,
        "consistent_mean_s": consistent_mean_s,
        "consistent_pred1_rate": consistent_pred1_rate,
        "abs_D_flip_mean": abs_D_flip_mean,
        "distractor_pred_flip_rate": distractor_pred_flip_rate,
    }


def compute_group_metrics(
    uv_scores: Dict[Tuple[str, int, int], float],
    vu_scores: Dict[Tuple[str, int, int], float],
) -> Dict[str, Any]:
    """Compute group-level (1 name pair = UV + VU) metrics, including cross-order flips."""
    u_uv = compute_unit_metrics(uv_scores, "UV")
    u_vu = compute_unit_metrics(vu_scores, "VU")

    def pred(val: float) -> int:
        return 1 if val > 0.0 else 0

    conf_flips = []
    cons_flips = []
    for qr in ("U", "V"):
        for ub in (0, 1):
            for vb in (0, 1):
                flipped = int(pred(uv_scores[(qr, ub, vb)]) != pred(vu_scores[(qr, ub, vb)]))
                if ub != vb:
                    conf_flips.append(flipped)
                else:
                    cons_flips.append(flipped)

    avg_keys = [
        "mU", "mV", "m_pos1", "m_pos2", "min_m", "S", "S_tie05_prod", "G",
        "same_dir_rank_rate", "T", "D", "J", "T_pos1", "T_pos2",
        "D_from_pos1", "D_from_pos2", "pos1_rank_ok", "pos2_rank_ok",
        "quad_both_ok", "quad_only_pos1_ok", "quad_only_pos2_ok", "quad_both_fail",
        "conflict_acc0_pos1", "conflict_acc0_pos2", "conflict_acc0_all",
        "conflict_all4_acc0", "consistent_acc0", "consistent_mean_s",
        "consistent_pred1_rate", "abs_D_flip_mean", "distractor_pred_flip_rate",
    ]
    out: Dict[str, Any] = {k: 0.5 * (u_uv[k] + u_vu[k]) for k in avg_keys}
    out["tie_mU"] = u_uv["tie_mU"] + u_vu["tie_mU"]
    out["tie_mV"] = u_uv["tie_mV"] + u_vu["tie_mV"]
    out["tie_gU"] = u_uv["tie_gU"] + u_vu["tie_gU"]
    out["tie_gV"] = u_uv["tie_gV"] + u_vu["tie_gV"]
    out["S_both_orders"] = float(u_uv["S"] == 1.0 and u_vu["S"] == 1.0)
    out["order_swap_flip_conflict"] = float(np.mean(conf_flips))
    out["order_swap_flip_consistent"] = float(np.mean(cons_flips))
    out["order_swap_flip_all"] = float(np.mean(conf_flips + cons_flips))
    out["uv"] = u_uv
    out["vu"] = u_vu
    return out


# =============================================================================
# Mandatory Synthetic-Score Unit Tests (Section 6 #1)
# =============================================================================
def run_unit_tests() -> None:
    print("Running Study 12 mandatory synthetic-score unit tests (Section 6 #1)...")

    def make_unit(fn, order="UV") -> Dict[Tuple[str, int, int], float]:
        out = {}
        for qr in ("U", "V"):
            for ub in (0, 1):
                for vb in (0, 1):
                    out[(qr, ub, vb)] = float(fn(qr, ub, vb, order))
        return out

    # 1. Constant score -> S=0, G=0, T=0, D=0, J=0
    m_const = compute_unit_metrics(make_unit(lambda qr, u, v, o: 2.5), "UV")
    assert m_const["S"] == 0.0 and abs(m_const["G"]) < 1e-12
    assert abs(m_const["T"]) < 1e-12 and abs(m_const["D"]) < 1e-12
    assert math.isnan(m_const["R"])

    # 2. s = u + v (pure open counter) -> S=0, G=2, T=1, D=1, J=0
    m_sum = compute_unit_metrics(make_unit(lambda qr, u, v, o: u + v), "UV")
    assert m_sum["S"] == 0.0
    assert abs(m_sum["G"] - 2.0) < 1e-12
    assert abs(m_sum["T"] - 1.0) < 1e-12 and abs(m_sum["D"] - 1.0) < 1e-12
    assert abs(m_sum["J"]) < 1e-12 and abs(m_sum["R"]) < 1e-12

    # 3. First-row-only (position-only) -> S=0 in both UV and VU
    def first_row_fn(qr, u, v, o):
        return float(u if o == "UV" else v)

    g_pos1 = compute_group_metrics(make_unit(first_row_fn, "UV"), make_unit(first_row_fn, "VU"))
    assert g_pos1["S"] == 0.0
    assert g_pos1["pos1_rank_ok"] == 1.0 and g_pos1["pos2_rank_ok"] == 0.0
    assert g_pos1["quad_only_pos1_ok"] == 1.0

    # 4. Ideal target model: s = target_state (0/1) -> S=1, T=1, D=0, G=1, J=1, R=1
    def ideal_fn(qr, u, v, o):
        return float(u if qr == "U" else v)

    uv_ideal = make_unit(ideal_fn, "UV")
    vu_ideal = make_unit(ideal_fn, "VU")
    m_ideal_uv = compute_unit_metrics(uv_ideal, "UV")
    m_ideal_vu = compute_unit_metrics(vu_ideal, "VU")
    assert m_ideal_uv["S"] == 1.0 and abs(m_ideal_uv["T"] - 1.0) < 1e-12 and abs(m_ideal_uv["D"]) < 1e-12
    assert abs(m_ideal_uv["G"] - 1.0) < 1e-12 and abs(m_ideal_uv["R"] - 1.0) < 1e-12
    # Swapping display order & scoring by identity preserves ideal S=1!
    assert m_ideal_vu["S"] == 1.0 and abs(m_ideal_vu["T"] - 1.0) < 1e-12 and abs(m_ideal_vu["D"]) < 1e-12

    # 5. Adding +7 or multiplying *3 per group leaves S and R strictly invariant!
    rng = np.random.default_rng(777)
    base_rand = {(qr, u, v): float(rng.normal()) for qr in ("U", "V") for u in (0, 1) for v in (0, 1)}
    m_r0 = compute_unit_metrics(base_rand, "UV")
    m_r_shift = compute_unit_metrics({k: v + 7.0 for k, v in base_rand.items()}, "UV")
    m_r_scale = compute_unit_metrics({k: v * 3.0 for k, v in base_rand.items()}, "UV")
    assert m_r0["S"] == m_r_shift["S"] == m_r_scale["S"]
    assert abs(m_r0["G"] - m_r_shift["G"]) < 1e-12
    assert abs(m_r_scale["G"] - 3.0 * m_r0["G"]) < 1e-12
    assert abs(m_r0["R"] - m_r_shift["R"]) < 1e-12
    assert abs(m_r0["R"] - m_r_scale["R"]) < 1e-12

    # 6. Exact AUROC fast matches O(N^2) pairwise reference including ties
    y_test = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    s_test = np.array([1.0, 2.0, 2.0, 3.0, 2.0, 1.0, -1.0, 3.0])
    pos = s_test[y_test == 1]
    neg = s_test[y_test == 0]
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    ref_auc = wins / (len(pos) * len(neg))
    assert abs(compute_auroc_fast_f64(y_test, s_test) - ref_auc) < 1e-12

    # 7. Missing key / out-of-bounds / NaN must raise AssertionError
    bad_missing = dict(uv_ideal)
    del bad_missing[("U", 1, 0)]
    raised_missing = False
    try:
        compute_unit_metrics(bad_missing, "UV")
    except AssertionError:
        raised_missing = True
    assert raised_missing, "Missing item did not raise AssertionError!"

    bad_extra = dict(uv_ideal)
    bad_extra[("W", 0, 0)] = 0.0
    raised_extra = False
    try:
        compute_unit_metrics(bad_extra, "UV")
    except AssertionError:
        raised_extra = True
    assert raised_extra, "Extra/out-of-bounds key did not raise AssertionError!"

    bad_order = False
    try:
        compute_unit_metrics(uv_ideal, "XY")
    except AssertionError:
        bad_order = True
    assert bad_order, "Invalid display_order did not raise AssertionError!"

    bad_nan = dict(uv_ideal)
    bad_nan[("V", 0, 1)] = float("nan")
    raised_nan = False
    try:
        compute_unit_metrics(bad_nan, "UV")
    except AssertionError:
        raised_nan = True
    assert raised_nan, "NaN score did not raise AssertionError!"

    print("ALL 7 synthetic-score unit tests PASSED!")


# =============================================================================
# Offline Positive-Slope Affine Control on Study 11 Calib (Section 4)
# =============================================================================
def fit_offline_affine_control() -> Dict[str, Any]:
    """Fit Balanced ≈ a * Base + b (a > 0) strictly on Study 11's 64 calib pairs."""
    rows_by_var: Dict[str, Dict[str, float]] = {"Base": {}, "Balanced": {}}
    with STUDY11_CALIB_PATH.open("r", encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            v = r["variant"]
            if v in rows_by_var:
                s_recomp = float(r["logit_1"]) - float(r["logit_0"])
                rows_by_var[v][r["item_id"]] = s_recomp

    common_ids = sorted(set(rows_by_var["Base"].keys()) & set(rows_by_var["Balanced"].keys()))
    assert len(common_ids) == 64, f"Expected 64 calib pairs, got {len(common_ids)}"
    x = np.array([rows_by_var["Base"][k] for k in common_ids], dtype=np.float64)
    y = np.array([rows_by_var["Balanced"][k] for k in common_ids], dtype=np.float64)

    xm, ym = float(x.mean()), float(y.mean())
    var_x = float(np.mean((x - xm) ** 2))
    cov_xy = float(np.mean((x - xm) * (y - ym)))
    a = cov_xy / var_x
    b = ym - a * xm
    fit_valid = bool(a > 0.0 and math.isfinite(a) and math.isfinite(b))
    pred = a * x + b
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - ym) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    corr = float(np.corrcoef(x, y)[0, 1])

    return {
        "source": str(STUDY11_CALIB_PATH.relative_to(ROOT)),
        "n_calib_pairs": len(common_ids),
        "slope_a": a,
        "intercept_b": b,
        "fit_valid_positive_slope": fit_valid,
        "calib_r2": r2,
        "calib_pearson_r": corr,
        "calib_base_mean": xm,
        "calib_balanced_mean": ym,
    }


# =============================================================================
# Formal Data Loading, Cross-Variant Integrity & Scoring
# =============================================================================
def load_and_validate_template_records(
    jsonl_path: Path,
    template: str,
    expected_groups: List[str],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load 6,144 records for one template and assert uniqueness & cross-variant token identity.

    Returns nested dict: `data[variant][group_id]` containing:
      - `uv_scores`, `vu_scores` (FP64 recomputed from logit_1 - logit_0)
      - `items` (list of 16 validated record dicts)
    """
    rows: List[Dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    assert len(rows) == len(expected_groups) * 16 * len(VARIANTS), (
        f"{template}: expected {len(expected_groups)*16*len(VARIANTS)} rows, got {len(rows)}"
    )

    seen_unique = set()
    prompt_sig_by_item: Dict[str, Tuple[str, str, int, int]] = {}
    grouped: Dict[str, Dict[str, Dict[str, Any]]] = {
        v: {
            g: {"uv_scores": {}, "vu_scores": {}, "items": []}
            for g in expected_groups
        }
        for v in VARIANTS
    }

    for r in rows:
        assert r["template"] == template
        v = r["variant"]
        g = r["group_id"]
        order = r["display_order"]
        qr = r["query_role"]
        ub = int(r["u_bin"])
        vb = int(r["v_bin"])
        assert v in VARIANTS and g in grouped[v]

        ukey = (template, g, order, ub, vb, qr, v)
        assert ukey not in seen_unique, f"Duplicate record condition: {ukey}"
        seen_unique.add(ukey)

        # Recompute gold label strictly from identity
        gold_recomp = ub if qr == "U" else vb
        assert int(r["label"]) == gold_recomp, f"Label mismatch in {r['item_id']}"

        # Assert token-identical prompt across all 3 variants
        item_key = r["item_id"]
        sig = (r["prompt"], r["prompt_token_ids_sha256"], int(r["n_prompt_tokens"]), int(r["trigger_pos"]))
        if item_key in prompt_sig_by_item:
            assert prompt_sig_by_item[item_key] == sig, f"Cross-variant prompt/token mismatch on {item_key}!"
        else:
            prompt_sig_by_item[item_key] = sig

        # Recompute FP64 score strictly from saved logit_0, logit_1
        s_recomp = float(np.float64(r["logit_1"]) - np.float64(r["logit_0"]))
        if "score_s" in r:
            assert abs(s_recomp - float(r["score_s"])) < 1e-6, f"Saved score_s mismatch on {item_key}"
        r = dict(r)
        r["score_s_f64"] = s_recomp

        bucket = grouped[v][g]
        if order == "UV":
            bucket["uv_scores"][(qr, ub, vb)] = s_recomp
        else:
            bucket["vu_scores"][(qr, ub, vb)] = s_recomp
        bucket["items"].append(r)

    # Assert exact completeness (16 items per group per variant)
    for v in VARIANTS:
        for g in expected_groups:
            assert len(grouped[v][g]["items"]) == 16
            assert len(grouped[v][g]["uv_scores"]) == 8
            assert len(grouped[v][g]["vu_scores"]) == 8

    return grouped


def summarize_variant_template(
    grouped_v: Dict[str, Dict[str, Any]],
    group_ids: List[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute group-level rows, point estimates, and raw arrays for bootstrapping."""
    group_rows: List[Dict[str, Any]] = []
    # Keep per-group item arrays (shape [128, 16]) for fast exact paired bootstrap of AUROC
    all_labels = np.empty((len(group_ids), 16), dtype=np.int64)
    all_scores = np.empty((len(group_ids), 16), dtype=np.float64)
    all_is_conf = np.empty((len(group_ids), 16), dtype=np.bool_)

    # Unit-level R values (shape [128, 2]) for jointly-valid unit bootstrap
    unit_R = np.empty((len(group_ids), 2), dtype=np.float64)

    # Readout diagnostics across all 2,048 items
    n_items = 0
    exact_digit_top1 = 0
    non_digit_top1 = 0
    newline_top1 = 0
    prob01_sums = []
    zero_ties = 0
    all_s_flat = []
    all_y_flat = []
    conf_s_flat = []
    conf_y_flat = []
    cons_s_flat = []
    cons_y_flat = []

    for gi, g in enumerate(group_ids):
        b = grouped_v[g]
        gm = compute_group_metrics(b["uv_scores"], b["vu_scores"])
        gm["group_id"] = g
        # Attach U, V from first item
        it0 = b["items"][0]
        gm["U"] = it0["U"]
        gm["V"] = it0["V"]
        group_rows.append(gm)

        unit_R[gi, 0] = gm["uv"]["R"]
        unit_R[gi, 1] = gm["vu"]["R"]

        items_sorted = sorted(b["items"], key=lambda x: x["local_idx"])
        for j, it in enumerate(items_sorted):
            sc = it["score_s_f64"]
            y = int(it["label"])
            isc = bool(it["is_conflict"])
            all_labels[gi, j] = y
            all_scores[gi, j] = sc
            all_is_conf[gi, j] = isc

            n_items += 1
            all_s_flat.append(sc)
            all_y_flat.append(y)
            if isc:
                conf_s_flat.append(sc)
                conf_y_flat.append(y)
            else:
                cons_s_flat.append(sc)
                cons_y_flat.append(y)

            if sc == 0.0:
                zero_ties += 1
            if "vocab_top1_id" in it:
                tid = int(it["vocab_top1_id"])
                gold_tid = ID1 if y == 1 else ID0
                if tid == gold_tid:
                    exact_digit_top1 += 1
                if tid not in (ID0, ID1):
                    non_digit_top1 += 1
                if tid == NEWLINE_ID:
                    newline_top1 += 1
                prob01_sums.append(float(it["prob_01_sum"]))

    # Group-mean metrics
    scalar_group_metrics = [
        "S", "S_tie05_prod", "S_both_orders", "min_m", "G", "same_dir_rank_rate",
        "T", "D", "J", "T_pos1", "T_pos2", "D_from_pos1", "D_from_pos2",
        "pos1_rank_ok", "pos2_rank_ok",
        "quad_both_ok", "quad_only_pos1_ok", "quad_only_pos2_ok", "quad_both_fail",
        "conflict_acc0_pos1", "conflict_acc0_pos2", "conflict_acc0_all", "conflict_all4_acc0",
        "consistent_acc0", "consistent_mean_s", "consistent_pred1_rate",
        "abs_D_flip_mean", "distractor_pred_flip_rate",
        "order_swap_flip_conflict", "order_swap_flip_consistent", "order_swap_flip_all",
    ]
    summary: Dict[str, Any] = {}
    group_arrays: Dict[str, np.ndarray] = {}
    for k in scalar_group_metrics:
        arr = np.array([r[k] for r in group_rows], dtype=np.float64)
        group_arrays[k] = arr
        summary[k] = float(arr.mean())

    # Order-stratified UV vs VU breakdowns
    for order_tag in ("uv", "vu"):
        for mk in ("S", "G", "T", "D", "J", "pos1_rank_ok", "pos2_rank_ok"):
            arr = np.array([r[order_tag][mk] for r in group_rows], dtype=np.float64)
            key = f"{mk}_{order_tag.upper()}"
            group_arrays[key] = arr
            summary[key] = float(arr.mean())

    # Tie counts across all 256 units (512 single-direction margins)
    summary["n_units"] = len(group_ids) * 2
    summary["n_groups"] = len(group_ids)
    summary["n_items"] = n_items
    summary["tie_mU_count"] = int(sum(r["tie_mU"] for r in group_rows))
    summary["tie_mV_count"] = int(sum(r["tie_mV"] for r in group_rows))
    summary["tie_gU_count"] = int(sum(r["tie_gU"] for r in group_rows))
    summary["tie_gV_count"] = int(sum(r["tie_gV"] for r in group_rows))
    summary["zero_score_tie_count"] = int(zero_ties)

    # Unit-level R stats
    valid_R = unit_R[~np.isnan(unit_R)]
    summary["R_mean_valid_units"] = float(valid_R.mean()) if len(valid_R) > 0 else float("nan")
    summary["R_valid_unit_count"] = int(len(valid_R))
    summary["R_missing_unit_count"] = int(np.isnan(unit_R).sum())

    # Global AUROC & threshold-0 stats
    all_s_arr = np.array(all_s_flat, dtype=np.float64)
    all_y_arr = np.array(all_y_flat, dtype=np.int64)
    conf_s_arr = np.array(conf_s_flat, dtype=np.float64)
    conf_y_arr = np.array(conf_y_flat, dtype=np.int64)
    cons_s_arr = np.array(cons_s_flat, dtype=np.float64)
    cons_y_arr = np.array(cons_y_flat, dtype=np.int64)

    summary["auroc_all"] = compute_auroc_fast_f64(all_y_arr, all_s_arr)
    summary["auroc_consistent"] = compute_auroc_fast_f64(cons_y_arr, cons_s_arr)
    summary["auroc_conflict"] = compute_auroc_fast_f64(conf_y_arr, conf_s_arr)

    summary["all_mean_s"] = float(all_s_arr.mean())
    summary["all_pred1_rate"] = float((all_s_arr > 0.0).mean())
    summary["all_acc0"] = float(((all_s_arr > 0.0).astype(np.int64) == all_y_arr).mean())
    summary["conflict_mean_s"] = float(conf_s_arr.mean())
    summary["conflict_pred1_rate"] = float((conf_s_arr > 0.0).mean())

    # Readout diagnostics (present for real model variants, absent for affine synthetic control)
    if prob01_sums:
        summary["vocab_top1_exact_acc"] = exact_digit_top1 / n_items
        summary["non_digit_top1_rate"] = non_digit_top1 / n_items
        summary["newline_top1_rate"] = newline_top1 / n_items
        summary["mean_prob_01_sum"] = float(np.mean(prob01_sums))
    else:
        summary["vocab_top1_exact_acc"] = float("nan")
        summary["non_digit_top1_rate"] = float("nan")
        summary["newline_top1_rate"] = float("nan")
        summary["mean_prob_01_sum"] = float("nan")

    arrays_bundle = {
        "group_arrays": group_arrays,
        "unit_R": unit_R,
        "all_labels": all_labels,
        "all_scores": all_scores,
        "all_is_conf": all_is_conf,
    }
    return group_rows, summary, arrays_bundle


def build_affine_grouped(
    base_grouped: Dict[str, Dict[str, Any]],
    a: float,
    b: float,
) -> Dict[str, Dict[str, Any]]:
    """Apply frozen offline affine transform s' = a * s + b to Base scores."""
    out: Dict[str, Dict[str, Any]] = {}
    for g, bucket in base_grouped.items():
        uv_new = {k: a * v + b for k, v in bucket["uv_scores"].items()}
        vu_new = {k: a * v + b for k, v in bucket["vu_scores"].items()}
        items_new = []
        for it in bucket["items"]:
            nit = {k: v for k, v in it.items() if k not in ("vocab_top1_id", "prob_0", "prob_1", "prob_01_sum")}
            nit["score_s_f64"] = a * it["score_s_f64"] + b
            nit["variant"] = "AffineControl"
            items_new.append(nit)
        out[g] = {"uv_scores": uv_new, "vu_scores": vu_new, "items": items_new}
    return out


def compute_paired_bootstrap(
    bundle_a: Dict[str, Any],
    bundle_b: Dict[str, Any],
    boot_idx: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """5,000-trial pair-paired bootstrap for `bundle_b - bundle_a` using shared `boot_idx [5000, 128]`."""
    out: Dict[str, Dict[str, float]] = {}

    # 1. All group-mean scalar metrics (instant vectorized bootstrap)
    for k in bundle_a["group_arrays"].keys():
        diff_g = bundle_b["group_arrays"][k] - bundle_a["group_arrays"][k]
        pt = float(diff_g.mean())
        boots = diff_g[boot_idx].mean(axis=1)
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        out[k] = {"diff": pt, "ci_lo": lo, "ci_hi": hi}

    # 2. Scale-invariant R on jointly valid units (both variants non-NaN)
    ra = bundle_a["unit_R"]  # [128, 2]
    rb = bundle_b["unit_R"]
    joint_valid = (~np.isnan(ra)) & (~np.isnan(rb))
    n_joint = int(joint_valid.sum())
    if n_joint > 0:
        pt_r = float((rb[joint_valid] - ra[joint_valid]).mean())
        # Group-level sum of diffs and count of valid units (0, 1, or 2)
        g_diff_sum = np.where(joint_valid, rb - ra, 0.0).sum(axis=1)
        g_cnt = joint_valid.sum(axis=1).astype(np.float64)
        b_num = g_diff_sum[boot_idx].sum(axis=1)
        b_den = g_cnt[boot_idx].sum(axis=1)
        valid_b = b_den > 0
        b_vals = b_num[valid_b] / b_den[valid_b]
        lo, hi = float(np.percentile(b_vals, 2.5)), float(np.percentile(b_vals, 97.5))
    else:
        pt_r, lo, hi = float("nan"), float("nan"), float("nan")
    out["R_joint_valid"] = {"diff": pt_r, "ci_lo": lo, "ci_hi": hi, "n_joint_valid_units": n_joint}

    # 3. Exact paired bootstrap for AUROC (all, consistent, conflict)
    # Since within each group the 16 items have fixed mask for consistent vs conflict, pre-slice per group
    y_all = bundle_a["all_labels"]       # [128, 16]
    is_conf = bundle_a["all_is_conf"]    # [128, 16]
    sa_all = bundle_a["all_scores"]
    sb_all = bundle_b["all_scores"]

    # Build slices: all (16), consistent (8), conflict (8)
    cons_mask = ~is_conf[0]
    conf_mask = is_conf[0]
    assert np.all(is_conf == is_conf[0:1, :]), "Expected consistent local_idx ordering across groups"

    for name, sl in [
        ("auroc_all", slice(None)),
        ("auroc_consistent", cons_mask),
        ("auroc_conflict", conf_mask),
    ]:
        ya = y_all[:, sl]
        sa = sa_all[:, sl]
        sb = sb_all[:, sl]
        pt = compute_auroc_fast_f64(ya.ravel(), sb.ravel()) - compute_auroc_fast_f64(ya.ravel(), sa.ravel())
        diffs = np.empty(len(boot_idx), dtype=np.float64)
        for bi in range(len(boot_idx)):
            ids = boot_idx[bi]
            yb = ya[ids].ravel()
            diffs[bi] = compute_auroc_fast_f64(yb, sb[ids].ravel()) - compute_auroc_fast_f64(yb, sa[ids].ravel())
        lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
        out[name] = {"diff": float(pt), "ci_lo": lo, "ci_hi": hi}

    return out


def classify_preregistered_verdict(results: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate the EXACT Section 5 pre-registered decision table using unrounded values."""
    d_t1 = results["T1"]["diff_Balanced_vs_Base"]
    d_t2 = results["T2"]["diff_Balanced_vs_Base"]

    dS_t1 = d_t1["S"]["diff"]
    dS_t1_lo, dS_t1_hi = d_t1["S"]["ci_lo"], d_t1["S"]["ci_hi"]
    dS_t2 = d_t2["S"]["diff"]
    dS_t2_lo, dS_t2_hi = d_t2["S"]["ci_lo"], d_t2["S"]["ci_hi"]

    dG_t1 = d_t1["G"]["diff"]
    dG_t1_lo, dG_t1_hi = d_t1["G"]["ci_lo"], d_t1["G"]["ci_hi"]
    d_cons_auc_t1 = d_t1["auroc_consistent"]["diff"]
    d_cons_auc_t1_lo = d_t1["auroc_consistent"]["ci_lo"]
    d_same_rank_t1 = d_t1["same_dir_rank_rate"]["diff"]
    d_same_rank_t1_lo = d_t1["same_dir_rank_rate"]["ci_lo"]

    d_pos1_t1 = d_t1["pos1_rank_ok"]["diff"]
    d_pos2_t1 = d_t1["pos2_rank_ok"]["diff"]
    dT_t1 = d_t1["T"]["diff"]
    dD_t1 = d_t1["D"]["diff"]

    # Check each pre-registered criterion strictly
    selectivity_met_t1 = (dS_t1 >= 0.05) and (dS_t1_lo > 0.0)
    selectivity_met_t2 = (dS_t2 >= 0.05) and (dS_t2_lo > 0.0)
    selectivity_null_within_5pp = (dS_t1_lo >= -0.05) and (dS_t1_hi <= 0.05)
    selectivity_degraded = (dS_t1 <= -0.05) and (dS_t1_hi < 0.0)

    pos_tradeoff_t1 = (d_pos1_t1 < -0.05) or (d_pos2_t1 < -0.05)

    g_positive = dG_t1_lo > 0.0
    cons_ranking_improved = (d_cons_auc_t1_lo > 0.0) or (d_same_rank_t1_lo > 0.0)
    amplification_with_ranking = g_positive and cons_ranking_improved
    amplification_scale_only = g_positive and (not cons_ranking_improved)

    # Determine primary verdict code & faithful Chinese statement per Section 5 table
    notes = []
    if selectivity_met_t1 and amplification_with_ranking:
        code = "BOTH_SELECTIVITY_AND_AMPLIFICATION"
        if dT_t1 > 0 and dD_t1 < 0:
            driver = "目标增强且干扰减弱共同驱动"
        elif dT_t1 > 0 and dD_t1 >= 0:
            driver = "目标与干扰同向上升，但目标增幅大于干扰增幅驱动"
        else:
            driver = "主要由干扰减弱驱动"
        verdict_cn = f"选择性排序增强与同向证据信号放大并存（{driver}）。"
    elif selectivity_met_t1:
        code = "SELECTIVITY_PRELIMINARY"
        verdict_cn = "T1 上有任务内选择性排序增强的初步证据（ΔS ≥ +5pp 且 95% CI 下界 > 0）。"
    elif amplification_with_ranking and selectivity_null_within_5pp:
        code = "AMPLIFICATION_PRIMARY_NO_PRACTICAL_SELECTIVITY"
        verdict_cn = "支持以同向证据信号放大为主、未观察到具有实用幅度（±5pp）的额外选择性收益（仅限该补丁与任务）。"
    elif amplification_with_ranking and selectivity_degraded:
        code = "AMPLIFICATION_WITH_SELECTIVITY_DEGRADATION"
        verdict_cn = "确认同向证据信号增强，但 T1 选择性主指标 S 出现负向退化。"
    elif amplification_with_ranking:
        code = "AMPLIFICATION_CONFIRMED_SELECTIVITY_INCONCLUSIVE"
        verdict_cn = "确认同向证据信号增强，但选择性主指标 ΔS 未定（区间跨零或未达 5pp 实用门槛，不得写成“只会放大”）。"
    elif amplification_scale_only:
        code = "MARGIN_SCALE_ONLY_NO_RANKING_GAIN"
        verdict_cn = "仅观察到分差幅度 G 放大，同向证据排序未见显著改善，不能称辨别改善。"
    elif selectivity_degraded:
        code = "SELECTIVITY_DEGRADED"
        verdict_cn = "T1 选择性主指标 S 出现负向退化，且未确认同向证据放大。"
    else:
        code = "BELOW_THRESHOLD_OR_INSUFFICIENT_EVIDENCE"
        verdict_cn = "低于预设门槛或证据不足，未确认实用幅度的选择性增强或同向排序改善。"

    if selectivity_met_t1 and pos_tradeoff_t1:
        notes.append(
            f"位置取舍警告：T1 上位置1排序变化 {d_pos1_t1:+.4f}，位置2排序变化 {d_pos2_t1:+.4f}，至少一侧下降超过 5pp。"
        )
    if selectivity_met_t1 and (not selectivity_met_t2):
        notes.append(
            f"句式范围限制：选择性门槛仅在 T1 成立，T2 上 ΔS = {dS_t2:+.4f} [{dS_t2_lo:+.4f}, {dS_t2_hi:+.4f}]。"
        )
    if (not selectivity_met_t1) and pos_tradeoff_t1:
        notes.append(
            f"位置非对称变化：T1 位置1排序变化 {d_pos1_t1:+.4f}，位置2排序变化 {d_pos2_t1:+.4f}。"
        )

    return {
        "code": code,
        "verdict_cn": verdict_cn,
        "notes": notes,
        "flags": {
            "selectivity_met_t1": selectivity_met_t1,
            "selectivity_met_t2": selectivity_met_t2,
            "selectivity_null_within_5pp": selectivity_null_within_5pp,
            "selectivity_degraded": selectivity_degraded,
            "pos_tradeoff_t1": pos_tradeoff_t1,
            "g_positive_t1": g_positive,
            "cons_ranking_improved_t1": cons_ranking_improved,
            "amplification_with_ranking_t1": amplification_with_ranking,
            "amplification_scale_only_t1": amplification_scale_only,
        },
        "key_numbers_unrounded": {
            "T1_dS": dS_t1,
            "T1_dS_ci": [dS_t1_lo, dS_t1_hi],
            "T2_dS": dS_t2,
            "T2_dS_ci": [dS_t2_lo, dS_t2_hi],
            "T1_dG": dG_t1,
            "T1_dG_ci": [dG_t1_lo, dG_t1_hi],
            "T1_dConsAUROC": d_cons_auc_t1,
            "T1_dConsAUROC_ci": [d_cons_auc_t1_lo, d_t1["auroc_consistent"]["ci_hi"]],
            "T1_dSameDirRank": d_same_rank_t1,
            "T1_dSameDirRank_ci": [d_same_rank_t1_lo, d_t1["same_dir_rank_rate"]["ci_hi"]],
            "T1_dT": dT_t1,
            "T1_dD": dD_t1,
            "T1_dPos1Rank": d_pos1_t1,
            "T1_dPos2Rank": d_pos2_t1,
        },
    }


def save_group_csv(
    path: Path,
    group_rows_by_var: Dict[str, List[Dict[str, Any]]],
    group_ids: List[str],
) -> None:
    cols = [
        "group_id", "U", "V", "variant",
        "S", "S_tie05_prod", "S_both_orders", "min_m", "G", "same_dir_rank_rate",
        "T", "D", "J", "T_pos1", "T_pos2", "D_from_pos1", "D_from_pos2",
        "pos1_rank_ok", "pos2_rank_ok",
        "quad_both_ok", "quad_only_pos1_ok", "quad_only_pos2_ok", "quad_both_fail",
        "conflict_acc0_pos1", "conflict_acc0_pos2", "conflict_acc0_all", "conflict_all4_acc0",
        "consistent_acc0", "consistent_mean_s", "consistent_pred1_rate",
        "abs_D_flip_mean", "distractor_pred_flip_rate",
        "order_swap_flip_conflict", "order_swap_flip_consistent", "order_swap_flip_all",
        "R_UV", "R_VU", "S_UV", "S_VU", "G_UV", "G_VU", "T_UV", "T_VU", "D_UV", "D_VU",
    ]
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for v in VARIANTS:
            for r in group_rows_by_var[v]:
                row = {k: r.get(k, "") for k in cols}
                row["variant"] = v
                row["R_UV"] = r["uv"]["R"]
                row["R_VU"] = r["vu"]["R"]
                row["S_UV"] = r["uv"]["S"]
                row["S_VU"] = r["vu"]["S"]
                row["G_UV"] = r["uv"]["G"]
                row["G_VU"] = r["vu"]["G"]
                row["T_UV"] = r["uv"]["T"]
                row["T_VU"] = r["vu"]["T"]
                row["D_UV"] = r["uv"]["D"]
                row["D_VU"] = r["vu"]["D"]
                w.writerow(row)


def save_summary_csv(path: Path, results: Dict[str, Any]) -> None:
    metrics_order = [
        "S", "S_tie05_prod", "S_both_orders", "min_m",
        "G", "same_dir_rank_rate", "auroc_consistent", "auroc_conflict", "auroc_all",
        "T", "D", "J", "R_mean_valid_units",
        "T_pos1", "T_pos2", "D_from_pos1", "D_from_pos2",
        "pos1_rank_ok", "pos2_rank_ok",
        "quad_both_ok", "quad_only_pos1_ok", "quad_only_pos2_ok", "quad_both_fail",
        "conflict_acc0_pos1", "conflict_acc0_pos2", "conflict_acc0_all", "conflict_all4_acc0",
        "consistent_acc0", "consistent_mean_s", "consistent_pred1_rate",
        "all_mean_s", "all_pred1_rate", "all_acc0",
        "abs_D_flip_mean", "distractor_pred_flip_rate",
        "order_swap_flip_conflict", "order_swap_flip_consistent", "order_swap_flip_all",
        "S_UV", "S_VU", "G_UV", "G_VU", "T_UV", "T_VU", "D_UV", "D_VU",
        "vocab_top1_exact_acc", "non_digit_top1_rate", "newline_top1_rate", "mean_prob_01_sum",
    ]
    cols = [
        "template", "metric", "Base", "Bias", "Balanced", "AffineControl",
        "Balanced_minus_Base", "CI_lo_95", "CI_hi_95",
        "Bias_minus_Base", "Bias_CI_lo_95", "Bias_CI_hi_95",
    ]
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for tmpl in TEMPLATES:
            t_res = results[tmpl]
            for m in metrics_order:
                diff_key = "R_joint_valid" if m == "R_mean_valid_units" else m
                d_bal = t_res["diff_Balanced_vs_Base"].get(diff_key, {})
                d_bia = t_res["diff_Bias_vs_Base"].get(diff_key, {})
                w.writerow({
                    "template": tmpl,
                    "metric": m,
                    "Base": t_res["variants"]["Base"].get(m, ""),
                    "Bias": t_res["variants"]["Bias"].get(m, ""),
                    "Balanced": t_res["variants"]["Balanced"].get(m, ""),
                    "AffineControl": t_res["variants"]["AffineControl"].get(m, ""),
                    "Balanced_minus_Base": d_bal.get("diff", ""),
                    "CI_lo_95": d_bal.get("ci_lo", ""),
                    "CI_hi_95": d_bal.get("ci_hi", ""),
                    "Bias_minus_Base": d_bia.get("diff", ""),
                    "Bias_CI_lo_95": d_bia.get("ci_lo", ""),
                    "Bias_CI_hi_95": d_bia.get("ci_hi", ""),
                })


# =============================================================================
# Plotting (2 Required Figures)
# =============================================================================
def generate_plots(results: Dict[str, Any], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Configure font cleanly for Windows (Microsoft YaHei fallback to DejaVu Sans)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # --- Plot 1: T / D / J / G Comparison (td_comparison.png) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    metrics_p1 = [("T", "Target T\n(目标效应)"), ("D", "Distractor D\n(干扰效应)"),
                  ("J", "Selectivity J=T-D\n(目标优势)"), ("G", "Signal G=T+D\n(同向放大)")]
    colors = {"Base": "#64748b", "Bias": "#f59e0b", "Balanced": "#2563eb"}
    x = np.arange(len(metrics_p1))
    width = 0.25

    for ax, tmpl in zip(axes, TEMPLATES):
        t_res = results[tmpl]
        for vi, v in enumerate(VARIANTS):
            vals = [t_res["variants"][v][k] for k, _ in metrics_p1]
            # Approximate SE via group std / sqrt(128) for visual reference
            bars = ax.bar(x + (vi - 1) * width, vals, width, label=v, color=colors[v], alpha=0.9, edgecolor="white")
            for bar, val in zip(bars, vals):
                va = "bottom" if val >= 0 else "top"
                offset = 0.03 if val >= 0 else -0.03
                ax.text(bar.get_x() + bar.get_width() / 2, val + offset, f"{val:+.2f}",
                        ha="center", va=va, fontsize=8, fontweight="bold" if v == "Balanced" else "normal")
        ax.axhline(0.0, color="#334155", linewidth=0.9, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metrics_p1], fontsize=9.5)
        subtitle = "主检验模板" if tmpl == "T1" else "已知第二句式复核"
        ax.set_title(f"{tmpl}（{subtitle}，N=128 名字对）", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("平均分差效应（logit 差 Δs，FP64）", fontsize=10)
    axes[1].legend(title="模型版本", loc="upper right", frameon=True)
    fig.suptitle("实验 12｜目标效应 T vs 干扰效应 D 与同向放大 G 拆解（G = T + D，J = T - D）", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "td_comparison.png", dpi=180)
    plt.close(fig)

    # --- Plot 2: S & Position Breakdown + 4-Quadrant Conflict Composition (s_by_position.png) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2))
    # Top row: S, Pos1 rank ok, Pos2 rank ok, S_both_orders
    top_metrics = [
        ("S", "主指标 S\n(双方向皆对)"),
        ("pos1_rank_ok", "问第一条\n排序正确"),
        ("pos2_rank_ok", "问第二条\n排序正确"),
        ("S_both_orders", "两种顺序\n同时通过 S"),
    ]
    xt = np.arange(len(top_metrics))
    for col, tmpl in enumerate(TEMPLATES):
        ax = axes[0, col]
        t_res = results[tmpl]
        for vi, v in enumerate(VARIANTS):
            vals = [t_res["variants"][v][k] * 100.0 for k, _ in top_metrics]
            bars = ax.bar(xt + (vi - 1) * width, vals, width, label=v, color=colors[v], alpha=0.9, edgecolor="white")
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%",
                        ha="center", va="bottom", fontsize=8, fontweight="bold" if v == "Balanced" else "normal")
        ax.set_ylim(0, 108)
        ax.set_xticks(xt)
        ax.set_xticklabels([lbl for _, lbl in top_metrics], fontsize=9)
        ax.set_title(f"{tmpl}｜选择性 S 与分位置排序正确率", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        if col == 0:
            ax.set_ylabel("比例 (%)", fontsize=10)
        if col == 1:
            ax.legend(title="模型版本", loc="upper right", frameon=True)

    # Bottom row: Stacked 4-way conflict quadrant composition
    quad_keys = [
        ("quad_both_ok", "两边皆对 (=S)", "#16a34a"),
        ("quad_only_pos1_ok", "仅问第一条对", "#3b82f6"),
        ("quad_only_pos2_ok", "仅问第二条对", "#f59e0b"),
        ("quad_both_fail", "两边皆错", "#dc2626"),
    ]
    xb = np.arange(len(VARIANTS))
    for col, tmpl in enumerate(TEMPLATES):
        ax = axes[1, col]
        t_res = results[tmpl]
        bottom = np.zeros(len(VARIANTS))
        for qk, qlbl, qcol in quad_keys:
            vals = np.array([t_res["variants"][v][qk] * 100.0 for v in VARIANTS])
            ax.bar(xb, vals, 0.52, bottom=bottom, label=qlbl, color=qcol, alpha=0.88, edgecolor="white")
            for xi, (b0, val) in enumerate(zip(bottom, vals)):
                if val >= 6.0:
                    ax.text(xi, b0 + val / 2.0, f"{val:.1f}%", ha="center", va="center",
                            color="white", fontsize=8.5, fontweight="bold")
            bottom += vals
        ax.set_ylim(0, 105)
        ax.set_xticks(xb)
        ax.set_xticklabels(VARIANTS, fontsize=10)
        ax.set_title(f"{tmpl}｜冲突四题单元四象限构成（256 单元）", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        if col == 0:
            ax.set_ylabel("占全部冲突单元比例 (%)", fontsize=10)
        if col == 1:
            ax.legend(title="象限类别", loc="upper right", frameon=True, fontsize=8.5)

    fig.suptitle("实验 12｜选择性主指标 S、分位置表现与冲突四象限拆解", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "s_by_position.png", dpi=180)
    plt.close(fig)


# =============================================================================
# Example Finder (1 Improved & 1 Failed Complete Cross-Quad on T1)
# =============================================================================
def find_cross_quad_examples(
    grouped_t1: Dict[str, Dict[str, Dict[str, Any]]],
    group_ids: List[str],
) -> Dict[str, Optional[Dict[str, Any]]]:
    """Pick 1 cleanest improved unit (Base S=0 -> Balanced S=1, largest min_m gain) and
    1 cleanest failed unit (Balanced S=0, preferring Base S=1->0 regression or largest |min_m| failure)."""
    improved_cands = []
    failed_regress = []
    failed_persist = []

    for g in group_ids:
        for order in ("UV", "VU"):
            sk_key = "uv_scores" if order == "UV" else "vu_scores"
            m_base = compute_unit_metrics(grouped_t1["Base"][g][sk_key], order)
            m_bias = compute_unit_metrics(grouped_t1["Bias"][g][sk_key], order)
            m_bal = compute_unit_metrics(grouped_t1["Balanced"][g][sk_key], order)
            it0 = grouped_t1["Base"][g]["items"][0]
            U, V = it0["U"], it0["V"]
            A, B = (U, V) if order == "UV" else (V, U)

            entry = {
                "group_id": g,
                "display_order": order,
                "U": U,
                "V": V,
                "A": A,
                "B": B,
                "scores": {
                    v: {
                        f"{qr}_{ub}{vb}": grouped_t1[v][g][sk_key][(qr, ub, vb)]
                        for qr in ("U", "V") for ub in (0, 1) for vb in (0, 1)
                    }
                    for v in VARIANTS
                },
                "metrics": {"Base": m_base, "Bias": m_bias, "Balanced": m_bal},
            }
            if m_base["S"] == 0.0 and m_bal["S"] == 1.0:
                improved_cands.append((m_bal["min_m"] - m_base["min_m"], entry))
            if m_bal["S"] == 0.0:
                if m_base["S"] == 1.0:
                    failed_regress.append((m_base["min_m"] - m_bal["min_m"], entry))
                else:
                    failed_persist.append((abs(m_bal["min_m"]), entry))

    improved_cands.sort(key=lambda x: x[0], reverse=True)
    failed_regress.sort(key=lambda x: x[0], reverse=True)
    failed_persist.sort(key=lambda x: x[0], reverse=True)

    best_improved = improved_cands[0][1] if improved_cands else None
    best_failed = failed_regress[0][1] if failed_regress else (failed_persist[0][1] if failed_persist else None)
    return {
        "improved": best_improved,
        "failed": best_failed,
        "n_improved_units": len(improved_cands),
        "n_regressed_units": len(failed_regress),
        "n_total_failed_balanced_units": len(failed_regress) + len(failed_persist),
    }


# =============================================================================
# Chinese Report Writer (`results/12_ple_selectivity/report.md`)
# =============================================================================
def fmt_pct(x: float) -> str:
    return f"{x * 100.0:.2f}%"


def fmt_pp(d: Dict[str, float]) -> str:
    return f"{d['diff'] * 100.0:+.2f}pp [{d['ci_lo'] * 100.0:+.2f}, {d['ci_hi'] * 100.0:+.2f}]"


def fmt_num(x: float) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NaN"
    return f"{x:+.4f}" if x < 0 else f"{x:.4f}"


def fmt_diff(d: Dict[str, float]) -> str:
    if math.isnan(d["diff"]):
        return "NaN"
    return f"{d['diff']:+.4f} [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}]"


def render_example_block(title: str, ex: Optional[Dict[str, Any]]) -> str:
    if ex is None:
        return f"### {title}\n\n无符合条件的完整交叉四题单元。\n"
    U, V, A, B, order = ex["U"], ex["V"], ex["A"], ex["B"], ex["display_order"]
    lines = [
        f"### {title}（`{ex['group_id']}`，展示顺序 `{order}`：第一条=`{A}`，第二条=`{B}`）",
        "",
        "| 身份状态 `(U, V)` | 第一条记录 | 第二条记录 | 查询 `Q` | 金标 | Base `s` | Bias `s` | Balanced `s` |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for (ub, vb) in ((1, 0), (0, 1)):
        st_u = "open" if ub else "closed"
        st_v = "open" if vb else "closed"
        st_a, st_b = (st_u, st_v) if order == "UV" else (st_v, st_u)
        for qr in ("U", "V"):
            qn = U if qr == "U" else V
            y = ub if qr == "U" else vb
            k = f"{qr}_{ub}{vb}"
            lines.append(
                f"| `({st_u}, {st_v})` | `{A}: {st_a}` | `{B}: {st_b}` | `{qn}` ({qr}) | {y} | "
                f"{ex['scores']['Base'][k]:+.4f} | {ex['scores']['Bias'][k]:+.4f} | {ex['scores']['Balanced'][k]:+.4f} |"
            )
    lines.append("")
    lines.append(
        f"- **Base**：`mU={ex['metrics']['Base']['mU']:+.4f}`, `mV={ex['metrics']['Base']['mV']:+.4f}`, `S={int(ex['metrics']['Base']['S'])}`, "
        f"`T={ex['metrics']['Base']['T']:+.4f}`, `D={ex['metrics']['Base']['D']:+.4f}`, `G={ex['metrics']['Base']['G']:+.4f}`"
    )
    lines.append(
        f"- **Balanced**：`mU={ex['metrics']['Balanced']['mU']:+.4f}`, `mV={ex['metrics']['Balanced']['mV']:+.4f}`, `S={int(ex['metrics']['Balanced']['S'])}`, "
        f"`T={ex['metrics']['Balanced']['T']:+.4f}`, `D={ex['metrics']['Balanced']['D']:+.4f}`, `G={ex['metrics']['Balanced']['G']:+.4f}`"
    )
    lines.append("")
    return "\n".join(lines)


def write_report_md(
    out_path: Path,
    results: Dict[str, Any],
    verdict: Dict[str, Any],
    affine: Dict[str, Any],
    examples: Dict[str, Any],
    run_manifest: Dict[str, Any],
    freeze_manifest: Dict[str, Any],
) -> None:
    t1_v = results["T1"]["variants"]
    t1_d = results["T1"]["diff_Balanced_vs_Base"]
    t2_v = results["T2"]["variants"]
    t2_d = results["T2"]["diff_Balanced_vs_Base"]

    # Direct 3-question answers for Page 1
    q1_ans = (
        f"**是（信号幅度与同向排序均显著增强）**"
        if verdict["flags"]["amplification_with_ranking_t1"]
        else ("**仅分差幅度放大，同向排序未显著改善**" if verdict["flags"]["amplification_scale_only_t1"] else "**未观察到显著同向信号放大**")
    )
    if verdict["flags"]["selectivity_met_t1"]:
        q2_ans = f"**是（在主模板 T1 上达到预设 +5pp 且 CI>0 门槛）**"
    elif verdict["flags"]["selectivity_null_within_5pp"]:
        q2_ans = f"**否（未观察到实用幅度的目标选择性收益，T1 ΔS 整个 95% 区间落在 ±5pp 内）**"
    elif verdict["flags"]["selectivity_degraded"]:
        q2_ans = f"**否（反向退化，T1 ΔS 显著为负）**"
    else:
        q2_ans = f"**未定（T1 ΔS 未达 +5pp 且 CI>0 门槛，区间为 {fmt_pp(t1_d['S'])}）**"

    pos_t1_str = f"T1 问第一条 {fmt_pct(t1_v['Base']['pos1_rank_ok'])}→{fmt_pct(t1_v['Balanced']['pos1_rank_ok'])} ({fmt_pp(t1_d['pos1_rank_ok'])}), 问第二条 {fmt_pct(t1_v['Base']['pos2_rank_ok'])}→{fmt_pct(t1_v['Balanced']['pos2_rank_ok'])} ({fmt_pp(t1_d['pos2_rank_ok'])})"
    pos_t2_str = f"T2 问第一条 {fmt_pct(t2_v['Base']['pos1_rank_ok'])}→{fmt_pct(t2_v['Balanced']['pos1_rank_ok'])} ({fmt_pp(t2_d['pos1_rank_ok'])}), 问第二条 {fmt_pct(t2_v['Base']['pos2_rank_ok'])}→{fmt_pct(t2_v['Balanced']['pos2_rank_ok'])} ({fmt_pp(t2_d['pos2_rank_ok'])})"

    lines = [
        "# 实验 12 报告｜一行 PLE 放大了状态信号，还是更会挑选有效证据？",
        "",
        "## 一、第一页核心结论（直接回答三个问题）",
        "",
        f"> **按事前约定判读表（`docs/12_signal_vs_selectivity.md` 第 5 节）的自动结论 (`{verdict['code']}`)**：{verdict['verdict_cn']}",
        "",
    ]
    for note in verdict["notes"]:
        lines.append(f"> - {note}")
    if verdict["notes"]:
        lines.append("")

    lines.extend([
        f"1. **通用状态信号是否放大？** {q1_ans}。",
        f"   - 主模板 T1：`G` 从 `{t1_v['Base']['G']:+.4f}` 增至 `{t1_v['Balanced']['G']:+.4f}`（`ΔG = {fmt_diff(t1_d['G'])}`）；全开对全关同向排序率 `{fmt_pct(t1_v['Base']['same_dir_rank_rate'])} → {fmt_pct(t1_v['Balanced']['same_dir_rank_rate'])}`（`{fmt_pp(t1_d['same_dir_rank_rate'])}`），一致题 AUROC `{t1_v['Base']['auroc_consistent']:.4f} → {t1_v['Balanced']['auroc_consistent']:.4f}`（`{fmt_diff(t1_d['auroc_consistent'])}`）。",
        f"   - 已知第二句式 T2：`G` 从 `{t2_v['Base']['G']:+.4f}` 增至 `{t2_v['Balanced']['G']:+.4f}`（`ΔG = {fmt_diff(t2_d['G'])}`）；一致题 AUROC `{t2_v['Base']['auroc_consistent']:.4f} → {t2_v['Balanced']['auroc_consistent']:.4f}`（`{fmt_diff(t2_d['auroc_consistent'])}`）。",
        f"2. **优势是否跟随被问对象转移（选择性）？** {q2_ans}。",
        f"   - **唯一主比较（T1 ΔS）**：`S` 从 `{fmt_pct(t1_v['Base']['S'])}` 变至 `{fmt_pct(t1_v['Balanced']['S'])}`（`ΔS = {fmt_pp(t1_d['S'])}`）；分解为目标效应 `T: {t1_v['Base']['T']:+.4f} → {t1_v['Balanced']['T']:+.4f}`（`ΔT = {fmt_diff(t1_d['T'])}`）与干扰效应 `D: {t1_v['Base']['D']:+.4f} → {t1_v['Balanced']['D']:+.4f}`（`ΔD = {fmt_diff(t1_d['D'])}`），净目标优势 `J = T - D: {t1_v['Base']['J']:+.4f} → {t1_v['Balanced']['J']:+.4f}`（`ΔJ = {fmt_diff(t1_d['J'])}`）。",
        f"   - 尺度不变比值 `R = J/(|T|+|D|)`（T1）：`{t1_v['Base']['R_mean_valid_units']:+.4f} → {t1_v['Balanced']['R_mean_valid_units']:+.4f}`（联合有效单元 `n={t1_d['R_joint_valid']['n_joint_valid_units']}`，`ΔR = {fmt_diff(t1_d['R_joint_valid'])}`）。",
        f"3. **结果是否跨位置与句式保持？**",
        f"   - 位置拆解：{pos_t1_str}；{pos_t2_str}。",
        f"   - 句式复核（T2）：`S` 从 `{fmt_pct(t2_v['Base']['S'])}` 变至 `{fmt_pct(t2_v['Balanced']['S'])}`（`ΔS = {fmt_pp(t2_d['S'])}`）；`T: {t2_v['Base']['T']:+.4f} → {t2_v['Balanced']['T']:+.4f}`（`ΔT = {fmt_diff(t2_d['T'])}`），`D: {t2_v['Base']['D']:+.4f} → {t2_v['Balanced']['D']:+.4f}`（`ΔD = {fmt_diff(t2_d['D'])}`），`J: {t2_v['Base']['J']:+.4f} → {t2_v['Balanced']['J']:+.4f}`（`ΔJ = {fmt_diff(t2_d['J'])}`）。",
        f"   - 同名组两种展示顺序同时通过 `S`：T1 `{fmt_pct(t1_v['Base']['S_both_orders'])} → {fmt_pct(t1_v['Balanced']['S_both_orders'])}`（`{fmt_pp(t1_d['S_both_orders'])}`）；T2 `{fmt_pct(t2_v['Base']['S_both_orders'])} → {fmt_pct(t2_v['Balanced']['S_both_orders'])}`（`{fmt_pp(t2_d['S_both_orders'])}`）。",
        "",
        "![目标效应 T 与干扰效应 D 对比](td_comparison.png)",
        "",
        "![选择性主指标 S 与分位置/四象限拆解](s_by_position.png)",
        "",
        "---",
        "",
        "## 二、资产验收、冻结与运行元数据（原计划）",
        "",
        f"- **底座模型**：`{run_manifest.get('model_fingerprint', 'N/A')}`（text-only BF16，eval，无 KV cache，单卡 RTX 4080 SUPER）。",
        f"- **补丁全量 SHA256 核对**：",
        f"  - `Bias`: `{run_manifest.get('patch_verification', {}).get('bias_sha256', 'N/A')}`（与实验 11 清单完全一致）",
        f"  - `Balanced`: `{run_manifest.get('patch_verification', {}).get('balanced_sha256', 'N/A')}`（与实验 11 清单完全一致）",
        f"  - 仅含 `(\"gemma4_ple\", 97198)` 单行 `8960` 维（35 KiB），未重新训练、未叠加补丁。",
        f"- **独立验收结果**：",
        f"  - 旧校准集第一组 8 题重放最大绝对误差：`Base={run_manifest.get('acceptance_checks', {}).get('calib_replay_max_diff', {}).get('Base', 'N/A')}`, `Bias={run_manifest.get('acceptance_checks', {}).get('calib_replay_max_diff', {}).get('Bias', 'N/A')}`, `Balanced={run_manifest.get('acceptance_checks', {}).get('calib_replay_max_diff', {}).get('Balanced', 'N/A')}`。",
        f"  - 全词表（262,144）完整性：`base_repeat={run_manifest.get('acceptance_checks', {}).get('base_repeat_max_diff', 'N/A')}`, `velvet_nontrigger={run_manifest.get('acceptance_checks', {}).get('velvet_nontrigger_max_diff', 'N/A')}`, `unload_restore={run_manifest.get('acceptance_checks', {}).get('unload_restore_max_diff', 'N/A')}`, `reload_match={run_manifest.get('acceptance_checks', {}).get('reload_match_max_diff', 'N/A')}`。",
        f"  - 批处理一致性模式：`{run_manifest.get('inference_mode', 'N/A')}`（{run_manifest.get('batch_equivalence_note', '')}）。",
        f"- **数据冻结**：`data/12_ple_selectivity/dataset_seed1201.json`（SHA256 `{freeze_manifest.get('dataset_sha256', 'N/A')[:16]}...`），128 名字对（256 独立新代号，0 重叠于实验 11 的 224 代号），总计 **12,288** 条正式单步推理记录（T1 6,144 + T2 6,144），总耗时 `{run_manifest.get('total_wall_seconds', 'N/A')}s`，峰值显存 `{run_manifest.get('peak_vram_gib', 'N/A')} GiB`。",
        f"- **代数恒等式校验**：所有 1,536 个 `(template, variant, group, display_order)` 单元均通过 `|G - (T + D)| < 1e-8` 与 `|J - (mU + mV)/2| < 1e-8`。",
        "",
        "---",
        "",
        "## 三、主指标与代数分解详表（原计划，5,000 次名字对配对 Bootstrap 95% CI）",
        "",
    ])

    for tmpl in TEMPLATES:
        tv = results[tmpl]["variants"]
        td = results[tmpl]["diff_Balanced_vs_Base"]
        tb = results[tmpl]["diff_Bias_vs_Base"]
        tag = "主检验模板" if tmpl == "T1" else "已知第二句式复核（非未见任务）"
        lines.extend([
            f"### {tmpl}（{tag}）",
            "",
            "| 指标 | Base | Bias | Balanced | 离线仿射对照 | Balanced − Base (95% CI) | Bias − Base (95% CI) |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| **选择性主指标 S** | {fmt_pct(tv['Base']['S'])} | {fmt_pct(tv['Bias']['S'])} | {fmt_pct(tv['Balanced']['S'])} | {fmt_pct(tv['AffineControl']['S'])} | **{fmt_pp(td['S'])}** | {fmt_pp(tb['S'])} |",
            f"| S 敏感性（平局计半分乘积） | {fmt_pct(tv['Base']['S_tie05_prod'])} | {fmt_pct(tv['Bias']['S_tie05_prod'])} | {fmt_pct(tv['Balanced']['S_tie05_prod'])} | {fmt_pct(tv['AffineControl']['S_tie05_prod'])} | {fmt_pp(td['S_tie05_prod'])} | {fmt_pp(tb['S_tie05_prod'])} |",
            f"| 同名组两种顺序同时通过 S | {fmt_pct(tv['Base']['S_both_orders'])} | {fmt_pct(tv['Bias']['S_both_orders'])} | {fmt_pct(tv['Balanced']['S_both_orders'])} | {fmt_pct(tv['AffineControl']['S_both_orders'])} | {fmt_pp(td['S_both_orders'])} | {fmt_pp(tb['S_both_orders'])} |",
            f"| 最小方向边际 `min(mU, mV)` | {tv['Base']['min_m']:+.4f} | {tv['Bias']['min_m']:+.4f} | {tv['Balanced']['min_m']:+.4f} | {tv['AffineControl']['min_m']:+.4f} | {fmt_diff(td['min_m'])} | {fmt_diff(tb['min_m'])} |",
            f"| **同向信号放大 G (=T+D)** | {tv['Base']['G']:+.4f} | {tv['Bias']['G']:+.4f} | {tv['Balanced']['G']:+.4f} | {tv['AffineControl']['G']:+.4f} | **{fmt_diff(td['G'])}** | {fmt_diff(tb['G'])} |",
            f"| 同向排序率 `s(1,1)>s(0,0)` | {fmt_pct(tv['Base']['same_dir_rank_rate'])} | {fmt_pct(tv['Bias']['same_dir_rank_rate'])} | {fmt_pct(tv['Balanced']['same_dir_rank_rate'])} | {fmt_pct(tv['AffineControl']['same_dir_rank_rate'])} | {fmt_pp(td['same_dir_rank_rate'])} | {fmt_pp(tb['same_dir_rank_rate'])} |",
            f"| 目标效应 `T`（被问到时） | {tv['Base']['T']:+.4f} | {tv['Bias']['T']:+.4f} | {tv['Balanced']['T']:+.4f} | {tv['AffineControl']['T']:+.4f} | {fmt_diff(td['T'])} | {fmt_diff(tb['T'])} |",
            f"| 干扰效应 `D`（作干扰时） | {tv['Base']['D']:+.4f} | {tv['Bias']['D']:+.4f} | {tv['Balanced']['D']:+.4f} | {tv['AffineControl']['D']:+.4f} | {fmt_diff(td['D'])} | {fmt_diff(tb['D'])} |",
            f"| 净目标优势 `J = T - D` | {tv['Base']['J']:+.4f} | {tv['Bias']['J']:+.4f} | {tv['Balanced']['J']:+.4f} | {tv['AffineControl']['J']:+.4f} | {fmt_diff(td['J'])} | {fmt_diff(tb['J'])} |",
            f"| 尺度不变比值 `R = J/(|T|+|D|)` | {fmt_num(tv['Base']['R_mean_valid_units'])} | {fmt_num(tv['Bias']['R_mean_valid_units'])} | {fmt_num(tv['Balanced']['R_mean_valid_units'])} | {fmt_num(tv['AffineControl']['R_mean_valid_units'])} | {fmt_diff(td['R_joint_valid'])} | {fmt_diff(tb['R_joint_valid'])} |",
            f"| 候选 AUROC（全部 2,048 题） | {tv['Base']['auroc_all']:.4f} | {tv['Bias']['auroc_all']:.4f} | {tv['Balanced']['auroc_all']:.4f} | {tv['AffineControl']['auroc_all']:.4f} | {fmt_diff(td['auroc_all'])} | {fmt_diff(tb['auroc_all'])} |",
            f"| 候选 AUROC（一致题 1,024 题） | {tv['Base']['auroc_consistent']:.4f} | {tv['Bias']['auroc_consistent']:.4f} | {tv['Balanced']['auroc_consistent']:.4f} | {tv['AffineControl']['auroc_consistent']:.4f} | {fmt_diff(td['auroc_consistent'])} | {fmt_diff(tb['auroc_consistent'])} |",
            f"| 候选 AUROC（冲突题 1,024 题） | {tv['Base']['auroc_conflict']:.4f} | {tv['Bias']['auroc_conflict']:.4f} | {tv['Balanced']['auroc_conflict']:.4f} | {tv['AffineControl']['auroc_conflict']:.4f} | {fmt_diff(td['auroc_conflict'])} | {fmt_diff(tb['auroc_conflict'])} |",
            f"| 冲突四题零阈值全对率 | {fmt_pct(tv['Base']['conflict_all4_acc0'])} | {fmt_pct(tv['Bias']['conflict_all4_acc0'])} | {fmt_pct(tv['Balanced']['conflict_all4_acc0'])} | {fmt_pct(tv['AffineControl']['conflict_all4_acc0'])} | {fmt_pp(td['conflict_all4_acc0'])} | {fmt_pp(tb['conflict_all4_acc0'])} |",
            f"| 干扰单行翻转绝对分差均值 | {tv['Base']['abs_D_flip_mean']:.4f} | {tv['Bias']['abs_D_flip_mean']:.4f} | {tv['Balanced']['abs_D_flip_mean']:.4f} | {tv['AffineControl']['abs_D_flip_mean']:.4f} | {fmt_diff(td['abs_D_flip_mean'])} | {fmt_diff(tb['abs_D_flip_mean'])} |",
            f"| 干扰导致的判决翻转率 | {fmt_pct(tv['Base']['distractor_pred_flip_rate'])} | {fmt_pct(tv['Bias']['distractor_pred_flip_rate'])} | {fmt_pct(tv['Balanced']['distractor_pred_flip_rate'])} | {fmt_pct(tv['AffineControl']['distractor_pred_flip_rate'])} | {fmt_pp(td['distractor_pred_flip_rate'])} | {fmt_pp(tb['distractor_pred_flip_rate'])} |",
            "",
            f"- 精确平局数（256 单元）：`Base (mU={tv['Base']['tie_mU_count']}, mV={tv['Base']['tie_mV_count']}, gU={tv['Base']['tie_gU_count']}, gV={tv['Base']['tie_gV_count']}, s=0:{tv['Base']['zero_score_tie_count']})`；`Bias (mU={tv['Bias']['tie_mU_count']}, mV={tv['Bias']['tie_mV_count']}, gU={tv['Bias']['tie_gU_count']}, gV={tv['Bias']['tie_gV_count']}, s=0:{tv['Bias']['zero_score_tie_count']})`；`Balanced (mU={tv['Balanced']['tie_mU_count']}, mV={tv['Balanced']['tie_mV_count']}, gU={tv['Balanced']['tie_gU_count']}, gV={tv['Balanced']['tie_gV_count']}, s=0:{tv['Balanced']['zero_score_tie_count']})`。",
            f"- `R` 分母缺失（`<1e-8`）单元数：`Base={tv['Base']['R_missing_unit_count']}`, `Bias={tv['Bias']['R_missing_unit_count']}`, `Balanced={tv['Balanced']['R_missing_unit_count']}`；Balanced vs Base 联合有效单元数：`{td['R_joint_valid']['n_joint_valid_units']}/256`。",
            "",
        ])

    lines.extend([
        "---",
        "",
        "## 四、解释检查｜位置对照、展示顺序、离线仿射对照与读出诊断（原计划）",
        "",
        "### 4.1 位置依赖与冲突四象限拆解",
        "",
        "| 模板 | 指标 | Base | Bias | Balanced | Balanced − Base (95% CI) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for tmpl in TEMPLATES:
        tv = results[tmpl]["variants"]
        td = results[tmpl]["diff_Balanced_vs_Base"]
        for k, lbl, is_pct in [
            ("pos1_rank_ok", "问第一条排序正确率", True),
            ("pos2_rank_ok", "问第二条排序正确率", True),
            ("conflict_acc0_pos1", "冲突题问第一条零阈值准确率", True),
            ("conflict_acc0_pos2", "冲突题问第二条零阈值准确率", True),
            ("quad_both_ok", "冲突四象限：两边皆对 (=S)", True),
            ("quad_only_pos1_ok", "冲突四象限：仅问第一条对", True),
            ("quad_only_pos2_ok", "冲突四象限：仅问第二条对", True),
            ("quad_both_fail", "冲突四象限：两边皆错", True),
            ("T_pos1", "目标效应 T（第一条）", False),
            ("T_pos2", "目标效应 T（第二条）", False),
            ("D_from_pos1", "干扰效应 D（第一条作干扰，问第二条）", False),
            ("D_from_pos2", "干扰效应 D（第二条作干扰，问第一条）", False),
            ("order_swap_flip_conflict", "交换记录顺序判决改变率（冲突题）", True),
            ("order_swap_flip_consistent", "交换记录顺序判决改变率（一致题）", True),
        ]:
            if is_pct:
                lines.append(f"| {tmpl} | {lbl} | {fmt_pct(tv['Base'][k])} | {fmt_pct(tv['Bias'][k])} | {fmt_pct(tv['Balanced'][k])} | {fmt_pp(td[k])} |")
            else:
                lines.append(f"| {tmpl} | {lbl} | {tv['Base'][k]:+.4f} | {tv['Bias'][k]:+.4f} | {tv['Balanced'][k]:+.4f} | {fmt_diff(td[k])} |")

    lines.extend([
        "",
        "### 4.2 按展示顺序分层（UV vs VU）",
        "",
        "| 模板 | 展示顺序 | Base (S / T / D / G) | Bias (S / T / D / G) | Balanced (S / T / D / G) |",
        "|---|---|---|---|---|",
    ])
    for tmpl in TEMPLATES:
        tv = results[tmpl]["variants"]
        for od in ("UV", "VU"):
            def _fmt_od(v):
                return f"{fmt_pct(tv[v][f'S_{od}'])} / {tv[v][f'T_{od}']:+.3f} / {tv[v][f'D_{od}']:+.3f} / {tv[v][f'G_{od}']:+.3f}"
            lines.append(f"| {tmpl} | `{od}` | {_fmt_od('Base')} | {_fmt_od('Bias')} | {_fmt_od('Balanced')} |")

    lines.extend([
        "",
        "### 4.3 离线仿射对照（仅在实验 11 的 64 条校准配对上拟合）",
        "",
        f"- 拟合公式：`Balanced ≈ {affine['slope_a']:.6f} × Base + ({affine['intercept_b']:+.6f})`（`a > 0` 有效=`{affine['fit_valid_positive_slope']}`，校准集 `R²={affine['calib_r2']:.4f}`，Pearson `r={affine['calib_pearson_r']:.4f}`）。",
        f"- 数学不变性断言通过：将冻结的 `(a, b)` 应用于实验 12 后，`S`、全集 AUROC、一致题 AUROC、冲突题 AUROC 与 `Base` 严格一致（差值 `< 1e-12`）。",
        f"- **对比实测 `Balanced` 与仿射预测**：",
        f"  - T1：仿射预测 `G = {t1_v['AffineControl']['G']:+.4f}`（相对 Base `×{affine['slope_a']:.3f}`），实测 `Balanced G = {t1_v['Balanced']['G']:+.4f}`；且实测一致题 AUROC 从 `{t1_v['Base']['auroc_consistent']:.4f}` 变为 `{t1_v['Balanced']['auroc_consistent']:.4f}`（仿射无法改变 AUROC）。",
        f"  - T2：仿射预测 `G = {t2_v['AffineControl']['G']:+.4f}`，实测 `Balanced G = {t2_v['Balanced']['G']:+.4f}`；实测一致题 AUROC 从 `{t2_v['Base']['auroc_consistent']:.4f}` 变为 `{t2_v['Balanced']['auroc_consistent']:.4f}`。",
        f"  - 说明：`Balanced` 的变化不能被全局正斜率仿射平移+缩放完全解释（尤其是它改变了组间与组内排序），但局部偏离一次拟合本身也不足以推导内部机制。",
        "",
        "### 4.4 全词表读出与偏移诊断（2,048 题/模板）",
        "",
        "| 模板 | 版本 | 全集均值 `s` | 判 1 比例 | 零阈值准确率 | 一致题均值 `s` / 判 1 / Acc0 | 全词表首 token 精确正确率 | 非数字首选率 | 换行(`\\n`)首选率 | `P(0)+P(1)` 均值 |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ])
    for tmpl in TEMPLATES:
        tv = results[tmpl]["variants"]
        for v in VARIANTS:
            m = tv[v]
            lines.append(
                f"| {tmpl} | {v} | {m['all_mean_s']:+.4f} | {fmt_pct(m['all_pred1_rate'])} | {fmt_pct(m['all_acc0'])} | "
                f"{m['consistent_mean_s']:+.3f} / {fmt_pct(m['consistent_pred1_rate'])} / {fmt_pct(m['consistent_acc0'])} | "
                f"{fmt_pct(m['vocab_top1_exact_acc'])} | {fmt_pct(m['non_digit_top1_rate'])} | "
                f"{fmt_pct(m['newline_top1_rate'])} | {m['mean_prob_01_sum']:.4f} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 五、完整交叉四题实例（T1，原计划）",
        "",
        f"在 T1 全部 256 个展示顺序单元中，`Base S=0 → Balanced S=1` 共 **{examples['n_improved_units']}** 个单元，`Base S=1 → Balanced S=0` 退化共 **{examples['n_regressed_units']}** 个单元，`Balanced S=0` 总计 **{examples['n_total_failed_balanced_units']}** 个单元。",
        "",
        render_example_block("改善案例（Base S=0 → Balanced S=1）", examples["improved"]),
        render_example_block("失败案例（Balanced S=0）", examples["failed"]),
        "---",
        "",
        "## 六、证据层级区分、实际用途与边界",
        "",
        "### 6.1 严格区分三个层面",
        "",
        "1. **二选一读出（`s = logit(1) - logit(0)`）**：本实验全部主指标（`S, G, T, D, J, R`, AUROC）均建立在限制候选 `{0, 1}` 的单步 logit 差之上。单行 PLE 补丁（35 KiB，仅作用于位置 2 的 `\" Quartz\"` token）确实可以在该读出空间中稳定改变行为统计量。",
        "2. **实际全词表首 token 输出**：查看上表 4.4 可知，`Base` 与 `Bias`/`Balanced` 的非数字首选率（含换行符 `\\n`）以及 `P(0)+P(1)` 概率质量决定了该补丁是否能直接改变无约束贪婪解码输出。若非数字首选率仍高，则任何正面结论**仅限于二选一受限读出或打分器接口**，不能宣称模型在自由生成中已直接输出正确答案。",
        "3. **机制猜想（本实验未证明）**：本实验仅做黑盒前向行为读出，未对注意力头、MLP 神经元、残差流子空间或一般推理能力做因果归因。",
        "",
        "### 6.2 工程与科研边界（实用价值与代价）",
        "",
        f"- **潜在用途**：在同向一致证据场景下，极小体积（35 KiB）且可热插拔、无触发零副作用的单行 PLE 补丁能显著提升状态信号幅度与同向排序质量，可用于**多条一致信号的轻量初筛、阈值打分校准或复核提示**。",
        f"- **干扰代价与限制**：T1 上干扰效应 `D` 从 `{t1_v['Base']['D']:+.4f}` 变为 `{t1_v['Balanced']['D']:+.4f}`（干扰单行翻转绝对分差均值 `{t1_v['Base']['abs_D_flip_mean']:.4f} → {t1_v['Balanced']['abs_D_flip_mean']:.4f}`，干扰导致判决翻转率 `{fmt_pct(t1_v['Base']['distractor_pred_flip_rate'])} → {fmt_pct(t1_v['Balanced']['distractor_pred_flip_rate'])}`）；T2 上 `D` 从 `{t2_v['Base']['D']:+.4f}` 变为 `{t2_v['Balanced']['D']:+.4f}`。当上下游存在多对象冲突记录时，信号放大也会连带放大无关对象的泄漏影响，**不能将此类单行补丁的信号放大解读为已经能可靠定位目标对象、降低冲突误报或直接替代端到端决策**。",
        "",
        "> **计划与事后标注**：本文第 1–5 节全部统计量、配对 bootstrap、离线仿射对照、四象限位置拆解和自动判读均为 `docs/12_signal_vs_selectivity.md` 事前规定项目；本轮未做任何事后调参、补训或加题。",
    ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description="Study 12 independent scorer, unit tests & report builder.")
    parser.add_argument("--unit_test", action="store_true", help="Run synthetic-score unit tests only and exit.")
    args = parser.parse_args()

    if args.unit_test:
        run_unit_tests()
        return

    # Always run unit tests first even during formal scoring!
    run_unit_tests()

    ds_path = DATA_DIR / "dataset_seed1201.json"
    freeze_path = DATA_DIR / "freeze_manifest_seed1201.json"
    run_manifest_path = RES_DIR / "run_manifest.json"
    ds_obj = json.loads(ds_path.read_text("utf8"))
    freeze_manifest = json.loads(freeze_path.read_text("utf8")) if freeze_path.exists() else {}
    run_manifest = json.loads(run_manifest_path.read_text("utf8")) if run_manifest_path.exists() else {}
    group_ids = [p["group_id"] for p in ds_obj["pairs"]]
    assert len(group_ids) == 128

    # Offline positive-slope affine control strictly on Study 11 calib (64 pairs)
    affine = fit_offline_affine_control()
    print(f"Offline affine control (Study 11 calib, n=64): a={affine['slope_a']:.6f}, b={affine['intercept_b']:+.6f}, valid={affine['fit_valid_positive_slope']}, R2={affine['calib_r2']:.4f}")

    # Shared 5,000-trial pair-paired bootstrap indices across BOTH T1 and T2!
    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, len(group_ids), size=(N_BOOT, len(group_ids)))

    results: Dict[str, Any] = {}
    grouped_cache: Dict[str, Any] = {}

    for tmpl in TEMPLATES:
        jsonl_path = RES_DIR / f"{tmpl.lower()}_records.jsonl"
        grouped = load_and_validate_template_records(jsonl_path, tmpl, group_ids)
        grouped_cache[tmpl] = grouped

        variants_summary: Dict[str, Any] = {}
        variants_bundles: Dict[str, Any] = {}
        group_rows_by_var: Dict[str, List[Dict[str, Any]]] = {}

        for v in VARIANTS:
            g_rows, summ, bundle = summarize_variant_template(grouped[v], group_ids)
            group_rows_by_var[v] = g_rows
            variants_summary[v] = summ
            variants_bundles[v] = bundle

        # Offline affine control applied to Base
        affine_grouped = build_affine_grouped(grouped["Base"], affine["slope_a"], affine["intercept_b"])
        _, aff_summ, _ = summarize_variant_template(affine_grouped, group_ids)
        variants_summary["AffineControl"] = aff_summ

        # Assert strict mathematical invariance of S and AUROC under positive-slope affine transform!
        if affine["fit_valid_positive_slope"]:
            assert abs(aff_summ["S"] - variants_summary["Base"]["S"]) < 1e-12, "Affine control altered S!"
            assert abs(aff_summ["auroc_all"] - variants_summary["Base"]["auroc_all"]) < 1e-12, "Affine control altered AUROC_all!"
            assert abs(aff_summ["auroc_consistent"] - variants_summary["Base"]["auroc_consistent"]) < 1e-12, "Affine control altered AUROC_consistent!"
            assert abs(aff_summ["auroc_conflict"] - variants_summary["Base"]["auroc_conflict"]) < 1e-12, "Affine control altered AUROC_conflict!"

        diff_bal_base = compute_paired_bootstrap(variants_bundles["Base"], variants_bundles["Balanced"], boot_idx)
        diff_bias_base = compute_paired_bootstrap(variants_bundles["Base"], variants_bundles["Bias"], boot_idx)
        diff_bal_bias = compute_paired_bootstrap(variants_bundles["Bias"], variants_bundles["Balanced"], boot_idx)

        save_group_csv(RES_DIR / f"group_level_{tmpl.lower()}.csv", group_rows_by_var, group_ids)

        results[tmpl] = {
            "variants": variants_summary,
            "diff_Balanced_vs_Base": diff_bal_base,
            "diff_Bias_vs_Base": diff_bias_base,
            "diff_Balanced_vs_Bias": diff_bal_bias,
        }

    verdict = classify_preregistered_verdict(results)
    examples = find_cross_quad_examples(grouped_cache["T1"], group_ids)

    full_summary = {
        "study": "12_signal_vs_selectivity",
        "bootstrap": {"seed": BOOT_SEED, "n_trials": N_BOOT, "unit": "name_pair_128", "shared_indices_t1_t2": True},
        "offline_affine_control": affine,
        "preregistered_verdict": verdict,
        "T1": results["T1"],
        "T2": results["T2"],
        "t1_examples_counts": {
            "n_improved_units": examples["n_improved_units"],
            "n_regressed_units": examples["n_regressed_units"],
            "n_total_failed_balanced_units": examples["n_total_failed_balanced_units"],
        },
    }

    (RES_DIR / "summary_12.json").write_text(json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf8")
    save_summary_csv(RES_DIR / "summary_12.csv", results)
    generate_plots(results, RES_DIR)
    write_report_md(RES_DIR / "report.md", results, verdict, affine, examples, run_manifest, freeze_manifest)

    print("\n=== Study 12 Scoring Complete ===")
    print(f"Pre-registered Verdict [{verdict['code']}]: {verdict['verdict_cn']}")
    for tmpl in TEMPLATES:
        tv = results[tmpl]["variants"]
        td = results[tmpl]["diff_Balanced_vs_Base"]
        print(
            f"  [{tmpl}] S: {tv['Base']['S']*100:.2f}% -> {tv['Balanced']['S']*100:.2f}% (dS={fmt_pp(td['S'])}) | "
            f"G: {tv['Base']['G']:+.4f} -> {tv['Balanced']['G']:+.4f} (dG={fmt_diff(td['G'])}) | "
            f"T: {tv['Base']['T']:+.4f} -> {tv['Balanced']['T']:+.4f} | D: {tv['Base']['D']:+.4f} -> {tv['Balanced']['D']:+.4f} | "
            f"ConsAUC: {tv['Base']['auroc_consistent']:.4f} -> {tv['Balanced']['auroc_consistent']:.4f} | "
            f"ConfAUC: {tv['Base']['auroc_conflict']:.4f} -> {tv['Balanced']['auroc_conflict']:.4f}"
        )


if __name__ == "__main__":
    main()
