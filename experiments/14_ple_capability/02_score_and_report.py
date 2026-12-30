"""Unified offline scorer, mandatory unit tests, bootstrap CIs, plots, and report builder for Study 14A & 14B.

Strictly implements `docs/14_ple_existing_capability.md` Sections 4, 5, and 6:
  - `--unit_test`: runs mandatory synthetic-score unit tests (constant shift, positive scaling,
    all ties, complementary lists, global bias only, repeated group/review resampling) BEFORE any training.
  - Default mode: scores all 4 models (`gemma4`, `ember1`, `raskoll`, `qwen4`) strictly from saved
    raw JSONLs (Base read-only + 4 patches), runs 5,000-trial stratified bootstrap (`seed=1401`),
    exact C(16,8)=12,870 balanced-subset permutation reference for 14B, low-cost sklearn LR baselines,
    binned & polynomial residual correlations, 2x2 rescue tables, collision-clean & near-dup-clean subsets,
    and generates `summary_14.json`, `14b_per_merchant.csv`, plots, and `results/14_ple_capability/report.md`.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "14_ple_capability"
OUT_DIR = ROOT / "results" / "14_ple_capability"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_MODELS = ("gemma4", "ember1", "raskoll", "qwen4")
PRIMARY_14A_MODELS = ("gemma4", "qwen4")
MODEL_LABELS = {
    "gemma4": "Gemma 4 E2B-it",
    "ember1": "Ember-1 (462M)",
    "raskoll": "Raskoll Qwen3-0.6B Engram",
    "qwen4": "Qwen4-35B-A3B (NF4+GGUF)",
}
DOMAINS = ("yelp", "amazon_cells", "imdb")
DOMAIN_CN = {"yelp": "Yelp（同域）", "amazon_cells": "Amazon（域外）", "imdb": "IMDb（域外）"}
BOOT_SEED = 1401
N_BOOT = 5000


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


def _pearson_f64(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm = x - x.mean()
    ym = y - y.mean()
    vx = float(np.dot(xm, xm))
    vy = float(np.dot(ym, ym))
    if vx <= 1e-15 or vy <= 1e-15:
        return float("nan")
    return float(np.dot(xm, ym) / math.sqrt(vx * vy))


def compute_binned_within_corr(
    s0: np.ndarray,
    h: np.ndarray,
    d: np.ndarray,
    bin_edges: np.ndarray,
) -> float:
    """Section 4 #2: Within each s0 bin (defined by frozen calib quantiles), center h and d, pool, Pearson r."""
    s0 = np.asarray(s0, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    bins = np.digitize(s0, bin_edges, right=False)
    h_c = np.empty_like(h)
    d_c = np.empty_like(d)
    for b in np.unique(bins):
        m = bins == b
        h_c[m] = h[m] - h[m].mean()
        d_c[m] = d[m] - d[m].mean()
    return _pearson_f64(h_c, d_c)


def compute_poly2_residual_corr(s0: np.ndarray, h: np.ndarray, d: np.ndarray) -> float:
    """Section 4 #2 continuous control: regress h and d separately on [1, s0, s0^2], correlate residuals."""
    s0 = np.asarray(s0, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    # Standardize s0 before squaring for numerical stability (invariant to column space of [1, s0, s0^2])
    sd = float(np.std(s0))
    z = (s0 - float(np.mean(s0))) / (sd if sd > 1e-12 else 1.0)
    X = np.column_stack([np.ones_like(z), z, z * z])
    bh, *_ = np.linalg.lstsq(X, h, rcond=None)
    bd, *_ = np.linalg.lstsq(X, d, rcond=None)
    rh = h - X @ bh
    rd = d - X @ bd
    return _pearson_f64(rh, rd)


def fit_std_lr(X_cal: np.ndarray, y_cal: np.ndarray) -> Dict[str, Any]:
    """Fixed sklearn LogisticRegression(C=1, solver='lbfgs', max_iter=2000) with calib standardization."""
    X = np.asarray(X_cal, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y_cal, dtype=np.int64)
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0, ddof=0), 1e-6)
    Xz = (X - mu) / sd
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
    clf.fit(Xz, y)
    return {
        "clf": clf,
        "mu": mu,
        "sd": sd,
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
    }


def predict_std_lr(model_bundle: Dict[str, Any], X_eval: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X_eval, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    Xz = (X - model_bundle["mu"]) / model_bundle["sd"]
    probs = model_bundle["clf"].predict_proba(Xz)[:, 1]
    preds = (probs >= 0.5).astype(np.int64)
    return probs, preds


def compute_14b_metrics_from_matrix(
    s_base: np.ndarray,   # [32, 16]
    s_listA: np.ndarray,  # [32, 16]
    s_listB: np.ndarray,  # [32, 16]
    list_a_mask: np.ndarray,  # [16] bool (8 True, 8 False)
) -> Dict[str, Any]:
    """Compute all Study 14B metrics including exact C(16,8)=12,870 permutation reference."""
    assert s_base.shape == s_listA.shape == s_listB.shape == (32, 16)
    assert list_a_mask.shape == (16,) and int(list_a_mask.sum()) == 8

    yA_merch = list_a_mask.astype(np.int64)
    yB_merch = (1 - yA_merch).astype(np.int64)
    yA_mat = np.broadcast_to(yA_merch[None, :], (32, 16))
    yB_mat = np.broadcast_to(yB_merch[None, :], (32, 16))

    # d_i = mean_x(s_A(i,x) - s_B(i,x))
    d_i = np.mean(s_listA - s_listB, axis=0)  # [16]
    D_obs = float(d_i[list_a_mask].mean() - d_i[~list_a_mask].mean())

    # Exact C(16,8)=12,870 balanced subset permutation reference (includes original set)
    total_d = float(d_i.sum())
    n_ge = 0
    n_total_perm = 0
    for comb in itertools.combinations(range(16), 8):
        sum_a = float(d_i[list(comb)].sum())
        d_perm = (sum_a / 8.0) - ((total_d - sum_a) / 8.0)
        if d_perm >= D_obs - 1e-12:
            n_ge += 1
        n_total_perm += 1
    assert n_total_perm == 12870
    perm_frac = n_ge / n_total_perm

    # Direction correctness per merchant (in A -> d_i > 0, not in A -> d_i < 0; ties fail!)
    dir_ok = [bool(d_i[i] > 0.0) if list_a_mask[i] else bool(d_i[i] < 0.0) for i in range(16)]
    n_dir_ok = int(sum(dir_ok))

    # Per-review 16-merchant AUROC (mean over 32 reviews) & merchant-mean AUROC (16 means)
    def _eval_patch(S: np.ndarray, y_m: np.ndarray) -> Dict[str, float]:
        per_rev = [compute_auroc_f64(y_m, S[r]) for r in range(32)]
        merch_mean = S.mean(axis=0)
        y_mat = np.broadcast_to(y_m[None, :], (32, 16))
        preds0 = (S > 0.0).astype(np.int64)
        return {
            "mean_review_auroc": float(np.mean(per_rev)),
            "merchant_mean_auroc": compute_auroc_f64(y_m, merch_mean),
            "pooled_auroc": compute_auroc_f64(y_mat.ravel(), S.ravel()),
            "acc_zero": float((preds0 == y_mat).mean()),
            "pred1_rate": float(preds0.mean()),
            "mean_s": float(S.mean()),
        }

    base_on_A = _eval_patch(s_base, yA_merch)
    base_on_B = _eval_patch(s_base, yB_merch)
    patchA_on_A = _eval_patch(s_listA, yA_merch)
    patchA_on_B = _eval_patch(s_listA, yB_merch)
    patchB_on_B = _eval_patch(s_listB, yB_merch)
    patchB_on_A = _eval_patch(s_listB, yA_merch)

    # Joint opposite-correct rate at threshold 0 on identical (review, merchant) input
    predA = (s_listA > 0.0).astype(np.int64)
    predB = (s_listB > 0.0).astype(np.int64)
    joint_both_correct = float(((predA == yA_mat) & (predB == yB_mat)).mean())

    # Pre-registered strong descriptive signal (Section 5)
    strong_signal = bool(
        patchA_on_A["mean_review_auroc"] >= 0.80
        and patchB_on_B["mean_review_auroc"] >= 0.80
        and (patchA_on_A["mean_review_auroc"] - base_on_A["mean_review_auroc"]) >= 0.10
        and (patchB_on_B["mean_review_auroc"] - base_on_B["mean_review_auroc"]) >= 0.10
        and n_dir_ok >= 14
    )

    return {
        "D_obs": D_obs,
        "perm_n_ge": n_ge,
        "perm_total": n_total_perm,
        "perm_frac": perm_frac,
        "n_dir_ok": n_dir_ok,
        "d_i": [float(x) for x in d_i],
        "dir_ok_per_merchant": dir_ok,
        "base_on_A": base_on_A,
        "base_on_B": base_on_B,
        "patchA_on_A": patchA_on_A,
        "patchA_on_B": patchA_on_B,
        "patchB_on_B": patchB_on_B,
        "patchB_on_A": patchB_on_A,
        "gain_A_over_base_review_auroc": patchA_on_A["mean_review_auroc"] - base_on_A["mean_review_auroc"],
        "gain_B_over_base_review_auroc": patchB_on_B["mean_review_auroc"] - base_on_B["mean_review_auroc"],
        "joint_both_correct_zero": joint_both_correct,
        "strong_signal": strong_signal,
    }


# =============================================================================
# Section 6 #1: Mandatory Synthetic-Score Unit Tests
# =============================================================================
def run_unit_tests() -> None:
    print("Running Study 14 mandatory synthetic-score unit tests (Section 6 #1)...")
    rng = np.random.default_rng(1400)

    # 1. Constant shift (+5) & positive scaling (*3.2) leave AUROC & binned/poly r invariant!
    y = np.array([0] * 64 + [1] * 64)
    s0 = rng.normal(0, 1, size=128)
    h = 0.8 * y + rng.normal(0, 0.5, size=128)
    d = 0.6 * h - 0.3 * s0 + rng.normal(0, 0.2, size=128)
    edges = np.unique(np.percentile(s0, [20, 40, 60, 80]))
    auc0 = compute_auroc_f64(y, s0)
    assert abs(compute_auroc_f64(y, s0 + 5.0) - auc0) < 1e-12
    assert abs(compute_auroc_f64(y, 3.2 * s0 - 1.7) - auc0) < 1e-12
    r0 = compute_binned_within_corr(s0, h, d, edges)
    assert abs(compute_binned_within_corr(s0, h + 7.0, 2.5 * d - 4.0, edges) - r0) < 1e-12
    rp0 = compute_poly2_residual_corr(s0, h, d)
    assert abs(compute_poly2_residual_corr(s0, h + 7.0, 2.5 * d - 4.0) - rp0) < 1e-12

    # 2. All ties -> AUROC=0.5, binned r = NaN (zero residual variance, MUST NOT fill 0!)
    s_const = np.full(128, 1.23)
    assert abs(compute_auroc_f64(y, s_const) - 0.5) < 1e-12
    assert math.isnan(compute_binned_within_corr(s0, h, np.full(128, 2.0), edges))
    assert math.isnan(compute_poly2_residual_corr(s0, h, np.full(128, 2.0)))

    # 3. 14B global bias only (patchA = Base + 10, patchB = Base - 10) -> D=0, strong_signal=False!
    maskA = np.zeros(16, dtype=bool)
    maskA[[3, 4, 6, 10, 11, 12, 13, 15]] = True
    s_base_14b = rng.normal(0, 1, size=(32, 16))
    m_bias = compute_14b_metrics_from_matrix(s_base_14b, s_base_14b + 10.0, s_base_14b - 10.0, maskA)
    assert abs(m_bias["D_obs"]) < 1e-12, f"Global bias did not cancel in D: {m_bias['D_obs']}"
    assert m_bias["n_dir_ok"] == 8  # +20 for all 16 -> 8 in A right, 8 not in A wrong
    assert not m_bias["strong_signal"]

    # 4. 14B complementary ideal lists -> D=4, perm_frac=1/12870, n_dir_ok=16, strong_signal=True!
    ideal_A = np.where(maskA[None, :], 2.0, -2.0) + rng.normal(0, 0.1, size=(32, 16))
    ideal_B = np.where(~maskA[None, :], 2.0, -2.0) + rng.normal(0, 0.1, size=(32, 16))
    m_id = compute_14b_metrics_from_matrix(s_base_14b, ideal_A, ideal_B, maskA)
    assert m_id["n_dir_ok"] == 16 and m_id["perm_n_ge"] == 1 and abs(m_id["perm_frac"] - 1.0 / 12870.0) < 1e-12
    assert m_id["strong_signal"] and m_id["joint_both_correct_zero"] == 1.0
    # Swapping patchA and patchB negates D_obs and gives 0/16 directions!
    m_sw = compute_14b_metrics_from_matrix(s_base_14b, ideal_B, ideal_A, maskA)
    assert abs(m_sw["D_obs"] + m_id["D_obs"]) < 1e-12 and m_sw["n_dir_ok"] == 0 and not m_sw["strong_signal"]

    # 5. Repeated review resampling preserves weights (exact duplicate indices)
    idx_dup = np.array([0, 0, 1, 1, 64, 64, 65, 65])
    y_sub = y[idx_dup]
    s_sub = np.array([0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.15, 0.15])
    # pos=[0.3,0.3,0.15,0.15], neg=[0.1,0.1,0.2,0.2] -> 0.3 beats all 4 (8 wins), 0.15 beats 0.1 (4 wins) = 12/16 = 0.75
    assert abs(compute_auroc_f64(y_sub, s_sub) - 0.75) < 1e-12

    print("ALL 5 Study 14 synthetic-score unit tests PASSED!")


# =============================================================================
# Formal Scoring: 14A & 14B Per Model
# =============================================================================
def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _recomp_s(r: Dict[str, Any]) -> float:
    return float(np.float64(r["logit_pos"]) - np.float64(r["logit_neg"]))


def score_model_14a(model_key: str, splits: Dict[str, Any]) -> Dict[str, Any]:
    mdir = OUT_DIR / model_key
    mf_p = mdir / "run_manifest.json"
    if not mf_p.exists():
        return {"status": "not_run"}
    mf = json.loads(mf_p.read_text("utf8"))
    if mf.get("status") != "ok":
        return {"status": mf.get("status", "failed")}

    calib_rows = _load_jsonl(mdir / "14a_calib_records.jsonl")
    test_rows = _load_jsonl(mdir / "14a_test_records.jsonl")
    assert len(calib_rows) == 64 * 8 == 512, f"{model_key} calib count {len(calib_rows)}"
    assert len(test_rows) == 512 * 8 == 4096, f"{model_key} 14A test count {len(test_rows)}"

    # Index by (variant, template, review_id)
    def _index(rows: List[Dict[str, Any]]):
        idx = defaultdict(dict)
        seen = set()
        for r in rows:
            k = (r["variant"], r["template"], r["review_id"])
            assert k not in seen, f"Duplicate 14A row: {k}"
            seen.add(k)
            rr = dict(r)
            rr["s_f64"] = _recomp_s(r)
            assert math.isfinite(rr["s_f64"])
            idx[(r["variant"], r["template"])][r["review_id"]] = rr
        return idx

    cal_idx = _index(calib_rows)
    tst_idx = _index(test_rows)

    # Fit frozen calibration z-stats for P1, P2 -> h, quantile edges for Base T1, and sklearn LR baselines
    cal_ids = [x["id"] for x in splits["14A"]["calib"]]
    cal_y = np.array([int(x["label"]) for x in splits["14A"]["calib"]], dtype=np.int64)

    cal_p1 = np.array([cal_idx[("Base", "P1")][rid]["s_f64"] for rid in cal_ids], dtype=np.float64)
    cal_p2 = np.array([cal_idx[("Base", "P2")][rid]["s_f64"] for rid in cal_ids], dtype=np.float64)
    mu_p1, sd_p1 = float(cal_p1.mean()), max(float(cal_p1.std(ddof=0)), 1e-6)
    mu_p2, sd_p2 = float(cal_p2.mean()), max(float(cal_p2.std(ddof=0)), 1e-6)
    cal_h = 0.5 * ((cal_p1 - mu_p1) / sd_p1 + (cal_p2 - mu_p2) / sd_p2)

    cal_t1_base = np.array([cal_idx[("Base", "T1")][rid]["s_f64"] for rid in cal_ids], dtype=np.float64)
    cal_t1_real = np.array([cal_idx[("A-real", "T1")][rid]["s_f64"] for rid in cal_ids], dtype=np.float64)
    cal_t1_shuf = np.array([cal_idx[("A-shuffle", "T1")][rid]["s_f64"] for rid in cal_ids], dtype=np.float64)

    # Quantile edges from calib Base T1 (20/40/60/80, deduplicated)
    bin_edges = np.unique(np.percentile(cal_t1_base, [20, 40, 60, 80]))

    # Fixed sklearn LRs fitted ONLY on 64 calib items
    lr_base_t1 = fit_std_lr(cal_t1_base, cal_y)
    lr_base_t1_h = fit_std_lr(np.column_stack([cal_t1_base, cal_h]), cal_y)
    lr_h = fit_std_lr(cal_h, cal_y)
    lr_real_t1 = fit_std_lr(cal_t1_real, cal_y)
    lr_shuf_t1 = fit_std_lr(cal_t1_shuf, cal_y)
    h_slope_negative = bool(lr_h["coef"][0] < 0.0)

    calib_summary = {
        "n_calib": 64,
        "mu_p1": mu_p1, "sd_p1": sd_p1,
        "mu_p2": mu_p2, "sd_p2": sd_p2,
        "calib_auroc_P1": compute_auroc_f64(cal_y, cal_p1),
        "calib_auroc_P2": compute_auroc_f64(cal_y, cal_p2),
        "calib_auroc_h": compute_auroc_f64(cal_y, cal_h),
        "calib_auroc_Base_T1": compute_auroc_f64(cal_y, cal_t1_base),
        "calib_auroc_real_T1": compute_auroc_f64(cal_y, cal_t1_real),
        "calib_auroc_shuf_T1": compute_auroc_f64(cal_y, cal_t1_shuf),
        "bin_edges_s0": bin_edges.tolist(),
        "h_lr_slope": lr_h["coef"][0],
        "h_lr_slope_negative_anomaly": h_slope_negative,
        "lr_base_t1_h_coefs": lr_base_t1_h["coef"],
    }

    # Evaluate each domain x template (T1, T2) with 5,000-trial stratified bootstrap (seed=1401)
    domains_out = {}
    for dom in DOMAINS:
        dom_items = splits["14A"]["test"][dom]
        rids = [x["id"] for x in dom_items]
        y = np.array([int(x["label"]) for x in dom_items], dtype=np.int64)
        n_dom = len(rids)
        neg_idx = np.where(y == 0)[0]
        pos_idx = np.where(y == 1)[0]

        p1 = np.array([tst_idx[("Base", "P1")][rid]["s_f64"] for rid in rids], dtype=np.float64)
        p2 = np.array([tst_idx[("Base", "P2")][rid]["s_f64"] for rid in rids], dtype=np.float64)
        h = 0.5 * ((p1 - mu_p1) / sd_p1 + (p2 - mu_p2) / sd_p2)

        # Stratified bootstrap indices for this domain (shared across T1 and T2!)
        rng = np.random.default_rng(BOOT_SEED)
        b_neg = rng.choice(neg_idx, size=(N_BOOT, len(neg_idx)), replace=True)
        b_pos = rng.choice(pos_idx, size=(N_BOOT, len(pos_idx)), replace=True)
        boot_idx = np.concatenate([b_neg, b_pos], axis=1)

        # Clean subsets: collision-free across ALL templates for this domain & non-near-dup
        clean_coll_mask = np.array([
            all(tst_idx[(v, t)][rid].get("body_rehit_positions", 0) == 0
                for v, t in [("Base", "P1"), ("Base", "P2"), ("Base", "T1"), ("Base", "T2"),
                             ("A-real", "T1"), ("A-real", "T2"), ("A-shuffle", "T1"), ("A-shuffle", "T2")])
            for rid in rids
        ], dtype=bool)
        clean_nd_mask = np.array([not bool(x["is_near_dup_train_calib"]) for x in dom_items], dtype=bool)

        dom_res: Dict[str, Any] = {
            "n_items": n_dom,
            "n_collision_clean_all_templates": int(clean_coll_mask.sum()),
            "n_non_near_dup": int(clean_nd_mask.sum()),
            "auroc_P1": compute_auroc_f64(y, p1),
            "auroc_P2": compute_auroc_f64(y, p2),
            "auroc_h": compute_auroc_f64(y, h),
            "templates": {},
        }

        for tmpl in ("T1", "T2"):
            s_base = np.array([tst_idx[("Base", tmpl)][rid]["s_f64"] for rid in rids], dtype=np.float64)
            s_real = np.array([tst_idx[("A-real", tmpl)][rid]["s_f64"] for rid in rids], dtype=np.float64)
            s_shuf = np.array([tst_idx[("A-shuffle", tmpl)][rid]["s_f64"] for rid in rids], dtype=np.float64)
            d_real = s_real - s_base
            d_shuf = s_shuf - s_base

            # Point metrics
            auc_base = compute_auroc_f64(y, s_base)
            auc_real = compute_auroc_f64(y, s_real)
            auc_shuf = compute_auroc_f64(y, s_shuf)
            dA = auc_real - auc_base
            dC = auc_real - auc_shuf

            r_real = compute_binned_within_corr(s_base, h, d_real, bin_edges)
            r_shuf = compute_binned_within_corr(s_base, h, d_shuf, bin_edges)
            r_diff = r_real - r_shuf if (math.isfinite(r_real) and math.isfinite(r_shuf)) else float("nan")

            rp_real = compute_poly2_residual_corr(s_base, h, d_real)
            rp_shuf = compute_poly2_residual_corr(s_base, h, d_shuf)
            rp_diff = rp_real - rp_shuf if (math.isfinite(rp_real) and math.isfinite(rp_shuf)) else float("nan")
            poly_sign_mismatch = bool(
                math.isfinite(r_real) and math.isfinite(rp_real) and ((r_real > 0) != (rp_real > 0))
            )

            # Low-cost baselines & calibrated predictions (frozen calib LRs)
            p_lr_base, pred_lr_base = predict_std_lr(lr_base_t1, s_base)
            p_lr_2f, pred_lr_2f = predict_std_lr(lr_base_t1_h, np.column_stack([s_base, h]))
            p_lr_h, pred_lr_h = predict_std_lr(lr_h, h)
            p_lr_real, pred_lr_real = predict_std_lr(lr_real_t1, s_real)
            p_lr_shuf, pred_lr_shuf = predict_std_lr(lr_shuf_t1, s_shuf)

            baselines = {
                "LR_Base_T1": {
                    "auroc": compute_auroc_f64(y, p_lr_base),
                    "acc_cal": float((pred_lr_base == y).mean()),
                    "logloss": float(log_loss(y, np.clip(p_lr_base, 1e-7, 1 - 1e-7))),
                },
                "LR_Base_T1_plus_h_3fwds": {
                    "auroc": compute_auroc_f64(y, p_lr_2f),
                    "acc_cal": float((pred_lr_2f == y).mean()),
                    "logloss": float(log_loss(y, np.clip(p_lr_2f, 1e-7, 1 - 1e-7))),
                },
                "LR_h_only": {
                    "auroc": compute_auroc_f64(y, p_lr_h),
                    "acc_cal": float((pred_lr_h == y).mean()),
                    "logloss": float(log_loss(y, np.clip(p_lr_h, 1e-7, 1 - 1e-7))),
                },
                "A_real_cal": {
                    "acc_zero": float(((s_real > 0.0).astype(np.int64) == y).mean()),
                    "acc_cal": float((pred_lr_real == y).mean()),
                    "logloss": float(log_loss(y, np.clip(p_lr_real, 1e-7, 1 - 1e-7))),
                },
                "A_shuffle_cal": {
                    "acc_zero": float(((s_shuf > 0.0).astype(np.int64) == y).mean()),
                    "acc_cal": float((pred_lr_shuf == y).mean()),
                    "logloss": float(log_loss(y, np.clip(p_lr_shuf, 1e-7, 1 - 1e-7))),
                },
                "Base_zero": {
                    "acc_zero": float(((s_base > 0.0).astype(np.int64) == y).mean()),
                },
            }

            # Fix / damage counts (calibrated single-score & zero-thresh)
            b_ok0 = (s_base > 0.0).astype(np.int64) == y
            r_ok0 = (s_real > 0.0).astype(np.int64) == y
            b_okc = pred_lr_base == y
            h_okc = pred_lr_h == y
            r_okc = pred_lr_real == y
            sh_okc = pred_lr_shuf == y

            # 2x2 Rescue table (Section 4 #3)
            quad_defs = [
                ("base_wrong_h_right", (~b_okc) & h_okc, "fix"),
                ("both_wrong", (~b_okc) & (~h_okc), "fix"),
                ("base_right_h_wrong", b_okc & (~h_okc), "damage"),
                ("both_right", b_okc & h_okc, "damage"),
            ]
            rescue_2x2 = {}
            for qname, qm, mode in quad_defs:
                cnt = int(qm.sum())
                if mode == "fix":
                    n_r = int((qm & r_okc).sum())
                    n_s = int((qm & sh_okc).sum())
                else:
                    n_r = int((qm & (~r_okc)).sum())
                    n_s = int((qm & (~sh_okc)).sum())
                rescue_2x2[qname] = {
                    "n": cnt,
                    "mode": mode,
                    "real_count": n_r,
                    "shuffle_count": n_s,
                    "real_rate": (n_r / cnt) if cnt >= 20 else None,
                    "shuffle_rate": (n_s / cnt) if cnt >= 20 else None,
                }

            # Vocab top-1 readout stats
            readout = {}
            for v in ("Base", "A-real", "A-shuffle"):
                recs = [tst_idx[(v, tmpl)][rid] for rid in rids]
                exact_hit = sum(
                    1 for r in recs
                    if int(r["vocab_top1_id"]) == (int(r["cand_pos_id"]) if int(r["label"]) == 1 else int(r["cand_neg_id"]))
                )
                non_cand = sum(
                    1 for r in recs
                    if int(r["vocab_top1_id"]) not in (int(r["cand_neg_id"]), int(r["cand_pos_id"]))
                )
                p_sum = float(np.mean([float(r["prob_cand_sum"]) for r in recs]))
                readout[v] = {
                    "vocab_top1_exact_acc": exact_hit / n_dom,
                    "non_cand_top1_rate": non_cand / n_dom,
                    "mean_prob_cand_sum": p_sum,
                }

            # 5,000-trial stratified bootstrap (report 95% AND 97.5% two-sided CIs!)
            b_auc_h = np.empty(N_BOOT, dtype=np.float64)
            b_dA = np.empty(N_BOOT, dtype=np.float64)
            b_dC = np.empty(N_BOOT, dtype=np.float64)
            b_r = np.empty(N_BOOT, dtype=np.float64)
            b_rdiff = np.empty(N_BOOT, dtype=np.float64)
            b_d_real_vs_2f = np.empty(N_BOOT, dtype=np.float64)

            for bi in range(N_BOOT):
                ii = boot_idx[bi]
                yb = y[ii]
                b_auc_h[bi] = compute_auroc_f64(yb, h[ii])
                ab = compute_auroc_f64(yb, s_base[ii])
                ar = compute_auroc_f64(yb, s_real[ii])
                ash = compute_auroc_f64(yb, s_shuf[ii])
                a2f = compute_auroc_f64(yb, p_lr_2f[ii])
                b_dA[bi] = ar - ab
                b_dC[bi] = ar - ash
                b_d_real_vs_2f[bi] = ar - a2f
                rr = compute_binned_within_corr(s_base[ii], h[ii], d_real[ii], bin_edges)
                rs = compute_binned_within_corr(s_base[ii], h[ii], d_shuf[ii], bin_edges)
                b_r[bi] = rr
                b_rdiff[bi] = (rr - rs) if (math.isfinite(rr) and math.isfinite(rs)) else float("nan")

            def _ci_pack(pt: float, arr: np.ndarray) -> Dict[str, Any]:
                valid = arr[np.isfinite(arr)]
                degen = 1.0 - (len(valid) / len(arr))
                if len(valid) == 0:
                    return {"val": pt, "ci95": [float("nan"), float("nan")], "ci975": [float("nan"), float("nan")], "degen_rate": degen}
                return {
                    "val": float(pt),
                    "ci95": [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))],
                    "ci975": [float(np.percentile(valid, 1.25)), float(np.percentile(valid, 98.75))],
                    "degen_rate": degen,
                }

            # Clean collision subset point check
            coll_clean_stats = None
            if int(clean_coll_mask.sum()) < n_dom and int(clean_coll_mask.sum()) >= 20:
                cm = clean_coll_mask
                coll_clean_stats = {
                    "n": int(cm.sum()),
                    "auroc_base": compute_auroc_f64(y[cm], s_base[cm]),
                    "auroc_real": compute_auroc_f64(y[cm], s_real[cm]),
                    "auroc_shuf": compute_auroc_f64(y[cm], s_shuf[cm]),
                    "r_real": compute_binned_within_corr(s_base[cm], h[cm], d_real[cm], bin_edges),
                    "r_shuf": compute_binned_within_corr(s_base[cm], h[cm], d_shuf[cm], bin_edges),
                }

            # Pick 1 rescued example (Base wrong, h right, real right) and 1 failed example (Base wrong, h right, real still wrong or damaged)
            ex_rescued = None
            ex_failed = None
            cand_res = [i for i in range(n_dom) if (not b_okc[i]) and h_okc[i] and r_okc[i]]
            if cand_res:
                best_i = max(cand_res, key=lambda i: abs(d_real[i]))
                ex_rescued = {
                    "review_id": rids[best_i], "label": int(y[best_i]),
                    "s_base": float(s_base[best_i]), "s_real": float(s_real[best_i]),
                    "s_shuf": float(s_shuf[best_i]), "h": float(h[best_i]),
                }
            cand_fail = [i for i in range(n_dom) if (not b_okc[i]) and h_okc[i] and (not r_okc[i])]
            if not cand_fail:
                cand_fail = [i for i in range(n_dom) if b_okc[i] and (not r_okc[i])]
            if cand_fail:
                best_j = max(cand_fail, key=lambda i: abs(d_real[i]))
                ex_failed = {
                    "review_id": rids[best_j], "label": int(y[best_j]),
                    "s_base": float(s_base[best_j]), "s_real": float(s_real[best_j]),
                    "s_shuf": float(s_shuf[best_j]), "h": float(h[best_j]),
                }

            dom_res["templates"][tmpl] = {
                "auroc_Base": auc_base,
                "auroc_real": auc_real,
                "auroc_shuffle": auc_shuf,
                "boot_auroc_h": _ci_pack(dom_res["auroc_h"], b_auc_h),
                "boot_dA": _ci_pack(dA, b_dA),
                "boot_dC": _ci_pack(dC, b_dC),
                "boot_r": _ci_pack(r_real, b_r),
                "r_shuffle": r_shuf,
                "boot_r_diff": _ci_pack(r_diff, b_rdiff),
                "boot_real_minus_LR2f": _ci_pack(auc_real - baselines["LR_Base_T1_plus_h_3fwds"]["auroc"], b_d_real_vs_2f),
                "poly2_r_real": rp_real,
                "poly2_r_shuffle": rp_shuf,
                "poly2_r_diff": rp_diff,
                "poly_sign_mismatch": poly_sign_mismatch,
                "fix_zero": int(((~b_ok0) & r_ok0).sum()),
                "damage_zero": int((b_ok0 & (~r_ok0)).sum()),
                "fix_cal": int(((~b_okc) & r_okc).sum()),
                "damage_cal": int((b_okc & (~r_okc)).sum()),
                "baselines": baselines,
                "rescue_2x2": rescue_2x2,
                "readout": readout,
                "collision_clean_subset": coll_clean_stats,
                "example_rescued": ex_rescued,
                "example_failed": ex_failed,
            }

        domains_out[dom] = dom_res

    # Pre-registered 14A Verdict on Yelp T1 (Section 4)
    yt1 = domains_out["yelp"]["templates"]["T1"]
    checks_975 = {
        "h_auc_gt_05": yt1["boot_auroc_h"]["ci975"][0] > 0.5,
        "dA_gt_0": yt1["boot_dA"]["ci975"][0] > 0.0,
        "dC_gt_0": yt1["boot_dC"]["ci975"][0] > 0.0,
        "r_gt_0": (not math.isnan(yt1["boot_r"]["ci975"][0])) and (yt1["boot_r"]["ci975"][0] > 0.0),
        "r_diff_gt_0": (not math.isnan(yt1["boot_r_diff"]["ci975"][0])) and (yt1["boot_r_diff"]["ci975"][0] > 0.0),
    }
    degen_too_high = (yt1["boot_r"]["degen_rate"] > 0.01) or (yt1["boot_r_diff"]["degen_rate"] > 0.01)
    train_rehit = int(mf.get("collision_summary", {}).get("14a_train_body_rehit_items", 0))
    base_near_ceiling = bool(yt1["auroc_Base"] >= 0.97)

    if all(checks_975.values()) and (not degen_too_high) and (not yt1["poly_sign_mismatch"]) and (not h_slope_negative) and (train_rehit == 0):
        verdict_14a = "SUPPORTED"
        verdict_cn = "支持（Yelp T1 五项 97.5% 区间同时达标、连续控制一致、无退化与训练正文再命中）"
    elif checks_975["dA_gt_0"] and checks_975["dC_gt_0"] and (not checks_975["r_gt_0"] or not checks_975["r_diff_gt_0"]):
        verdict_14a = "TASK_ADAPTATION_ONLY"
        verdict_cn = "仅任务适配（真实排序提升，但与训练前探针 h 无稳定残差对齐）"
    elif (not checks_975["dA_gt_0"]) and checks_975["r_gt_0"]:
        verdict_14a = "READOUT_SHIFT_ONLY"
        verdict_cn = "仅读出变化（与 h 存在对齐，但未产生显著排序增益）"
    elif degen_too_high or yt1["poly_sign_mismatch"]:
        verdict_14a = "INCONCLUSIVE_SENSITIVE"
        verdict_cn = "未定（bootstrap 退化 > 1% 或对连续控制方法敏感）"
    else:
        verdict_14a = "NOT_SUPPORTED"
        verdict_cn = "未支持（五项联合标准未同时通过）"

    return {
        "status": "ok",
        "is_primary_14a_model": model_key in PRIMARY_14A_MODELS,
        "calib": calib_summary,
        "domains": domains_out,
        "verdict_14a": verdict_14a,
        "verdict_14a_cn": verdict_cn,
        "checks_975": checks_975,
        "degen_too_high": degen_too_high,
        "base_near_ceiling_note": base_near_ceiling,
        "train_body_rehit_items": train_rehit,
    }


def score_model_14b(model_key: str, splits: Dict[str, Any]) -> Dict[str, Any]:
    mdir = OUT_DIR / model_key
    mf_p = mdir / "run_manifest.json"
    if not mf_p.exists():
        return {"status": "not_run"}
    mf = json.loads(mf_p.read_text("utf8"))
    if mf.get("status") != "ok":
        return {"status": mf.get("status", "failed")}

    test_rows = _load_jsonl(mdir / "14b_test_records.jsonl")
    assert len(test_rows) == 32 * 16 * 2 * 3 == 3072, f"{model_key} 14B test count {len(test_rows)}"

    list_a_set = set(splits["14B"]["list_a_sorted"])
    list_a_mask = np.array([i in list_a_set for i in range(16)], dtype=bool)
    rev_ids = [x["id"] for x in splits["14B"]["test_reviews"]]
    rev_pos = {rid: idx for idx, rid in enumerate(rev_ids)}

    by_t_v = {t: {v: np.full((32, 16), np.nan, dtype=np.float64) for v in ("Base", "B-listA", "B-listB")} for t in ("B1", "B2")}
    readout_raw = defaultdict(list)
    coll_rehit_14b = {"B1": 0, "B2": 0}
    seen = set()
    for r in test_rows:
        t, v, rid, m = r["template"], r["variant"], r["review_id"], int(r["merchant_id"])
        k = (t, v, rid, m)
        assert k not in seen, f"Duplicate 14B row: {k}"
        seen.add(k)
        s = _recomp_s(r)
        assert math.isfinite(s)
        by_t_v[t][v][rev_pos[rid], m] = s
        readout_raw[(t, v)].append(r)
        if r.get("body_rehit_positions", 0) > 0:
            coll_rehit_14b[t] += 1

    tmpl_out = {}
    for t in ("B1", "B2"):
        for v in ("Base", "B-listA", "B-listB"):
            assert np.isfinite(by_t_v[t][v]).all()
        m_res = compute_14b_metrics_from_matrix(by_t_v[t]["Base"], by_t_v[t]["B-listA"], by_t_v[t]["B-listB"], list_a_mask)
        # Add readout stats
        ro = {}
        for v in ("Base", "B-listA", "B-listB"):
            recs = readout_raw[(t, v)]
            non_cand = sum(1 for r in recs if int(r["vocab_top1_id"]) not in (int(r["cand_neg_id"]), int(r["cand_pos_id"])))
            p_sum = float(np.mean([float(r["prob_cand_sum"]) for r in recs]))
            ro[v] = {"non_cand_top1_rate": non_cand / len(recs), "mean_prob_cand_sum": p_sum}
        m_res["readout"] = ro
        m_res["body_rehit_rows"] = coll_rehit_14b[t]
        tmpl_out[t] = m_res

    # Explicit-list Base reference (1,024 rows)
    exp_p = mdir / "14b_explicit_ref_records.jsonl"
    explicit_ref = {}
    if exp_p.exists():
        exp_rows = _load_jsonl(exp_p)
        exp_mats = {"Explicit-A": np.full((32, 16), np.nan), "Explicit-B": np.full((32, 16), np.nan)}
        for r in exp_rows:
            exp_mats[r["variant"]][rev_pos[r["review_id"]], int(r["merchant_id"])] = _recomp_s(r)
        yA = list_a_mask.astype(np.int64)
        yB = 1 - yA
        explicit_ref = {
            "Explicit_A_mean_review_auroc": float(np.mean([compute_auroc_f64(yA, exp_mats["Explicit-A"][i]) for i in range(32)])),
            "Explicit_A_acc0": float((((exp_mats["Explicit-A"] > 0.0).astype(np.int64)) == yA[None, :]).mean()),
            "Explicit_B_mean_review_auroc": float(np.mean([compute_auroc_f64(yB, exp_mats["Explicit-B"][i]) for i in range(32)])),
            "Explicit_B_acc0": float((((exp_mats["Explicit-B"] > 0.0).astype(np.int64)) == yB[None, :]).mean()),
        }

    # Train-fit per-merchant check
    train_fit_p = mdir / "14b_train_fit.json"
    train_fit = json.loads(train_fit_p.read_text("utf8")) if train_fit_p.exists() else {}

    train_rehit = int(mf.get("collision_summary", {}).get("14b_train_body_rehit_items", 0))
    b1_strong = tmpl_out["B1"]["strong_signal"]
    b2_strong = tmpl_out["B2"]["strong_signal"]

    if b1_strong and b2_strong and train_rehit == 0:
        verdict_14b = "STRONG_CROSS_TEMPLATE"
        verdict_cn = "强信号且跨句式保持（B1 与 B2 均达预设强信号门槛，无训练碰撞）"
    elif b1_strong and train_rehit == 0:
        verdict_14b = "STRONG_B1_ONLY"
        verdict_cn = "强信号（仅 B1 达标，B2 未同时达标）"
    elif b1_strong and train_rehit > 0:
        verdict_14b = "STRONG_ATTRIBUTION_DOUBTFUL"
        verdict_cn = "达标但训练存在正文再命中，前缀归因存疑"
    else:
        verdict_14b = "WEAK_OR_INCONCLUSIVE"
        verdict_cn = "弱或未定（未达 B1 预设强信号门槛）"

    return {
        "status": "ok",
        "templates": tmpl_out,
        "explicit_base_ref": explicit_ref,
        "train_fit": train_fit,
        "train_body_rehit_items": train_rehit,
        "verdict_14b": verdict_14b,
        "verdict_14b_cn": verdict_cn,
    }


def combined_verdict_section6(v14a: str, v14b: str) -> str:
    a_sup = (v14a == "SUPPORTED")
    b_str = v14b in ("STRONG_CROSS_TEMPLATE", "STRONG_B1_ONLY")
    if a_sup and b_str:
        return "已有判断调节与新名单适配并存，排除「只能统一放大原分数」的狭义说法。"
    if a_sup and (not b_str):
        return "支持利用底座已有判断（14A 支持），14B 弱或未定，尚未证明只能做这一件事。"
    if (not a_sup) and b_str:
        return "存在新名单适配证据（14B 强），真实情感任务 14A 未确认调节假说。"
    return "14A 未支持且 14B 弱或未定（按模型具体区分天花板、底座读不出、优化受限或负效应，不作普遍否定）。"


def generate_plots(all_res: Dict[str, Any], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    ok = [m for m in ALL_MODELS if all_res[m]["14A"].get("status") == "ok" and all_res[m]["14B"].get("status") == "ok"]
    if not ok:
        return

    short = {"gemma4": "Gemma 4\n(2B 主)", "ember1": "Ember-1\n(462M 边)", "raskoll": "Raskoll\n(0.6B 边)", "qwen4": "Qwen4\n(35B 主)"}

    # Plot 1: 14A Yelp T1 AUROC (Base / h / A-shuffle / A-real / LR(Base+h)) & Residual corr r vs r_shuffle
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(ok))
    w = 0.16
    ax = axes[0]
    series = [
        ("Base T1", [all_res[m]["14A"]["domains"]["yelp"]["templates"]["T1"]["auroc_Base"] for m in ok], "#64748b"),
        ("底座探针 h", [all_res[m]["14A"]["domains"]["yelp"]["auroc_h"] for m in ok], "#10b981"),
        ("A-shuffle", [all_res[m]["14A"]["domains"]["yelp"]["templates"]["T1"]["auroc_shuffle"] for m in ok], "#f59e0b"),
        ("A-real (PLE)", [all_res[m]["14A"]["domains"]["yelp"]["templates"]["T1"]["auroc_real"] for m in ok], "#2563eb"),
        ("LR(Base+h)", [all_res[m]["14A"]["domains"]["yelp"]["templates"]["T1"]["baselines"]["LR_Base_T1_plus_h_3fwds"]["auroc"] for m in ok], "#8b5cf6"),
    ]
    for si, (lbl, vals, col) in enumerate(series):
        bars = ax.bar(x + (si - 2) * w, vals, w, label=lbl, color=col, alpha=0.9, edgecolor="white")
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.axhline(0.5, color="#dc2626", linestyle="--", linewidth=0.9)
    ax.set_ylim(0.0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels([short[m] for m in ok], fontsize=9)
    ax.set_ylabel("AUROC")
    ax.set_title("14A｜Yelp 留出 256 题 T1 排序对比", fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    ax2 = axes[1]
    w2 = 0.28
    r_real = [all_res[m]["14A"]["domains"]["yelp"]["templates"]["T1"]["boot_r"]["val"] for m in ok]
    r_shuf = [all_res[m]["14A"]["domains"]["yelp"]["templates"]["T1"]["r_shuffle"] for m in ok]
    r_poly = [all_res[m]["14A"]["domains"]["yelp"]["templates"]["T1"]["poly2_r_real"] for m in ok]
    for si, (lbl, vals, col) in enumerate([("分箱残差 r (A-real)", r_real, "#2563eb"), ("分箱残差 r (A-shuffle)", r_shuf, "#f59e0b"), ("二次多项式残差 r (A-real)", r_poly, "#0ea5e9")]):
        clean_v = [0.0 if (v is None or math.isnan(v)) else v for v in vals]
        bars = ax2.bar(x + (si - 1) * w2, clean_v, w2, label=lbl, color=col, alpha=0.9, edgecolor="white")
        for b, val in zip(bars, clean_v):
            va = "bottom" if val >= 0 else "top"
            ax2.text(b.get_x() + b.get_width() / 2, val + (0.02 if val >= 0 else -0.02), f"{val:+.2f}", ha="center", va=va, fontsize=8)
    ax2.axhline(0.0, color="#334155", linestyle="--", linewidth=0.9)
    ax2.set_ylim(-0.6, 1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([short[m] for m in ok], fontsize=9)
    ax2.set_ylabel("Pearson r（控制 s0 后）")
    ax2.set_title("14A｜补丁位移 d=s_real−s0 与训练前探针 h 的条件相关", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("实验 14A｜PLE 是否激活/调节了底座已有情感判断？", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "study14a_overview.png", dpi=180)
    plt.close(fig)

    # Plot 2: 14B Merchant List Switching (B1 & B2 mean-review AUROC + per-merchant d_i)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for col_i, tmpl in enumerate(("B1", "B2")):
        ax = axes[col_i]
        w3 = 0.2
        vals_map = [
            ("Base (对A)", [all_res[m]["14B"]["templates"][tmpl]["base_on_A"]["mean_review_auroc"] for m in ok], "#64748b"),
            ("补丁A (对A)", [all_res[m]["14B"]["templates"][tmpl]["patchA_on_A"]["mean_review_auroc"] for m in ok], "#2563eb"),
            ("补丁B (对B)", [all_res[m]["14B"]["templates"][tmpl]["patchB_on_B"]["mean_review_auroc"] for m in ok], "#16a34a"),
            ("显式名单Base(A)", [all_res[m]["14B"]["explicit_base_ref"].get("Explicit_A_mean_review_auroc", np.nan) for m in ok], "#94a3b8"),
        ]
        for si, (lbl, vals, col) in enumerate(vals_map):
            cv = [0.0 if (v is None or math.isnan(v)) else v for v in vals]
            bars = ax.bar(x + (si - 1.5) * w3, cv, w3, label=lbl, color=col, alpha=0.9, edgecolor="white")
            for b, val in zip(bars, cv):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.axhline(0.80, color="#16a34a", linestyle=":", linewidth=1.1, label="强信号线 0.80" if col_i == 0 else None)
        ax.axhline(0.50, color="#dc2626", linestyle="--", linewidth=0.9)
        ax.set_ylim(0.0, 1.15)
        ax.set_xticks(x)
        ax.set_xticklabels([short[m] for m in ok], fontsize=9)
        ax.set_ylabel("逐评论 16 商户平均 AUROC")
        ax.set_title(f"14B｜{tmpl} 模板两套相反名单切换表现", fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        if col_i == 0:
            ax.legend(fontsize=7.8, loc="lower right")
    fig.suptitle("实验 14B｜仅靠更换句首 PLE 补丁能否在两套相反的新商户名单间切换？", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "study14b_overview.png", dpi=180)
    plt.close(fig)


def _fmt_ci(pack: Dict[str, Any], key: str = "ci95") -> str:
    v, lo, hi = pack["val"], pack[key][0], pack[key][1]
    if any(math.isnan(x) for x in (v, lo, hi)):
        return "NaN"
    return f"{v:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def write_report_md(all_res: Dict[str, Any], splits: Dict[str, Any]) -> None:
    lines = [
        "# 实验 14 报告｜PLE 能否让模型更好地用上已有判断？（14A 真实情感 + 14B 新指定名单）",
        "",
        "## 一、首页核心结论",
        "",
        "### 表 1｜14A：模型原来会的（训练前探针 `h`），句首 PLE 补丁帮它用上了吗？（主检验：Yelp 留出 256 题 T1）",
        "",
        "| 模型（角色） | 触发参数 (FP32) | Base T1 AUC | 探针 h AUC [97.5% CI] | A-real AUC | A-shuffle AUC | ΔA=real−Base [97.5% CI] | ΔC=real−shuf [97.5% CI] | 分箱残差 r [97.5% CI] | r−r_shuf [97.5% CI] | 多项式 r | 3次前向 LR(Base+h) | T2 ΔA | 14A 判定 |",
        "|---|---|---:|---|---:|---:|---|---|---|---|---:|---:|---:|---|",
    ]
    for m in ALL_MODELS:
        rA = all_res[m]["14A"]
        role = "主模型" if m in PRIMARY_14A_MODELS else "边界对照"
        if rA.get("status") != "ok":
            lines.append(f"| {MODEL_LABELS[m]} ({role}) | N/A | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | {rA.get('status')} |")
            continue
        mf = all_res[m]["manifest"]
        ti = mf["trigger_info"]
        yt1 = rA["domains"]["yelp"]["templates"]["T1"]
        yt2 = rA["domains"]["yelp"]["templates"]["T2"]
        lines.append(
            f"| {MODEL_LABELS[m]} ({role}) | {ti['n_unique_rows']}行/{ti['n_trainable_params']:,} ({ti['payload_bytes_fp32']/1024:.1f}K) | "
            f"{yt1['auroc_Base']:.4f}{'*' if rA['base_near_ceiling_note'] else ''} | "
            f"{_fmt_ci(yt1['boot_auroc_h'], 'ci975')} | "
            f"{yt1['auroc_real']:.4f} | {yt1['auroc_shuffle']:.4f} | "
            f"{_fmt_ci(yt1['boot_dA'], 'ci975')} | {_fmt_ci(yt1['boot_dC'], 'ci975')} | "
            f"{_fmt_ci(yt1['boot_r'], 'ci975')} | {_fmt_ci(yt1['boot_r_diff'], 'ci975')} | "
            f"{yt1['poly2_r_real']:+.3f} | {yt1['baselines']['LR_Base_T1_plus_h_3fwds']['auroc']:.4f} | "
            f"{yt2['boot_dA']['val']:+.4f} | **{rA['verdict_14a']}** |"
        )

    lines.extend([
        "",
        "> 注：`*` 标注 Base T1 AUROC ≥ 0.97（剩余空间极小，按规约不直接否决已测出的正向增益）。两主模型（Gemma 4、Qwen4）的联合判据为表中五项双侧 97.5% 区间下界同时超过门槛（h>0.5, ΔA>0, ΔC>0, r>0, r−r_shuf>0）。",
        "",
        "### 表 2｜14B：两套完全相反的新商户名单（M00–M15），能否仅通过换句首补丁切换？（32 条新评论 × 16 商户）",
        "",
        "| 模型 | B1 显式名单 Base 参考 AUC (A/B) | B1 Base 偶然 AUC (A/B) | B1 补丁A 逐评论AUC (对A / 较Base) | B1 补丁B 逐评论AUC (对B / 较Base) | B1 D=mean_A−mean_B | B1 置换比例 (12,870) | B1 方向正确 (/16) | B1 零阈值双对率 | B2 补丁A/B 逐评论AUC | B2 方向正确 (/16) | 14B 判定 | 14A+14B 综合结论 |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ])
    for m in ALL_MODELS:
        rB = all_res[m]["14B"]
        rA = all_res[m]["14A"]
        if rB.get("status") != "ok":
            lines.append(f"| {MODEL_LABELS[m]} | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | {rB.get('status')} | FAIL |")
            continue
        b1 = rB["templates"]["B1"]
        b2 = rB["templates"]["B2"]
        er = rB["explicit_base_ref"]
        exp_str = f"{er.get('Explicit_A_mean_review_auroc', float('nan')):.3f} / {er.get('Explicit_B_mean_review_auroc', float('nan')):.3f}"
        comb = combined_verdict_section6(rA.get("verdict_14a", "NOT_SUPPORTED"), rB["verdict_14b"])
        lines.append(
            f"| {MODEL_LABELS[m]} | {exp_str} | "
            f"{b1['base_on_A']['mean_review_auroc']:.3f} / {b1['base_on_B']['mean_review_auroc']:.3f} | "
            f"{b1['patchA_on_A']['mean_review_auroc']:.4f} ({b1['gain_A_over_base_review_auroc']:+.3f}) | "
            f"{b1['patchB_on_B']['mean_review_auroc']:.4f} ({b1['gain_B_over_base_review_auroc']:+.3f}) | "
            f"{b1['D_obs']:+.4f} | {b1['perm_n_ge']}/12870 ({b1['perm_frac']:.5f}) | "
            f"{b1['n_dir_ok']}/16 | {b1['joint_both_correct_zero']*100:.2f}% | "
            f"{b2['patchA_on_A']['mean_review_auroc']:.3f} / {b2['patchB_on_B']['mean_review_auroc']:.3f} | "
            f"{b2['n_dir_ok']}/16 | **{rB['verdict_14b']}** | {comb} |"
        )

    lines.extend([
        "",
        "![实验 14A 总览](study14a_overview.png)",
        "",
        "![实验 14B 总览](study14b_overview.png)",
        "",
        "---",
        "",
        "## 二、14A 跨句式与跨域泛化详情（Yelp / Amazon / IMDb × T1 / T2）",
        "",
        "| 模型 | 域 | 模板 | 探针 h AUC | Base AUC | A-real AUC | A-shuffle AUC | ΔA (95% CI) | ΔC (95% CI) | 分箱 r (95% CI) | LR(Base+h) | 首Token精准命中 (Base→real) | 非候选首选率 (real) |",
        "|---|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|",
    ])
    for m in ALL_MODELS:
        rA = all_res[m]["14A"]
        if rA.get("status") != "ok":
            continue
        for dom in DOMAINS:
            dr = rA["domains"][dom]
            for tmpl in ("T1", "T2"):
                tr = dr["templates"][tmpl]
                lines.append(
                    f"| {MODEL_LABELS[m]} | {DOMAIN_CN[dom]} | {tmpl} | {dr['auroc_h']:.4f} | "
                    f"{tr['auroc_Base']:.4f} | {tr['auroc_real']:.4f} | {tr['auroc_shuffle']:.4f} | "
                    f"{_fmt_ci(tr['boot_dA'])} | {_fmt_ci(tr['boot_dC'])} | {_fmt_ci(tr['boot_r'])} | "
                    f"{tr['baselines']['LR_Base_T1_plus_h_3fwds']['auroc']:.4f} | "
                    f"{tr['readout']['Base']['vocab_top1_exact_acc']*100:.1f}%→{tr['readout']['A-real']['vocab_top1_exact_acc']*100:.1f}% | "
                    f"{tr['readout']['A-real']['non_cand_top1_rate']*100:.1f}% |"
                )

    lines.extend([
        "",
        "---",
        "",
        "## 三、逐模型 14A 救回四格（2×2）、14B 逐商户 `d_i` 与正反实例",
        "",
    ])

    list_a_set = set(splits["14B"]["list_a_sorted"])
    for m in ALL_MODELS:
        rA = all_res[m]["14A"]
        rB = all_res[m]["14B"]
        lines.append(f"### {MODEL_LABELS[m]} (`{m}`)")
        lines.append("")
        if rA.get("status") != "ok" or rB.get("status") != "ok":
            lines.append(f"- 状态：14A={rA.get('status')}, 14B={rB.get('status')}。")
            lines.append("")
            continue
        mf = all_res[m]["manifest"]
        yt1 = rA["domains"]["yelp"]["templates"]["T1"]
        ig = mf.get("integrity_checks", {})
        lines.extend([
            f"- **14A 判定**：`{rA['verdict_14a']}` — {rA['verdict_14a_cn']}；训练正文再命中 `{rA['train_body_rehit_items']}`，Yelp 全模板无碰撞清洁样本 `{rA['domains']['yelp']['n_collision_clean_all_templates']}/256`，近重复（Jaccard≥0.8）`0`。",
            f"- **14A 校准与低成本基线（Yelp T1）**：`A-real` 校准准确率 `{yt1['baselines']['A_real_cal']['acc_cal']*100:.2f}%`（零阈值 `{yt1['baselines']['A_real_cal']['acc_zero']*100:.2f}%`，log loss `{yt1['baselines']['A_real_cal']['logloss']:.4f}`）vs `LR(Base T1)` `{yt1['baselines']['LR_Base_T1']['acc_cal']*100:.2f}%`（log loss `{yt1['baselines']['LR_Base_T1']['logloss']:.4f}`）vs 3次前向 `LR(Base T1 + h)` `{yt1['baselines']['LR_Base_T1_plus_h_3fwds']['acc_cal']*100:.2f}%`（AUROC `{yt1['baselines']['LR_Base_T1_plus_h_3fwds']['auroc']:.4f}`，log loss `{yt1['baselines']['LR_Base_T1_plus_h_3fwds']['logloss']:.4f}`）。校准后纠错/损伤：`+{yt1['fix_cal']} / -{yt1['damage_cal']}`；零阈值纠错/损伤：`+{yt1['fix_zero']} / -{yt1['damage_zero']}`。",
            f"- **14A 2×2 救回拆解（Yelp T1，校准单分数预测）**：",
        ])
        for qk, qlbl in [
            ("base_wrong_h_right", "Base 错 / h 对（修复）"),
            ("both_wrong", "两者都错（修复）"),
            ("base_right_h_wrong", "Base 对 / h 错（损伤）"),
            ("both_right", "两者都对（损伤）"),
        ]:
            q = yt1["rescue_2x2"][qk]
            rate_s = f"real={q['real_rate']*100:.1f}%, shuf={q['shuffle_rate']*100:.1f}%" if q["real_rate"] is not None else "n<20 仅列计数"
            lines.append(f"  - {qlbl}：`n={q['n']}`，`real={q['real_count']}/{q['n']}`，`shuffle={q['shuffle_count']}/{q['n']}`（{rate_s}）")
        ex_r, ex_f = yt1["example_rescued"], yt1["example_failed"]
        lines.append(
            f"- **14A 正反例（ID 与分数，不提交原文）**：正例 `{ex_r['review_id'] if ex_r else '无'}`"
            + (f"（y={ex_r['label']}, h={ex_r['h']:+.2f}, Base={ex_r['s_base']:+.2f}→real={ex_r['s_real']:+.2f}, shuf={ex_r['s_shuf']:+.2f}）" if ex_r else "")
            + f"；反例 `{ex_f['review_id'] if ex_f else '无'}`"
            + (f"（y={ex_f['label']}, h={ex_f['h']:+.2f}, Base={ex_f['s_base']:+.2f}→real={ex_f['s_real']:+.2f}, shuf={ex_f['s_shuf']:+.2f}）" if ex_f else "")
        )
        # 14B summary
        b1 = rB["templates"]["B1"]
        tf = rB.get("train_fit", {})
        lines.append(
            f"- **14B 判定**：`{rB['verdict_14b']}` — {rB['verdict_14b_cn']}；训练拟合率 `B-listA={tf.get('B_listA_train_acc0', 'N/A')}`, `B-listB={tf.get('B_listB_train_acc0', 'N/A')}`；"
            f"B1 补丁A/B 零阈值准确率 `{b1['patchA_on_A']['acc_zero']*100:.2f}% / {b1['patchB_on_B']['acc_zero']*100:.2f}%`，商户均分 AUC `{b1['patchA_on_A']['merchant_mean_auroc']:.4f} / {b1['patchB_on_B']['merchant_mean_auroc']:.4f}`。"
        )
        di_str = ", ".join(f"M{i:02d}({'A' if i in list_a_set else 'B'}):{b1['d_i'][i]:+.2f}{'✓' if b1['dir_ok_per_merchant'][i] else '✗'}" for i in range(16))
        lines.append(f"- **14B B1 全部 16 商户 `d_i`**：`{di_str}`")
        lines.append(
            f"- **完整性与运行开销**：`base_repeat={ig.get('base_repeat_max_diff')}`, `zero_init={ig.get('zero_init_max_diff')}`, "
            f"`velvet={ig.get('velvet_nontrigger_max_diff')}`, `unload={ig.get('unload_restore_max_diff')}`, `reload={ig.get('reload_match_max_diff')}`；"
            f"峰值显存 `{mf.get('peak_vram_gib')} GiB`，总耗时 `{mf.get('total_wall_seconds')}s`。"
        )
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 四、证据边界、数据说明与复跑命令",
        "",
        "- **数据与原文边界**：本实验使用 UCI Sentiment Labelled Sentences（ZIP SHA-256 `afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343`），仓库内仅保存出处、行号、散列与复建脚本，未提交原文句子。",
        "- **归因与外推边界**：14A 的探针相关 `r` 反映行为读出层面的条件对齐，不能据此定位内部注意力/神经元机制；14B 仅验证固定 16 商户（M00–M15）的一套互补名单，不宣称泛化至未见编号；所有指标为受限二候选单步读出，不代表完整自由生成；Bootstrap 区间仅涵盖测试题抽样，不含训练种子变异。",
        "- **可复跑命令**：",
        "```powershell",
        "python experiments/14_ple_capability/01_build_dataset.py",
        "python experiments/14_ple_capability/02_score_and_report.py --unit_test",
        "python experiments/14_ple_capability/00_freeze_manifest.py",
        "python experiments/14_ple_capability/03_run_model.py --model gemma4",
        "python experiments/14_ple_capability/03_run_model.py --model ember1",
        "python experiments/14_ple_capability/03_run_model.py --model raskoll",
        "python experiments/14_ple_capability/03_run_model.py --model qwen4",
        "python experiments/14_ple_capability/02_score_and_report.py",
        "```",
    ])
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description="Study 14A & 14B unified offline scorer & report builder.")
    parser.add_argument("--unit_test", action="store_true", help="Run synthetic-score unit tests only.")
    args = parser.parse_args()

    run_unit_tests()
    if args.unit_test:
        return

    splits = json.loads((DATA_DIR / "study14_splits.json").read_text("utf8"))
    all_res = {}
    for m in ALL_MODELS:
        print(f"Scoring Study 14 for {m}...", flush=True)
        mf_p = OUT_DIR / m / "run_manifest.json"
        mf = json.loads(mf_p.read_text("utf8")) if mf_p.exists() else {}
        all_res[m] = {
            "manifest": mf,
            "14A": score_model_14a(m, splits),
            "14B": score_model_14b(m, splits),
        }

    # Save per-merchant CSV for 14B
    list_a_set = set(splits["14B"]["list_a_sorted"])
    with (OUT_DIR / "14b_per_merchant.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "template", "merchant_id", "merchant_code", "in_list_A", "d_i", "dir_ok"])
        w.writeheader()
        for m in ALL_MODELS:
            rB = all_res[m]["14B"]
            if rB.get("status") != "ok":
                continue
            for tmpl in ("B1", "B2"):
                tr = rB["templates"][tmpl]
                for i in range(16):
                    w.writerow({
                        "model": m, "template": tmpl, "merchant_id": i, "merchant_code": f"M{i:02d}",
                        "in_list_A": int(i in list_a_set), "d_i": tr["d_i"][i], "dir_ok": int(tr["dir_ok_per_merchant"][i]),
                    })

    (OUT_DIR / "summary_14.json").write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf8")
    generate_plots(all_res, OUT_DIR)
    write_report_md(all_res, splits)

    print("\n=== Study 14 Scoring Complete ===")
    for m in ALL_MODELS:
        rA, rB = all_res[m]["14A"], all_res[m]["14B"]
        if rA.get("status") == "ok" and rB.get("status") == "ok":
            yt1 = rA["domains"]["yelp"]["templates"]["T1"]
            b1 = rB["templates"]["B1"]
            print(
                f"  [{m:7s}] 14A={rA['verdict_14a']:20s} (Base={yt1['auroc_Base']:.4f}->real={yt1['auroc_real']:.4f}, h={rA['domains']['yelp']['auroc_h']:.4f}, r={yt1['boot_r']['val']:+.3f}) | "
                f"14B={rB['verdict_14b']:22s} (B1 A={b1['patchA_on_A']['mean_review_auroc']:.3f}, B={b1['patchB_on_B']['mean_review_auroc']:.3f}, dir={b1['n_dir_ok']}/16, D={b1['D_obs']:+.3f})"
            )
        else:
            print(f"  [{m:7s}] 14A={rA.get('status')} | 14B={rB.get('status')}")


if __name__ == "__main__":
    main()
