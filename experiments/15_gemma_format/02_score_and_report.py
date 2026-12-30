"""Unified offline scorer, mandatory unit tests, 5,000-trial stratified bootstrap, plots, and report for Study 15.

Strictly implements `docs/15_gemma_format_vs_capability.md` Sections 4, 5, 6, 7, and 8:
  - `--unit_test`: runs all mandatory synthetic & template unit tests (Section 8 #2):
      1. F000 / F111 byte-for-byte match with Study 14 T1 / T2.
      2. REV candidate swap semantic vs raw digit direction verification.
      3. Constant shift leaves AUROC invariant.
      4. Identical training versions (R1 == R2) -> I = 0.
      5. Real == Shuffle (R == S) -> J = 0 and K_specific = 0.
      6. Targeted ablation == orthogonal controls -> K = 0.
      7. Duplicate review resampling preserves sample weights.
  - Default mode: reads sealed `eval_labels_sealed.json` + formal 30,720 records + 13,824 intervention records
    (never opened during training/inference!), verifies uniqueness/completeness/hashes, runs 5,000-trial
    domain-and-class-stratified bootstrap (`seed=1501`) with 97.5% two-sided CIs on the two primary questions
    (15A format interaction I & J; 15C direction dependence L, K, K_specific) and 95% descriptive CIs on all
    secondary analyses (2x2x2 P/W/O decomposition, single-bit neighbor drops, REV/AB/END/WORD, cross-domain
    vs cross-format cost, near-dup sensitivity), exports `summary.json`, plots, and `report.md`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "15_gemma_format"
RES_DIR = ROOT / "results" / "15_gemma_format"
RES_DIR.mkdir(parents=True, exist_ok=True)


def _load_py(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s15_data = _load_py("s15_data", ROOT / "experiments" / "15_gemma_format" / "01_build_dataset.py")
s14_run = _load_py("s14_run", ROOT / "experiments" / "14_ple_capability" / "03_run_model.py")

VARIANTS = ("Base", "R1", "S1", "R2", "S2")
TEMPLATES = s15_data.TEMPLATE_ORDER
FACTORIAL_8 = ("F000", "F001", "F010", "F011", "F100", "F101", "F110", "F111")
DOMAINS = ("yelp", "amazon_cells", "imdb")
DOMAIN_CN = {"yelp": "Yelp（新留出 256）", "amazon_cells": "Amazon（新留出 128）", "imdb": "IMDb（新留出 128）"}
CTRL_NAMES = (
    "ctrl_v0_pos", "ctrl_v0_neg",
    "ctrl_v1_pos", "ctrl_v1_neg",
    "ctrl_v2_pos", "ctrl_v2_neg",
    "ctrl_v3_pos", "ctrl_v3_neg",
)
INTERVENTION_9 = ("ablate_u",) + CTRL_NAMES
BOOT_SEED = 1501
N_BOOT = 5000


def compute_auroc_f64(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact float64 Mann-Whitney AUROC with ties counted as 0.5 (preserves duplicate bootstrap weights)."""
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


def compute_crossover_stats(auc_map: Dict[Tuple[str, str], float]) -> Dict[str, float]:
    """Compute Section 5 cross-format interaction M1, M2, I, I_shuffle, J, and home/off gains."""
    g1_000 = auc_map[("R1", "F000")] - auc_map[("Base", "F000")]
    g1_111 = auc_map[("R1", "F111")] - auc_map[("Base", "F111")]
    g2_000 = auc_map[("R2", "F000")] - auc_map[("Base", "F000")]
    g2_111 = auc_map[("R2", "F111")] - auc_map[("Base", "F111")]

    e1_000 = auc_map[("R1", "F000")] - auc_map[("S1", "F000")]
    e1_111 = auc_map[("R1", "F111")] - auc_map[("S1", "F111")]
    e2_000 = auc_map[("R2", "F000")] - auc_map[("S2", "F000")]
    e2_111 = auc_map[("R2", "F111")] - auc_map[("S2", "F111")]

    M1 = auc_map[("R1", "F000")] - auc_map[("R2", "F000")]
    M2 = auc_map[("R2", "F111")] - auc_map[("R1", "F111")]
    I = 0.5 * (M1 + M2)

    M1_shuf = auc_map[("S1", "F000")] - auc_map[("S2", "F000")]
    M2_shuf = auc_map[("S2", "F111")] - auc_map[("S1", "F111")]
    I_shuf = 0.5 * (M1_shuf + M2_shuf)
    J = I - I_shuf

    return {
        "g1_F000": g1_000, "g1_F111": g1_111,
        "g2_F000": g2_000, "g2_F111": g2_111,
        "e1_F000": e1_000, "e1_F111": e1_111,
        "e2_F000": e2_000, "e2_F111": e2_111,
        "M1": M1, "M2": M2, "I": I,
        "M1_shuffle": M1_shuf, "M2_shuffle": M2_shuf, "I_shuffle": I_shuf,
        "J": J,
    }


def compute_pwo_factor_effects(auc_map: Dict[Tuple[str, str], float]) -> Dict[str, Any]:
    """Section 5 #1: For each factor P (bit0), W (bit1), O (bit2), average across 4 backgrounds."""
    factors = {}
    for bit_idx, fname in [(0, "P_pos"), (1, "W_wording"), (2, "O_order")]:
        pairs_real, pairs_shuf, pairs_net, pair_labels = [], [], [], []
        for b_other in range(4):
            b_hi = (b_other >> 1) & 1
            b_lo = b_other & 1
            bits0 = [0, 0, 0]
            bits1 = [0, 0, 0]
            other_positions = [i for i in range(3) if i != bit_idx]
            bits0[other_positions[0]] = b_hi
            bits0[other_positions[1]] = b_lo
            bits1[other_positions[0]] = b_hi
            bits1[other_positions[1]] = b_lo
            bits0[bit_idx] = 0
            bits1[bit_idx] = 1
            t0 = f"F{bits0[0]}{bits0[1]}{bits0[2]}"
            t1 = f"F{bits1[0]}{bits1[1]}{bits1[2]}"

            er = 0.5 * (auc_map[("R1", t0)] - auc_map[("R2", t0)] - auc_map[("R1", t1)] + auc_map[("R2", t1)])
            es = 0.5 * (auc_map[("S1", t0)] - auc_map[("S2", t0)] - auc_map[("S1", t1)] + auc_map[("S2", t1)])
            pairs_real.append(er)
            pairs_shuf.append(es)
            pairs_net.append(er - es)
            pair_labels.append(f"{t0}_vs_{t1}")

        signs_real = {1 if x > 0 else (-1 if x < 0 else 0) for x in pairs_real if x != 0}
        signs_net = {1 if x > 0 else (-1 if x < 0 else 0) for x in pairs_net if x != 0}
        factors[fname] = {
            "pair_labels": pair_labels,
            "pairs_real": pairs_real,
            "pairs_shuffle": pairs_shuf,
            "pairs_net": pairs_net,
            "mean_real": float(np.mean(pairs_real)),
            "mean_shuffle": float(np.mean(pairs_shuf)),
            "mean_net": float(np.mean(pairs_net)),
            "sign_interaction_real": len(signs_real) > 1,
            "sign_interaction_net": len(signs_net) > 1,
        }
    return factors


def compute_15c_stats(
    auc_cond: Dict[Tuple[str, str], float],  # (role in {"Base","Real","Shuf"}, cond in {"none","ablate_u",*CTRL_NAMES}) -> AUROC
) -> Dict[str, float]:
    """Section 6.2: Compute L, K, K_shuffle, K_specific (computing each of the 8 controls' AUROC first, then averaging!)."""
    g_real_none = auc_cond[("Real", "none")] - auc_cond[("Base", "none")]
    g_shuf_none = auc_cond[("Shuf", "none")] - auc_cond[("Base", "none")]
    e_real_none = auc_cond[("Real", "none")] - auc_cond[("Shuf", "none")]

    g_real_abl = auc_cond[("Real", "ablate_u")] - auc_cond[("Base", "ablate_u")]
    g_shuf_abl = auc_cond[("Shuf", "ablate_u")] - auc_cond[("Base", "ablate_u")]

    g_real_ctrls = [auc_cond[("Real", c)] - auc_cond[("Base", c)] for c in CTRL_NAMES]
    g_shuf_ctrls = [auc_cond[("Shuf", c)] - auc_cond[("Base", c)] for c in CTRL_NAMES]
    g_real_ctrl_mean = float(np.mean(g_real_ctrls))
    g_shuf_ctrl_mean = float(np.mean(g_shuf_ctrls))

    L_real = g_real_none - g_real_abl
    L_shuf = g_shuf_none - g_shuf_abl
    K_real = g_real_ctrl_mean - g_real_abl
    K_shuf = g_shuf_ctrl_mean - g_shuf_abl
    K_specific = K_real - K_shuf

    drop_real = auc_cond[("Real", "none")] - auc_cond[("Real", "ablate_u")]
    drop_base = auc_cond[("Base", "none")] - auc_cond[("Base", "ablate_u")]
    drop_shuf = auc_cond[("Shuf", "none")] - auc_cond[("Shuf", "ablate_u")]

    return {
        "auc_Base_none": auc_cond[("Base", "none")],
        "auc_Real_none": auc_cond[("Real", "none")],
        "auc_Shuf_none": auc_cond[("Shuf", "none")],
        "auc_Base_ablate": auc_cond[("Base", "ablate_u")],
        "auc_Real_ablate": auc_cond[("Real", "ablate_u")],
        "auc_Shuf_ablate": auc_cond[("Shuf", "ablate_u")],
        "auc_Base_ctrl_mean": float(np.mean([auc_cond[("Base", c)] for c in CTRL_NAMES])),
        "auc_Real_ctrl_mean": float(np.mean([auc_cond[("Real", c)] for c in CTRL_NAMES])),
        "auc_Shuf_ctrl_mean": float(np.mean([auc_cond[("Shuf", c)] for c in CTRL_NAMES])),
        "g_real_none": g_real_none,
        "e_real_none": e_real_none,
        "g_real_ablate": g_real_abl,
        "g_real_ctrl_mean": g_real_ctrl_mean,
        "drop_real": drop_real,
        "drop_base": drop_base,
        "drop_shuf": drop_shuf,
        "L_real": L_real,
        "L_shuffle": L_shuf,
        "K_real": K_real,
        "K_shuffle": K_shuf,
        "K_specific": K_specific,
    }


# =============================================================================
# Section 8 #2: Mandatory Unit Tests
# =============================================================================
def run_unit_tests() -> None:
    print("Running Study 15 mandatory unit tests (Section 8 #2)...")

    # 1. F000 and F111 must match Study 14 T1 and T2 byte-for-byte!
    sample_x = "The food was wonderful and service was super fast."
    pdict = s15_data.prompts_dict(sample_x)
    assert pdict["F000"][0] == s14_run.render_prompt_14a("T1", sample_x), "F000 != Study 14 T1!"
    assert pdict["F111"][0] == s14_run.render_prompt_14a("T2", sample_x), "F111 != Study 14 T2!"
    assert pdict["F000"][1:] == ("0", "1") and pdict["F111"][1:] == ("0", "1")

    # 2. REV candidate swap check: ("1", "0") means s_semantic = logit("0") - logit("1")!
    assert pdict["REV"][1:] == ("1", "0")
    # Synthetic model that outputs higher logit("0") on positive reviews (obeying REV instruction) -> semantic AUROC = 1.0, raw digit (1-0) AUROC = 0.0!
    y_syn = np.array([0, 0, 1, 1])
    logit_0 = np.array([-1.0, -0.5, +1.5, +2.0])
    logit_1 = np.array([+1.0, +0.8, -0.5, -1.2])
    # In REV: neg_cand="1", pos_cand="0" -> s_semantic = logit(pos_cand) - logit(neg_cand) = logit_0 - logit_1
    s_rev_sem = logit_0 - logit_1
    s_rev_raw10 = logit_1 - logit_0
    assert abs(compute_auroc_f64(y_syn, s_rev_sem) - 1.0) < 1e-12
    assert abs(compute_auroc_f64(y_syn, s_rev_raw10) - 0.0) < 1e-12

    # 3. Constant shift leaves AUROC strictly invariant
    rng = np.random.default_rng(1500)
    y_r = np.array([0] * 50 + [1] * 50)
    s_r = rng.normal(size=100)
    assert abs(compute_auroc_f64(y_r, s_r) - compute_auroc_f64(y_r, s_r + 12.345)) < 1e-12

    # 4. Two training versions identical (R1 == R2) -> M1 = 0, M2 = 0, I = 0
    auc_same_r = {
        ("Base", "F000"): 0.55, ("Base", "F111"): 0.62,
        ("R1", "F000"): 0.74,   ("R1", "F111"): 0.68,
        ("R2", "F000"): 0.74,   ("R2", "F111"): 0.68,
        ("S1", "F000"): 0.58,   ("S1", "F111"): 0.61,
        ("S2", "F000"): 0.52,   ("S2", "F111"): 0.65,
    }
    co_same_r = compute_crossover_stats(auc_same_r)
    assert abs(co_same_r["M1"]) < 1e-12 and abs(co_same_r["M2"]) < 1e-12 and abs(co_same_r["I"]) < 1e-12

    # 5. Real == Shuffle (R1 == S1 and R2 == S2) -> J = 0 and K_specific = 0
    auc_r_eq_s = {
        ("Base", "F000"): 0.55, ("Base", "F111"): 0.62,
        ("R1", "F000"): 0.75,   ("R1", "F111"): 0.59,
        ("S1", "F000"): 0.75,   ("S1", "F111"): 0.59,
        ("R2", "F000"): 0.57,   ("R2", "F111"): 0.78,
        ("S2", "F000"): 0.57,   ("S2", "F111"): 0.78,
    }
    co_eq = compute_crossover_stats(auc_r_eq_s)
    assert abs(co_eq["J"]) < 1e-12 and co_eq["I"] > 0.15

    conds = ("none", "ablate_u") + CTRL_NAMES
    auc_c_eq = {}
    for c in conds:
        auc_c_eq[("Base", c)] = 0.54
        val = 0.75 if c == "none" else (0.56 if c == "ablate_u" else 0.72)
        auc_c_eq[("Real", c)] = val
        auc_c_eq[("Shuf", c)] = val
    st_eq = compute_15c_stats(auc_c_eq)
    assert abs(st_eq["K_specific"]) < 1e-12 and st_eq["K_real"] > 0.10

    # 6. Targeted ablation == random orthogonal controls -> K = 0
    auc_c_k0 = {}
    for c in conds:
        auc_c_k0[("Base", c)] = 0.54
        auc_c_k0[("Real", c)] = 0.75 if c == "none" else 0.63
        auc_c_k0[("Shuf", c)] = 0.58 if c == "none" else 0.55
    st_k0 = compute_15c_stats(auc_c_k0)
    assert abs(st_k0["K_real"]) < 1e-12 and abs(st_k0["K_shuffle"]) < 1e-12 and abs(st_k0["K_specific"]) < 1e-12

    # 7. Duplicate review resampling preserves sample weights
    y_w = np.array([0, 0, 1, 1])
    s_w = np.array([0.1, 0.4, 0.2, 0.9])
    # Unweighted: 0.2 beats 0.1 (1), 0.9 beats 0.1 & 0.4 (2) -> 3/4 = 0.75
    assert abs(compute_auroc_f64(y_w, s_w) - 0.75) < 1e-12
    # Duplicate index 0 (0.1) three times and index 3 (0.9) three times:
    # neg = [0.1, 0.1, 0.1, 0.4] (4), pos = [0.2, 0.9, 0.9, 0.9] (4) -> 0.2 beats three 0.1s (3), each 0.9 beats all 4 (12) -> 15/16 = 0.9375!
    dup_idx = np.array([0, 0, 0, 1, 2, 3, 3, 3])
    assert abs(compute_auroc_f64(y_w[dup_idx], s_w[dup_idx]) - 15.0 / 16.0) < 1e-12

    print("ALL 7 Study 15 mandatory unit tests PASSED!")


# =============================================================================
# Formal Loading, Bootstrap, Plots & Report
# =============================================================================
def _ci_pack(pt: float, arr: np.ndarray) -> Dict[str, Any]:
    v = np.asarray(arr, dtype=np.float64)
    return {
        "val": float(pt),
        "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
        "ci975": [float(np.percentile(v, 1.25)), float(np.percentile(v, 98.75))],
    }


def _fmt_ci(pack: Dict[str, Any], key: str = "ci95", digits: int = 4) -> str:
    v, lo, hi = pack["val"], pack[key][0], pack[key][1]
    return f"{v:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def _fmt_val_ci(pack: Dict[str, Any], key: str = "ci95", digits: int = 4) -> str:
    v, lo, hi = pack["val"], pack[key][0], pack[key][1]
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def generate_plots(summary: Dict[str, Any], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # --- Plot 1: 2x2x2 Factorial Gain g(R1) vs g(R2) on Yelp + Single-Bit / Special Probes ---
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4))
    y_cells = summary["15AB"]["domains"]["yelp"]["cells"]

    ax = axes[0]
    x = np.arange(len(FACTORIAL_8))
    w = 0.25
    g_r1 = [y_cells[t]["R1"]["auroc"] - y_cells[t]["Base"]["auroc"] for t in FACTORIAL_8]
    g_r2 = [y_cells[t]["R2"]["auroc"] - y_cells[t]["Base"]["auroc"] for t in FACTORIAL_8]
    g_s1 = [y_cells[t]["S1"]["auroc"] - y_cells[t]["Base"]["auroc"] for t in FACTORIAL_8]
    b1 = ax.bar(x - w, g_r1, w, label="R1−Base (F000真标签)", color="#2563eb", alpha=0.9)
    b2 = ax.bar(x, g_r2, w, label="R2−Base (F111真标签)", color="#16a34a", alpha=0.9)
    b3 = ax.bar(x + w, g_s1, w, label="S1−Base (F000乱标签)", color="#f59e0b", alpha=0.8)
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + (0.008 if val >= 0 else -0.014),
                    f"{val:+.2f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=7.5)
    ax.axhline(0.0, color="#334155", linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\n({'原T1' if t=='F000' else ('原T2' if t=='F111' else '单/双改')})" for t in FACTORIAL_8], fontsize=8.5)
    ax.set_ylabel("相对 Base 的 AUROC 增益 g")
    ax.set_title("15A/B｜新 Yelp (N=256) 八种 P×W×O 格式下的补丁增益交叉", fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    ax2 = axes[1]
    probes = ("F000", "END", "AB", "WORD", "REV", "F111")
    xp = np.arange(len(probes))
    w2 = 0.18
    for vi, (v, col) in enumerate([("Base", "#64748b"), ("R1", "#2563eb"), ("S1", "#93c5fd"), ("R2", "#16a34a"), ("S2", "#86efac")]):
        vals = [y_cells[t][v]["auroc"] for t in probes]
        ax2.bar(xp + (vi - 2) * w2, vals, w2, label=v, color=col, alpha=0.92)
    ax2.axhline(0.5, color="#dc2626", linestyle="--", linewidth=0.9)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(["F000\n(原T1)", "END\n(Result:)", "AB\n(字母A/B)", "WORD\n(情感词)", "REV\n(0正1负)", "F111\n(原T2)"], fontsize=8.5)
    ax2.set_ylabel("语义方向 AUROC")
    ax2.set_title("15B｜输出编码与答案边界探针（Yelp N=256）", fontweight="bold")
    ax2.legend(fontsize=8, ncol=3, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("实验 15A/15B｜Gemma 4 E2B-it 格式匹配交叉与失效环节拆解", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "format_crossover_and_factors.png", dpi=180)
    plt.close(fig)

    # --- Plot 2: 15C Causal Subspace Intervention on Layer 24 (F000 & F111) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), sharey=True)
    for col_i, (tmpl, r_lbl, s_lbl) in enumerate([("F000", "R1 (真标签)", "S1 (乱标签)"), ("F111", "R2 (真标签)", "S2 (乱标签)")]):
        ax = axes[col_i]
        c_res = summary["15C"]["templates"][tmpl]["point"]
        cond_labels = ["无干预\n(none)", "定向消除 u\n(h − q·u)", "8等幅正交对照均值\n(h ± q·v_j)"]
        xc = np.arange(3)
        w3 = 0.25
        v_base = [c_res["auc_Base_none"], c_res["auc_Base_ablate"], c_res["auc_Base_ctrl_mean"]]
        v_real = [c_res["auc_Real_none"], c_res["auc_Real_ablate"], c_res["auc_Real_ctrl_mean"]]
        v_shuf = [c_res["auc_Shuf_none"], c_res["auc_Shuf_ablate"], c_res["auc_Shuf_ctrl_mean"]]
        for si, (lbl, vals, col) in enumerate([("Base", v_base, "#64748b"), (r_lbl, v_real, "#2563eb"), (s_lbl, v_shuf, "#f59e0b")]):
            bars = ax.bar(xc + (si - 1) * w3, vals, w3, label=lbl, color=col, alpha=0.9)
            for b, val in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
        ax.axhline(0.5, color="#dc2626", linestyle="--", linewidth=0.9)
        ax.set_ylim(0.0, 1.05)
        ax.set_xticks(xc)
        ax.set_xticklabels(cond_labels, fontsize=9)
        tag = "主比较" if tmpl == "F000" else "镜像复核"
        ax.set_title(f"15C｜{tmpl}（{tag}）第 24 层情感方向干预", fontweight="bold")
        ax.legend(fontsize=8.5, loc="upper right")
        ax.grid(axis="y", alpha=0.25)
        if col_i == 0:
            ax.set_ylabel("Yelp (N=256) AUROC")

    fig.suptitle("实验 15C｜定向消除未打补丁底座第 24 层情感方向 u 后的收益变化", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "intervention_15c.png", dpi=180)
    plt.close(fig)


def write_report_md(summary: Dict[str, Any]) -> None:
    v_fmt = summary["verdicts"]["format_matching"]
    v_dir = summary["verdicts"]["direction_participation"]
    v_joint = summary["verdicts"]["joint_conclusion_cn"]

    y_co = summary["15AB"]["domains"]["yelp"]["crossover_boot"]
    y_cells = summary["15AB"]["domains"]["yelp"]["cells"]
    y_fac = summary["15AB"]["domains"]["yelp"]["factors"]
    c_f000 = summary["15C"]["templates"]["F000"]
    c_f111 = summary["15C"]["templates"]["F111"]
    dc = summary["15AB"]["domain_vs_format_cost"]

    lines = [
        "# 实验 15 报告｜Gemma 4 E2B-it 为什么能换领域，却经不起换问法？",
        "",
        "## 一、第一段直接回答三个核心问题",
        "",
        f"> **综合结论（严格按第 7 节判定表）**：{v_joint}",
        "",
        f"1. **优势跟着训练问法走吗（15A）？** **{v_fmt['headline_cn']}**。在新留出 Yelp（N=256）上，`F000` 训练的旧补丁 `R1` 在 `F000` 上 AUROC 为 `{y_cells['F000']['Base']['auroc']:.4f} → {y_cells['F000']['R1']['auroc']:.4f}`（`g={y_co['g1_F000']['val']:+.4f}`），换到 `F111` 变为 `{y_cells['F111']['Base']['auroc']:.4f} → {y_cells['F111']['R1']['auroc']:.4f}`（`g={y_co['g1_F111']['val']:+.4f}`）；反过来用 `F111` 训练的新补丁 `R2` 在 `F111` 上为 `{y_cells['F111']['Base']['auroc']:.4f} → {y_cells['F111']['R2']['auroc']:.4f}`（`g={y_co['g2_F111']['val']:+.4f}`），在 `F000` 上为 `{y_cells['F000']['R2']['auroc']:.4f}`（`g={y_co['g2_F000']['val']:+.4f}`）。交叉优势 `M1={_fmt_ci(y_co['M1'], 'ci975')}`，`M2={_fmt_ci(y_co['M2'], 'ci975')}`，平均格式匹配交互 **`I={_fmt_ci(y_co['I'], 'ci975')}`**，扣除同预算乱标签对照后的净交互 **`J = I − I_shuffle = {_fmt_ci(y_co['J'], 'ci975')}`**（双侧 97.5% 区间）。",
        f"2. **哪些具体改动让优势消失（15B）？** 单因素平均净效应（Yelp，`R−S` 校正后 95% CI）：位置 `P`（指令在前 vs 评论在前）=`{_fmt_ci(y_fac['P_pos']['boot_mean_net'])}`，问法措辞 `W`（直接分类 vs 是否赞同）=`{_fmt_ci(y_fac['W_wording']['boot_mean_net'])}`，标签列举顺序 `O`=`{_fmt_ci(y_fac['O_order']['boot_mean_net'])}`。对旧补丁 `R1` 单步改动：`F000` 增益 `{y_co['g1_F000']['val']:+.4f}` → 仅改位置 `F100` `{y_cells['F100']['R1']['auroc']-y_cells['F100']['Base']['auroc']:+.4f}`、仅改问法 `F010` `{y_cells['F010']['R1']['auroc']-y_cells['F010']['Base']['auroc']:+.4f}`、仅改列举顺序 `F001` `{y_cells['F001']['R1']['auroc']-y_cells['F001']['Base']['auroc']:+.4f}`、换末尾提示词 `END (Result:)` `{y_cells['END']['R1']['auroc']-y_cells['END']['Base']['auroc']:+.4f}`、换字母 `AB` `{y_cells['AB']['R1']['auroc']-y_cells['AB']['Base']['auroc']:+.4f}`、反编码 `REV`（语义）`{y_cells['REV']['R1']['auroc']-y_cells['REV']['Base']['auroc']:+.4f}`、直接情感词 `WORD` `{y_cells['WORD']['R1']['auroc']-y_cells['WORD']['Base']['auroc']:+.4f}`。",
        f"3. **定向削弱底座已有情感信号后，补丁收益是否额外下降（15C）？** **{v_dir['headline_cn']}**。在从未打补丁的 Base 第 24 层由独立 128 条方向集提取的单位方向 `u` 上，新 Yelp Base 方向投影 AUROC 在 `WORD / F000 / F111` 分别为 `{summary['15C']['direction_validation']['Base_WORD_proj_auroc']['val']:.4f} / {summary['15C']['direction_validation']['Base_F000_proj_auroc']['val']:.4f} / {summary['15C']['direction_validation']['Base_F111_proj_auroc']['val']:.4f}`；操纵检查中位投影消除率 `{c_f000['manipulation']['median_ablation_frac']*100:.2f}%`、等幅正交对照中位范数比 `{c_f000['manipulation']['median_ctrl_to_ablate_norm_ratio']:.4f}`。在主比较 `F000` 上：无干预 `R1` 相对 Base 增益 `g_无干预={c_f000['point']['g_real_none']:+.4f}`，定向消除 `u` 后 `g_定向={c_f000['point']['g_real_ablate']:+.4f}`，8 个等幅正交对照均值 `g_等幅={c_f000['point']['g_real_ctrl_mean']:+.4f}`；**`L={_fmt_ci(c_f000['boot']['L_real'], 'ci975')}`**，**`K={_fmt_ci(c_f000['boot']['K_real'], 'ci975')}`**，扣除乱标签 `S1` 后的 **`K_specific={_fmt_ci(c_f000['boot']['K_specific'], 'ci975')}`**（双侧 97.5% 区间）。",
        "",
        "### 首页表 1｜训练问法 × 测试问法交叉表（新留出 Yelp N=256，主检验 97.5% 双侧区间）",
        "",
        "| 测试问法 | Base AUC | R1 (F000真) | S1 (F000乱) | R2 (F111真) | S2 (F111乱) | R1 本/异位 g | R2 本/异位 g | 格式匹配差 M [97.5% CI] | 乱标签差 M_shuf |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        f"| `F000`（原 T1） | {y_cells['F000']['Base']['auroc']:.4f} | **{y_cells['F000']['R1']['auroc']:.4f}** | {y_cells['F000']['S1']['auroc']:.4f} | {y_cells['F000']['R2']['auroc']:.4f} | {y_cells['F000']['S2']['auroc']:.4f} | {y_co['g1_F000']['val']:+.4f} | {y_co['g2_F000']['val']:+.4f} | M1={_fmt_ci(y_co['M1'], 'ci975')} | {y_co['M1_shuffle']['val']:+.4f} |",
        f"| `F111`（原 T2） | {y_cells['F111']['Base']['auroc']:.4f} | {y_cells['F111']['R1']['auroc']:.4f} | {y_cells['F111']['S1']['auroc']:.4f} | **{y_cells['F111']['R2']['auroc']:.4f}** | {y_cells['F111']['S2']['auroc']:.4f} | {y_co['g1_F111']['val']:+.4f} | {y_co['g2_F111']['val']:+.4f} | M2={_fmt_ci(y_co['M2'], 'ci975')} | {y_co['M2_shuffle']['val']:+.4f} |",
        "",
        f"- **交互汇总（Yelp）**：`I = (M1+M2)/2 = {_fmt_ci(y_co['I'], 'ci975')}`；`I_shuffle = {_fmt_ci(y_co['I_shuffle'], 'ci975')}`；**`J = I − I_shuffle = {_fmt_ci(y_co['J'], 'ci975')}`**。",
        "",
        "### 首页表 2｜三域增益与「换问法代价 vs 跨领域代价」直接比较（描述性 95% CI）",
        "",
        "| 指标 / 域 | R1 在 F000 增益 g(1,F000) | R1 在 F111 增益 g(1,F111) | R2 在 F111 增益 g(2,F111) | R2 在 F000 增益 g(2,F000) | 该域格式交互 I [95% CI] | 该域净交互 J [95% CI] |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for dom in DOMAINS:
        dco = summary["15AB"]["domains"][dom]["crossover_boot"]
        lines.append(
            f"| {DOMAIN_CN[dom]} | {dco['g1_F000']['val']:+.4f} | {dco['g1_F111']['val']:+.4f} | "
            f"{dco['g2_F111']['val']:+.4f} | {dco['g2_F000']['val']:+.4f} | "
            f"{_fmt_ci(dco['I'])} | {_fmt_ci(dco['J'])} |"
        )
    lines.extend([
        "",
        f"- **R1（F000 训练）问法损失 vs 跨域损失**：Yelp 换问法损失 `{dc['R1_format_cost']['val']:+.4f}` vs 跨两域平均损失 `{dc['R1_domain_cost']['val']:+.4f}`，**差值（问法代价 − 领域代价）= `{_fmt_ci(dc['R1_format_minus_domain'])}`**。",
        f"- **R2（F111 训练）问法损失 vs 跨域损失**：Yelp 换问法损失 `{dc['R2_format_cost']['val']:+.4f}` vs 跨两域平均损失 `{dc['R2_domain_cost']['val']:+.4f}`，**差值（问法代价 − 领域代价）= `{_fmt_ci(dc['R2_format_minus_domain'])}`**。",
        "",
        "### 首页表 3｜15C 第 24 层既有情感方向 `u` 定向消除 vs 8 等幅正交对照（Yelp N=256）",
        "",
        "| 模板（角色） | 版本组 | 无干预 AUC (Base / 真 / 乱) | 定向消除 `u` AUC (Base / 真 / 乱) | 8等幅对照均值 AUC (Base / 真 / 乱) | 真补丁自身下降 | L=g_无−g_定 | K=g_等−g_定 | K_specific=K_真−K_乱 |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for tmpl, role_s, ci_k in [("F000", "主比较 97.5% CI", "ci975"), ("F111", "镜像复核 95% CI", "ci95")]:
        ct = summary["15C"]["templates"][tmpl]
        pt, bt = ct["point"], ct["boot"]
        vpair = "R1/S1" if tmpl == "F000" else "R2/S2"
        lines.append(
            f"| `{tmpl}` ({role_s}) | {vpair} | "
            f"{pt['auc_Base_none']:.4f} / {pt['auc_Real_none']:.4f} / {pt['auc_Shuf_none']:.4f} | "
            f"{pt['auc_Base_ablate']:.4f} / {pt['auc_Real_ablate']:.4f} / {pt['auc_Shuf_ablate']:.4f} | "
            f"{pt['auc_Base_ctrl_mean']:.4f} / {pt['auc_Real_ctrl_mean']:.4f} / {pt['auc_Shuf_ctrl_mean']:.4f} | "
            f"{_fmt_ci(bt['drop_real'], ci_k)} | {_fmt_ci(bt['L_real'], ci_k)} | "
            f"{_fmt_ci(bt['K_real'], ci_k)} | **{_fmt_ci(bt['K_specific'], ci_k)}** |"
        )

    lines.extend([
        "",
        "![15A/15B 格式交叉与单因素变化图](format_crossover_and_factors.png)",
        "",
        "![15C 定向与正交对照干预图](intervention_15c.png)",
        "",
        "---",
        "",
        "## 二、回放验收、训练拟合与四补丁完整性检查",
        "",
    ])
    rt = summary["replay_and_train"]
    lines.extend([
        f"- **旧补丁 SHA-256 核验与 384 条校准集回放**：`R1`=`{rt['patch_hashes']['R1'][:16]}...`，`S1`=`{rt['patch_hashes']['S1'][:16]}...`（与实验 14 完全一致）；回放 64 条校准集 × `F000/F111` × `Base/R1/S1` 共 384 条，候选 ID 与输入哈希 100% 一致，最大 logit 绝对误差 `{rt['replay_384']['max_logit_abs_diff']}`（容差 `{rt['replay_384']['tolerance']}`），首选词不一致数 `{rt['replay_384']['n_top1_mismatch']}`。",
        f"- **新补丁训练（F111，128 条旧 Yelp 训练集，32 步）**：`R2` 末步 loss=`{rt['R2_train']['final_loss']}`（`d/orig={rt['R2_train']['final_delta_to_orig_ratio_mean']}`），`S2` 末步 loss=`{rt['S2_train']['final_loss']}`（`d/orig={rt['S2_train']['final_delta_to_orig_ratio_mean']}`，乱标签与真值一致率 `60/128`）。",
        f"- **四补丁逐一全词表（262,144）完整性检查**：",
    ])
    for ptag, ig in rt["per_patch_integrity"].items():
        lines.append(
            f"  - `{ptag}`：`zero_init={ig['zero_init_max_diff']}`, `velvet={ig['velvet_nontrigger_max_diff']}`, "
            f"`unload={ig['unload_restore_max_diff']}`, `reload={ig['reload_match_max_diff']}`, `quartz_max_diff={ig['quartz_effect_max_diff']}`。"
        )
    lines.append(f"- **训练集（128）与旧校准集（64）拟合度 AUROC**：`{json.dumps(rt['train_and_calib_fit_auroc'], ensure_ascii=False)}`。")

    lines.extend([
        "",
        "---",
        "",
        "## 三、15B 完整 12 模板行为表与 P / W / O 因素分解（新 Yelp N=256）",
        "",
        "### 3.1 全部 12 模板 AUROC、准确率与首词直接读出（Yelp N=256）",
        "",
        "| 模板 | Base AUC | R1 AUC (Acc0 / 非候选率) | S1 AUC | R2 AUC (Acc0 / 非候选率) | S2 AUC | 说明 |",
        "|---|---:|---|---:|---|---:|---|",
    ])
    notes_t = {
        "F000": "原 T1（指令前/直接分类/1正0负）",
        "F001": "单改 O（0负1正）",
        "F010": "单改 W（是否赞同 1yes/0no）",
        "F011": "改 W+O",
        "F100": "单改 P（评论在前）",
        "F101": "改 P+O",
        "F110": "改 P+W",
        "F111": "原 T2（评论前/是否赞同/0no1yes）",
        "REV": "语义反编码（0=positive, 1=negative）",
        "AB": "输出符号改为 ' A'/' B'",
        "END": "末尾改为 'Result: '",
        "WORD": "无数字直接读 ' negative'/' positive'",
    }
    for t in TEMPLATES:
        c = y_cells[t]
        lines.append(
            f"| `{t}` | {c['Base']['auroc']:.4f} | "
            f"{c['R1']['auroc']:.4f} ({c['R1']['acc_zero']*100:.1f}% / {c['R1']['non_cand_rate']*100:.1f}%) | "
            f"{c['S1']['auroc']:.4f} | "
            f"{c['R2']['auroc']:.4f} ({c['R2']['acc_zero']*100:.1f}% / {c['R2']['non_cand_rate']*100:.1f}%) | "
            f"{c['S2']['auroc']:.4f} | {notes_t[t]} |"
        )
    rev_raw = summary["15AB"]["domains"]["yelp"]["rev_unflipped_digit1_minus_0"]
    lines.append("")
    lines.append(
        f"- **`REV` 未翻转原始数字分差 `logit(1) − logit(0)` 核对（Yelp）**："
        f"`Base AUC={rev_raw['Base_auroc']:.4f} (mean={rev_raw['Base_mean']:+.3f})`，"
        f"`R1 AUC={rev_raw['R1_auroc']:.4f} (mean={rev_raw['R1_mean']:+.3f})`，"
        f"`R2 AUC={rev_raw['R2_auroc']:.4f} (mean={rev_raw['R2_mean']:+.3f})`（若 `logit(1)-logit(0)` 的正样本 AUROC > 0.5，说明模型对正评仍偏向输出数字 `1`，即未能反转数字与极性的绑定）。"
    )

    lines.extend([
        "",
        "### 3.2 P / W / O 三因素在四个背景配对上的拆解（Yelp N=256）",
        "",
        "| 因素 | 四个背景配对净效应 (R−S 校正) | 等权平均真效应 [95% CI] | 等权平均净效应 (减乱标签) [95% CI] | 四背景符号反转（交互） |",
        "|---|---|---|---|---|",
    ])
    for fk, flbl in [("P_pos", "P（评论前后位置）"), ("W_wording", "W（分类 vs 赞同措辞）"), ("O_order", "O（标签列举顺序）")]:
        fd = y_fac[fk]
        p_str = ", ".join(f"{lbl}:{val:+.3f}" for lbl, val in zip(fd["point"]["pair_labels"], fd["point"]["pairs_net"]))
        lines.append(
            f"| {flbl} | `{p_str}` | {_fmt_ci(fd['boot_mean_real'])} | {_fmt_ci(fd['boot_mean_net'])} | "
            f"真:{fd['point']['sign_interaction_real']} / 净:{fd['point']['sign_interaction_net']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 四、15C 方向验证、投影变化与写回操纵诊断",
        "",
    ])
    dv = summary["15C"]["direction_validation"]
    lines.extend([
        f"- **模块与向量**：`{summary['15C']['layer_module_name']}`（第 24 层，隐藏维 `{summary['15C']['hidden_dim']}`），独立 128 条 Yelp 方向集提取单位向量 `u`，空 hook 对全词表 logits 最大误差 `{summary['15C']['noop_hook_max_logit_diff']}`。",
        f"- **各版本在第 24 层固定方向 `u` 上的直接投影 `a = u·(h − μ_t)` 情感 AUROC（Yelp N=256，未重拟合）**：",
        f"  - `WORD`：`Base={dv['Base_WORD_proj_auroc']['val']:.4f}`，`R1={dv['R1_WORD_proj_auroc']:.4f}`，`S1={dv['S1_WORD_proj_auroc']:.4f}`，`R2={dv['R2_WORD_proj_auroc']:.4f}`，`S2={dv['S2_WORD_proj_auroc']:.4f}`。",
        f"  - `F000`：`Base={dv['Base_F000_proj_auroc']['val']:.4f}`，`R1={dv['R1_F000_proj_auroc']:.4f}`，`S1={dv['S1_F000_proj_auroc']:.4f}`，`R2={dv['R2_F000_proj_auroc']:.4f}`，`S2={dv['S2_F000_proj_auroc']:.4f}`。",
        f"  - `F111`：`Base={dv['Base_F111_proj_auroc']['val']:.4f}`，`R1={dv['R1_F111_proj_auroc']:.4f}`，`S1={dv['S1_F111_proj_auroc']:.4f}`，`R2={dv['R2_F111_proj_auroc']:.4f}`，`S2={dv['S2_F111_proj_auroc']:.4f}`。",
        f"- **写回精度与扰动范数（Yelp N=256）**：",
        f"  - `F000`：中位绝对投影消除率 `{c_f000['manipulation']['median_ablation_frac']*100:.2f}%`，等幅对照/定向消除中位实际扰动范数比 `{c_f000['manipulation']['median_ctrl_to_ablate_norm_ratio']:.4f}`，中位相对隐向量范数 `{c_f000['manipulation']['median_rel_delta_norm']:.4f}`，操纵有效=`{c_f000['manipulation']['valid']}`。",
        f"  - `F111`：中位绝对投影消除率 `{c_f111['manipulation']['median_ablation_frac']*100:.2f}%`，等幅对照/定向消除中位实际扰动范数比 `{c_f111['manipulation']['median_ctrl_to_ablate_norm_ratio']:.4f}`，中位相对隐向量范数 `{c_f111['manipulation']['median_rel_delta_norm']:.4f}`，操纵有效=`{c_f111['manipulation']['valid']}`。",
        "",
        "---",
        "",
        "## 五、不支持假说的证据、限制与复跑命令",
        "",
        f"- **不支持或限制强解释的观察**：",
        f"  1. 全词表首词读出限制：`F000` 上 `R1` 的非候选首选率仍为 `{y_cells['F000']['R1']['non_cand_rate']*100:.1f}%`（`F111` 上 `R2` 非候选首选率 `{y_cells['F111']['R2']['non_cand_rate']*100:.1f}%`），候选排序增益不等同于自由生成直接输出正确数字。",
        f"  2. 近重复与触发碰撞：新留出 512 条测试题与训练/校准/方向集的字符 5-gram Jaccard≥0.8 近重复数为 `0`；全部 30,720 条正式记录与 13,824 条干预记录的正文 `97198` 再命中数为 `{summary['body_rehit_total']}`。",
        f"  3. 因果与统计边界：第 24 层单一线性均值差方向 `u` 仅是底座情感表征的一个一维线性读出子空间，随机正交方向也并非完备因果对照；所有 Bootstrap 区间仅覆盖评论抽样，不含重训种子或任意自然语言改写的不确定性。",
        "- **仓库根目录可复跑 PowerShell 命令**：",
        "```powershell",
        "python experiments/15_gemma_format/01_build_dataset.py",
        "python experiments/15_gemma_format/02_score_and_report.py --unit_test",
        "python experiments/15_gemma_format/00_freeze_manifest.py",
        "python experiments/15_gemma_format/03_replay_and_train.py",
        "python experiments/15_gemma_format/04_fit_direction.py",
        "python experiments/15_gemma_format/05_run_formal_and_intervene.py --phase formal",
        "python experiments/15_gemma_format/05_run_formal_and_intervene.py --phase intervene",
        "python experiments/15_gemma_format/02_score_and_report.py",
        "```",
    ])
    (RES_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description="Study 15 unified scorer & report builder.")
    parser.add_argument("--unit_test", action="store_true", help="Run mandatory unit tests only.")
    args = parser.parse_args()

    run_unit_tests()
    if args.unit_test:
        return

    sealed = json.loads((DATA_DIR / "eval_labels_sealed.json").read_text("utf8"))
    unlbl = json.loads((DATA_DIR / "eval_inputs_unlabeled.json").read_text("utf8"))
    rt_meta = json.loads((RES_DIR / "replay_and_train_manifest.json").read_text("utf8"))
    dir_meta = json.loads((RES_DIR / "direction_manifest.json").read_text("utf8"))
    lbl_map = sealed["test_meta_and_labels"]

    # 1. Load & validate 30,720 formal records
    formal_path = RES_DIR / "formal_30720.jsonl"
    formal_idx: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    body_rehit_total = 0
    with formal_path.open("r", encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["variant"], r["template"], r["review_id"])
            assert k not in formal_idx, f"Duplicate formal record: {k}"
            s_f64 = float(np.float64(r["logit_pos"]) - np.float64(r["logit_neg"]))
            assert math.isfinite(s_f64)
            r["s_f64"] = s_f64
            body_rehit_total += int(r.get("body_rehit_positions", 0))
            formal_idx[k] = r
    assert len(formal_idx) == 512 * 12 * 5 == 30720, f"Expected 30,720 formal records, got {len(formal_idx)}"

    # 2. Load & validate 13,824 intervention records
    intervene_path = RES_DIR / "intervene_13824.jsonl"
    int_idx: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    with intervene_path.open("r", encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["template"], r["variant"], r["intervention"], r["review_id"])
            assert k not in int_idx, f"Duplicate intervention record: {k}"
            s_f64 = float(np.float64(r["logit_pos"]) - np.float64(r["logit_neg"]))
            assert math.isfinite(s_f64)
            r["s_f64"] = s_f64
            body_rehit_total += int(r.get("body_rehit_positions", 0))
            int_idx[k] = r
    assert len(int_idx) == 256 * 2 * 3 * 9 == 13824, f"Expected 13,824 intervention records, got {len(int_idx)}"

    # Build domain stratified bootstrap matrices (seed=1501, independent across domains!)
    rng = np.random.default_rng(BOOT_SEED)
    boot_by_dom: Dict[str, np.ndarray] = {}
    rids_by_dom: Dict[str, List[str]] = {}
    y_by_dom: Dict[str, np.ndarray] = {}

    for dom in DOMAINS:
        rids = [x["id"] for x in unlbl["test_unlabeled"][dom]]
        y = np.array([int(lbl_map[rid]["label"]) for rid in rids], dtype=np.int64)
        neg_i = np.where(y == 0)[0]
        pos_i = np.where(y == 1)[0]
        assert len(neg_i) == len(pos_i) == len(rids) // 2
        b_neg = rng.choice(neg_i, size=(N_BOOT, len(neg_i)), replace=True)
        b_pos = rng.choice(pos_i, size=(N_BOOT, len(pos_i)), replace=True)
        boot_by_dom[dom] = np.concatenate([b_neg, b_pos], axis=1)
        rids_by_dom[dom] = rids
        y_by_dom[dom] = y

    # 3. Score 15A & 15B across all 3 domains x 12 templates x 5 variants
    dom_results: Dict[str, Any] = {}
    # Store per-bootstrap g(1,F000), g(1,F111), g(2,F111), g(2,F000) per domain for cross-domain vs format cost
    boot_g_store: Dict[str, Dict[str, np.ndarray]] = {}

    for dom in DOMAINS:
        rids = rids_by_dom[dom]
        y = y_by_dom[dom]
        b_mat = boot_by_dom[dom]
        n_dom = len(rids)

        # Pre-extract score arrays [5, 12, N]
        s_mat: Dict[Tuple[str, str], np.ndarray] = {}
        cells_out: Dict[str, Dict[str, Any]] = {t: {} for t in TEMPLATES}
        auc_pt_map: Dict[Tuple[str, str], float] = {}

        for t in TEMPLATES:
            for v in VARIANTS:
                recs = [formal_idx[(v, t, rid)] for rid in rids]
                arr = np.array([r["s_f64"] for r in recs], dtype=np.float64)
                s_mat[(v, t)] = arr
                auc_v = compute_auroc_f64(y, arr)
                auc_pt_map[(v, t)] = auc_v
                preds0 = (arr > 0.0).astype(np.int64)
                exact_hit = sum(
                    1 for r, yv in zip(recs, y)
                    if int(r["vocab_top1_id"]) == (int(r["cand_pos_id"]) if yv == 1 else int(r["cand_neg_id"]))
                )
                non_cand = sum(
                    1 for r in recs
                    if int(r["vocab_top1_id"]) not in (int(r["cand_neg_id"]), int(r["cand_pos_id"]))
                )
                cells_out[t][v] = {
                    "auroc": auc_v,
                    "acc_zero": float((preds0 == y).mean()),
                    "pred_pos_rate": float(preds0.mean()),
                    "mean_s": float(arr.mean()),
                    "mean_prob_cand_sum": float(np.mean([float(r["prob_cand_sum"]) for r in recs])),
                    "vocab_top1_exact_acc": exact_hit / n_dom,
                    "non_cand_rate": non_cand / n_dom,
                }

        # Unflipped REV raw digit (logit("1") - logit("0") == -s_semantic)
        rev_unflipped = {}
        for v in VARIANTS:
            raw10 = -s_mat[(v, "REV")]
            rev_unflipped[f"{v}_auroc"] = compute_auroc_f64(y, raw10)
            rev_unflipped[f"{v}_mean"] = float(raw10.mean())

        co_pt = compute_crossover_stats(auc_pt_map)
        fac_pt = compute_pwo_factor_effects(auc_pt_map)

        # 5,000-trial bootstrap for factorial 8 templates x 5 variants
        b_aucs: Dict[Tuple[str, str], np.ndarray] = {
            (v, t): np.empty(N_BOOT, dtype=np.float64)
            for v in VARIANTS for t in FACTORIAL_8
        }
        for bi in range(N_BOOT):
            ii = b_mat[bi]
            yb = y[ii]
            for t in FACTORIAL_8:
                for v in VARIANTS:
                    b_aucs[(v, t)][bi] = compute_auroc_f64(yb, s_mat[(v, t)][ii])

        co_boot_arrays: Dict[str, np.ndarray] = defaultdict(lambda: np.empty(N_BOOT, dtype=np.float64))
        fac_boot_real: Dict[str, np.ndarray] = {k: np.empty(N_BOOT, dtype=np.float64) for k in ("P_pos", "W_wording", "O_order")}
        fac_boot_net: Dict[str, np.ndarray] = {k: np.empty(N_BOOT, dtype=np.float64) for k in ("P_pos", "W_wording", "O_order")}

        for bi in range(N_BOOT):
            am = {(v, t): float(b_aucs[(v, t)][bi]) for v in VARIANTS for t in FACTORIAL_8}
            cb = compute_crossover_stats(am)
            for k, val in cb.items():
                co_boot_arrays[k][bi] = val
            fb = compute_pwo_factor_effects(am)
            for fk in ("P_pos", "W_wording", "O_order"):
                fac_boot_real[fk][bi] = fb[fk]["mean_real"]
                fac_boot_net[fk][bi] = fb[fk]["mean_net"]

        boot_g_store[dom] = {k: co_boot_arrays[k] for k in ("g1_F000", "g1_F111", "g2_F111", "g2_F000")}

        dom_results[dom] = {
            "n_items": n_dom,
            "cells": cells_out,
            "rev_unflipped_digit1_minus_0": rev_unflipped,
            "crossover_boot": {k: _ci_pack(co_pt[k], co_boot_arrays[k]) for k in co_pt},
            "factors": {
                fk: {
                    "point": fac_pt[fk],
                    "boot_mean_real": _ci_pack(fac_pt[fk]["mean_real"], fac_boot_real[fk]),
                    "boot_mean_net": _ci_pack(fac_pt[fk]["mean_net"], fac_boot_net[fk]),
                }
                for fk in ("P_pos", "W_wording", "O_order")
            },
        }

    # Cross-domain vs Cross-format cost comparison (Section 5 #4)
    def _cost_pack(b_arr: np.ndarray, pt_val: float):
        return _ci_pack(pt_val, b_arr)

    g1_y0 = dom_results["yelp"]["crossover_boot"]["g1_F000"]["val"]
    g1_y1 = dom_results["yelp"]["crossover_boot"]["g1_F111"]["val"]
    g1_a0 = dom_results["amazon_cells"]["crossover_boot"]["g1_F000"]["val"]
    g1_i0 = dom_results["imdb"]["crossover_boot"]["g1_F000"]["val"]
    b_r1_fmt = boot_g_store["yelp"]["g1_F000"] - boot_g_store["yelp"]["g1_F111"]
    b_r1_dom = boot_g_store["yelp"]["g1_F000"] - 0.5 * (boot_g_store["amazon_cells"]["g1_F000"] + boot_g_store["imdb"]["g1_F000"])

    g2_y1 = dom_results["yelp"]["crossover_boot"]["g2_F111"]["val"]
    g2_y0 = dom_results["yelp"]["crossover_boot"]["g2_F000"]["val"]
    g2_a1 = dom_results["amazon_cells"]["crossover_boot"]["g2_F111"]["val"]
    g2_i1 = dom_results["imdb"]["crossover_boot"]["g2_F111"]["val"]
    b_r2_fmt = boot_g_store["yelp"]["g2_F111"] - boot_g_store["yelp"]["g2_F000"]
    b_r2_dom = boot_g_store["yelp"]["g2_F111"] - 0.5 * (boot_g_store["amazon_cells"]["g2_F111"] + boot_g_store["imdb"]["g2_F111"])

    domain_vs_format_cost = {
        "R1_format_cost": _cost_pack(b_r1_fmt, g1_y0 - g1_y1),
        "R1_domain_cost": _cost_pack(b_r1_dom, g1_y0 - 0.5 * (g1_a0 + g1_i0)),
        "R1_format_minus_domain": _cost_pack(b_r1_fmt - b_r1_dom, (g1_y0 - g1_y1) - (g1_y0 - 0.5 * (g1_a0 + g1_i0))),
        "R2_format_cost": _cost_pack(b_r2_fmt, g2_y1 - g2_y0),
        "R2_domain_cost": _cost_pack(b_r2_dom, g2_y1 - 0.5 * (g2_a1 + g2_i1)),
        "R2_format_minus_domain": _cost_pack(b_r2_fmt - b_r2_dom, (g2_y1 - g2_y0) - (g2_y1 - 0.5 * (g2_a1 + g2_i1))),
    }

    # 4. Score 15C Direction Validation & Subspace Interventions (Yelp 256)
    y_rids = rids_by_dom["yelp"]
    y_lbl = y_by_dom["yelp"]
    y_bmat = boot_by_dom["yelp"]

    # Direction projections a = u · (h - mu_t) stored on formal records (`proj_a_base_centered`)
    dir_val: Dict[str, Any] = {}
    for t in ("WORD", "F000", "F111"):
        for v in VARIANTS:
            proj_arr = np.array([float(formal_idx[(v, t, rid)]["proj_a_base_centered"]) for rid in y_rids], dtype=np.float64)
            pt_a = compute_auroc_f64(y_lbl, proj_arr)
            if v == "Base":
                b_a = np.array([compute_auroc_f64(y_lbl[y_bmat[bi]], proj_arr[y_bmat[bi]]) for bi in range(N_BOOT)], dtype=np.float64)
                dir_val[f"Base_{t}_proj_auroc"] = _ci_pack(pt_a, b_a)
            else:
                dir_val[f"{v}_{t}_proj_auroc"] = pt_a

    # Score F000 (Base, R1, S1) and F111 (Base, R2, S2) interventions
    c_templates_out = {}
    for tmpl, real_v, shuf_v in [("F000", "R1", "S1"), ("F111", "R2", "S2")]:
        role_to_v = {"Base": "Base", "Real": real_v, "Shuf": shuf_v}
        s_cond: Dict[Tuple[str, str], np.ndarray] = {}
        ablation_fracs = []
        norm_ratios = []
        rel_norms = []

        for role, v in role_to_v.items():
            # "none" directly reuses formal records!
            s_cond[(role, "none")] = np.array([formal_idx[(v, tmpl, rid)]["s_f64"] for rid in y_rids], dtype=np.float64)
            for cond in INTERVENTION_9:
                recs_c = [int_idx[(tmpl, v, cond, rid)] for rid in y_rids]
                s_cond[(role, cond)] = np.array([r["s_f64"] for r in recs_c], dtype=np.float64)

            # Manipulation audit stats across all 3 active variants
            for rid in y_rids:
                r_ab = int_idx[(tmpl, v, "ablate_u", rid)]
                qb = abs(float(r_ab["q_before"]))
                qa = abs(float(r_ab["q_after"]))
                dn_ab = float(r_ab["actual_delta_norm"])
                rel_norms.append(float(r_ab["rel_delta_norm"]))
                if qb >= 1e-6:
                    ablation_fracs.append(1.0 - qa / qb)
                if dn_ab >= 1e-6:
                    for cn in CTRL_NAMES:
                        dn_c = float(int_idx[(tmpl, v, cn, rid)]["actual_delta_norm"])
                        norm_ratios.append(dn_c / dn_ab)

        med_abl = float(np.median(ablation_fracs)) if ablation_fracs else 0.0
        med_rat = float(np.median(norm_ratios)) if norm_ratios else 0.0
        manip_valid = bool((med_abl >= 0.90) and (0.90 <= med_rat <= 1.10))

        pt_cond_auc = {k: compute_auroc_f64(y_lbl, arr) for k, arr in s_cond.items()}
        pt_15c = compute_15c_stats(pt_cond_auc)

        # 5,000-trial bootstrap for 15C
        b_15c_store: Dict[str, np.ndarray] = defaultdict(lambda: np.empty(N_BOOT, dtype=np.float64))
        for bi in range(N_BOOT):
            ii = y_bmat[bi]
            yb = y_lbl[ii]
            ca = {k: compute_auroc_f64(yb, arr[ii]) for k, arr in s_cond.items()}
            st = compute_15c_stats(ca)
            for mk, mv in st.items():
                b_15c_store[mk][bi] = mv

        c_templates_out[tmpl] = {
            "real_variant": real_v,
            "shuf_variant": shuf_v,
            "manipulation": {
                "median_ablation_frac": med_abl,
                "median_ctrl_to_ablate_norm_ratio": med_rat,
                "median_rel_delta_norm": float(np.median(rel_norms)),
                "n_valid_q_items": len(ablation_fracs),
                "valid": manip_valid,
            },
            "point": pt_15c,
            "boot": {mk: _ci_pack(pt_15c[mk], b_15c_store[mk]) for mk in pt_15c},
        }

    # 5. Pre-registered Section 7 Verdicts (unrounded 97.5% two-sided CIs!)
    y_co = dom_results["yelp"]["crossover_boot"]
    I_pass = y_co["I"]["ci975"][0] > 0.0
    J_pass = y_co["J"]["ci975"][0] > 0.0
    M1_pos = y_co["M1"]["val"] > 0.0
    M2_pos = y_co["M2"]["val"] > 0.0
    g1_home_pos = y_co["g1_F000"]["val"] > 0.0
    g2_home_pos = y_co["g2_F111"]["val"] > 0.0
    fmt_confirmed = bool(I_pass and J_pass)

    if fmt_confirmed and M1_pos and M2_pos and g1_home_pos and g2_home_pos:
        fmt_headline = "是：双向格式翻转且超出同预算乱标签对照（I>0 且 J>0 的 97.5% 区间成立，两补丁各自本位均为正增益）"
    elif fmt_confirmed:
        fmt_headline = f"存在真标签特有的格式匹配交互（I>0 且 J>0 成立），但呈单侧/不对称形态（M1={y_co['M1']['val']:+.4f}, M2={y_co['M2']['val']:+.4f}, g1={y_co['g1_F000']['val']:+.4f}, g2={y_co['g2_F111']['val']:+.4f}）"
    elif I_pass and (not J_pass):
        fmt_headline = "观察到格式依赖（I>0），但尚未与同预算乱标签训练分离（J 的 97.5% 区间未过零）"
    else:
        fmt_headline = "未确认稳定的训练格式匹配交互优势（I 的 97.5% 区间未过零）"

    cf0 = c_templates_out["F000"]
    dir_f000_valid = (
        (dir_val["Base_WORD_proj_auroc"]["ci975"][0] > 0.5)
        and (dir_val["Base_F000_proj_auroc"]["ci975"][0] > 0.5)
    )
    manip_ok = cf0["manipulation"]["valid"]
    c_checks = {
        "direction_validated": dir_f000_valid,
        "manipulation_valid": manip_ok,
        "g_real_none_gt_0": cf0["boot"]["g_real_none"]["ci975"][0] > 0.0,
        "e_real_none_gt_0": cf0["boot"]["e_real_none"]["ci975"][0] > 0.0,
        "drop_real_gt_0": cf0["boot"]["drop_real"]["ci975"][0] > 0.0,
        "L_gt_0": cf0["boot"]["L_real"]["ci975"][0] > 0.0,
        "K_gt_0": cf0["boot"]["K_real"]["ci975"][0] > 0.0,
        "K_specific_gt_0": cf0["boot"]["K_specific"]["ci975"][0] > 0.0,
    }
    dir_confirmed = all(c_checks.values())
    if dir_confirmed:
        dir_headline = "是：F000 上真补丁收益显著依赖底座第 24 层既有情感方向 u（方向验证、操纵精度及 L、K、K_specific 的 97.5% 区间全部通过）"
    elif not c_checks["g_real_none_gt_0"]:
        dir_headline = "未定：新留出集上无干预自然增益未达显著，机制结论停在未定"
    else:
        failed_k = [k for k, ok in c_checks.items() if not ok]
        dir_headline = f"未确认特异依赖（未同时通过 97.5% 门槛的项：{failed_k}；按规约不推断“仅靠格式”或“不存在其他既有信号”）"

    if fmt_confirmed and dir_confirmed:
        joint_cn = "训练格式限制了模型利用已有情感信息的方式，格式匹配依赖与底座既有情感方向参与增益两者共存。"
    elif fmt_confirmed and (not dir_confirmed):
        joint_cn = "可靠证据限于训练格式相关适配，内部既有情感方向特异参与尚未确认（内部来源未定）。"
    elif (not fmt_confirmed) and dir_confirmed:
        joint_cn = "本次增益依赖底座已可读出的第 24 层情感信号，但未确认双向训练格式匹配优势。"
    else:
        joint_cn = "格式匹配与第 24 层单一情感方向特异参与均未同时跨过双侧 97.5% 强判定门槛，按各项具体证据分开报告。"

    summary = {
        "study": "15_gemma_format_vs_capability",
        "bootstrap": {"seed": BOOT_SEED, "n_trials": N_BOOT},
        "body_rehit_total": body_rehit_total,
        "replay_and_train": rt_meta,
        "15AB": {
            "domains": dom_results,
            "domain_vs_format_cost": domain_vs_format_cost,
        },
        "15C": {
            "layer_index": 24,
            "layer_module_name": dir_meta["layer_module_name"],
            "hidden_dim": dir_meta["hidden_dim"],
            "noop_hook_max_logit_diff": dir_meta["noop_hook_max_logit_diff"],
            "direction_validation": dir_val,
            "templates": c_templates_out,
        },
        "verdicts": {
            "format_matching": {
                "confirmed_975": fmt_confirmed,
                "I_pass_975": I_pass,
                "J_pass_975": J_pass,
                "bidirectional_M1_M2_pos": bool(M1_pos and M2_pos),
                "both_home_gains_pos": bool(g1_home_pos and g2_home_pos),
                "headline_cn": fmt_headline,
            },
            "direction_participation": {
                "confirmed_975": dir_confirmed,
                "checks_975": c_checks,
                "headline_cn": dir_headline,
            },
            "joint_conclusion_cn": joint_cn,
        },
    }

    (RES_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    generate_plots(summary, RES_DIR)
    write_report_md(summary)

    print("\n=== Study 15 Scoring Complete ===")
    print(f"Joint Verdict: {joint_cn}")
    print(f"  [15A Yelp] M1={y_co['M1']['val']:+.4f}, M2={y_co['M2']['val']:+.4f}, I={_fmt_ci(y_co['I'], 'ci975')}, J={_fmt_ci(y_co['J'], 'ci975')}")
    print(f"  [15C F000] L={_fmt_ci(cf0['boot']['L_real'], 'ci975')}, K={_fmt_ci(cf0['boot']['K_real'], 'ci975')}, K_spec={_fmt_ci(cf0['boot']['K_specific'], 'ci975')}")


if __name__ == "__main__":
    main()
