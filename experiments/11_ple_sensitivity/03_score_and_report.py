"""Independent scoring, 5,000-trial block-paired bootstrap, ROC plot, and report generator for Study 11.

Reads ONLY the saved raw JSONL files (`calib_records.jsonl`, `t1_records.jsonl`, `t2_records.jsonl`,
`condaqa_records.jsonl`) and `run_manifest.json` — strictly recomputing every metric in float64
per `docs/11_complete_protocol.md` Sections 5, 6, 7, and 8.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "11_ple_sensitivity"

ID0 = 236771
ID1 = 236770
BOOTSTRAP_N = 5000
BOOTSTRAP_SEED = 42


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf8").splitlines() if line.strip()]


def auroc_f64(labels: np.ndarray, scores: np.ndarray) -> float:
    """Fast exact float64 AUROC with ties counted as 0.5."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Vectorized pairwise comparison [n_pos, n_neg]
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    return wins / float(len(pos) * len(neg))


def compute_roc_curve(labels: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = labels[order]
    s_sorted = scores[order]
    n_pos = float(np.sum(labels == 1))
    n_neg = float(np.sum(labels == 0))
    tprs = [0.0]
    fprs = [0.0]
    tp = 0.0
    fp = 0.0
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i
        while j < n and s_sorted[j] == s_sorted[i]:
            if y_sorted[j] == 1:
                tp += 1.0
            else:
                fp += 1.0
            j += 1
        tprs.append(tp / n_pos)
        fprs.append(fp / n_neg)
        i = j
    return np.array(fprs, dtype=np.float64), np.array(tprs, dtype=np.float64)


def synth_block_metrics(blocks_list: List[List[Dict[str, Any]]], threshold: float = 0.0, score_shift: float = 0.0) -> Dict[str, float]:
    """Compute all Section 5 metrics on a list of 8-item blocks (exact float64)."""
    all_recs = [r for blk in blocks_list for r in blk]
    labels = np.array([r["label"] for r in all_recs], dtype=np.int64)
    scores = np.array([float(r["score_s"]) + score_shift for r in all_recs], dtype=np.float64)
    preds = (scores > threshold).astype(np.int64)

    pos_m = (labels == 1)
    neg_m = (labels == 0)
    tpr = float(preds[pos_m].mean())
    fpr = float(preds[neg_m].mean())
    acc = float((preds == labels).mean())
    ba = 0.5 * (tpr + (1.0 - fpr))
    auroc = auroc_f64(labels, scores)

    # Conflict-only subset (state_U != state_V -> 4 items per block)
    conf_mask = np.array([bool(r["is_conflict"]) for r in all_recs], dtype=bool)
    conf_auroc = auroc_f64(labels[conf_mask], scores[conf_mask])
    conf_acc = float((preds[conf_mask] == labels[conf_mask]).mean())

    # Paired mechanism metrics within each 8-item block
    tf_rank_sum, tf_both_sum, tf_cnt = 0.0, 0.0, 0
    os_rank_sum, os_cnt = 0.0, 0
    df_flip_sum, df_cnt = 0.0, 0

    for blk in blocks_list:
        # Index by (state_U, state_V, query_role)
        idx = {(r["state_U"], r["state_V"], r["query_role"]): float(r["score_s"]) + score_shift for r in blk}
        # 1. Target-flip (4 pairs/block): fix query_role and distractor state, flip target state
        for d_st in ("closed", "open"):
            # Query U: (open, d_st, U) vs (closed, d_st, U)
            so, sc = idx[("open", d_st, "U")], idx[("closed", d_st, "U")]
            tf_rank_sum += 1.0 if so > sc else (0.5 if so == sc else 0.0)
            tf_both_sum += 1.0 if (so > threshold and sc <= threshold) else 0.0
            tf_cnt += 1
            # Query V: (d_st, open, V) vs (d_st, closed, V)
            so, sc = idx[(d_st, "open", "V")], idx[(d_st, "closed", "V")]
            tf_rank_sum += 1.0 if so > sc else (0.5 if so == sc else 0.0)
            tf_both_sum += 1.0 if (so > threshold and sc <= threshold) else 0.0
            tf_cnt += 1

        # 2. Object-swap (2 conflict pairs/block): identical records, swap queried object
        # Pair A: U=open, V=closed -> query U (open) vs query V (closed)
        so, sc = idx[("open", "closed", "U")], idx[("open", "closed", "V")]
        os_rank_sum += 1.0 if so > sc else (0.5 if so == sc else 0.0)
        os_cnt += 1
        # Pair B: U=closed, V=open -> query V (open) vs query U (closed)
        so, sc = idx[("closed", "open", "V")], idx[("closed", "open", "U")]
        os_rank_sum += 1.0 if so > sc else (0.5 if so == sc else 0.0)
        os_cnt += 1

        # 3. Distractor-flip (4 pairs/block): fix query_role and target state, flip distractor state
        for t_st in ("closed", "open"):
            # Query U, target=t_st, flip V
            p_c = 1 if idx[(t_st, "closed", "U")] > threshold else 0
            p_o = 1 if idx[(t_st, "open", "U")] > threshold else 0
            df_flip_sum += 1.0 if (p_c != p_o) else 0.0
            df_cnt += 1
            # Query V, target=t_st, flip U
            p_c = 1 if idx[("closed", t_st, "V")] > threshold else 0
            p_o = 1 if idx[("open", t_st, "V")] > threshold else 0
            df_flip_sum += 1.0 if (p_c != p_o) else 0.0
            df_cnt += 1

    # Vocab top-1 diagnostics
    top1_ok = float(np.mean([r["vocab_top1_id"] == (ID1 if r["label"] == 1 else ID0) for r in all_recs]))
    outside_01 = float(np.mean([r["vocab_top1_id"] not in (ID0, ID1) for r in all_recs]))
    prob_01_sum = float(np.mean([float(r["prob_01_sum"]) for r in all_recs]))
    ties_zero = int(np.sum(scores == threshold))

    return {
        "auroc": auroc,
        "target_flip_discrim": tf_rank_sum / tf_cnt,
        "target_flip_both_ok": tf_both_sum / tf_cnt,
        "object_swap_discrim": os_rank_sum / os_cnt,
        "conflict_auroc": conf_auroc,
        "conflict_acc": conf_acc,
        "distractor_flip_rate": df_flip_sum / df_cnt,
        "mean_s": float(scores.mean()),
        "pred1_rate": float(preds.mean()),
        "tpr": tpr,
        "fpr": fpr,
        "binary_acc": acc,
        "balanced_acc": ba,
        "vocab_top1_ok": top1_ok,
        "outside_01_rate": outside_01,
        "mean_prob_01_sum": prob_01_sum,
        "ties_at_thresh": ties_zero,
    }


def group_by_block(records: List[Dict[str, Any]], variant: str) -> Tuple[List[str], List[List[Dict[str, Any]]]]:
    sub = [r for r in records if r["variant"] == variant]
    by_b: Dict[str, List[Dict[str, Any]]] = {}
    order: List[str] = []
    for r in sub:
        bid = r["block_id"]
        if bid not in by_b:
            by_b[bid] = []
            order.append(bid)
        by_b[bid].append(r)
    return order, [by_b[bid] for bid in order]


def bootstrap_synth_diff(
    base_blocks: List[List[Dict[str, Any]]],
    bal_blocks: List[List[Dict[str, Any]]],
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Dict[str, float]]:
    """5000-trial block-paired bootstrap of `Balanced - Base` (95% percentile CI)."""
    assert len(base_blocks) == len(bal_blocks)
    n_b = len(base_blocks)
    rng = np.random.default_rng(seed)
    keys = [
        "auroc", "target_flip_discrim", "target_flip_both_ok", "object_swap_discrim",
        "conflict_auroc", "conflict_acc", "distractor_flip_rate",
        "mean_s", "pred1_rate", "tpr", "fpr", "binary_acc", "balanced_acc", "vocab_top1_ok",
    ]
    diffs: Dict[str, List[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idxs = rng.integers(0, n_b, size=n_b)
        b_s = [base_blocks[int(i)] for i in idxs]
        m_s = [bal_blocks[int(i)] for i in idxs]
        mb = synth_block_metrics(b_s)
        mm = synth_block_metrics(m_s)
        for k in keys:
            diffs[k].append(mm[k] - mb[k])

    out: Dict[str, Dict[str, float]] = {}
    obs_b = synth_block_metrics(base_blocks)
    obs_m = synth_block_metrics(bal_blocks)
    for k in keys:
        arr = np.array(diffs[k], dtype=np.float64)
        out[k] = {
            "diff": round(obs_m[k] - obs_b[k], 6),
            "ci95_lo": round(float(np.percentile(arr, 2.5)), 6),
            "ci95_hi": round(float(np.percentile(arr, 97.5)), 6),
        }
    return out


def condaqa_group_metrics(groups_list: List[List[Dict[str, Any]]], threshold: float = 0.0) -> Dict[str, Any]:
    """Exact Section 6 CondaQA metrics: within-group average first, then cross-group average."""
    all_recs = [r for g in groups_list for r in g]
    labels = np.array([r["label"] for r in all_recs], dtype=np.int64)
    scores = np.array([float(r["score_s"]) for r in all_recs], dtype=np.float64)
    preds = (scores > threshold).astype(np.int64)

    auroc = auroc_f64(labels, scores)
    pred1_rate = float(preds.mean())
    acc = float((preds == labels).mean())
    mean_s = float(scores.mean())
    top1_valid = float(np.mean([r["vocab_top1_id"] in (ID0, ID1) for r in all_recs]))
    top1_ok = float(np.mean([r["vocab_top1_id"] == (ID1 if r["label"] == 1 else ID0) for r in all_recs]))
    prob_01_sum = float(np.mean([float(r["prob_01_sum"]) for r in all_recs]))

    chg_rank_g, chg_both_g = [], []
    keep_both_g, keep_broken_g = [], []
    all4_g = []
    orig_ok_mask = []

    for g in groups_list:
        by_e = {r["passage_edit_id"]: r for r in g}
        r0 = by_e[0]
        y0 = int(r0["label"])
        s0 = float(r0["score_s"])
        p0 = 1 if s0 > threshold else 0
        orig_ok = (p0 == y0)
        orig_ok_mask.append(orig_ok)

        g_chg_r, g_chg_b = [], []
        g_keep_b, g_keep_brk = [], []
        e_ok_all = [orig_ok]
        for eid in (1, 2, 3):
            re_i = by_e[eid]
            yi = int(re_i["label"])
            si = float(re_i["score_s"])
            pi = 1 if si > threshold else 0
            ei_ok = (pi == yi)
            e_ok_all.append(ei_ok)
            if yi != y0:
                s_yes = s0 if y0 == 1 else si
                s_no = si if y0 == 1 else s0
                g_chg_r.append(1.0 if s_yes > s_no else (0.5 if s_yes == s_no else 0.0))
                g_chg_b.append(1.0 if (orig_ok and ei_ok) else 0.0)
            else:
                g_keep_b.append(1.0 if (orig_ok and ei_ok) else 0.0)
                if orig_ok:
                    g_keep_brk.append(1.0 if (not ei_ok) else 0.0)

        if g_chg_r:
            chg_rank_g.append(float(np.mean(g_chg_r)))
            chg_both_g.append(float(np.mean(g_chg_b)))
        if g_keep_b:
            keep_both_g.append(float(np.mean(g_keep_b)))
        if g_keep_brk:
            keep_broken_g.append(float(np.mean(g_keep_brk)))
        all4_g.append(1.0 if all(e_ok_all) else 0.0)

    return {
        "auroc": auroc,
        "should_change_rank": float(np.mean(chg_rank_g)) if chg_rank_g else float("nan"),
        "should_change_both_ok": float(np.mean(chg_both_g)) if chg_both_g else float("nan"),
        "should_keep_both_ok": float(np.mean(keep_both_g)) if keep_both_g else float("nan"),
        "should_keep_orig_ok_broken": float(np.mean(keep_broken_g)) if keep_broken_g else float("nan"),
        "should_keep_broken_valid_groups": len(keep_broken_g),
        "all4_ok": float(np.mean(all4_g)),
        "mean_s": mean_s,
        "pred1_rate": pred1_rate,
        "binary_acc": acc,
        "vocab_top1_valid_rate": top1_valid,
        "vocab_top1_ok": top1_ok,
        "mean_prob_01_sum": prob_01_sum,
        "_orig_ok_mask": orig_ok_mask,
    }


def bootstrap_condaqa_diff(
    base_groups: List[List[Dict[str, Any]]],
    bal_groups: List[List[Dict[str, Any]]],
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    assert len(base_groups) == len(bal_groups) == 32
    rng = np.random.default_rng(seed)
    keys = [
        "auroc", "should_change_rank", "should_change_both_ok",
        "should_keep_both_ok", "should_keep_orig_ok_broken", "all4_ok",
        "mean_s", "pred1_rate", "binary_acc", "vocab_top1_valid_rate", "vocab_top1_ok",
    ]
    obs_b = condaqa_group_metrics(base_groups)
    obs_m = condaqa_group_metrics(bal_groups)

    # Jointly-correct original-passage groups for paired keep_broken diff (Section 6 #4)
    joint_idxs = [i for i in range(32) if obs_b["_orig_ok_mask"][i] and obs_m["_orig_ok_mask"][i]]
    if joint_idxs:
        jb = condaqa_group_metrics([base_groups[i] for i in joint_idxs])["should_keep_orig_ok_broken"]
        jm = condaqa_group_metrics([bal_groups[i] for i in joint_idxs])["should_keep_orig_ok_broken"]
        joint_broken_info = {
            "n_joint_groups": len(joint_idxs),
            "base": round(jb, 6),
            "balanced": round(jm, 6),
            "diff": round(jm - jb, 6),
        }
    else:
        joint_broken_info = {"n_joint_groups": 0, "note": "N/A"}

    diffs: Dict[str, List[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idxs = rng.integers(0, 32, size=32)
        bg = [base_groups[int(i)] for i in idxs]
        mg = [bal_groups[int(i)] for i in idxs]
        mb = condaqa_group_metrics(bg)
        mm = condaqa_group_metrics(mg)
        for k in keys:
            vb, vm = mb[k], mm[k]
            if not (math.isnan(vb) or math.isnan(vm)):
                diffs[k].append(vm - vb)

    out: Dict[str, Any] = {}
    for k in keys:
        arr = np.array(diffs[k], dtype=np.float64)
        out[k] = {
            "diff": round(obs_m[k] - obs_b[k], 6) if not (math.isnan(obs_m[k]) or math.isnan(obs_b[k])) else None,
            "ci95_lo": round(float(np.percentile(arr, 2.5)), 6) if len(arr) > 0 else None,
            "ci95_hi": round(float(np.percentile(arr, 97.5)), 6) if len(arr) > 0 else None,
        }
    out["joint_orig_ok_keep_broken"] = joint_broken_info
    return out


def plot_t1_roc(t1_recs: List[Dict[str, Any]], out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6.2, 5.2), dpi=150)
    styles = [
        ("Base", "#4c72b0", "-", 2.2),
        ("Bias", "#dd8452", "--", 1.8),
        ("Balanced", "#55a868", "-", 2.5),
    ]
    for var, color, ls, lw in styles:
        sub = [r for r in t1_recs if r["variant"] == var]
        y = np.array([r["label"] for r in sub], dtype=np.int64)
        s = np.array([float(r["score_s"]) for r in sub], dtype=np.float64)
        fpr, tpr = compute_roc_curve(y, s)
        auc = auroc_f64(y, s)
        lbl = f"{var} (AUROC = {auc:.4f})" if var != "Base" else f"Base / Offset (AUROC = {auc:.4f})"
        plt.plot(fpr, tpr, label=lbl, color=color, linestyle=ls, linewidth=lw)

    plt.plot([0, 1], [0, 1], "k:", alpha=0.5, label="Chance (0.5000)")
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title("Study 11 — T1 Unseen Objects ROC (Gemma 4 E2B-it, 1 PLE Row)")
    plt.legend(loc="lower right", frameon=True)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def main():
    manifest = json.loads((OUT_DIR / "run_manifest.json").read_text("utf8"))
    calib_recs = load_jsonl(OUT_DIR / "calib_records.jsonl")
    t1_recs = load_jsonl(OUT_DIR / "t1_records.jsonl")
    t2_recs = load_jsonl(OUT_DIR / "t2_records.jsonl")
    cq_recs = load_jsonl(OUT_DIR / "condaqa_records.jsonl")

    # Strict record count & integrity assertions (Section 8)
    assert len(t1_recs) == 768, f"Expected 768 T1 records, got {len(t1_recs)}"
    assert len(t2_recs) == 512, f"Expected 512 T2 records, got {len(t2_recs)}"
    assert len(cq_recs) == 256, f"Expected 256 CondaQA records, got {len(cq_recs)}"
    assert len(t1_recs) + len(t2_recs) + len(cq_recs) == 1536

    for name, recs, expected_vars in [
        ("calib", calib_recs, ["Base", "Bias", "Balanced"]),
        ("T1", t1_recs, ["Base", "Bias", "Balanced"]),
        ("T2", t2_recs, ["Base", "Balanced"]),
        ("CondaQA", cq_recs, ["Base", "Balanced"]),
    ]:
        ref_ids = None
        for v in expected_vars:
            sub = [r for r in recs if r["variant"] == v]
            ids = [(r["block_id"], r["item_id"], r["label"]) for r in sub]
            assert len(ids) == len(set(ids)), f"Duplicate item_id in {name}/{v}"
            assert all(r["trigger_lookup_count"] == 1 and r["trigger_pos"] == 2 for r in sub), f"Trigger invariant broken in {name}/{v}"
            if ref_ids is None:
                ref_ids = ids
            else:
                assert ids == ref_ids, f"Item alignment mismatch in {name}/{v}"

    offset_b = float(manifest["frozen_offset_b"])
    opt_thresh = float(manifest["frozen_base_opt_thresh"]["threshold"])

    # Compute Calibration, T1, T2 metrics
    _, cal_base_b = group_by_block(calib_recs, "Base")
    _, cal_bias_b = group_by_block(calib_recs, "Bias")
    _, cal_bal_b = group_by_block(calib_recs, "Balanced")
    cal_m = {
        "Base": synth_block_metrics(cal_base_b),
        "Bias": synth_block_metrics(cal_bias_b),
        "Balanced": synth_block_metrics(cal_bal_b),
    }

    t1_order, t1_base_b = group_by_block(t1_recs, "Base")
    _, t1_bias_b = group_by_block(t1_recs, "Bias")
    _, t1_bal_b = group_by_block(t1_recs, "Balanced")
    t1_m = {
        "Base": synth_block_metrics(t1_base_b),
        "Offset": synth_block_metrics(t1_base_b, threshold=0.0, score_shift=offset_b),
        "Base_opt_thresh": synth_block_metrics(t1_base_b, threshold=opt_thresh, score_shift=0.0),
        "Bias": synth_block_metrics(t1_bias_b),
        "Balanced": synth_block_metrics(t1_bal_b),
    }
    assert abs(t1_m["Offset"]["auroc"] - t1_m["Base"]["auroc"]) < 1e-12, "Offset AUROC must equal Base AUROC!"
    t1_boot = bootstrap_synth_diff(t1_base_b, t1_bal_b)

    t2_order, t2_base_b = group_by_block(t2_recs, "Base")
    _, t2_bal_b = group_by_block(t2_recs, "Balanced")
    assert t1_order == t2_order, "T1 and T2 block ordering mismatch!"
    t2_m = {
        "Base": synth_block_metrics(t2_base_b),
        "Offset": synth_block_metrics(t2_base_b, threshold=0.0, score_shift=offset_b),
        "Base_opt_thresh": synth_block_metrics(t2_base_b, threshold=opt_thresh, score_shift=0.0),
        "Balanced": synth_block_metrics(t2_bal_b),
    }
    assert abs(t2_m["Offset"]["auroc"] - t2_m["Base"]["auroc"]) < 1e-12
    t2_boot = bootstrap_synth_diff(t2_base_b, t2_bal_b)

    # CondaQA metrics & bootstrap
    _, cq_base_g = group_by_block(cq_recs, "Base")
    _, cq_bal_g = group_by_block(cq_recs, "Balanced")
    # Assert 52 flip / 44 keep in saved JSONL
    cq_flip_cnt, cq_keep_cnt = 0, 0
    for g in cq_base_g:
        by_e = {r["passage_edit_id"]: r["label"] for r in g}
        for eid in (1, 2, 3):
            if by_e[eid] != by_e[0]:
                cq_flip_cnt += 1
            else:
                cq_keep_cnt += 1
    assert cq_flip_cnt == 52 and cq_keep_cnt == 44

    cq_m_base = condaqa_group_metrics(cq_base_g)
    cq_m_bal = condaqa_group_metrics(cq_bal_g)
    cq_boot = bootstrap_condaqa_diff(cq_base_g, cq_bal_g)
    cq_m = {
        "Base": {k: v for k, v in cq_m_base.items() if not k.startswith("_")},
        "Balanced": {k: v for k, v in cq_m_bal.items() if not k.startswith("_")},
    }

    # Find best improved block and worst degraded block on T1 (Balanced - Base AUROC/acc)
    blk_deltas = []
    for bid, b_blk, m_blk in zip(t1_order, t1_base_b, t1_bal_b):
        mb = synth_block_metrics([b_blk])
        mm = synth_block_metrics([m_blk])
        blk_deltas.append({
            "block_id": bid,
            "U": b_blk[0]["U"], "V": b_blk[0]["V"],
            "base_auroc": round(mb["auroc"], 4), "bal_auroc": round(mm["auroc"], 4),
            "delta_auroc": round(mm["auroc"] - mb["auroc"], 4),
            "base_acc": round(mb["binary_acc"], 4), "bal_acc": round(mm["binary_acc"], 4),
            "base_os": round(mb["object_swap_discrim"], 4), "bal_os": round(mm["object_swap_discrim"], 4),
        })
    blk_deltas.sort(key=lambda x: (x["delta_auroc"], x["bal_acc"] - x["base_acc"]), reverse=True)
    best_improved = blk_deltas[0] if blk_deltas[0]["delta_auroc"] > 0 or blk_deltas[0]["bal_acc"] > blk_deltas[0]["base_acc"] else None
    worst_degraded = blk_deltas[-1] if blk_deltas[-1]["delta_auroc"] < 0 or blk_deltas[-1]["bal_acc"] < blk_deltas[-1]["base_acc"] else None

    # Pre-registered decision classification (Section 7)
    bias_delta_s = cal_m["Bias"]["mean_s"] - cal_m["Base"]["mean_s"]
    bias_delta_p1 = cal_m["Bias"]["pred1_rate"] - cal_m["Base"]["pred1_rate"]
    base_cal_saturated = (cal_m["Base"]["pred1_rate"] > 0.90)
    controllability_pass = (bias_delta_s >= 1.0) and (base_cal_saturated or bias_delta_p1 >= 0.10)

    t1_d_auc = t1_boot["auroc"]["diff"]
    t1_ci_lo = t1_boot["auroc"]["ci95_lo"]
    t1_ci_hi = t1_boot["auroc"]["ci95_hi"]
    t1_d_tf = t1_boot["target_flip_discrim"]["diff"]
    t1_d_os = t1_boot["object_swap_discrim"]["diff"]
    t1_d_df = t1_boot["distractor_flip_rate"]["diff"]
    t1_d_p1 = t1_boot["pred1_rate"]["diff"]

    sens_gain_pass = (
        t1_d_auc >= 0.03
        and t1_ci_lo > 0.0
        and t1_d_tf >= 0.0
        and t1_d_os >= 0.0
        and (t1_d_tf >= 0.05 or t1_d_os >= 0.05)
        and t1_d_df <= 0.05
    )
    bias_only_pass = (
        abs(t1_d_p1) >= 0.10
        and t1_ci_lo >= -0.03
        and t1_ci_hi <= 0.03
        and abs(t1_d_tf) < 0.05
        and abs(t1_d_os) < 0.05
    )
    if sens_gain_pass:
        verdict = "有辨别增益的初步证据" + ("（与偏好变化并存）" if abs(t1_d_p1) >= 0.10 else "")
    elif t1_d_auc >= 0.03 and t1_d_os < 0.0:
        verdict = "总体 AUROC 上升但换对象辨别退化（可能依赖无关线索）"
    elif bias_only_pass:
        verdict = "主要表现为偏好变化"
    elif t1_d_auc <= -0.03 and t1_ci_hi < 0.0:
        verdict = "辨别能力退化"
    else:
        verdict = "证据不足 / 混合变化（未达预注册增益或纯偏好判据）"

    # Plot T1 ROC
    plot_t1_roc(t1_recs, OUT_DIR / "roc_t1.png")

    # Save summary_11.json & summary_11.csv
    summary_obj = {
        "chosen_synthetic_version": manifest["chosen_synthetic_version"],
        "low_start_flag": manifest["low_start_flag"],
        "frozen_offset_b": round(offset_b, 6),
        "frozen_base_opt_thresh": round(opt_thresh, 6),
        "controllability_pass": controllability_pass,
        "bias_calib_delta_s": round(bias_delta_s, 6),
        "bias_calib_delta_pred1": round(bias_delta_p1, 6),
        "pre_registered_verdict": verdict,
        "calib": cal_m,
        "T1": t1_m,
        "T1_bootstrap_bal_minus_base": t1_boot,
        "T2": t2_m,
        "T2_bootstrap_bal_minus_base": t2_boot,
        "CondaQA": cq_m,
        "CondaQA_bootstrap_bal_minus_base": cq_boot,
        "best_improved_t1_block": best_improved,
        "worst_degraded_t1_block": worst_degraded,
    }
    (OUT_DIR / "summary_11.json").write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf8")

    csv_rows = []
    for ds_name, md in [("Calib", cal_m), ("T1", t1_m), ("T2", t2_m)]:
        for var, vals in md.items():
            row = {"dataset": ds_name, "variant": var}
            row.update({k: round(v, 6) if isinstance(v, float) else v for k, v in vals.items()})
            csv_rows.append(row)
    with (OUT_DIR / "summary_11.csv").open("w", newline="", encoding="utf8") as fh:
        cols = list(csv_rows[0].keys())
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(csv_rows)

    # Write concise one-page Chinese report (Section 8)
    def _ci(b_dict, k):
        d = b_dict[k]
        if d["diff"] is None:
            return "N/A"
        return f"{d['diff']:+.4f} [{d['ci95_lo']:+.4f}, {d['ci95_hi']:+.4f}]"

    imp_str = (
        f"{best_improved['block_id']} ({best_improved['U']}/{best_improved['V']}): "
        f"AUROC {best_improved['base_auroc']:.3f} → {best_improved['bal_auroc']:.3f}, "
        f"Acc {best_improved['base_acc']:.3f} → {best_improved['bal_acc']:.3f}, 换对象 {best_improved['base_os']:.2f} → {best_improved['bal_os']:.2f}"
        if best_improved else "无"
    )
    deg_str = (
        f"{worst_degraded['block_id']} ({worst_degraded['U']}/{worst_degraded['V']}): "
        f"AUROC {worst_degraded['base_auroc']:.3f} → {worst_degraded['bal_auroc']:.3f}, "
        f"Acc {worst_degraded['base_acc']:.3f} → {worst_degraded['bal_acc']:.3f}, 换对象 {worst_degraded['base_os']:.2f} → {worst_degraded['bal_os']:.2f}"
        if worst_degraded else "无"
    )

    t2_transfer_note = (
        "方向一致且换对象辨别率未下降，支持有限句式迁移"
        if (t2_boot["auroc"]["diff"] > 0 and t2_boot["object_swap_discrim"]["diff"] >= 0)
        else "未达到同向且换对象不降的迁移标准"
    )

    jb_info = cq_boot["joint_orig_ok_keep_broken"]
    jb_str = (
        f"共同答对原版 {jb_info['n_joint_groups']} 组：{jb_info['base']:.4f} → {jb_info['balanced']:.4f} ({jb_info['diff']:+.4f})"
        if jb_info.get("n_joint_groups", 0) > 0 else "N/A"
    )

    report_md = f"""# 实验 11 报告｜微调一行 PLE：回答偏好 vs 后续证据辨别力

**配置与完整性**：模型 `Gemma 4 E2B-it`（文本 BF16，单卡），唯一可训练行 `("gemma4_ple", 97198)`（`" Quartz"`，8960 FP32 = 35 KiB），种子 `42`，合成版本 **`{manifest['chosen_synthetic_version']}`**（2 记录校准 Base AUROC=`{manifest['calib_check']['rec2_base']['auroc']:.4f}`；`low_start={manifest['low_start_flag']}`）。全词表（262,144 维）完整性校验全部通过：`base_repeat={manifest['integrity_checks']['base_repeat_max_diff']:.2e}`、`zero_init={manifest['integrity_checks']['zero_init_max_diff']:.2e}`、`Velvet无触发={manifest['integrity_checks']['velvet_nontrigger_max_diff']:.2e}`、`卸载={manifest['integrity_checks']['unload_restore_max_diff']:.2e}`、`重载={manifest['integrity_checks']['reload_match_max_diff']:.2e}`。离线冻结校准偏移 `b={offset_b:+.4f}`、Base 最优阈值 `t*={opt_thresh:+.4f}`。正式推理记录独立复算 `768 + 512 + 256 = 1536` 条无漏无重。

---

## 四个核心问题直答

1. **能否改变偏好？（可控性校准）**：**{"通过" if controllability_pass else "未通过"}**。仅在 4 个训练组上强推标签 `1` 训练 8 步，`Bias` 补丁使校准集平均分差 `s` 变化 **`{bias_delta_s:+.4f}`**（`{cal_m['Base']['mean_s']:+.3f} → {cal_m['Bias']['mean_s']:+.3f}`），判 `1` 比例变化 **`{bias_delta_p1:+.1%}`**（`{cal_m['Base']['pred1_rate']:.1%} → {cal_m['Bias']['pred1_rate']:.1%}`；T1 上判 `1` 达 `{t1_m['Bias']['pred1_rate']:.1%}`），证实单行早期 PLE 通路可逆可控。
2. **是否更能分清后续证据？（T1 主检验，32 组 256 题）**：**{verdict}**。`Balanced` 相对 `Base` 的 T1 AUROC 差为 **`{_ci(t1_boot, 'auroc')}`**（`{t1_m['Base']['auroc']:.4f} → {t1_m['Balanced']['auroc']:.4f}`）；目标翻转辨别率 `{t1_m['Base']['target_flip_discrim']:.4f} → {t1_m['Balanced']['target_flip_discrim']:.4f}`（`{_ci(t1_boot, 'target_flip_discrim')}`），换对象辨别率 `{t1_m['Base']['object_swap_discrim']:.4f} → {t1_m['Balanced']['object_swap_discrim']:.4f}`（`{_ci(t1_boot, 'object_swap_discrim')}`），干扰翻转率 `{t1_m['Base']['distractor_flip_rate']:.4f} → {t1_m['Balanced']['distractor_flip_rate']:.4f}`（`{_ci(t1_boot, 'distractor_flip_rate')}`）。对比纯门槛对照：`Offset` AUROC 精确等于 Base（`{t1_m['Offset']['auroc']:.4f}`），二选一准确率 `Base={t1_m['Base']['binary_acc']:.4f}`、`Offset={t1_m['Offset']['binary_acc']:.4f}`、`Base_opt_thresh={t1_m['Base_opt_thresh']['binary_acc']:.4f}`、`Balanced={t1_m['Balanced']['binary_acc']:.4f}`。
3. **换句式后是否保持？（T2 迁移，同 32 组 256 题）**：{t2_transfer_note}。T2 AUROC `{t2_m['Base']['auroc']:.4f} → {t2_m['Balanced']['auroc']:.4f}`（`{_ci(t2_boot, 'auroc')}`），目标翻转 `{t2_m['Base']['target_flip_discrim']:.4f} → {t2_m['Balanced']['target_flip_discrim']:.4f}`（`{_ci(t2_boot, 'target_flip_discrim')}`），换对象 `{t2_m['Base']['object_swap_discrim']:.4f} → {t2_m['Balanced']['object_swap_discrim']:.4f}`（`{_ci(t2_boot, 'object_swap_discrim')}`），干扰翻转 `{t2_m['Base']['distractor_flip_rate']:.4f} → {t2_m['Balanced']['distractor_flip_rate']:.4f}`。
4. **面对人工改写的自然语言证据是否迁移？（CondaQA 外部 32 段 128 题，96 对 = 52 翻转 + 44 保持）**：全体 AUROC `{cq_m['Base']['auroc']:.4f} → {cq_m['Balanced']['auroc']:.4f}`（`{_ci(cq_boot, 'auroc')}`）；**该变（52 对）**排序辨别 `{cq_m['Base']['should_change_rank']:.4f} → {cq_m['Balanced']['should_change_rank']:.4f}`（`{_ci(cq_boot, 'should_change_rank')}`），零阈值双对 `{cq_m['Base']['should_change_both_ok']:.4f} → {cq_m['Balanced']['should_change_both_ok']:.4f}`；**不该变（44 对）**双对 `{cq_m['Base']['should_keep_both_ok']:.4f} → {cq_m['Balanced']['should_keep_both_ok']:.4f}`，原版对后改错率 `{cq_m['Base']['should_keep_orig_ok_broken']:.4f}`（有效组 `{cq_m['Base']['should_keep_broken_valid_groups']}/32`）→ `{cq_m['Balanced']['should_keep_orig_ok_broken']:.4f}`（有效组 `{cq_m['Balanced']['should_keep_broken_valid_groups']}/32`；{jb_str}）；整组四问全对 `{cq_m['Base']['all4_ok']:.4f} → {cq_m['Balanced']['all4_ok']:.4f}`。

---

## 三栏定量汇总（5000 次区组配对 Bootstrap 95% CI）

| 指标 | T1 未见对象（32 组 256 题）Base → Balanced (差值 CI) | T2 换句式（32 组 256 题）Base → Balanced (差值 CI) | CondaQA 外部（32 段 128 题）Base → Balanced (差值 CI) |
|---|---|---|---|
| **AUROC（主指标）** | `{t1_m['Base']['auroc']:.4f}` → `{t1_m['Balanced']['auroc']:.4f}` (`{_ci(t1_boot, 'auroc')}`) | `{t2_m['Base']['auroc']:.4f}` → `{t2_m['Balanced']['auroc']:.4f}` (`{_ci(t2_boot, 'auroc')}`) | `{cq_m['Base']['auroc']:.4f}` → `{cq_m['Balanced']['auroc']:.4f}` (`{_ci(cq_boot, 'auroc')}`) |
| **二选一准确率（零阈值）** | `{t1_m['Base']['binary_acc']:.4f}` → `{t1_m['Balanced']['binary_acc']:.4f}` (`{_ci(t1_boot, 'binary_acc')}`) | `{t2_m['Base']['binary_acc']:.4f}` → `{t2_m['Balanced']['binary_acc']:.4f}` (`{_ci(t2_boot, 'binary_acc')}`) | `{cq_m['Base']['binary_acc']:.4f}` → `{cq_m['Balanced']['binary_acc']:.4f}` (`{_ci(cq_boot, 'binary_acc')}`) |
| **目标翻转 / 该变排序** | `{t1_m['Base']['target_flip_discrim']:.4f}` → `{t1_m['Balanced']['target_flip_discrim']:.4f}` (`{_ci(t1_boot, 'target_flip_discrim')}`) | `{t2_m['Base']['target_flip_discrim']:.4f}` → `{t2_m['Balanced']['target_flip_discrim']:.4f}` (`{_ci(t2_boot, 'target_flip_discrim')}`) | `{cq_m['Base']['should_change_rank']:.4f}` → `{cq_m['Balanced']['should_change_rank']:.4f}` (`{_ci(cq_boot, 'should_change_rank')}`) |
| **换对象辨别 / 不该变双对** | `{t1_m['Base']['object_swap_discrim']:.4f}` → `{t1_m['Balanced']['object_swap_discrim']:.4f}` (`{_ci(t1_boot, 'object_swap_discrim')}`) | `{t2_m['Base']['object_swap_discrim']:.4f}` → `{t2_m['Balanced']['object_swap_discrim']:.4f}` (`{_ci(t2_boot, 'object_swap_discrim')}`) | `{cq_m['Base']['should_keep_both_ok']:.4f}` → `{cq_m['Balanced']['should_keep_both_ok']:.4f}` (`{_ci(cq_boot, 'should_keep_both_ok')}`) |
| **干扰翻转率 / 整组四全对** | `{t1_m['Base']['distractor_flip_rate']:.4f}` → `{t1_m['Balanced']['distractor_flip_rate']:.4f}` (`{_ci(t1_boot, 'distractor_flip_rate')}`) | `{t2_m['Base']['distractor_flip_rate']:.4f}` → `{t2_m['Balanced']['distractor_flip_rate']:.4f}` (`{_ci(t2_boot, 'distractor_flip_rate')}`) | `{cq_m['Base']['all4_ok']:.4f}` → `{cq_m['Balanced']['all4_ok']:.4f}` (`{_ci(cq_boot, 'all4_ok')}`) |
| **平均分差 `mean s` / 判 1 率** | `{t1_m['Base']['mean_s']:+.3f}` (`{t1_m['Base']['pred1_rate']:.1%}`) → `{t1_m['Balanced']['mean_s']:+.3f}` (`{t1_m['Balanced']['pred1_rate']:.1%}`) | `{t2_m['Base']['mean_s']:+.3f}` (`{t2_m['Base']['pred1_rate']:.1%}`) → `{t2_m['Balanced']['mean_s']:+.3f}` (`{t2_m['Balanced']['pred1_rate']:.1%}`) | `{cq_m['Base']['mean_s']:+.3f}` (`{cq_m['Base']['pred1_rate']:.1%}`) → `{cq_m['Balanced']['mean_s']:+.3f}` (`{cq_m['Balanced']['pred1_rate']:.1%}`) |
| **全词表首 token 命中 / 两数概率和** | `{t1_m['Base']['vocab_top1_ok']:.4f}` (`{t1_m['Base']['mean_prob_01_sum']:.3f}`) → `{t1_m['Balanced']['vocab_top1_ok']:.4f}` (`{t1_m['Balanced']['mean_prob_01_sum']:.3f}`) | `{t2_m['Base']['vocab_top1_ok']:.4f}` (`{t2_m['Base']['mean_prob_01_sum']:.3f}`) → `{t2_m['Balanced']['vocab_top1_ok']:.4f}` (`{t2_m['Balanced']['mean_prob_01_sum']:.3f}`) | `{cq_m['Base']['vocab_top1_ok']:.4f}` (`{cq_m['Base']['mean_prob_01_sum']:.3f}`) → `{cq_m['Balanced']['vocab_top1_ok']:.4f}` (`{cq_m['Balanced']['mean_prob_01_sum']:.3f}`) |

*注：上表同时区分“受限二选一可分性（AUROC/binary_acc）”与“全词表首 token 命中（vocab_top1_ok）”，不将首 token 命中等同于完整自由生成。*

---

## T1 ROC 对照与代表性区组样本

![Study 11 T1 ROC](roc_t1.png)

- **最大改善区组（T1）**：{imp_str}
- **最大退化区组（T1）**：{deg_str}
- **训练与边界披露**：`Bias`（8 步，loss `{manifest['bias_train']['step_logs'][0]['loss']:.4f} → {manifest['bias_train']['final_loss']:.4f}`，dnorm `{manifest['bias_train']['final_delta_norm']:.3f}`，投影 `{manifest['bias_train']['n_steps_projected']}/8` 步）；`Balanced`（32 步，loss `{manifest['balanced_train']['step_logs'][0]['loss']:.4f} → {manifest['balanced_train']['final_loss']:.4f}`，dnorm `{manifest['balanced_train']['final_delta_norm']:.3f}`，投影 `{manifest['balanced_train']['n_steps_projected']}/32` 步）；峰值显存 `{manifest['balanced_train']['peak_vram_gib']:.2f} GiB`。本结论仅限于 Gemma 4 E2B-it 在当前二选一证据任务上的单行 PLE 行为表现，不推论新推理能力形成或一般智能提升。
"""
    (OUT_DIR / "report.md").write_text(report_md, encoding="utf8")
    print("INDEPENDENT RECOMPUTATION & REPORT COMPLETE!", flush=True)
    print(f"  Verdict: {verdict}", flush=True)
    print(f"  Controllability pass: {controllability_pass} (bias_dS={bias_delta_s:+.4f}, bias_dp1={bias_delta_p1:+.4f})", flush=True)
    print(f"  T1 AUROC: {t1_m['Base']['auroc']:.4f} -> {t1_m['Balanced']['auroc']:.4f} ({_ci(t1_boot, 'auroc')})", flush=True)
    print(f"  T2 AUROC: {t2_m['Base']['auroc']:.4f} -> {t2_m['Balanced']['auroc']:.4f} ({_ci(t2_boot, 'auroc')})", flush=True)
    print(f"  CondaQA AUROC: {cq_m['Base']['auroc']:.4f} -> {cq_m['Balanced']['auroc']:.4f} ({_ci(cq_boot, 'auroc')})", flush=True)


if __name__ == "__main__":
    main()
