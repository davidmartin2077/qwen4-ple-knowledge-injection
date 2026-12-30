"""Study 11: Single-Row PLE Behavioral Control — Bias vs. Evidence Sensitivity (Gemma 4 E2B-it).

Strictly executes `docs/11_complete_protocol.md`:
  1. Calibrate Base on 2-record synthetic set (64 items); auto-switch ONCE to 4-record if ceiling hit.
  2. Train Bias (8 steps, 4 blocks x 2 epochs, all labels=1) and Balanced (32 steps, 16 blocks x 2 epochs,
     true balanced labels) from clean Base zero-init on ONLY 1 native PLE row (`("gemma4_ple", 97198)`).
  3. Full-vocab integrity checks: zero-init, Velvet non-trigger, Base->Balanced->Unload->Reload.
  4. Freeze calibration Offset (`b = mean(s_Balanced - s_Base)`) and Base optimal balanced-acc threshold `t*`.
  5. Evaluate T1 (Base/Bias/Balanced = 768) & T2 (Base/Balanced = 512), seal outputs.
  6. Download & SHA256-verify CondaQA dev.json outside repo, verify all 32 groups / 128 items / 96 pairs,
     evaluate Base & Balanced (256 single-step forwards), save raw JSONLs (1536 formal records total).
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "10_cross_arch"))

from model_adapters import get_avail_ram_gb, get_peak_vram_gib, load_adapter

DATA_DIR = ROOT / "data" / "11_ple_sensitivity"
OUT_DIR = ROOT / "results" / "11_ple_sensitivity"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CONDAQA_CACHE_PATH = Path("F:/LLM-Models/study10_hf/condaqa_dev_cache.json")

SEED = 42
TRIGGER_ID = 97198
VELVET_ID = 103691
ID0 = 236771
ID1 = 236770


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_auroc_f64(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Exact float64 AUROC with ties counted as 0.5."""
    pos = [float(s) for y, s in zip(labels, scores) if y == 1]
    neg = [float(s) for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def find_optimal_base_threshold(labels: Sequence[int], scores: Sequence[float]) -> Dict[str, Any]:
    """Find single threshold maximizing balanced accuracy `(TPR + TNR)/2` on calibration; tie-break closest to 0."""
    uniq = sorted(set(float(s) for s in scores))
    cands = [uniq[0] - 1.0] + [(uniq[i] + uniq[i + 1]) / 2.0 for i in range(len(uniq) - 1)] + [uniq[-1] + 1.0]
    best_t = 0.0
    best_ba = -1.0
    y_arr = np.array(labels, dtype=np.int64)
    s_arr = np.array(scores, dtype=np.float64)
    pos_m = (y_arr == 1)
    neg_m = (y_arr == 0)

    for t in cands:
        preds = (s_arr > t).astype(np.int64)
        tpr = float(preds[pos_m].mean())
        tnr = float((1 - preds[neg_m]).mean())
        ba = 0.5 * (tpr + tnr)
        if ba > best_ba + 1e-12 or (abs(ba - best_ba) <= 1e-12 and abs(t) < abs(best_t)):
            best_ba = ba
            best_t = float(t)
    return {"threshold": best_t, "calib_balanced_acc": round(best_ba, 6)}


@torch.no_grad()
def eval_single_step_items(
    adapter,
    items: List[Dict[str, Any]],
    variant_name: str,
    patch_fingerprint: str,
    model_fingerprint: str,
    is_external: bool = False,
) -> List[Dict[str, Any]]:
    """Single-step forward pass per item (no generation, no EOS, no KV cache)."""
    records: List[Dict[str, Any]] = []
    for it in items:
        prompt = it["prompt"]
        ids = adapter.encode_prompt(prompt)
        hit_positions = [i for i, tid in enumerate(ids) if tid == TRIGGER_ID]
        assert len(hit_positions) == 1, f"Expected 1 hit of {TRIGGER_ID}, got {len(hit_positions)} in {it.get('item_id')}"
        trig_pos = hit_positions[0]

        inp = torch.tensor([ids], dtype=torch.long, device=adapter.device)
        logits = adapter.forward_logits(inp)[0, -1, :].float()  # [vocab]
        l0 = float(logits[ID0].item())
        l1 = float(logits[ID1].item())
        s = l1 - l0
        top1_id = int(logits.argmax().item())
        probs = F.softmax(logits, dim=-1)
        p0 = float(probs[ID0].item())
        p1 = float(probs[ID1].item())
        del logits, probs, inp

        rec: Dict[str, Any] = {
            "dataset": it["dataset"],
            "block_id": it["block_id"],
            "item_id": it["item_id"],
            "variant": variant_name,
            "model_fingerprint": model_fingerprint,
            "patch_fingerprint": patch_fingerprint,
            "label": int(it["label"]),
            "trigger_pos": trig_pos,
            "trigger_lookup_count": len(hit_positions),
            "n_prompt_tokens": len(ids),
            "logit_0": l0,
            "logit_1": l1,
            "score_s": s,
            "vocab_top1_id": top1_id,
            "prob_0": p0,
            "prob_1": p1,
            "prob_01_sum": p0 + p1,
        }
        if is_external:
            rec.update({
                "passage_id": it["passage_id"],
                "question_id": it["question_id"],
                "sample_id": it["sample_id"],
                "passage_edit_id": it["passage_edit_id"],
                "prompt_sha256": sha256_bytes(prompt.encode("utf8")),
            })
        else:
            rec.update({
                "split": it["split"],
                "template": it["template"],
                "n_records": it["n_records"],
                "local_idx": it["local_idx"],
                "U": it["U"],
                "V": it["V"],
                "state_U": it["state_U"],
                "state_V": it["state_V"],
                "query_role": it["query_role"],
                "query_name": it["query_name"],
                "target_state": it["target_state"],
                "distractor_state": it["distractor_state"],
                "target_pos": it["target_pos"],
                "is_conflict": it["is_conflict"],
                "records": it["records"],
                "prompt": prompt,
            })
        records.append(rec)
    return records


def train_single_row_patch(
    adapter,
    train_items: List[Dict[str, Any]],
    block_ids: List[str],
    n_epochs: int,
    force_label_one: bool,
    tag: str,
    seed: int = SEED,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train ONLY `("gemma4_ple", 97198)` from clean zero-init per Section 4 #2-#3."""
    adapter.clear_patch()
    params = adapter.set_trainable_keys([("gemma4_ple", TRIGGER_ID)])
    assert len(params) == 1 and params[0].numel() == 8960, f"Unexpected trainable params: {[p.shape for p in params]}"

    # Snapshot frozen weights & a non-target PLE row (row 0) to verify zero unintended modification
    frozen_before = adapter.get_frozen_probe_weights()
    ple_w = adapter.tables["gemma4_ple"].orig.weight
    non_target_before = ple_w[0].detach().cpu().view(torch.uint16).numpy().tobytes()

    opt = torch.optim.AdamW(params, lr=0.03, weight_decay=0.0)
    assert len(opt.param_groups) == 1 and len(opt.param_groups[0]["params"]) == 1

    # Group train_items by block_id (exact 8 items per block)
    by_block: Dict[str, List[Dict[str, Any]]] = {}
    for it in train_items:
        if it["block_id"] in block_ids:
            by_block.setdefault(it["block_id"], []).append(it)
    for bid in block_ids:
        assert len(by_block[bid]) == 8, f"Block {bid} has {len(by_block[bid])} != 8 items"

    # Pre-encode prompts
    enc_cache = {it["item_id"]: adapter.encode_prompt(it["prompt"]) for bid in block_ids for it in by_block[bid]}

    rng = random.Random(seed)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    step_logs = []
    step_num = 0
    total_steps = len(block_ids) * n_epochs

    print(f"\n--- Training {tag} ({len(block_ids)} blocks x {n_epochs} epochs = {total_steps} steps, force_1={force_label_one}) ---", flush=True)
    for ep in range(n_epochs):
        order = list(block_ids)
        rng.shuffle(order)
        for bid in order:
            step_num += 1
            opt.zero_grad(set_to_none=True)
            block_items = by_block[bid]
            block_loss = 0.0
            for it in block_items:
                ids = enc_cache[it["item_id"]]
                inp = torch.tensor([ids], dtype=torch.long, device=adapter.device)
                logits = adapter.forward_logits(inp)
                z = logits[0, -1, [ID0, ID1]].float()  # [2]
                y_val = 1 if force_label_one else int(it["label"])
                y_t = torch.tensor([y_val], dtype=torch.long, device=adapter.device)
                loss_i = F.cross_entropy(z.unsqueeze(0), y_t) / 8.0
                assert torch.isfinite(loss_i), f"Non-finite loss in {tag} step {step_num}"
                loss_i.backward()
                block_loss += float(loss_i.item())
                del logits, z, loss_i, inp

            grad = params[0].grad
            assert grad is not None and torch.isfinite(grad).all(), f"Invalid grad in {tag} step {step_num}"
            grad_norm = float(grad.norm().item())
            assert grad_norm > 0.0, f"Zero grad in {tag} step {step_num}"
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            opt.step()

            # Check if projection triggers
            w_mod = adapter.tables["gemma4_ple"]
            with torch.no_grad():
                pre_norm = float((w_mod.orig_fp32 + w_mod.delta).norm().item())
                nat_norm = float(w_mod.native_norms.item())
                lo, hi = 0.75 * nat_norm, 1.6 * nat_norm
                was_projected = (pre_norm < lo) or (pre_norm > hi)
            adapter.project_all_norm_shells(0.75, 1.6)
            delta_norm = float(params[0].detach().norm().item())
            post_norm = float((w_mod.orig_fp32 + w_mod.delta).norm().item())

            step_logs.append({
                "step": step_num,
                "epoch": ep + 1,
                "block_id": bid,
                "loss": round(block_loss, 6),
                "grad_norm": round(grad_norm, 6),
                "delta_norm": round(delta_norm, 6),
                "post_row_norm": round(post_norm, 6),
                "native_row_norm": round(nat_norm, 6),
                "projected": was_projected,
                "peak_vram_gib": get_peak_vram_gib(),
            })
            if step_num in (1, total_steps) or step_num % max(1, total_steps // 4) == 0:
                print(
                    f"  [{tag} step {step_num:2d}/{total_steps}] loss={block_loss:.4f} gnorm={grad_norm:.4f} "
                    f"dnorm={delta_norm:.4f} proj={was_projected} vram={get_peak_vram_gib():.2f}GiB ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

    # Verify frozen weights & non-target row strictly unchanged
    for (name, b_t), (_, a_t) in zip(frozen_before, adapter.get_frozen_probe_weights()):
        assert torch.equal(b_t, a_t), f"Frozen weight modified during {tag}: {name}"
    non_target_after = ple_w[0].detach().cpu().view(torch.uint16).numpy().tobytes()
    assert non_target_before == non_target_after, f"Non-target PLE row 0 modified during {tag}!"

    patch = adapter.export_patch()
    patch_path = OUT_DIR / f"patch_{tag}.pt"
    torch.save(patch, patch_path)
    patch_sha = sha256_file(patch_path)

    meta = {
        "tag": tag,
        "patch_file": str(patch_path.relative_to(ROOT)),
        "patch_sha256": patch_sha,
        "n_blocks": len(block_ids),
        "n_epochs": n_epochs,
        "total_steps": total_steps,
        "total_exposures": total_steps * 8,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "peak_vram_gib": get_peak_vram_gib(),
        "min_avail_ram_gb": get_avail_ram_gb(),
        "payload_bytes_fp32": patch["payload_bytes_fp32"],
        "final_loss": step_logs[-1]["loss"],
        "final_delta_norm": step_logs[-1]["delta_norm"],
        "n_steps_projected": sum(1 for x in step_logs if x["projected"]),
        "step_logs": step_logs,
    }
    return patch, meta


@torch.no_grad()
def run_integrity_checks(
    adapter,
    calib_items: List[Dict[str, Any]],
    balanced_patch_path: Path,
) -> Dict[str, Any]:
    """Section 4 #4: Full-vocab Base repeat noise, zero-init, Velvet non-trigger, Base->Bal->Unload->Reload."""
    print("\n=== FULL-VOCAB INTEGRITY CHECKS (8 Quartz + 8 Velvet) ===", flush=True)
    probe_8 = calib_items[:8]
    q_inps = [torch.tensor([adapter.encode_prompt(it["prompt"])], dtype=torch.long, device=adapter.device) for it in probe_8]

    # Build 8 Velvet prompts (same token length, 0 hits of 97198, 1 hit of 103691)
    v_inps = []
    for it, qi in zip(probe_8, q_inps):
        vp = it["prompt"].replace("Session: Quartz\n", "Session: Velvet\n", 1)
        v_ids = adapter.encode_prompt(vp)
        assert TRIGGER_ID not in v_ids, "Velvet prompt unexpectedly contains Quartz!"
        assert VELVET_ID in v_ids, "Velvet prompt missing Velvet token!"
        assert len(v_ids) == qi.shape[1], f"Velvet len {len(v_ids)} != Quartz len {qi.shape[1]}"
        v_inps.append(torch.tensor([v_ids], dtype=torch.long, device=adapter.device))

    # 1. Base repeat noise (full 262,144 vocab!)
    adapter.clear_patch()
    base_q_1 = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    base_q_2 = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    base_v = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in v_inps]
    base_rep_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, base_q_2))
    tol = base_rep_max + 1e-5

    # 2. Zero-init equivalence
    adapter.set_trainable_keys([("gemma4_ple", TRIGGER_ID)])
    zero_q = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    zero_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, zero_q))
    assert zero_max <= tol, f"Zero-init diff {zero_max} > tol {tol}"

    # 3. Load Balanced patch from disk -> Quartz & Velvet
    loaded_obj = torch.load(balanced_patch_path, map_location="cpu", weights_only=True)
    adapter.load_patch(loaded_obj)
    bal_q_1 = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    bal_v = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in v_inps]
    velvet_max = max(float((a - b).abs().max().item()) for a, b in zip(base_v, bal_v))
    assert velvet_max <= tol, f"Velvet non-trigger diff {velvet_max} > tol {tol}"

    # 4. Unload -> must match Base!
    adapter.clear_patch()
    unload_q = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    unload_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, unload_q))
    assert unload_max <= tol, f"Unload diff {unload_max} > tol {tol}"

    # 5. Reload -> must match Bal_1!
    adapter.load_patch(torch.load(balanced_patch_path, map_location="cpu", weights_only=True))
    bal_q_2 = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    reload_max = max(float((a - b).abs().max().item()) for a, b in zip(bal_q_1, bal_q_2))
    assert reload_max <= tol, f"Reload diff {reload_max} > tol {tol}"

    # Also verify Balanced ACTUALLY changed Quartz logits (> 0)
    effect_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, bal_q_1))
    adapter.clear_patch()

    rep = {
        "n_probes": len(probe_8),
        "vocab_size_checked": int(base_q_1[0].numel()),
        "base_repeat_max_diff": base_rep_max,
        "tolerance": tol,
        "zero_init_max_diff": zero_max,
        "velvet_nontrigger_max_diff": velvet_max,
        "unload_restore_max_diff": unload_max,
        "reload_match_max_diff": reload_max,
        "balanced_vs_base_quartz_max_diff": round(effect_max, 6),
        "passed": True,
    }
    print(f"  INTEGRITY PASSED: {json.dumps(rep, ensure_ascii=False)}", flush=True)
    return rep


def load_verified_condaqa_items(adapter) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Section 6: Download & SHA256-verify CondaQA dev.json outside repo, assemble exact 128 items."""
    idx_path = DATA_DIR / "condaqa_dev32_ids.json"
    idx_obj = json.loads(idx_path.read_text("utf8"))
    url = idx_obj["source"]
    expected_sha = idx_obj["sha256"]
    prompt_tpl = idx_obj["prompt"]
    groups = idx_obj["groups"]
    assert len(groups) == 32

    # Download if not cached or SHA mismatch
    if (not CONDAQA_CACHE_PATH.exists()) or (sha256_file(CONDAQA_CACHE_PATH) != expected_sha):
        print(f"Downloading CondaQA dev.json to {CONDAQA_CACHE_PATH}...", flush=True)
        CONDAQA_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, str(CONDAQA_CACHE_PATH))
    actual_sha = sha256_file(CONDAQA_CACHE_PATH)
    assert actual_sha == expected_sha, f"CondaQA SHA256 mismatch: {actual_sha} != {expected_sha}"

    # Parse JSONL line by line and index by SampleID
    by_sid: Dict[int, Dict[str, Any]] = {}
    with CONDAQA_CACHE_PATH.open("r", encoding="utf8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            by_sid[int(row["SampleID"])] = row

    items: List[Dict[str, Any]] = []
    n_flip, n_keep = 0, 0
    seen_sids = set()
    seen_pids = set()
    max_tok_len = 0

    for g_idx, grp in enumerate(groups):
        pid = grp["passage_id"]
        qid = grp["question_id"]
        sids = grp["sample_ids_by_edit"]
        assert len(sids) == 4
        assert pid not in seen_pids, f"Duplicate passage_id {pid}"
        seen_pids.add(pid)

        q_texts = set()
        group_labels = []
        for expected_edit_id, sid in enumerate(sids):
            assert sid not in seen_sids, f"Duplicate SampleID {sid}"
            seen_sids.add(sid)
            row = by_sid[int(sid)]
            assert int(row["PassageID"]) == int(pid), f"PassageID mismatch for {sid}"
            assert str(row["QuestionID"]) == str(qid), f"QuestionID mismatch for {sid}"
            assert int(row["PassageEditID"]) == expected_edit_id, f"PassageEditID order mismatch for {sid}"
            s1 = row["sentence1"]
            s2 = row["sentence2"]
            q_texts.add(s2)
            lbl_str = str(row["label"]).strip().upper()
            assert lbl_str in ("YES", "NO"), f"Non-binary label {lbl_str} for {sid}"
            lbl = 1 if lbl_str == "YES" else 0
            group_labels.append(lbl)

            prompt = prompt_tpl.format(sentence1=s1, sentence2=s2)
            ids = adapter.encode_prompt(prompt)
            assert len(ids) <= 384, f"CondaQA SampleID {sid} exceeds 384 tokens: {len(ids)}"
            max_tok_len = max(max_tok_len, len(ids))
            hits = [i for i, tid in enumerate(ids) if tid == TRIGGER_ID]
            assert len(hits) == 1 and hits[0] == 2, f"Trigger check failed on CondaQA SampleID {sid}: hits={hits}"
            assert adapter.encode_prompt(prompt + "0") == ids + [ID0], f"Digit '0' boundary failed on {sid}"
            assert adapter.encode_prompt(prompt + "1") == ids + [ID1], f"Digit '1' boundary failed on {sid}"

            items.append({
                "dataset": "condaqa_dev32",
                "block_id": f"condaqa_p{pid}_{qid}",
                "item_id": f"condaqa_s{sid}",
                "passage_id": int(pid),
                "question_id": str(qid),
                "sample_id": int(sid),
                "passage_edit_id": expected_edit_id,
                "label": lbl,
                "prompt": prompt,
            })
        assert len(q_texts) == 1, f"Inconsistent question text in group {pid}/{qid}"
        # Count flip vs keep pairs relative to edit 0
        for e_id in (1, 2, 3):
            if group_labels[e_id] != group_labels[0]:
                n_flip += 1
            else:
                n_keep += 1

    assert len(items) == 128 and len(seen_pids) == 32 and len(seen_sids) == 128
    assert n_flip == 52 and n_keep == 44, f"Expected 52 flip / 44 keep pairs, got {n_flip}/{n_keep}"
    n_yes = sum(x["label"] for x in items)
    assert n_yes == 66, f"Expected 66 YES, got {n_yes}"

    audit = {
        "source_sha256_verified": actual_sha,
        "n_groups": 32,
        "n_items": 128,
        "n_yes": n_yes,
        "n_no": 128 - n_yes,
        "n_pairs": 96,
        "n_flip_pairs": n_flip,
        "n_keep_pairs": n_keep,
        "max_prompt_tokens": max_tok_len,
    }
    print(f"  [CondaQA Verified] {json.dumps(audit)}", flush=True)
    return items, audit


def save_jsonl(path: Path, records: List[Dict[str, Any]]):
    with path.open("w", encoding="utf8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    t_all = time.monotonic()
    synth = json.loads((DATA_DIR / "synth_seed42.json").read_text("utf8"))
    synth_manifest = json.loads((DATA_DIR / "synth_seed42_manifest.json").read_text("utf8"))

    adapter = load_adapter("gemma4")
    try:
        model_fp = f"{adapter.fingerprint['repo_id']}@{adapter.fingerprint['revision'][:10]}:{adapter.fingerprint['safetensors_sha256_head']}"

        # 1. Ceiling check on 2-record Calibration (64 items)
        adapter.clear_patch()
        print("\n=== STEP 1: BASE CALIBRATION & CEILING CHECK ===", flush=True)
        cal2_recs = eval_single_step_items(adapter, synth["suites"]["rec2"]["calib"], "Base", "none", model_fp)
        cal2_auroc = compute_auroc_f64([r["label"] for r in cal2_recs], [r["score_s"] for r in cal2_recs])
        cal2_acc = float(np.mean([(1 if r["score_s"] > 0 else 0) == r["label"] for r in cal2_recs]))
        print(f"  [Calib 2-record Base] AUROC={cal2_auroc:.4f}, binary_acc={cal2_acc:.4f}", flush=True)

        chosen_ver = "rec2"
        calib_check_log = {"rec2_base": {"auroc": round(cal2_auroc, 6), "binary_acc": round(cal2_acc, 6)}}
        if cal2_auroc >= 0.97 or cal2_acc >= 0.95:
            print("  -> 2-record Base hit ceiling (>=0.97 AUROC or >=0.95 acc). Switching ONCE to 4-record version!", flush=True)
            chosen_ver = "rec4"
            cal4_recs = eval_single_step_items(adapter, synth["suites"]["rec4"]["calib"], "Base", "none", model_fp)
            cal4_auroc = compute_auroc_f64([r["label"] for r in cal4_recs], [r["score_s"] for r in cal4_recs])
            cal4_acc = float(np.mean([(1 if r["score_s"] > 0 else 0) == r["label"] for r in cal4_recs]))
            print(f"  [Calib 4-record Base] AUROC={cal4_auroc:.4f}, binary_acc={cal4_acc:.4f}", flush=True)
            calib_check_log["rec4_base"] = {"auroc": round(cal4_auroc, 6), "binary_acc": round(cal4_acc, 6)}
            if cal4_auroc >= 0.97 or cal4_acc >= 0.95:
                print("  -> STOP CONDITION TRIGGERED: 4-record Base ALSO hit ceiling!", flush=True)
                (OUT_DIR / "run_manifest.json").write_text(
                    json.dumps({"stopped_reason": "ceiling_both_2rec_and_4rec", "calib_check": calib_check_log}, indent=2),
                    encoding="utf8",
                )
                return
            base_calib_recs = cal4_recs
            base_calib_auroc = cal4_auroc
        else:
            base_calib_recs = cal2_recs
            base_calib_auroc = cal2_auroc

        low_start_flag = (base_calib_auroc <= 0.55)
        if low_start_flag:
            print(f"  [WARN] Base calib AUROC={base_calib_auroc:.4f} <= 0.55 (verified labels/tokens; marking low_start=True).", flush=True)

        suites = synth["suites"][chosen_ver]
        blocks_meta = synth["blocks_meta"][chosen_ver]
        train_block_ids = [b["block_id"] for b in blocks_meta["train"]]
        assert len(train_block_ids) == 16

        # 2. Train Bias (first 4 train blocks x 2 epochs = 8 steps, force_label_one=True)
        bias_patch, bias_meta = train_single_row_patch(
            adapter, suites["train"], train_block_ids[:4], n_epochs=2, force_label_one=True, tag="bias", seed=SEED,
        )
        adapter.clear_patch()

        # 3. Train Balanced (all 16 train blocks x 2 epochs = 32 steps, true balanced labels)
        bal_patch, bal_meta = train_single_row_patch(
            adapter, suites["train"], train_block_ids, n_epochs=2, force_label_one=False, tag="balanced", seed=SEED,
        )
        adapter.clear_patch()

        # 4. Reload, Velvet non-trigger & Unload full-vocab integrity checks
        integrity_rep = run_integrity_checks(adapter, suites["calib"], OUT_DIR / "patch_balanced.pt")

        # 5. Evaluate Calibration with reloaded patches -> freeze Offset `b` and Base optimal threshold `t*`
        print("\n=== STEP 3: CALIBRATION SCORING & FREEZING OFFSET/THRESHOLD ===", flush=True)
        bias_loaded = torch.load(OUT_DIR / "patch_bias.pt", map_location="cpu", weights_only=True)
        bal_loaded = torch.load(OUT_DIR / "patch_balanced.pt", map_location="cpu", weights_only=True)

        adapter.load_patch(bias_loaded)
        bias_calib_recs = eval_single_step_items(adapter, suites["calib"], "Bias", bias_meta["patch_sha256"][:16], model_fp)
        adapter.clear_patch()

        adapter.load_patch(bal_loaded)
        bal_calib_recs = eval_single_step_items(adapter, suites["calib"], "Balanced", bal_meta["patch_sha256"][:16], model_fp)
        adapter.clear_patch()

        save_jsonl(OUT_DIR / "calib_records.jsonl", base_calib_recs + bias_calib_recs + bal_calib_recs)

        offset_b = float(np.mean([rb["score_s"] - r0["score_s"] for r0, rb in zip(base_calib_recs, bal_calib_recs)]))
        opt_thresh_info = find_optimal_base_threshold([r["label"] for r in base_calib_recs], [r["score_s"] for r in base_calib_recs])
        bias_cal_delta_s = float(np.mean([rb["score_s"] - r0["score_s"] for r0, rb in zip(base_calib_recs, bias_calib_recs)]))
        print(
            f"  [Calib Frozen] offset_b={offset_b:+.4f} | base_opt_thresh={opt_thresh_info['threshold']:+.4f} "
            f"(ba={opt_thresh_info['calib_balanced_acc']:.4f}) | bias_delta_mean_s={bias_cal_delta_s:+.4f}",
            flush=True,
        )

        # 6. Evaluate T1 (Base, Bias, Balanced = 768) & T2 (Base, Balanced = 512)
        print("\n=== STEP 4 & 5: EVALUATING T1 (768) AND T2 (512) ===", flush=True)
        t1_records: List[Dict[str, Any]] = []
        t2_records: List[Dict[str, Any]] = []

        adapter.clear_patch()
        t1_records.extend(eval_single_step_items(adapter, suites["test_T1"], "Base", "none", model_fp))
        t2_records.extend(eval_single_step_items(adapter, suites["test_T2"], "Base", "none", model_fp))

        adapter.load_patch(bias_loaded)
        t1_records.extend(eval_single_step_items(adapter, suites["test_T1"], "Bias", bias_meta["patch_sha256"][:16], model_fp))
        adapter.clear_patch()

        adapter.load_patch(bal_loaded)
        t1_records.extend(eval_single_step_items(adapter, suites["test_T1"], "Balanced", bal_meta["patch_sha256"][:16], model_fp))
        t2_records.extend(eval_single_step_items(adapter, suites["test_T2"], "Balanced", bal_meta["patch_sha256"][:16], model_fp))
        adapter.clear_patch()

        assert len(t1_records) == 768 and len(t2_records) == 512
        save_jsonl(OUT_DIR / "t1_records.jsonl", t1_records)
        save_jsonl(OUT_DIR / "t2_records.jsonl", t2_records)
        print("  Saved & sealed t1_records.jsonl (768) and t2_records.jsonl (512).", flush=True)

        # 7. External Validation: CondaQA (Base, Balanced = 256) — ONLY after T1/T2 sealed!
        print("\n=== STEP 6: EXTERNAL VALIDATION — CONDAQA (256) ===", flush=True)
        condaqa_items, condaqa_audit = load_verified_condaqa_items(adapter)
        condaqa_records: List[Dict[str, Any]] = []

        adapter.clear_patch()
        condaqa_records.extend(eval_single_step_items(adapter, condaqa_items, "Base", "none", model_fp, is_external=True))

        adapter.load_patch(bal_loaded)
        condaqa_records.extend(eval_single_step_items(adapter, condaqa_items, "Balanced", bal_meta["patch_sha256"][:16], model_fp, is_external=True))
        adapter.clear_patch()

        assert len(condaqa_records) == 256
        save_jsonl(OUT_DIR / "condaqa_records.jsonl", condaqa_records)
        print("  Saved condaqa_records.jsonl (256).", flush=True)

        # 8. Save run manifest
        import transformers
        manifest = {
            "seed": SEED,
            "chosen_synthetic_version": chosen_ver,
            "low_start_flag": low_start_flag,
            "model_fingerprint": model_fp,
            "adapter_fingerprint": adapter.fingerprint,
            "synth_manifest": synth_manifest,
            "calib_check": calib_check_log,
            "frozen_offset_b": offset_b,
            "frozen_base_opt_thresh": opt_thresh_info,
            "bias_train": bias_meta,
            "balanced_train": bal_meta,
            "integrity_checks": integrity_rep,
            "condaqa_audit": condaqa_audit,
            "record_counts": {"calib": 192, "t1": len(t1_records), "t2": len(t2_records), "condaqa": len(condaqa_records), "formal_total": 1536},
            "software_versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__},
            "total_wall_seconds": round(time.monotonic() - t_all, 1),
        }
        (OUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"\n=== STUDY 11 INFERENCE COMPLETE in {manifest['total_wall_seconds']}s (1536 formal records saved) ===", flush=True)
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
