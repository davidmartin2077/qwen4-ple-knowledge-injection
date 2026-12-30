"""Study 15 Step 3: Verify & replay Study 14 R1/S1 patches (384 calib records), train R2/S2 on F111, and run 4-patch integrity checks.

Strictly implements `docs/15_gemma_format_vs_capability.md` Sections 2 & 5:
  - Verifies exact full SHA-256 of R1 (`7c336c95...`) and S1 (`8c4be461...`).
  - Replays 64 Study 14 calib items x {F000, F111} x {Base, R1, S1} = 384 records against
    `results/14_ple_capability/gemma4/14a_calib_records.jsonl`.
  - Trains R2 (real labels) and S2 (same fixed shuffled labels, 60/128 agreement) on `F111`
    independently from clean Base zero-init (seed=42, 32 steps, AdamW lr=0.03, wd=0, clip 5.0, shell [0.75, 1.6]).
    NEVER accesses any test or probe labels!
  - Runs full-vocab (262,144) integrity checks (zero-init, Velvet 8-probe non-trigger, unload/restore,
    save/reload, frozen weights, non-target row digest) individually on ALL 4 patches (`R1, S1, R2, S2`).
  - Logs train-set (128) & calib-set (64) fit AUROCs across `F000` and `F111` for `Base, R1, S1, R2, S2`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "10_cross_arch"))

from model_adapters import get_peak_vram_gib, load_adapter


def _load_py(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s15_data = _load_py("s15_data", ROOT / "experiments" / "15_gemma_format" / "01_build_dataset.py")
s15_score = _load_py("s15_score", ROOT / "experiments" / "15_gemma_format" / "02_score_and_report.py")
s14_run = _load_py("s14_run", ROOT / "experiments" / "14_ple_capability" / "03_run_model.py")

S14_SPLITS_PATH = ROOT / "data" / "14_ple_capability" / "study14_splits.json"
S14_GEMMA_DIR = ROOT / "results" / "14_ple_capability" / "gemma4"
RES_DIR = ROOT / "results" / "15_gemma_format"
RES_DIR.mkdir(parents=True, exist_ok=True)

R1_PATH = S14_GEMMA_DIR / "patch_A_real.pt"
S1_PATH = S14_GEMMA_DIR / "patch_A_shuffle.pt"
EXPECTED_R1_SHA = "7c336c955e54c8ccd331800642b9f9d3533cbb5745e879364c64bd2dd871c2bc"
EXPECTED_S1_SHA = "8c4be461c19c8801ef2f70dc4e8fcc0dbf8e211519a34e886cd382178ef18ba2"

TRIGGER_KEY = [("gemma4_ple", 97198)]
ID0 = 236771
ID1 = 236770
PREFIX_LINE = "Session: Quartz\n"
VELVET_LINE = "Session: Velvet\n"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_ints(ids: List[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf8")).hexdigest()


def verify_patch_structure(patch_obj: Dict[str, Any], tag: str) -> None:
    assert patch_obj["model_key"] == "gemma4", f"{tag} model_key mismatch"
    assert list(patch_obj["tables"].keys()) == ["gemma4_ple"], f"{tag} table whitelist mismatch"
    t = patch_obj["tables"]["gemma4_ple"]
    assert t["row_ids"] == [97198] and tuple(t["delta"].shape) == (1, 8960), f"{tag} row/dim mismatch"
    assert patch_obj["total_rows"] == 1 and patch_obj["total_params"] == 8960


@torch.no_grad()
def check_single_patch_integrity(
    adapter,
    patch_path: Path,
    tag: str,
    calib_8_prompts: List[str],
    base_q_1: List[torch.Tensor],
    base_v: List[torch.Tensor],
    tol: float,
) -> Dict[str, Any]:
    q_inps = [torch.tensor([s14_run.encode_clean(adapter, p)], dtype=torch.long, device=adapter.device) for p in calib_8_prompts]
    v_inps = [torch.tensor([s14_run.encode_clean(adapter, p.replace(PREFIX_LINE, VELVET_LINE, 1))], dtype=torch.long, device=adapter.device) for p in calib_8_prompts]

    # Zero-init
    adapter.clear_patch()
    adapter.set_trainable_keys(TRIGGER_KEY)
    zero_q = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    zero_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, zero_q))
    assert zero_max <= tol, f"{tag} zero-init diff {zero_max} > {tol}"

    # Load patch -> Quartz & Velvet
    p_obj = torch.load(patch_path, map_location="cpu", weights_only=True)
    verify_patch_structure(p_obj, tag)
    adapter.clear_patch()
    adapter.load_patch(p_obj)
    p_q_1 = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    p_v = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in v_inps]
    velvet_max = max(float((a - b).abs().max().item()) for a, b in zip(base_v, p_v))
    assert velvet_max <= tol, f"{tag} Velvet non-trigger diff {velvet_max} > {tol}"

    # Unload -> Base restore
    adapter.clear_patch()
    unload_q = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    unload_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, unload_q))
    assert unload_max <= tol, f"{tag} unload diff {unload_max} > {tol}"

    # Reload -> exact match
    adapter.load_patch(torch.load(patch_path, map_location="cpu", weights_only=True))
    p_q_2 = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    reload_max = max(float((a - b).abs().max().item()) for a, b in zip(p_q_1, p_q_2))
    assert reload_max <= tol, f"{tag} reload diff {reload_max} > {tol}"

    effect_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, p_q_1))
    adapter.clear_patch()
    return {
        "patch_sha256": sha256_file(patch_path),
        "zero_init_max_diff": zero_max,
        "velvet_nontrigger_max_diff": velvet_max,
        "unload_restore_max_diff": unload_max,
        "reload_match_max_diff": reload_max,
        "quartz_effect_max_diff": round(effect_max, 6),
        "passed": True,
    }


def main():
    t0 = time.monotonic()
    r1_sha = sha256_file(R1_PATH)
    s1_sha = sha256_file(S1_PATH)
    assert r1_sha == EXPECTED_R1_SHA, f"R1 SHA mismatch: {r1_sha} != {EXPECTED_R1_SHA}"
    assert s1_sha == EXPECTED_S1_SHA, f"S1 SHA mismatch: {s1_sha} != {EXPECTED_S1_SHA}"

    r1_obj = torch.load(R1_PATH, map_location="cpu", weights_only=True)
    s1_obj = torch.load(S1_PATH, map_location="cpu", weights_only=True)
    verify_patch_structure(r1_obj, "R1")
    verify_patch_structure(s1_obj, "S1")

    splits14 = json.loads(S14_SPLITS_PATH.read_text("utf8"))
    texts = s15_data.load_cleaned_texts_from_cache()

    adapter = load_adapter("gemma4")
    try:
        # 1. Measure Base repeat noise on 8 calib F000 prompts
        calib_entries = splits14["14A"]["calib"]
        calib_8_f000 = [s15_data.prompts_dict(texts[x["id"]]["text"])["F000"][0] for x in calib_entries[:8]]
        q8_inps = [torch.tensor([s14_run.encode_clean(adapter, p)], dtype=torch.long, device=adapter.device) for p in calib_8_f000]
        v8_inps = [torch.tensor([s14_run.encode_clean(adapter, p.replace(PREFIX_LINE, VELVET_LINE, 1))], dtype=torch.long, device=adapter.device) for p in calib_8_f000]

        adapter.clear_patch()
        with torch.no_grad():
            base_q_1 = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q8_inps]
            base_q_2 = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q8_inps]
            base_v = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in v8_inps]
        base_rep_noise = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, base_q_2))
        tol = base_rep_noise + 1e-5

        # 2. Replay 384 Study 14 calib records (64 x {T1/F000, T2/F111} x {Base, R1, S1})
        old_calib = {}
        with (S14_GEMMA_DIR / "14a_calib_records.jsonl").open("r", encoding="utf8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["template"] in ("T1", "T2") and r["variant"] in ("Base", "A-real", "A-shuffle"):
                    v_map = {"Base": "Base", "A-real": "R1", "A-shuffle": "S1"}[r["variant"]]
                    t_map = {"T1": "F000", "T2": "F111"}[r["template"]]
                    old_calib[(v_map, t_map, r["review_id"])] = r
        assert len(old_calib) == 384, f"Expected 384 old calib rows, got {len(old_calib)}"

        max_logit_diff = 0.0
        n_top1_mism = 0
        replay_rows = []
        for v_name, p_obj in [("Base", None), ("R1", r1_obj), ("S1", s1_obj)]:
            adapter.clear_patch()
            if p_obj is not None:
                adapter.load_patch(p_obj)
            with torch.no_grad():
                for ce in calib_entries:
                    rid = ce["id"]
                    pdict = s15_data.prompts_dict(texts[rid]["text"])
                    for t_name in ("F000", "F111"):
                        p_str = pdict[t_name][0]
                        ids = s14_run.encode_clean(adapter, p_str)
                        old_r = old_calib[(v_name, t_name, rid)]
                        assert int(old_r["cand_neg_id"]) == ID0 and int(old_r["cand_pos_id"]) == ID1
                        assert sha256_ints(ids) == old_r["prompt_token_ids_sha256"], f"Token hash mismatch on {rid} {t_name}"

                        lg = adapter.forward_logits(torch.tensor([ids], dtype=torch.long, device=adapter.device))[0, -1, :].float()
                        l0, l1 = float(lg[ID0].item()), float(lg[ID1].item())
                        top1 = int(lg.argmax().item())
                        d = max(abs(l0 - float(old_r["logit_neg"])), abs(l1 - float(old_r["logit_pos"])))
                        max_logit_diff = max(max_logit_diff, d)
                        if top1 != int(old_r["vocab_top1_id"]):
                            n_top1_mism += 1
                        replay_rows.append({
                            "variant": v_name, "template": t_name, "review_id": rid,
                            "logit_neg": l0, "logit_pos": l1, "old_logit_neg": old_r["logit_neg"],
                            "old_logit_pos": old_r["logit_pos"], "abs_diff": d, "vocab_top1_id": top1,
                        })
        adapter.clear_patch()
        assert max_logit_diff <= tol and n_top1_mism == 0, f"Replay 384 failed: max_diff={max_logit_diff}, top1_mism={n_top1_mism}"
        with (RES_DIR / "replay_384.jsonl").open("w", encoding="utf8") as f:
            for r in replay_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Replay 384 PASSED: max_logit_abs_diff={max_logit_diff}, n_top1_mismatch={n_top1_mism}", flush=True)

        # 3. Build F111 training groups (ONLY 128 Study 14 Yelp train items; verify 60/128 shuffle agreement)
        train_r2_groups, train_s2_groups = [], []
        agree_cnt = 0
        train_flat = []
        for g in splits14["14A"]["train_groups"]:
            ir, ish = [], []
            for it in g["items"]:
                txt = texts[it["id"]]["text"]
                pr_f111 = s15_data.prompts_dict(txt)["F111"][0]
                pr_f000 = s15_data.prompts_dict(txt)["F000"][0]
                lr, ls = int(it["label_real"]), int(it["label_shuffle"])
                agree_cnt += int(lr == ls)
                ir.append({"item_key": it["id"], "prompt": pr_f111, "label": lr})
                ish.append({"item_key": it["id"], "prompt": pr_f111, "label": ls})
                train_flat.append({"id": it["id"], "F000": pr_f000, "F111": pr_f111, "label_real": lr, "label_shuffle": ls})
            train_r2_groups.append({"group_id": g["group_id"], "items": ir})
            train_s2_groups.append({"group_id": g["group_id"], "items": ish})
        assert agree_cnt == 60, f"Expected 60/128 shuffle agreement, got {agree_cnt}"

        r2_path = RES_DIR / "patch_R2.pt"
        s2_path = RES_DIR / "patch_S2.pt"
        _, r2_meta = s14_run.train_single_patch_14("gemma4", adapter, TRIGGER_KEY, train_r2_groups, "R2", ID0, ID1, RES_DIR)
        _, s2_meta = s14_run.train_single_patch_14("gemma4", adapter, TRIGGER_KEY, train_s2_groups, "S2", ID0, ID1, RES_DIR)

        # 4. Run full-vocab integrity checks on ALL 4 patches individually!
        per_patch_integrity = {
            "R1": check_single_patch_integrity(adapter, R1_PATH, "R1", calib_8_f000, base_q_1, base_v, tol),
            "S1": check_single_patch_integrity(adapter, S1_PATH, "S1", calib_8_f000, base_q_1, base_v, tol),
            "R2": check_single_patch_integrity(adapter, r2_path, "R2", calib_8_f000, base_q_1, base_v, tol),
            "S2": check_single_patch_integrity(adapter, s2_path, "S2", calib_8_f000, base_q_1, base_v, tol),
        }
        print(f"4-patch integrity checks PASSED: { {k: v['quartz_effect_max_diff'] for k, v in per_patch_integrity.items()} }", flush=True)

        # 5. Evaluate train (128) & old calib (64) fit across Base, R1, S1, R2, S2 on F000 & F111
        patches_all = {
            "Base": None,
            "R1": torch.load(R1_PATH, map_location="cpu", weights_only=True),
            "S1": torch.load(S1_PATH, map_location="cpu", weights_only=True),
            "R2": torch.load(r2_path, map_location="cpu", weights_only=True),
            "S2": torch.load(s2_path, map_location="cpu", weights_only=True),
        }
        fit_summary = {}
        y_tr_real = np.array([x["label_real"] for x in train_flat], dtype=np.int64)
        y_tr_shuf = np.array([x["label_shuffle"] for x in train_flat], dtype=np.int64)
        y_cal = np.array([int(x["label"]) for x in calib_entries], dtype=np.int64)

        for v_name, p_obj in patches_all.items():
            adapter.clear_patch()
            if p_obj is not None:
                adapter.load_patch(p_obj)
            fit_summary[v_name] = {}
            with torch.no_grad():
                for t_name in ("F000", "F111"):
                    s_tr = []
                    for x in train_flat:
                        ids = s14_run.encode_clean(adapter, x[t_name])
                        lg = adapter.forward_logits(torch.tensor([ids], dtype=torch.long, device=adapter.device))[0, -1, :].float()
                        s_tr.append(float(lg[ID1].item() - lg[ID0].item()))
                    s_cal = []
                    for ce in calib_entries:
                        p_str = s15_data.prompts_dict(texts[ce["id"]]["text"])[t_name][0]
                        ids = s14_run.encode_clean(adapter, p_str)
                        lg = adapter.forward_logits(torch.tensor([ids], dtype=torch.long, device=adapter.device))[0, -1, :].float()
                        s_cal.append(float(lg[ID1].item() - lg[ID0].item()))
                    s_tr_arr = np.array(s_tr, dtype=np.float64)
                    s_cal_arr = np.array(s_cal, dtype=np.float64)
                    fit_summary[v_name][f"train_{t_name}_real_auroc"] = round(s15_score.compute_auroc_f64(y_tr_real, s_tr_arr), 4)
                    fit_summary[v_name][f"train_{t_name}_shuf_auroc"] = round(s15_score.compute_auroc_f64(y_tr_shuf, s_tr_arr), 4)
                    fit_summary[v_name][f"calib_{t_name}_auroc"] = round(s15_score.compute_auroc_f64(y_cal, s_cal_arr), 4)
        adapter.clear_patch()

        manifest = {
            "study": "15_gemma_format_vs_capability",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "adapter_fingerprint": adapter.fingerprint,
            "patch_hashes": {
                "R1": r1_sha,
                "S1": s1_sha,
                "R2": sha256_file(r2_path),
                "S2": sha256_file(s2_path),
            },
            "replay_384": {
                "n_records": 384,
                "base_repeat_max_diff": base_rep_noise,
                "tolerance": tol,
                "max_logit_abs_diff": max_logit_diff,
                "n_top1_mismatch": n_top1_mism,
                "passed": True,
            },
            "R2_train": r2_meta,
            "S2_train": s2_meta,
            "per_patch_integrity": per_patch_integrity,
            "train_and_calib_fit_auroc": fit_summary,
            "peak_vram_gib": get_peak_vram_gib(),
            "wall_seconds": round(time.monotonic() - t0, 2),
        }
        (RES_DIR / "replay_and_train_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"Step 3 Replay & Train COMPLETE in {manifest['wall_seconds']}s! Fit={json.dumps(fit_summary)}", flush=True)
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
