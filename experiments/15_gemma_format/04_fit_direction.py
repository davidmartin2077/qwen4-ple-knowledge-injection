"""Study 15 Step 4: Extract unpatched Base layer-24 sentiment direction `u`, orthogonal controls `v_j`, and calib mean vectors.

Strictly implements `docs/15_gemma_format_vs_capability.md` Section 6.1 & 6.2:
  - Hooks `adapter.model.model.layers[24]` (25th decoder block, pre-specified, never tuned).
  - Verifies empty/no-op clone hook leaves all 262,144 vocab logits bit-exact (0.0 diff), leaves non-last
    token positions untouched, fires ONCE per forward, and cleanly restores Base when removed.
  - Uses ONLY unpatched `Base` on the 128 disjoint Yelp direction-probe items (`WORD` template) to compute
    unit vector `u = (mean_pos - mean_neg) / ||mean_pos - mean_neg||` (reads ONLY `probe_labels`, NEVER `test_meta_and_labels`!).
  - Computes & saves 64-item Study 14 calibration mean vectors `c_{v,t}` for `v in {Base, R1, S1, R2, S2}`
    and `t in {F000, F111}` (`mu_t = c_{Base,t}`).
  - Generates 4 Gaussian vectors (`np.random.default_rng(1503)`), projects out `u`, and Gram-Schmidt
    orthonormalizes `v_0..v_3` (asserts orthonormal up to 1e-6).
  - Freezes `results/15_gemma_format/directions_layer24.pt` and `direction_manifest.json`.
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

from model_adapters import load_adapter


def _load_py(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s15_data = _load_py("s15_data", ROOT / "experiments" / "15_gemma_format" / "01_build_dataset.py")
s14_run = _load_py("s14_run", ROOT / "experiments" / "14_ple_capability" / "03_run_model.py")

DATA_DIR = ROOT / "data" / "15_gemma_format"
S14_SPLITS_PATH = ROOT / "data" / "14_ple_capability" / "study14_splits.json"
S14_GEMMA_DIR = ROOT / "results" / "14_ple_capability" / "gemma4"
RES_DIR = ROOT / "results" / "15_gemma_format"
LAYER_IDX = 24


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    t0 = time.monotonic()
    unlbl = json.loads((DATA_DIR / "eval_inputs_unlabeled.json").read_text("utf8"))
    # Read ONLY probe_labels from sealed file (NEVER read test_meta_and_labels!)
    probe_labels: Dict[str, int] = json.loads((DATA_DIR / "eval_labels_sealed.json").read_text("utf8"))["probe_labels"]
    splits14 = json.loads(S14_SPLITS_PATH.read_text("utf8"))
    texts = s15_data.load_cleaned_texts_from_cache()

    adapter = load_adapter("gemma4")
    try:
        adapter.clear_patch()
        layer_mod = adapter.model.model.layers[LAYER_IDX]
        mod_name = f"model.model.layers[{LAYER_IDX}] ({layer_mod.__class__.__name__})"

        # 1. Verify no-op clone hook on 8 calib probes
        calib_entries = splits14["14A"]["calib"]
        probe8_ids = [
            s14_run.encode_clean(adapter, s15_data.prompts_dict(texts[x["id"]]["text"])["F000"][0])
            for x in calib_entries[:8]
        ]

        with torch.no_grad():
            clean_logits = [
                adapter.forward_logits(torch.tensor([ids], dtype=torch.long, device=adapter.device))[0, -1, :].float().cpu()
                for ids in probe8_ids
            ]

        call_counts = []
        non_last_equal_flags = []
        captured_shapes = []

        def _noop_hook(module, args, output):
            call_counts.append(1)
            h_t = output[0] if isinstance(output, tuple) else output
            captured_shapes.append(list(h_t.shape))
            h_clone = h_t.clone()
            h_clone[0, -1, :] = h_clone[0, -1, :].float().to(h_clone.dtype)
            non_last_equal_flags.append(bool(torch.equal(h_t[0, :-1, :], h_clone[0, :-1, :])))
            return (h_clone, *output[1:]) if isinstance(output, tuple) else h_clone

        hk = layer_mod.register_forward_hook(_noop_hook)
        try:
            with torch.no_grad():
                hooked_logits = []
                for ids in probe8_ids:
                    call_counts.clear()
                    lg = adapter.forward_logits(torch.tensor([ids], dtype=torch.long, device=adapter.device))[0, -1, :].float().cpu()
                    assert len(call_counts) == 1, f"Expected hook to fire ONCE, fired {len(call_counts)} times"
                    hooked_logits.append(lg)
        finally:
            hk.remove()

        with torch.no_grad():
            post_remove_logits = [
                adapter.forward_logits(torch.tensor([ids], dtype=torch.long, device=adapter.device))[0, -1, :].float().cpu()
                for ids in probe8_ids
            ]

        noop_max_diff = max(float((a - b).abs().max().item()) for a, b in zip(clean_logits, hooked_logits))
        remove_max_diff = max(float((a - b).abs().max().item()) for a, b in zip(clean_logits, post_remove_logits))
        assert noop_max_diff == 0.0 and remove_max_diff == 0.0 and all(non_last_equal_flags)
        hidden_dim = int(captured_shapes[0][-1])
        print(f"Verified {mod_name}: hidden_dim={hidden_dim}, noop_diff={noop_max_diff}, remove_diff={remove_max_diff}", flush=True)

        # Helper to extract last-token hidden vector in FP64
        @torch.no_grad()
        def get_last_hidden_f64(prompt_str: str) -> np.ndarray:
            buf: List[torch.Tensor] = []
            def _obs(m, a, out):
                h_t = out[0] if isinstance(out, tuple) else out
                buf.append(h_t[0, -1, :].detach().float().cpu())
            h_obs = layer_mod.register_forward_hook(_obs)
            try:
                ids = s14_run.encode_clean(adapter, prompt_str)
                _ = adapter.forward_logits(torch.tensor([ids], dtype=torch.long, device=adapter.device))
            finally:
                h_obs.remove()
            assert len(buf) == 1
            return buf[0].numpy().astype(np.float64)

        # 2. Extract direction `u` strictly from unpatched Base on 128 disjoint Yelp probe items (WORD template)
        adapter.clear_patch()
        pos_vecs, neg_vecs = [], []
        for item in unlbl["probe_unlabeled"]:
            rid = item["id"]
            p_word = s15_data.prompts_dict(texts[rid]["text"])["WORD"][0]
            vec = get_last_hidden_f64(p_word)
            if int(probe_labels[rid]) == 1:
                pos_vecs.append(vec)
            else:
                neg_vecs.append(vec)
        assert len(pos_vecs) == 64 and len(neg_vecs) == 64
        mean_pos = np.mean(pos_vecs, axis=0)
        mean_neg = np.mean(neg_vecs, axis=0)
        diff_vec = mean_pos - mean_neg
        diff_norm = float(np.linalg.norm(diff_vec))
        assert diff_norm > 1e-6
        u_f64 = diff_vec / diff_norm

        # 3. Generate 4 orthogonal unit control directions v_0..v_3 (`np.random.default_rng(1503)`)
        rng = np.random.default_rng(1503)
        basis = [u_f64]
        v_list = []
        for _ in range(4):
            g = rng.standard_normal(hidden_dim).astype(np.float64)
            for b_vec in basis:
                g = g - float(np.dot(g, b_vec)) * b_vec
            gn = float(np.linalg.norm(g))
            assert gn > 1e-6
            v_unit = g / gn
            basis.append(v_unit)
            v_list.append(v_unit)
        v_mat_f64 = np.stack(v_list, axis=0)  # [4, D]

        # Verify strict orthonormality
        all_5 = np.vstack([u_f64[None, :], v_mat_f64])  # [5, D]
        gram = all_5 @ all_5.T
        max_ortho_err = float(np.max(np.abs(gram - np.eye(5))))
        assert max_ortho_err < 1e-10, f"Orthonormality error: {max_ortho_err}"

        # 4. Compute calibration mean vectors c_{v,t} across 64 Study 14 calib items for Base, R1, S1, R2, S2 on F000 & F111
        patch_files = {
            "Base": None,
            "R1": S14_GEMMA_DIR / "patch_A_real.pt",
            "S1": S14_GEMMA_DIR / "patch_A_shuffle.pt",
            "R2": RES_DIR / "patch_R2.pt",
            "S2": RES_DIR / "patch_S2.pt",
        }
        calib_means: Dict[str, Dict[str, torch.Tensor]] = {}
        calib_mean_proj_on_u: Dict[str, float] = {}

        for v_name, p_path in patch_files.items():
            adapter.clear_patch()
            if p_path is not None:
                adapter.load_patch(torch.load(p_path, map_location="cpu", weights_only=True))
            calib_means[v_name] = {}
            for t_name in ("F000", "F111"):
                vecs = [
                    get_last_hidden_f64(s15_data.prompts_dict(texts[ce["id"]]["text"])[t_name][0])
                    for ce in calib_entries
                ]
                m_vec = np.mean(vecs, axis=0)
                calib_means[v_name][t_name] = torch.from_numpy(m_vec.astype(np.float32))
                calib_mean_proj_on_u[f"{v_name}_{t_name}"] = round(float(np.dot(u_f64, m_vec)), 6)
        adapter.clear_patch()

        save_bundle = {
            "layer_idx": LAYER_IDX,
            "hidden_dim": hidden_dim,
            "probe_ids_sha256": unlbl["probe_ids_sha256"],
            "u": torch.from_numpy(u_f64.astype(np.float32)),
            "v_controls": torch.from_numpy(v_mat_f64.astype(np.float32)),
            "mu_Base_F000": calib_means["Base"]["F000"],
            "mu_Base_F111": calib_means["Base"]["F111"],
            "calib_means": calib_means,
        }
        dir_pt_path = RES_DIR / "directions_layer24.pt"
        torch.save(save_bundle, dir_pt_path)
        dir_sha = sha256_file(dir_pt_path)

        manifest = {
            "study": "15_gemma_format_vs_capability",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "layer_idx": LAYER_IDX,
            "layer_module_name": mod_name,
            "hidden_dim": hidden_dim,
            "probe_ids_sha256": unlbl["probe_ids_sha256"],
            "raw_pos_minus_neg_norm": round(diff_norm, 6),
            "max_orthonormality_error": max_ortho_err,
            "noop_hook_max_logit_diff": noop_max_diff,
            "remove_hook_max_logit_diff": remove_max_diff,
            "calib_mean_projections_on_u": calib_mean_proj_on_u,
            "directions_file": str(dir_pt_path.relative_to(ROOT)),
            "directions_sha256": dir_sha,
            "wall_seconds": round(time.monotonic() - t0, 2),
        }
        (RES_DIR / "direction_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"Step 4 Direction Fit COMPLETE in {manifest['wall_seconds']}s! sha256={dir_sha[:16]}... | calib_u_proj={calib_mean_proj_on_u}", flush=True)
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
