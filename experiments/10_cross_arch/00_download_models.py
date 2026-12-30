"""Download pinned Study 10 checkpoints to F:/LLM-Models/study10_hf and inspect headers."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from huggingface_hub import snapshot_download
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = Path("F:/LLM-Models/study10_hf")
RESULTS_DIR = ROOT / "results" / "10_cross_arch"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_ROOT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "raskoll": {
        "repo_id": "Raskoll/qwen3-0.6b-engram",
        "revision": "64c20ea9ac294371e68cdfacfa57ae3225694a23",
        "local_dir": MODEL_ROOT / "raskoll_qwen3_0.6b_engram",
    },
    "ember1": {
        "repo_id": "dihazkawsar/Ember-1",
        "revision": "310d0da897b1c80ffc409ca9cb25d93d4ee27e84",
        "local_dir": MODEL_ROOT / "ember1",
    },
    "gemma4": {
        "repo_id": "google/gemma-4-E2B-it",
        "revision": "4adf15748de9e1a0097b6274cee9c15836c41c37",
        "local_dir": MODEL_ROOT / "gemma4_e2b_it",
    },
}


def inspect_dir(local_dir: Path) -> dict:
    files = sorted(str(p.relative_to(local_dir)) for p in local_dir.rglob("*") if p.is_file())
    py_files = [f for f in files if f.endswith(".py")]
    cfg = {}
    cfg_path = local_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf8"))

    # Inspect key embedding / engram / per_layer tensors from safetensors headers
    interesting_tensors = {}
    st_files = sorted(local_dir.glob("*.safetensors"))
    for st in st_files:
        with safe_open(str(st), framework="pt", device="cpu") as f:
            for k in f.keys():
                kl = k.lower()
                if any(w in kl for w in ("engram", "lut", "ngram", "per_layer", "embed_tokens")):
                    sl = f.get_slice(k)
                    interesting_tensors[k] = {"file": st.name, "shape": list(sl.get_shape()), "dtype": str(sl.get_dtype())}

    return {
        "n_files": len(files),
        "py_files": py_files,
        "safetensors_files": [p.name for p in st_files],
        "total_gb": round(sum(p.stat().st_size for p in local_dir.rglob("*") if p.is_file()) / (1024**3), 3),
        "architectures": cfg.get("architectures"),
        "model_type": cfg.get("model_type"),
        "auto_map": cfg.get("auto_map"),
        "interesting_tensors": interesting_tensors,
    }


def main():
    manifest = {"downloaded_at": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}}
    for key, spec in MODELS.items():
        t0 = time.monotonic()
        print(f"\n=== Downloading {key}: {spec['repo_id']} @ {spec['revision'][:10]} ===", flush=True)
        local_dir = spec["local_dir"]
        snapshot_download(
            repo_id=spec["repo_id"],
            revision=spec["revision"],
            local_dir=str(local_dir),
            resume_download=True,
        )
        dt = round(time.monotonic() - t0, 1)
        info = inspect_dir(local_dir)
        info["repo_id"] = spec["repo_id"]
        info["revision"] = spec["revision"]
        info["local_dir"] = str(local_dir)
        info["download_seconds"] = dt
        manifest["models"][key] = info
        print(f"  Done {key} in {dt}s | {info['total_gb']} GiB | py={info['py_files']}", flush=True)
        for tk, tv in info["interesting_tensors"].items():
            print(f"    tensor: {tk} -> {tv['shape']} ({tv['dtype']})", flush=True)

    out_path = RESULTS_DIR / "models_manifest.json"
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\nSaved manifest to {out_path}", flush=True)


if __name__ == "__main__":
    main()
