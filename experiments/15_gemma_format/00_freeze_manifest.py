"""Freeze Study 15 protocol, data, scripts, reused dependencies, model fingerprint, and R1/S1 patch hashes."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "15_gemma_format"
GEMMA4_DIR = Path("F:/LLM-Models/study10_hf/gemma4_e2b_it")


def hash_both(path: Path):
    raw = path.read_bytes()
    return {
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "lf_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
        "bytes": len(raw),
    }


def sha256_head(path: Path, n_bytes: int = 16 * 1024 * 1024) -> str:
    with path.open("rb") as f:
        return hashlib.sha256(f.read(n_bytes)).hexdigest()[:16]


def main():
    repo_files = [
        "docs/15_gemma_format_vs_capability.md",
        "data/14_ple_capability/study14_splits.json",
        "data/15_gemma_format/eval_inputs_unlabeled.json",
        "data/15_gemma_format/eval_labels_sealed.json",
        "experiments/10_cross_arch/model_adapters.py",
        "experiments/14_ple_capability/01_build_dataset.py",
        "experiments/14_ple_capability/03_run_model.py",
        "experiments/15_gemma_format/00_freeze_manifest.py",
        "experiments/15_gemma_format/01_build_dataset.py",
        "experiments/15_gemma_format/02_score_and_report.py",
        "experiments/15_gemma_format/03_replay_and_train.py",
        "experiments/15_gemma_format/04_fit_direction.py",
        "experiments/15_gemma_format/05_run_formal_and_intervene.py",
        "results/14_ple_capability/gemma4/patch_A_real.pt",
        "results/14_ple_capability/gemma4/patch_A_shuffle.pt",
    ]
    hashes = {rel: hash_both(ROOT / rel) for rel in repo_files}

    assert hashes["results/14_ple_capability/gemma4/patch_A_real.pt"]["raw_sha256"] == "7c336c955e54c8ccd331800642b9f9d3533cbb5745e879364c64bd2dd871c2bc"
    assert hashes["results/14_ple_capability/gemma4/patch_A_shuffle.pt"]["raw_sha256"] == "8c4be461c19c8801ef2f70dc4e8fcc0dbf8e211519a34e886cd382178ef18ba2"

    manifest = {
        "study": "15_gemma_format_vs_capability",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "uci_zip_sha256": "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343",
        "gemma4_checkpoint": {
            "dir": str(GEMMA4_DIR),
            "revision": "4adf15748de9e1a0097b6274cee9c15836c41c37",
            "config_sha256": hashlib.sha256((GEMMA4_DIR / "config.json").read_bytes()).hexdigest(),
            "tokenizer_sha256": hashlib.sha256((GEMMA4_DIR / "tokenizer.json").read_bytes()).hexdigest(),
            "safetensors_head16_sha256": sha256_head(GEMMA4_DIR / "model.safetensors"),
        },
        "seeds": {"train_patch": 42, "orthogonal_controls": 1503, "bootstrap": 1501},
        "file_hashes": hashes,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    out_p = DATA_DIR / "freeze_manifest.json"
    out_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Study 15 freeze manifest sealed: {out_p}")


if __name__ == "__main__":
    main()
