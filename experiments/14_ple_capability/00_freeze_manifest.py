"""Freeze Study 14A & 14B protocol, dataset manifest, and code hashes BEFORE running any model."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import sklearn
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "14_ple_capability"


def hash_both(path: Path):
    raw = path.read_bytes()
    return {
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "lf_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
        "bytes": len(raw),
    }


def main():
    files = [
        "docs/14_ple_existing_capability.md",
        "data/14_ple_capability/study14_splits.json",
        "experiments/14_ple_capability/00_freeze_manifest.py",
        "experiments/14_ple_capability/01_build_dataset.py",
        "experiments/14_ple_capability/02_score_and_report.py",
        "experiments/14_ple_capability/03_run_model.py",
    ]
    hashes = {rel: hash_both(ROOT / rel) for rel in files}
    manifest = {
        "study": "14_ple_existing_capability",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "uci_zip_sha256": "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343",
        "models_order": ["gemma4", "ember1", "raskoll", "qwen4"],
        "seeds": {"train_patch_reset": 42, "a_shuffle": 1402, "boot_14a": 1401},
        "file_hashes": hashes,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sklearn": sklearn.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    out_p = DATA_DIR / "freeze_manifest.json"
    out_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Study 14 freeze manifest sealed: {out_p}")
    for k, v in hashes.items():
        print(f"  {k}: lf={v['lf_sha256'][:16]}...")


if __name__ == "__main__":
    main()
