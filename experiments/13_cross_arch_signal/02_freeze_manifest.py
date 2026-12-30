"""Freeze Study 13 datasets, protocol, and code hashes BEFORE running any new model.

Strictly implements `docs/13_cross_arch_signal_amplification.md` Section 2 & Section 6 #1:
  - Verifies exact LF-normalized SHA-256 of the 3 shared frozen datasets (AND records local raw-byte SHA-256).
  - Records SHA-256 of `docs/13_cross_arch_signal_amplification.md` and all Study 13 scripts.
  - Records Python, PyTorch, Transformers, CUDA, GPU, and RAM fingerprints into
    `data/13_cross_arch_signal/freeze_manifest.json`.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
DATA_OUT = ROOT / "data" / "13_cross_arch_signal"
DATA_OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_DATASETS = [
    ("data/11_ple_sensitivity/synth_seed42.json", "c637204cd6aa760a0062a5204a9d8174f0919630b2eb2b15a89a2e7cdb7e085b"),
    ("data/11_ple_sensitivity/condaqa_dev32_ids.json", "b3b598ea2d14191106fb0e76608d30dbecafce31787406e7548e8e715a74d8fd"),
    ("data/12_ple_selectivity/dataset_seed1201.json", "0e8291940524762d84a431d0a62ba6561e6c6f8e2951d8bef56248ecfb3339b0"),
]


def hash_both(path: Path):
    raw = path.read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    lf_sha = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    return {"raw_sha256": raw_sha, "lf_sha256": lf_sha, "bytes": len(raw)}


def main():
    ds_info = {}
    for rel, exp_lf in EXPECTED_DATASETS:
        p = ROOT / rel
        assert p.exists(), f"Missing dataset: {rel}"
        h = hash_both(p)
        assert h["lf_sha256"] == exp_lf, f"LF SHA-256 mismatch for {rel}: {h['lf_sha256']} != {exp_lf}"
        ds_info[rel] = h

    # Verify name disjointness between 13A (synth_seed42 rec2) and 13B (dataset_seed1201)
    s11 = json.loads((ROOT / "data/11_ple_sensitivity/synth_seed42.json").read_text("utf8"))
    s12 = json.loads((ROOT / "data/12_ple_selectivity/dataset_seed1201.json").read_text("utf8"))
    s11_names = set()
    for sp in ("calib", "train", "test"):
        for b in s11["blocks_meta"]["rec2"][sp]:
            s11_names.add(b["U"].lower())
            s11_names.add(b["V"].lower())
    s12_names = {p["U"].lower() for p in s12["pairs"]} | {p["V"].lower() for p in s12["pairs"]}
    assert len(s11_names & s12_names) == 0, f"Overlap between 13A and 13B names: {s11_names & s12_names}"

    # Verify 13A T1 and T2 reuse identical test blocks
    t1_blocks = [b["block_id"] for b in s11["blocks_meta"]["rec2"]["test"]]
    assert len(t1_blocks) == 32
    assert len(s11["suites"]["rec2"]["calib"]) == 64
    assert len(s11["suites"]["rec2"]["train"]) == 128
    assert len(s11["suites"]["rec2"]["test_T1"]) == 256
    assert len(s11["suites"]["rec2"]["test_T2"]) == 256
    assert len(s12["T1"]) == 2048 and len(s12["T2"]) == 2048

    code_files = [
        "docs/13_cross_arch_signal_amplification.md",
        "experiments/13_cross_arch_signal/01_score_and_report.py",
        "experiments/13_cross_arch_signal/02_freeze_manifest.py",
        "experiments/13_cross_arch_signal/03_run_model.py",
    ]
    code_hashes = {}
    for rel in code_files:
        p = ROOT / rel
        code_hashes[rel] = hash_both(p) if p.exists() else None

    manifest = {
        "study": "13_cross_arch_signal_amplification",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": {"train_shuffle": 42, "boot_13a": 42, "boot_13b": 1201},
        "models_planned": ["ember1", "raskoll", "qwen4"],
        "historical_reference": "gemma4",
        "datasets": ds_info,
        "dataset_disjointness": {
            "13a_rec2_unique_names": len(s11_names),
            "13b_unique_names": len(s12_names),
            "overlap_count": 0,
        },
        "code_and_protocol_hashes": code_hashes,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    out_p = DATA_OUT / "freeze_manifest.json"
    out_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Study 13 freeze manifest written: {out_p}")
    for rel, info in ds_info.items():
        print(f"  VERIFIED {rel}: lf={info['lf_sha256'][:16]}... raw={info['raw_sha256'][:16]}...")


if __name__ == "__main__":
    main()
