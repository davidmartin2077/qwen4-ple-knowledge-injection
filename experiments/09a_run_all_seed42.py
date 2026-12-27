"""Study 9A Overnight Supervisor: Runs Smoke Check -> Base, A, B, C, D (+Withdrawals), E in Clean Subprocesses.

Each group runs in an isolated Python subprocess so GPU VRAM and system RAM are 100% freed
between runs. Results are checkpointed after each group and aggregated into CSV + Markdown.
"""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "09_ple_ablation"
SCRIPT = ROOT / "experiments" / "09a_reading_ablation.py"


def run_cmd(args: list[str], label: str):
    print(f"\n>>> [{label}] Running: {' '.join(args)}", flush=True)
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, str(SCRIPT)] + args, cwd=str(ROOT))
    dt = time.monotonic() - t0
    print(f"<<< [{label}] Exited with code {p.returncode} in {dt:.1f}s", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"Step {label} failed with exit code {p.returncode}")


def aggregate_seed(seed: int = 42):
    groups = ["Base", "A", "B", "C", "D", "E"]
    loaded = {}
    for g in groups:
        fp = OUT_DIR / f"seed{seed}_{g}.json"
        if fp.exists():
            loaded[g] = json.loads(fp.read_text("utf8"))

    assert "Base" in loaded, "Missing Base result!"
    base_sp = {r["id"]: r["correct"] for r in loaded["Base"]["eval"]["details"]["shared_prefix_20"]}
    base_ur = {r["id"]: r["correct"] for r in loaded["Base"]["eval"]["details"]["unrelated_20"]}
    sp_denom = sum(1 for v in base_sp.values() if v)
    ur_denom = sum(1 for v in base_ur.values() if v)

    def _side_effect(details_dict):
        sp_drop = sum(1 for r in details_dict["shared_prefix_20"] if base_sp.get(r["id"]) and not r["correct"])
        ur_drop = sum(1 for r in details_dict["unrelated_20"] if base_ur.get(r["id"]) and not r["correct"])
        return f"sp:{sp_drop}/{sp_denom}, ur:{ur_drop}/{ur_denom}"

    rows = []

    def add_row(label: str, g_obj: dict, eval_block: dict, is_withdrawal: bool = False):
        m = eval_block["metrics"]
        rows.append({
            "group_seed": f"{label} / s{seed}",
            "train_orig_30": m["train_orig_30"],
            "dev_para_15": m["dev_para_15"],
            "blind_para_15": m["blind_para_15"],
            "official_ans_17": m["official_answerable_17"],
            "official_abstain_3": m["official_abstain_3"],
            "official_total_20": m["official_total_20"],
            "confusion_cnt": m["official_wrong_non_abstain"],
            "side_effect_drop": _side_effect(eval_block["details"]),
            "mean_gate": m["mean_gate_official"],
            "peak_vram_gib": g_obj["peak_vram_gib"],
            "min_avail_ram_gib": g_obj["min_avail_ram_gib"],
            "train_s": 0.0 if is_withdrawal else g_obj["train_seconds"],
            "param_size_kb": f"tbl:{g_obj['table_iq4_kb']}KB / rd:{g_obj['read_fp16_kb']}KB",
        })

    for g in groups:
        if g not in loaded:
            continue
        add_row(g, loaded[g], loaded[g]["eval"], is_withdrawal=False)
        if g == "D":
            for wname in ("D_no_table", "D_no_read", "D_none"):
                if wname in loaded[g].get("withdrawals", {}):
                    add_row(wname, loaded[g], loaded[g]["withdrawals"][wname], is_withdrawal=True)

    csv_path = OUT_DIR / f"summary_9a_seed{seed}.csv"
    with csv_path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    md_lines = [
        f"# Study 9A Results Summary (Seed {seed})",
        "",
        "| 组别 / 种子 | 原问 (30) | 开发改写 (15) | 盲评改写 (15) | 可答 /17 | 拒答 /3 | 总分 /20 | 串台/非拒答错 | 旁路退化 (底座对→后错) | 门值均值 | 显存峰值 | 最低可用内存 | 训练耗时 | 表 / 读取参数大小 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['group_seed']} | {r['train_orig_30']} | {r['dev_para_15']} | {r['blind_para_15']} | "
            f"{r['official_ans_17']} | {r['official_abstain_3']} | {r['official_total_20']} | {r['confusion_cnt']} | "
            f"{r['side_effect_drop']} | {r['mean_gate']} | {r['peak_vram_gib']} GiB | {r['min_avail_ram_gib']} GiB | "
            f"{r['train_s']}s | {r['param_size_kb']} |"
        )
    md_path = OUT_DIR / f"summary_9a_seed{seed}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf8")
    print("\n" + "\n".join(md_lines), flush=True)
    print(f"\nSaved {csv_path} and {md_path}", flush=True)


def main():
    seed = 42
    # Smoke check already verified separately (pass --with-smoke to re-run)
    if "--with-smoke" in sys.argv:
        run_cmd(["--mode", "smoke", "--seed", str(seed)], "SMOKE_D_3STEPS")
    # Run all 6 groups in clean isolated subprocesses (exact bs=1 eval, VRAM-safe budget=300 w/ auto OOM guard)
    for g in ["Base", "A", "B", "C", "D", "E"]:
        out_fp = OUT_DIR / f"seed{seed}_{g}.json"
        if out_fp.exists():
            print(f">>> [SKIP] {out_fp} already exists.", flush=True)
            continue
        run_cmd(
            ["--mode", "run", "--group", g, "--seed", str(seed), "--steps", "48", "--eval-bs", "1", "--token-budget", "300"],
            f"GROUP_{g}",
        )
    # Aggregate full summary table
    aggregate_seed(seed=seed)


if __name__ == "__main__":
    main()
