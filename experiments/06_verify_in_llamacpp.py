"""Verify Study 6 trained IQ4_NL patches directly inside native llama.cpp (Qwen4-35B-A3B GGUF).

Loads patches exported by `experiments/06_sparse_delta_ple_backprop.py` from
`results/06_sparse_delta_ple_backprop/raw.json`, hot-patches them into a temporary
GGUF copy served by `llama-server`, and evaluates both individual and merged
held-out cloze, held-out chat, control isolation, and rollback!
"""
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.iq4_nl import ROW_BYTES, validate_iq4_codec
from src.server_patcher import (
    EXE,
    RESULTS_DIR,
    PLETablePatcher,
    chat_reply,
    complete,
    run_with_temp_server,
    seq_prob,
)

OUT_DIR = RESULTS_DIR / "06_sparse_delta_ple_backprop"
CONTROLS = [
    ("资料显示，富士山位于", "日本"),
    ("资料显示，奇琴伊察位于", "墨西哥"),
]


def eval_on_llama(item):
    target = item["target"]
    ho_c = []
    for rec in item["base"]["heldout_cloze"]:
        # Reconstruct prompt from tasks or store prompts in raw.json
        pass


def run(a, b):
    from experiments.zero6_tasks import TASKS_BY_ID  # fallback unused; import directly below


def _run_verify(a, b):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "study6", Path(__file__).resolve().parent / "06_sparse_delta_ple_backprop.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tasks_by_id = {t["id"]: t for t in mod.TASKS}

    trained = json.loads((OUT_DIR / "raw.json").read_text(encoding="utf8"))
    t0 = time.monotonic()
    verified = []

    with PLETablePatcher(a, b) as patcher:
        base_controls = [seq_prob(p, t) for p, t in CONTROLS]

        def eval_one(task):
            target = task["target"]
            clz = []
            for p in task["heldout_cloze"]:
                sp = seq_prob(p, target)
                gen = complete(p, n_predict=12, n_probs=1)["content"].strip()
                sp["greedy"] = gen
                sp["hit"] = target.lower() in gen.lower()
                clz.append(sp)
            cht = []
            for q in task["heldout_chat"]:
                rep, fin = chat_reply(q, max_tokens=32)
                cht.append({"q": q, "reply": rep, "finish": fin, "hit": target.lower() in rep.lower()})
            oth = []
            for p in task["other_attr"]:
                gen = complete(p, n_predict=10, n_probs=1)["content"].strip()
                oth.append({"prompt": p, "greedy": gen})
            return {"heldout_cloze": clz, "heldout_chat": cht, "other_attr": oth}

        merged_patch = {}
        for item in trained:
            tid = item["id"]
            task = tasks_by_id[tid]
            rows = item["rows"]
            old_bytes = bytes.fromhex(item["old_hex"])
            new_bytes = bytes.fromhex(item["new_hex"])
            validate_iq4_codec(new_bytes, EXE)

            # Verify old bytes match original GGUF bit-for-bit!
            cur_map = patcher.read_rows(rows)
            assert b"".join(cur_map[r] for r in rows) == old_bytes, f"Original GGUF mismatch on {tid}!"

            patch_map = {r: new_bytes[i * ROW_BYTES : (i + 1) * ROW_BYTES] for i, r in enumerate(rows)}
            merged_patch.update(patch_map)

            base_ev = eval_one(task)
            with patcher.patch_scope(patch_map):
                after_ev = eval_one(task)
                assert [seq_prob(p, t) for p, t in CONTROLS] == base_controls, f"Control changed on {tid}!"

            b_c = sum(x["hit"] for x in base_ev["heldout_cloze"])
            a_c = sum(x["hit"] for x in after_ev["heldout_cloze"])
            b_ch = sum(x["hit"] for x in base_ev["heldout_chat"])
            a_ch = sum(x["hit"] for x in after_ev["heldout_chat"])
            a_p = float(np.mean([x["prob"] for x in after_ev["heldout_cloze"]]))
            print(
                f"[llama.cpp VERIFY] {tid:22s} ({len(rows)*ROW_BYTES}B) | "
                f"heldout_cloze: {b_c}/4 -> {a_c}/4 (avgP={a_p:.3f}) | "
                f"heldout_chat: {b_ch}/4 -> {a_ch}/4 | replies={[c['reply'][:28] for c in after_ev['heldout_chat']]}",
                flush=True,
            )
            verified.append({"id": tid, "entity": item["entity"], "target": item["target"], "base": base_ev, "after_single": after_ev})

        # Also test all trained patches merged together simultaneously!
        print(f"\n--- Merged verification ({len(trained)} trained entities, {len(merged_patch)*ROW_BYTES} bytes total) ---", flush=True)
        with patcher.patch_scope(merged_patch):
            for v in verified:
                task = tasks_by_id[v["id"]]
                m_ev = eval_one(task)
                v["after_merged"] = m_ev
                print(
                    f"  [MERGED] {v['id']:22s} | clz={sum(x['hit'] for x in m_ev['heldout_cloze'])}/4 | "
                    f"chat={sum(x['hit'] for x in m_ev['heldout_chat'])}/4",
                    flush=True,
                )
            assert [seq_prob(p, t) for p, t in CONTROLS] == base_controls, "Control changed under merged patch!"

        # Final rollback verification
        assert [seq_prob(p, t) for p, t in CONTROLS] == base_controls
        print(f"llama.cpp verification & rollback PASSED in {time.monotonic()-t0:.1f}s!", flush=True)

    (OUT_DIR / "llamacpp_verified.json").write_text(json.dumps(verified, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    run_with_temp_server(_run_verify, OUT_DIR / "study6_llamacpp_verify.log")
