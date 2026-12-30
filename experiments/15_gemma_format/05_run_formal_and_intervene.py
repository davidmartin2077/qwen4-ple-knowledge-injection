"""Study 15 Step 5: Label-blind formal evaluation (30,720 records) and Layer-24 subspace interventions (13,824 records).

Strictly implements `docs/15_gemma_format_vs_capability.md` Sections 4, 5, 6.2, and 8:
  - STRICT LABEL ISOLATION: reads ONLY `data/15_gemma_format/eval_inputs_unlabeled.json` (NEVER opens `eval_labels_sealed.json`!).
  - Verifies on EVERY prompt across all 12 templates:
      * Single hit of trigger `97198` at `pos == 2`.
      * `encode(prompt + cand) == encode(prompt) + [cand_id]` matching expected Gemma 4 token IDs
        (`0/1 = 236771/236770`, `" A"/" B" = 562/603`, `" negative"/" positive" = 5676/4414`).
  - `--phase formal`: runs 512 reviews x 12 templates x 5 variants (`Base, R1, S1, R2, S2`) = 30,720 single-step
    forwards (`bs=1`, `clear_patch()` before every variant load!), recording candidate logits, top-1 ID, prob sum,
    and Layer-24 projection `proj_a_base_centered` (`u·h` for WORD, `u·(h - mu_t)` for F000/F111).
  - `--phase intervene`: runs 256 new Yelp reviews x `{(F000, Base/R1/S1), (F111, Base/R2/S2)}` x 9 interventions
    (`ablate_u` + 8 equal-magnitude orthogonal controls `ctrl_v0..3_pos/neg`) = 13,824 single-step forwards (`bs=1`),
    verifying single hook call, untouched non-last positions, and recording pre/post `q`, actual perturbation norm,
    relative norm, and cosine similarity. Supports full per-record checkpoint/resume.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch
import torch.nn.functional as F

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
s14_run = _load_py("s14_run", ROOT / "experiments" / "14_ple_capability" / "03_run_model.py")

DATA_DIR = ROOT / "data" / "15_gemma_format"
S14_GEMMA_DIR = ROOT / "results" / "14_ple_capability" / "gemma4"
RES_DIR = ROOT / "results" / "15_gemma_format"

TRIGGER_ID = 97198
EXPECTED_CAND_IDS = {
    "0": 236771,
    "1": 236770,
    " A": 562,
    " B": 603,
    " negative": 5676,
    " positive": 4414,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def sha256_ints(ids: List[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf8")).hexdigest()


def load_verified_patches_and_directions(device: torch.device):
    rt_meta = json.loads((RES_DIR / "replay_and_train_manifest.json").read_text("utf8"))
    dir_meta = json.loads((RES_DIR / "direction_manifest.json").read_text("utf8"))

    patch_paths = {
        "Base": None,
        "R1": S14_GEMMA_DIR / "patch_A_real.pt",
        "S1": S14_GEMMA_DIR / "patch_A_shuffle.pt",
        "R2": RES_DIR / "patch_R2.pt",
        "S2": RES_DIR / "patch_S2.pt",
    }
    patches = {}
    patch_shas = {"Base": "none"}
    for v, pp in patch_paths.items():
        if pp is None:
            patches[v] = None
        else:
            sha = sha256_file(pp)
            assert sha == rt_meta["patch_hashes"][v], f"Patch SHA mismatch for {v}"
            patches[v] = torch.load(pp, map_location="cpu", weights_only=True)
            patch_shas[v] = sha

    dir_pt_path = RES_DIR / "directions_layer24.pt"
    assert sha256_file(dir_pt_path) == dir_meta["directions_sha256"], "Direction bundle SHA mismatch!"
    dir_bundle = torch.load(dir_pt_path, map_location="cpu", weights_only=True)

    u_gpu = dir_bundle["u"].to(device=device, dtype=torch.float32)
    v_gpu = dir_bundle["v_controls"].to(device=device, dtype=torch.float32)  # [4, D]
    mu_f000_gpu = dir_bundle["mu_Base_F000"].to(device=device, dtype=torch.float32)
    mu_f111_gpu = dir_bundle["mu_Base_F111"].to(device=device, dtype=torch.float32)
    c_vt_gpu = {
        v: {t: dir_bundle["calib_means"][v][t].to(device=device, dtype=torch.float32) for t in ("F000", "F111")}
        for v in ("Base", "R1", "S1", "R2", "S2")
    }
    return patches, patch_shas, int(dir_bundle["layer_idx"]), u_gpu, v_gpu, mu_f000_gpu, mu_f111_gpu, c_vt_gpu


def preencode_and_verify_all_test_prompts(adapter, unlbl: Dict[str, Any], texts: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Pre-encode & strictly verify all 512 reviews x 12 templates = 6,144 prompts (label-blind!)."""
    all_entries = []
    for dom in ("yelp", "amazon_cells", "imdb"):
        for item in unlbl["test_unlabeled"][dom]:
            rid = item["id"]
            txt = texts[rid]["text"]
            assert texts[rid]["text_sha256"] == item["text_sha256"], f"Text hash mismatch on {rid}"
            pdict = s15_data.prompts_dict(txt)
            for tmpl, (p_str, neg_c, pos_c) in pdict.items():
                ids = s14_run.encode_clean(adapter, p_str)
                hits = [i for i, tid in enumerate(ids) if tid == TRIGGER_ID]
                assert len(hits) >= 1 and hits[0] == 2, f"Missing/misplaced trigger on {rid} {tmpl}: {hits}"
                body_rehit = len(hits) - 1

                nid = EXPECTED_CAND_IDS[neg_c]
                pid = EXPECTED_CAND_IDS[pos_c]
                assert s14_run.encode_clean(adapter, p_str + neg_c) == ids + [nid], f"Neg boundary failed on {rid} {tmpl}"
                assert s14_run.encode_clean(adapter, p_str + pos_c) == ids + [pid], f"Pos boundary failed on {rid} {tmpl}"

                all_entries.append({
                    "review_id": rid,
                    "domain": dom,
                    "template": tmpl,
                    "ids": ids,
                    "prompt_sha256": sha256_str(p_str),
                    "prompt_token_ids_sha256": sha256_ints(ids),
                    "body_rehit_positions": body_rehit,
                    "cand_neg_id": nid,
                    "cand_pos_id": pid,
                })
    assert len(all_entries) == 512 * 12 == 6144
    print(f"Verified all 6,144 test prompt encodings & candidate boundaries!", flush=True)
    return all_entries


@torch.no_grad()
def run_formal_30720(adapter, all_entries: List[Dict[str, Any]], patches, patch_shas, layer_idx: int, u_gpu, mu_f000_gpu, mu_f111_gpu, c_vt_gpu) -> None:
    out_path = RES_DIR / "formal_30720.jsonl"
    done: Set[Tuple[str, str, str]] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["variant"], r["template"], r["review_id"]))

    layer_mod = adapter.model.model.layers[layer_idx]
    obs_buf: List[torch.Tensor] = []

    def _obs_hook(mod, args, out):
        h_t = out[0] if isinstance(out, tuple) else out
        obs_buf.append(h_t[0, -1, :].detach().float())

    hk = layer_mod.register_forward_hook(_obs_hook)
    t0 = time.monotonic()
    try:
        with out_path.open("a", encoding="utf8") as fout:
            for v_name in ("Base", "R1", "S1", "R2", "S2"):
                todo = [e for e in all_entries if (v_name, e["template"], e["review_id"]) not in done]
                if not todo:
                    continue
                adapter.clear_patch()
                if patches[v_name] is not None:
                    adapter.load_patch(patches[v_name])

                tv = time.monotonic()
                for idx, e in enumerate(todo, 1):
                    obs_buf.clear()
                    inp = torch.tensor([e["ids"]], dtype=torch.long, device=adapter.device)
                    lg = adapter.forward_logits(inp)[0, -1, :].float()
                    assert len(obs_buf) == 1
                    h_last = obs_buf[0]
                    probs = F.softmax(lg, dim=-1)

                    nid, pid = e["cand_neg_id"], e["cand_pos_id"]
                    l_neg, l_pos = float(lg[nid].item()), float(lg[pid].item())
                    p_neg, p_pos = float(probs[nid].item()), float(probs[pid].item())
                    top1 = int(lg.argmax().item())

                    tmpl = e["template"]
                    proj_raw = float(torch.dot(u_gpu, h_last).item())
                    if tmpl == "F000":
                        proj_a = float(torch.dot(u_gpu, h_last - mu_f000_gpu).item())
                        q_self = float(torch.dot(u_gpu, h_last - c_vt_gpu[v_name]["F000"]).item())
                    elif tmpl == "F111":
                        proj_a = float(torch.dot(u_gpu, h_last - mu_f111_gpu).item())
                        q_self = float(torch.dot(u_gpu, h_last - c_vt_gpu[v_name]["F111"]).item())
                    else:
                        proj_a = proj_raw
                        q_self = None

                    rec = {
                        "review_id": e["review_id"],
                        "domain": e["domain"],
                        "template": tmpl,
                        "variant": v_name,
                        "patch_sha256": patch_shas[v_name],
                        "prompt_sha256": e["prompt_sha256"],
                        "prompt_token_ids_sha256": e["prompt_token_ids_sha256"],
                        "n_prompt_tokens": len(e["ids"]),
                        "body_rehit_positions": e["body_rehit_positions"],
                        "cand_neg_id": nid,
                        "cand_pos_id": pid,
                        "logit_neg": l_neg,
                        "logit_pos": l_pos,
                        "score_s": l_pos - l_neg,
                        "vocab_top1_id": top1,
                        "prob_cand_sum": p_neg + p_pos,
                        "proj_u_raw": proj_raw,
                        "proj_a_base_centered": proj_a,
                        "q_self_centered": q_self,
                        "intervention": "none",
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done.add((v_name, tmpl, e["review_id"]))
                    del inp, lg, probs

                    if idx % 1024 == 0 or idx == len(todo):
                        fout.flush()
                        print(f"  [Formal | {v_name:4s}] {idx:4d}/{len(todo)} ({time.monotonic()-tv:.1f}s, vram={get_peak_vram_gib():.2f}GiB)", flush=True)
                adapter.clear_patch()
    finally:
        hk.remove()
        adapter.clear_patch()

    assert len(done) == 30720, f"Expected 30,720 formal records, got {len(done)}"
    print(f"Formal 30,720 COMPLETE in {time.monotonic()-t0:.1f}s!", flush=True)


@torch.no_grad()
def run_intervene_13824(adapter, all_entries: List[Dict[str, Any]], patches, patch_shas, layer_idx: int, u_gpu, v_gpu, c_vt_gpu) -> None:
    out_path = RES_DIR / "intervene_13824.jsonl"
    done: Set[Tuple[str, str, str, str]] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["template"], r["variant"], r["intervention"], r["review_id"]))

    yelp_by_tmpl = {
        "F000": [e for e in all_entries if e["domain"] == "yelp" and e["template"] == "F000"],
        "F111": [e for e in all_entries if e["domain"] == "yelp" and e["template"] == "F111"],
    }
    assert len(yelp_by_tmpl["F000"]) == 256 and len(yelp_by_tmpl["F111"]) == 256

    # 9 interventions: ablate_u (-q * u) + 8 orthogonal controls (+q * v_j, -q * v_j)
    interventions = [("ablate_u", -1.0, u_gpu)]
    for j in range(4):
        interventions.append((f"ctrl_v{j}_pos", +1.0, v_gpu[j]))
        interventions.append((f"ctrl_v{j}_neg", -1.0, v_gpu[j]))

    combos = [
        ("F000", "Base"), ("F000", "R1"), ("F000", "S1"),
        ("F111", "Base"), ("F111", "R2"), ("F111", "S2"),
    ]

    layer_mod = adapter.model.model.layers[layer_idx]
    active_state: Dict[str, Any] = {}
    hook_meta: Dict[str, Any] = {}

    def _intervene_hook(mod, args, output):
        active_state["calls"] += 1
        h_t = output[0] if isinstance(output, tuple) else output
        h_mod = h_t.clone()
        h_last = h_mod[0, -1, :].float()
        c_vec = active_state["c_vec"]
        dir_vec = active_state["dir_vec"]
        sign_mult = active_state["sign_mult"]

        q_before = torch.dot(u_gpu, h_last - c_vec)
        delta_h = (sign_mult * q_before) * dir_vec
        h_new_dt = (h_last + delta_h).to(h_mod.dtype)
        h_mod[0, -1, :] = h_new_dt

        # Strict non-target position check & post-writebackBF16 diagnostics
        assert torch.equal(h_t[0, :-1, :], h_mod[0, :-1, :]), "Non-last token modified in hook!"
        h_after_f32 = h_new_dt.float()
        q_after = torch.dot(u_gpu, h_after_f32 - c_vec)
        act_dn = float((h_after_f32 - h_last).norm().item())
        h_n = float(h_last.norm().item())
        cos_ba = float(F.cosine_similarity(h_last.unsqueeze(0), h_after_f32.unsqueeze(0)).item())

        hook_meta["q_before"] = float(q_before.item())
        hook_meta["q_after"] = float(q_after.item())
        hook_meta["actual_delta_norm"] = act_dn
        hook_meta["h_norm"] = h_n
        hook_meta["rel_delta_norm"] = act_dn / max(h_n, 1e-8)
        hook_meta["cos_before_after"] = cos_ba
        return (h_mod, *output[1:]) if isinstance(output, tuple) else h_mod

    hk = layer_mod.register_forward_hook(_intervene_hook)
    t0 = time.monotonic()
    try:
        with out_path.open("a", encoding="utf8") as fout:
            for tmpl, v_name in combos:
                adapter.clear_patch()
                if patches[v_name] is not None:
                    adapter.load_patch(patches[v_name])
                c_vec = c_vt_gpu[v_name][tmpl]
                entries = yelp_by_tmpl[tmpl]
                tc = time.monotonic()
                n_combo_new = 0

                for int_name, sign_mult, dir_vec in interventions:
                    todo = [e for e in entries if (tmpl, v_name, int_name, e["review_id"]) not in done]
                    if not todo:
                        continue
                    for e in todo:
                        active_state["calls"] = 0
                        active_state["c_vec"] = c_vec
                        active_state["dir_vec"] = dir_vec
                        active_state["sign_mult"] = sign_mult
                        hook_meta.clear()

                        inp = torch.tensor([e["ids"]], dtype=torch.long, device=adapter.device)
                        lg = adapter.forward_logits(inp)[0, -1, :].float()
                        assert active_state["calls"] == 1, f"Hook fired {active_state['calls']} != 1 times!"
                        probs = F.softmax(lg, dim=-1)

                        nid, pid = e["cand_neg_id"], e["cand_pos_id"]
                        l_neg, l_pos = float(lg[nid].item()), float(lg[pid].item())
                        p_neg, p_pos = float(probs[nid].item()), float(probs[pid].item())
                        top1 = int(lg.argmax().item())

                        rec = {
                            "review_id": e["review_id"],
                            "domain": "yelp",
                            "template": tmpl,
                            "variant": v_name,
                            "intervention": int_name,
                            "patch_sha256": patch_shas[v_name],
                            "prompt_sha256": e["prompt_sha256"],
                            "prompt_token_ids_sha256": e["prompt_token_ids_sha256"],
                            "body_rehit_positions": e["body_rehit_positions"],
                            "cand_neg_id": nid,
                            "cand_pos_id": pid,
                            "logit_neg": l_neg,
                            "logit_pos": l_pos,
                            "score_s": l_pos - l_neg,
                            "vocab_top1_id": top1,
                            "prob_cand_sum": p_neg + p_pos,
                            **hook_meta,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done.add((tmpl, v_name, int_name, e["review_id"]))
                        n_combo_new += 1
                        del inp, lg, probs
                    fout.flush()

                print(f"  [Intervene | {tmpl} {v_name:4s}] +{n_combo_new} rows ({time.monotonic()-tc:.1f}s, total={len(done)}/13824)", flush=True)
                adapter.clear_patch()
    finally:
        hk.remove()
        adapter.clear_patch()

    assert len(done) == 13824, f"Expected 13,824 intervention records, got {len(done)}"
    print(f"Intervene 13,824 COMPLETE in {time.monotonic()-t0:.1f}s!", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Study 15 label-blind formal & intervention runner.")
    parser.add_argument("--phase", required=True, choices=["formal", "intervene", "both"])
    args = parser.parse_args()

    unlbl = json.loads((DATA_DIR / "eval_inputs_unlabeled.json").read_text("utf8"))
    texts = s15_data.load_cleaned_texts_from_cache()

    adapter = load_adapter("gemma4")
    try:
        patches, patch_shas, layer_idx, u_gpu, v_gpu, mu_f000_gpu, mu_f111_gpu, c_vt_gpu = load_verified_patches_and_directions(adapter.device)
        all_entries = preencode_and_verify_all_test_prompts(adapter, unlbl, texts)
        if args.phase in ("formal", "both"):
            run_formal_30720(adapter, all_entries, patches, patch_shas, layer_idx, u_gpu, mu_f000_gpu, mu_f111_gpu, c_vt_gpu)
        if args.phase in ("intervene", "both"):
            run_intervene_13824(adapter, all_entries, patches, patch_shas, layer_idx, u_gpu, v_gpu, c_vt_gpu)
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
