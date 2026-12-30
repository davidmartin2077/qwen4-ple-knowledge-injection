"""Study 13 single-model isolated runner (Ember-1 / Raskoll / Qwen4-35B-A3B).

Strictly implements `docs/13_cross_arch_signal_amplification.md` Sections 2, 3, 4, and 6:
  - Runs ONE model per process (clean GPU lifecycle; never co-loads two models).
  - Unifies prefix trigger semantics: fixed prefix `Session: Quartz\\n`, locates the LAST token of `Quartz`
    strictly before `\\n`, extracts ALL native context-complete N-gram rows at that terminal position
    across participating layers/orders/heads, deduplicated by `(physical_table, row_id)`, and verifies
    against a real forward hook on the actual embedding module.
  - Performs full pre-training tokenizer & body-collision scan across 13A + 13B + Velvet negative controls
    (never drops or swaps keys based on test collisions; records exact collision-clean & equal-length group lists).
  - Runs 13A training (Bias: 8 steps, Balanced: 32 steps, AdamW lr=0.03, wd=0, grad clip 5.0, per-row true
    orig_norm shell [0.75, 1.6]), full-vocab integrity checks (base repeat, zero-init, Velvet non-trigger,
    unload restore, reload match, frozen weight & non-target row immutability), and 64-item calibration fit.
  - Evaluates 13A (T1 256 + T2 256 + CondaQA 128) x 3 variants = 1,920 formal records, then re-loads and
    SHA256-verifies the exact same patches for 13B (T1 2,048 + T2 2,048) x 3 variants = 12,288 formal records,
    with per-(stage, template, variant) checkpoint/resume support.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "10_cross_arch"))

from model_adapters import get_avail_ram_gb, get_peak_vram_gib, load_adapter

S11_DATA = ROOT / "data" / "11_ple_sensitivity"
S12_DATA = ROOT / "data" / "12_ple_selectivity"
CONDAQA_CACHE = Path("F:/LLM-Models/study10_hf/condaqa_dev_cache.json")
OUT_ROOT = ROOT / "results" / "13_cross_arch_signal"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

SEED_TRAIN = 42
PREFIX_PRE = "Session: "
PREFIX_Q = "Session: Quartz"
PREFIX_LINE = "Session: Quartz\n"
VELVET_LINE = "Session: Velvet\n"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_ints(ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode("utf8")).hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def _load_py_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# Study 13 Qwen4 Adapter (reuses Study 6 loader + Study 9B bit-exact selective NF4)
# =============================================================================
class Study13Qwen4Adapter:
    """Clean Study 13 adapter for Qwen4-35B-A3B (NF4 backbone + mmap GGUF IQ4_NL PLE).

    Important Study 13 Section 3 & 4 fixes vs Study 6:
      - Uses TRUE `orig_norm` (no `clamp_min(1.0)`!) so zero-delta projection NEVER alters orig rows.
      - NEVER enables Study 9B conditional gating or zero-reset of orig rows.
      - Exposes the exact same interface as `Ember1Adapter` and `RaskollAdapter`.
    """

    def __init__(self):
        self.model_key = "qwen4"
        self.device = torch.device("cuda:0")
        t0 = time.monotonic()

        mod06 = _load_py_module("study06_mod", ROOT / "experiments" / "06_sparse_delta_ple_backprop.py")
        mod09b = _load_py_module("study09b_mod", ROOT / "experiments" / "09b_joint_addressing.py")
        from src.iq4_nl import unpack_rows
        from src.ple_hash import ple_rows_by_pos, row_to_head

        self._unpack_rows = unpack_rows
        self._ple_rows_by_pos = ple_rows_by_pos
        self._row_to_head = row_to_head

        hf_dir = mod06.HF_MODEL_DIR
        model, tokenizer, ple_emb, gguf_meta, _ = mod06.load_model_and_gguf_ple(hf_dir, offload_top_layers=0)
        self.model = model
        self.tokenizer = tokenizer
        self.ple_emb = ple_emb  # GGUFSparseDeltaEmbedding
        self.gguf_meta = gguf_meta
        self.model.eval()

        # Verify bit-exact equivalence BEFORE vs AFTER installing Study 9B selective NF4 dequantization!
        probe_ids = self.encode_prompt("Session: Quartz\nRead the status of Sabig. Return 1 for open and 0 for closed.\nSabig: closed\nGetas: open\nAnswer: ")
        inp = torch.tensor([probe_ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            lg_before = self.model(input_ids=inp, use_cache=False).logits[0, -1, :].float().cpu()
        mod09b.install_selective_nf4_experts(self.model)
        with torch.no_grad():
            lg_after = self.model(input_ids=inp, use_cache=False).logits[0, -1, :].float().cpu()
        sel_diff = float((lg_before - lg_after).abs().max().item())
        del inp, lg_before, lg_after
        assert sel_diff == 0.0, f"Selective NF4 mismatch: {sel_diff}"
        print(f"  [Qwen4] Selective NF4 verified bit-exact (max_diff={sel_diff})", flush=True)

        self.fingerprint = {
            "model_key": "qwen4",
            "hf_dir": str(hf_dir),
            "dtype": "nf4_bf16_iq4nl_ple",
            "selective_nf4_max_diff": sel_diff,
            "gguf_ple_rows": 160003584,
            "gguf_ple_dim": 128,
            "load_seconds": round(time.monotonic() - t0, 2),
        }

    def encode_prompt(self, prompt: str) -> List[int]:
        ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        # Ensure no trailing EOS
        if ids and self.tokenizer.eos_token_id is not None and ids[-1] == self.tokenizer.eos_token_id:
            ids = ids[:-1]
        return ids

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, use_cache=False)
        return out.logits

    def clear_patch(self):
        self.ple_emb.clear_patch()

    def set_trainable_keys(
        self,
        keys: Sequence[Tuple[str, int]],
        init_map: Optional[Dict[Tuple[str, int], torch.Tensor]] = None,
    ) -> List[nn.Parameter]:
        rids = sorted(set(int(r) for tname, r in keys if tname == "qwen4_ple"))
        assert rids, "Empty Qwen4 keys!"
        self.ple_emb.override_quantized_map = None
        self.ple_emb.target_rows = rids
        self.ple_emb.row_to_slot = {r: i for i, r in enumerate(rids)}
        raw = self.ple_emb.read_raw_rows(rids)
        orig_np = self._unpack_rows(raw)  # (R, 128) float32
        self.ple_emb.orig_fp32 = torch.from_numpy(orig_np).to(self.device, dtype=torch.float32)
        # CRITICAL Study 13 Section 4 fix: use TRUE orig norm (NO clamp_min(1.0)!)
        self.ple_emb.native_norms = torch.linalg.norm(self.ple_emb.orig_fp32, dim=-1, keepdim=True).clamp_min(1e-6)
        if init_map is not None:
            d_init = torch.stack([init_map[("qwen4_ple", r)] for r in rids], dim=0).to(self.device, dtype=torch.float32).clone()
        else:
            d_init = torch.zeros_like(self.ple_emb.orig_fp32)
        self.ple_emb.delta = nn.Parameter(d_init, requires_grad=True)
        return [self.ple_emb.delta]

    @torch.no_grad()
    def project_all_norm_shells(self, min_mult: float, max_mult: float) -> Tuple[int, int]:
        if self.ple_emb.delta is None:
            return 0, 0
        x = self.ple_emb.orig_fp32 + self.ple_emb.delta
        nrm = torch.linalg.norm(x, dim=-1, keepdim=True)
        lo = min_mult * self.ple_emb.native_norms
        hi = max_mult * self.ple_emb.native_norms
        was_proj = int(((nrm < lo) | (nrm > hi)).sum().item())
        clamped = torch.clamp(nrm, lo, hi)
        self.ple_emb.delta.copy_(x * (clamped / nrm.clamp_min(1e-8)) - self.ple_emb.orig_fp32)
        return was_proj, len(self.ple_emb.target_rows)

    def export_patch(self) -> Dict[str, Any]:
        assert self.ple_emb.delta is not None
        d_cpu = self.ple_emb.delta.detach().cpu().float().clone()
        n_rows = len(self.ple_emb.target_rows)
        n_params = int(d_cpu.numel())
        return {
            "model_key": "qwen4",
            "tables": {
                "qwen4_ple": {
                    "row_ids": list(self.ple_emb.target_rows),
                    "delta": d_cpu,
                    "row_dim": 128,
                }
            },
            "total_rows": n_rows,
            "total_params": n_params,
            "payload_bytes_fp32": n_params * 4,
            "payload_bytes_bf16": n_params * 2,
        }

    def load_patch(self, patch_obj: Dict[str, Any]):
        self.clear_patch()
        info = patch_obj["tables"]["qwen4_ple"]
        init_map = {("qwen4_ple", int(r)): info["delta"][i] for i, r in enumerate(info["row_ids"])}
        self.set_trainable_keys([("qwen4_ple", int(r)) for r in info["row_ids"]], init_map=init_map)

    def get_frozen_probe_weights(self) -> List[Tuple[str, torch.Tensor]]:
        return [
            ("embed_tokens", self.model.model.embed_tokens.weight[:8, :8].detach().cpu().clone()),
            ("ple_key_proj", self.model.model.layers[1].ple.key_proj.weight[:8, :8].detach().cpu().clone()),
            ("ple_value_proj", self.model.model.layers[1].ple.value_proj.weight[:8, :8].detach().cpu().clone()),
        ]

    def non_target_row_digest(self, excluded_rows: Set[int]) -> str:
        probe_rows = [r for r in (0, 1, 2, 100, 1000) if r not in excluded_rows][:3]
        raw = self.ple_emb.read_raw_rows(probe_rows)
        return hashlib.sha256(raw).hexdigest()

    def close(self):
        self.clear_patch()
        self.ple_emb.close()
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


# =============================================================================
# Unified Trigger Key Extraction, Forward Hook Verification & Collision Audit
# =============================================================================
def encode_prompt_clean(adapter, prompt: str) -> List[int]:
    ids = adapter.tokenizer.encode(prompt, add_special_tokens=True)
    if ids and adapter.tokenizer.eos_token_id is not None and ids[-1] == adapter.tokenizer.eos_token_id:
        ids = ids[:-1]
    return ids


def verify_digit_and_prefix_rules(adapter, all_prompts: Sequence[str]) -> Dict[str, Any]:
    """Section 2: Verify model's own tokenizer, BOS/no-EOS rule, prefix tokens, and exact 0/1 digit IDs."""
    ids_pre = encode_prompt_clean(adapter, PREFIX_PRE)
    ids_q = encode_prompt_clean(adapter, PREFIX_Q)
    ids_line = encode_prompt_clean(adapter, PREFIX_LINE)
    assert ids_line[: len(ids_q)] == ids_q, f"Quartz prefix boundary mismatch: {ids_q} vs {ids_line}"
    assert ids_q[: len(ids_pre)] == ids_pre or len(ids_q) > len(ids_pre) - 1, f"Unexpected prefix split: {ids_pre} vs {ids_q}"

    q_end_pos = len(ids_q) - 1
    q_tok_strs = adapter.tokenizer.convert_ids_to_tokens(ids_line)

    # Determine digit IDs from first prompt + "0" / "1"
    p0 = all_prompts[0]
    base_0 = encode_prompt_clean(adapter, p0)
    a0 = encode_prompt_clean(adapter, p0 + "0")
    a1 = encode_prompt_clean(adapter, p0 + "1")
    assert a0[:-1] == base_0 and a1[:-1] == base_0, f"Digit append changed prompt prefix! {base_0[-3:]} vs {a0[-4:]} / {a1[-4:]}"
    id0, id1 = int(a0[-1]), int(a1[-1])
    assert id0 != id1, f"Digit 0 and 1 mapped to same ID: {id0}"

    # Verify across EVERY prompt!
    n_checked = 0
    for p in all_prompts:
        ids = encode_prompt_clean(adapter, p)
        assert ids[: len(ids_q)] == ids_q, f"Prompt prefix mismatch on {p[:30]!r}: {ids[:len(ids_q)]} != {ids_q}"
        e0 = encode_prompt_clean(adapter, p + "0")
        e1 = encode_prompt_clean(adapter, p + "1")
        assert e0 == ids + [id0], f"Digit '0' boundary mismatch on prompt ending {p[-20:]!r}"
        assert e1 == ids + [id1], f"Digit '1' boundary mismatch on prompt ending {p[-20:]!r}"
        n_checked += 1

    # Find newline token IDs
    nl_ids = set()
    for nl_s in ("\n", "\n\n"):
        enc = adapter.tokenizer.encode(nl_s, add_special_tokens=False)
        if len(enc) == 1:
            nl_ids.add(int(enc[0]))

    info = {
        "prefix_ids_up_to_quartz": ids_q,
        "prefix_line_ids": ids_line,
        "prefix_line_tokens": [str(x) for x in q_tok_strs],
        "quartz_end_pos": q_end_pos,
        "quartz_end_token_id": int(ids_q[-1]),
        "quartz_end_token_str": str(q_tok_strs[q_end_pos]),
        "id0": id0,
        "id1": id1,
        "newline_ids": sorted(nl_ids),
        "n_prompts_verified": n_checked,
        "bos_token_id": adapter.tokenizer.bos_token_id,
        "eos_token_id": adapter.tokenizer.eos_token_id,
    }
    print(f"Tokenizer verified ({n_checked} prompts): q_end_pos={q_end_pos} ({q_tok_strs[q_end_pos]!r}), id0={id0}, id1={id1}, prefix={q_tok_strs}", flush=True)
    return info


@torch.no_grad()
def extract_and_verify_trigger_keys(
    model_key: str,
    adapter,
    sample_prompt: str,
    tok_info: Dict[str, Any],
) -> Tuple[List[Tuple[str, int]], List[Dict[str, Any]], Dict[str, Any]]:
    """Section 3: Extract ALL context-complete native N-gram rows at `quartz_end_pos` and verify via real forward hook!"""
    q_end_pos = int(tok_info["quartz_end_pos"])
    ids = encode_prompt_clean(adapter, sample_prompt)
    inp = torch.tensor([ids], dtype=torch.long, device=adapter.device)

    key_records: List[Dict[str, Any]] = []
    unique_keys_set: Set[Tuple[str, int]] = set()
    tables_used: Set[str] = set()

    if model_key == "ember1":
        # Hook every engram layer's embed module during a real forward pass
        captured: Dict[int, torch.Tensor] = {}
        hooks = []
        for lid in adapter.model.config.engram_layer_ids:
            def _mk_hook(layer_id):
                def _hk(mod, args, out):
                    captured[layer_id] = args[0].detach().cpu()
                return _hk
            hooks.append(adapter.model.layers[lid].engram.embed.register_forward_hook(_mk_hook(lid)))
        try:
            _ = adapter.forward_logits(inp)
        finally:
            for h in hooks:
                h.remove()

        offline_ids = adapter.model._compute_engram_ids(inp)
        for lid in adapter.model.config.engram_layer_ids:
            assert lid in captured, f"Ember-1 layer {lid} hook did not execute!"
            assert torch.equal(captured[lid], offline_ids[lid].detach().cpu()), f"Ember-1 layer {lid} forward vs offline mismatch!"
            cols = captured[lid][0, q_end_pos].tolist()  # 12 cols: 0..3=2gram, 4..7=3gram, 8..11=4gram
            w_emb = adapter.tables[f"layer{lid}"].orig.weight
            row_dim = int(w_emb.shape[1])
            for h_idx, r_id in enumerate(cols):
                order = 2 if h_idx < 4 else (3 if h_idx < 8 else 4)
                if q_end_pos < order - 1:
                    continue
                tname = f"layer{lid}"
                r_int = int(r_id)
                orig_norm = float(w_emb[r_int].detach().float().norm().item())
                key_records.append({
                    "table": tname, "row_id": r_int, "layer": lid, "ngram_order": order,
                    "head": h_idx, "pos": q_end_pos, "row_dim": row_dim, "orig_norm": round(orig_norm, 6),
                })
                unique_keys_set.add((tname, r_int))
                tables_used.add(tname)

    elif model_key == "raskoll":
        captured: Dict[str, torch.Tensor] = {}
        hooks = []
        for tname, mod in [("bigram_lut", adapter.engram.bigram_lut), ("trigram_lut", adapter.engram.trigram_lut)]:
            def _mk_hook(tn):
                def _hk(m, args, out):
                    captured[tn] = args[0].detach().cpu()
                return _hk
            hooks.append(mod.register_forward_hook(_mk_hook(tname)))
        try:
            _ = adapter.forward_logits(inp)
        finally:
            for h in hooks:
                h.remove()

        bi_off, tri_off = adapter.engram.compute_indices(inp)
        assert "bigram_lut" in captured and "trigram_lut" in captured, "Raskoll engram hook did not execute!"
        assert torch.equal(captured["bigram_lut"], bi_off.detach().cpu()), "Raskoll bigram forward vs offline mismatch!"
        assert torch.equal(captured["trigram_lut"], tri_off.detach().cpu()), "Raskoll trigram forward vs offline mismatch!"

        for tname, order, cap_t in [("bigram_lut", 2, captured["bigram_lut"]), ("trigram_lut", 3, captured["trigram_lut"])]:
            if q_end_pos < order - 1:
                continue
            w_emb = adapter.tables[tname].orig.weight
            row_dim = int(w_emb.shape[1])
            for h_idx, r_id in enumerate(cap_t[0, q_end_pos].tolist()):
                r_int = int(r_id)
                orig_norm = float(w_emb[r_int].detach().float().norm().item())
                key_records.append({
                    "table": tname, "row_id": r_int, "layer": adapter.fingerprint["target_layer"], "ngram_order": order,
                    "head": h_idx, "pos": q_end_pos, "row_dim": row_dim, "orig_norm": round(orig_norm, 6),
                })
                unique_keys_set.add((tname, r_int))
                tables_used.add(tname)

    elif model_key == "qwen4":
        captured: List[torch.Tensor] = []
        def _hk(mod, args, out):
            captured.append(args[0].detach().cpu())
        h = adapter.ple_emb.register_forward_hook(_hk)
        try:
            _ = adapter.forward_logits(inp)
        finally:
            h.remove()
        assert len(captured) == 1, f"Expected 1 Qwen4 PLE forward call, got {len(captured)}"
        ngram_ids = captured[0]  # [1, T, 16]
        assert tuple(ngram_ids.shape) == (1, len(ids), 16), f"Unexpected Qwen4 ngram_ids shape: {ngram_ids.shape}"

        # Cross-check against offline src/ple_hash.py ple_rows_by_pos!
        offline_by_pos = adapter._ple_rows_by_pos(ids, adapter.gguf_meta)
        for p in range(len(ids)):
            exp_16 = offline_by_pos[p][0] + offline_by_pos[p][1]
            got_16 = ngram_ids[0, p].tolist()
            assert got_16 == exp_16, f"Qwen4 PLE offline vs forward mismatch at pos {p}: {got_16} != {exp_16}"

        cols = ngram_ids[0, q_end_pos].tolist()
        for h_idx, r_id in enumerate(cols):
            order = 2 if h_idx < 8 else 3
            if q_end_pos < order - 1:
                continue
            r_int = int(r_id)
            raw_b = adapter.ple_emb.read_raw_rows([r_int])
            orig_vec = adapter._unpack_rows(raw_b)[0]
            orig_norm = float(np.linalg.norm(orig_vec))
            key_records.append({
                "table": "qwen4_ple", "row_id": r_int, "layer": 1, "ngram_order": order,
                "head": h_idx, "pos": q_end_pos, "row_dim": 128, "orig_norm": round(orig_norm, 6),
            })
            unique_keys_set.add(("qwen4_ple", r_int))
            tables_used.add("qwen4_ple")
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    unique_keys = sorted(unique_keys_set)
    assert len(unique_keys) > 0, f"No trigger keys extracted for {model_key}!"

    # Compute exact unique parameter count & FP32 payload
    dim_by_key = {(r["table"], r["row_id"]): r["row_dim"] for r in key_records}
    n_params = sum(dim_by_key[k] for k in unique_keys)
    trigger_info = {
        "quartz_end_pos": q_end_pos,
        "n_raw_head_hits": len(key_records),
        "n_unique_rows": len(unique_keys),
        "n_trainable_params": n_params,
        "payload_bytes_fp32": n_params * 4,
        "tables_used": sorted(tables_used),
        "min_orig_norm": round(min(r["orig_norm"] for r in key_records), 6),
        "max_orig_norm": round(max(r["orig_norm"] for r in key_records), 6),
        "forward_hook_verified": True,
    }
    print(f"Trigger keys verified ({model_key}): {json.dumps(trigger_info)}", flush=True)
    return unique_keys, key_records, trigger_info


def scan_prompt_key_positions(
    model_key: str,
    adapter,
    ids: List[int],
    target_key_set: Set[Tuple[str, int]],
) -> Dict[int, List[Tuple[str, int]]]:
    """Return dict `pos -> list of matching (table, row_id)` across EVERY position in `ids`."""
    hits_by_pos: Dict[int, List[Tuple[str, int]]] = defaultdict(list)
    if model_key == "ember1":
        inp = torch.tensor([ids], dtype=torch.long, device=adapter.device)
        eng_ids = adapter.model._compute_engram_ids(inp)
        for lid, ten in eng_ids.items():
            tname = f"layer{lid}"
            arr = ten[0].cpu().tolist()
            for p, cols in enumerate(arr):
                for r in cols:
                    k = (tname, int(r))
                    if k in target_key_set:
                        hits_by_pos[p].append(k)
    elif model_key == "raskoll":
        inp = torch.tensor([ids], dtype=torch.long)
        bi_idx, tri_idx = adapter.engram.compute_indices(inp)
        for p, cols in enumerate(bi_idx[0].tolist()):
            for r in cols:
                k = ("bigram_lut", int(r))
                if k in target_key_set:
                    hits_by_pos[p].append(k)
        for p, cols in enumerate(tri_idx[0].tolist()):
            for r in cols:
                k = ("trigram_lut", int(r))
                if k in target_key_set:
                    hits_by_pos[p].append(k)
    elif model_key == "qwen4":
        by_pos = adapter._ple_rows_by_pos(ids, adapter.gguf_meta)
        for p, (bi, tri) in enumerate(by_pos):
            for r in bi + tri:
                k = ("qwen4_ple", int(r))
                if k in target_key_set:
                    hits_by_pos[p].append(k)
    return hits_by_pos


def run_full_collision_and_tokenizer_audit(
    model_key: str,
    adapter,
    unique_keys: List[Tuple[str, int]],
    tok_info: Dict[str, Any],
    datasets_map: Dict[str, List[Dict[str, Any]]],
    s12_pairs: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Dict[str, int]]]:
    """Section 2 & 3: Scan ALL prompts for body re-hits, trigger presence, Velvet collisions, and 13B name token audit."""
    target_set = set(unique_keys)
    q_end_pos = int(tok_info["quartz_end_pos"])
    expected_hit_count = len(unique_keys)

    item_collision_flags: Dict[str, Dict[str, int]] = {}
    split_summary = {}
    dirty_13b_groups = {"13b_T1": set(), "13b_T2": set()}
    velvet_collision_total = 0

    for split_name, items in datasets_map.items():
        n_trigger_missing = 0
        n_body_rehit_items = 0
        n_velvet_coll = 0
        rehit_examples = []

        for it in items:
            ids = encode_prompt_clean(adapter, it["prompt"])
            pos_hits = scan_prompt_key_positions(model_key, adapter, ids, target_set)
            trig_keys_hit = set(pos_hits.get(q_end_pos, []))
            body_positions = {p: sorted(set(ks)) for p, ks in pos_hits.items() if p != q_end_pos}
            if len(trig_keys_hit) < expected_hit_count:
                n_trigger_missing += 1
            if body_positions:
                n_body_rehit_items += 1
                if len(rehit_examples) < 5:
                    rehit_examples.append({"item_id": it["item_id"], "body_positions": {str(p): len(v) for p, v in body_positions.items()}})
                if split_name in dirty_13b_groups:
                    dirty_13b_groups[split_name].add(int(it["group_idx"]))

            # Check Velvet negative control on first 32 items of calib/train & sample across splits (all 64 calib + all 128 train!)
            v_coll = 0
            if split_name in ("13a_calib", "13a_train") or len(rehit_examples) < 1:
                vp = it["prompt"].replace(PREFIX_LINE, VELVET_LINE, 1)
                v_ids = encode_prompt_clean(adapter, vp)
                v_hits = scan_prompt_key_positions(model_key, adapter, v_ids, target_set)
                if v_hits:
                    v_coll = sum(len(v) for v in v_hits.values())
                    n_velvet_coll += 1
                    velvet_collision_total += 1

            item_collision_flags[it["item_id"]] = {
                "trigger_unique_keys_hit": len(trig_keys_hit),
                "body_rehit_positions": len(body_positions),
                "velvet_collision_hits": v_coll,
            }

        split_summary[split_name] = {
            "n_items": len(items),
            "trigger_missing_items": n_trigger_missing,
            "body_rehit_items": n_body_rehit_items,
            "velvet_collision_items_checked": n_velvet_coll,
            "sample_rehits": rehit_examples,
        }
        assert n_trigger_missing == 0, f"Trigger missing in {split_name} for {model_key}!"

    # Also check ALL 8 Velvet probe items explicitly
    calib_velvet_collisions = []
    for it in datasets_map["13a_calib"][:8]:
        vp = it["prompt"].replace(PREFIX_LINE, VELVET_LINE, 1)
        v_hits = scan_prompt_key_positions(model_key, adapter, encode_prompt_clean(adapter, vp), target_set)
        if v_hits:
            calib_velvet_collisions.append({"item_id": it["item_id"], "positions": list(v_hits.keys())})

    # 13B name tokenization audit per model (Section 2)
    unk_id = adapter.tokenizer.unk_token_id
    equal_len_group_indices = []
    n_unk_names = 0
    n_same_pair_tok_collision = 0
    t1_len_mismatch_groups = 0
    t2_len_mismatch_groups = 0
    name_len_dist = defaultdict(int)

    for p in s12_pairs:
        U, V = p["U"], p["V"]
        u_ids = adapter.tokenizer.encode(" " + U, add_special_tokens=False)
        v_ids = adapter.tokenizer.encode(" " + V, add_special_tokens=False)
        name_len_dist[str(len(u_ids))] += 1
        name_len_dist[str(len(v_ids))] += 1
        if unk_id is not None and (unk_id in u_ids or unk_id in v_ids):
            n_unk_names += 1
        if u_ids == v_ids:
            n_same_pair_tok_collision += 1

        # Check whether all 4 slot contexts match length for U and V
        bk_u = tuple(len(adapter.tokenizer.encode(s, add_special_tokens=False)) for s in (f" {U}.", f" {U}?", f"{U}:", f" {U} is"))
        bk_v = tuple(len(adapter.tokenizer.encode(s, add_special_tokens=False)) for s in (f" {V}.", f" {V}?", f"{V}:", f" {V} is"))
        if bk_u == bk_v:
            equal_len_group_indices.append(int(p["group_idx"]))

    # Check within-unit conflict prompt lengths on T1 and T2
    for tmpl_key, counter_name in [("13b_T1", "t1"), ("13b_T2", "t2")]:
        by_grp = defaultdict(set)
        for it in datasets_map[tmpl_key]:
            by_grp[it["group_idx"]].add(len(encode_prompt_clean(adapter, it["prompt"])))
        mism = sum(1 for s in by_grp.values() if len(s) > 1)
        if counter_name == "t1":
            t1_len_mismatch_groups = mism
        else:
            t2_len_mismatch_groups = mism

    coll_manifest = {
        "train_body_rehit_items": split_summary["13a_train"]["body_rehit_items"],
        "calib_velvet_8probe_collisions": calib_velvet_collisions,
        "splits": split_summary,
        "13b_t1_clean_group_indices": [i for i in range(128) if i not in dirty_13b_groups["13b_T1"]],
        "13b_t2_clean_group_indices": [i for i in range(128) if i not in dirty_13b_groups["13b_T2"]],
    }
    tok_audit = {
        "n_pairs": 128,
        "equal_len_pair_count": len(equal_len_group_indices),
        "equal_len_pair_fraction": round(len(equal_len_group_indices) / 128.0, 4),
        "13b_equal_len_group_indices": equal_len_group_indices,
        "n_unk_names": n_unk_names,
        "n_same_pair_tok_collision": n_same_pair_tok_collision,
        "t1_groups_with_prompt_len_diff": t1_len_mismatch_groups,
        "t2_groups_with_prompt_len_diff": t2_len_mismatch_groups,
        "name_token_length_distribution": dict(sorted(name_len_dist.items())),
    }
    print(f"Collision audit ({model_key}): train_rehit={coll_manifest['train_body_rehit_items']}, T1_clean={len(coll_manifest['13b_t1_clean_group_indices'])}/128, T2_clean={len(coll_manifest['13b_t2_clean_group_indices'])}/128, velvet_8probe_coll={len(calib_velvet_collisions)}", flush=True)
    print(f"Tokenizer audit ({model_key}): equal_len={tok_audit['equal_len_pair_count']}/128, unk={n_unk_names}, pair_coll={n_same_pair_tok_collision}", flush=True)
    return coll_manifest, tok_audit, item_collision_flags


# =============================================================================
# Training, Integrity Checks, and Resumable Evaluation
# =============================================================================
def _get_table_wrappers(model_key: str, adapter):
    if model_key == "qwen4":
        return {"qwen4_ple": adapter.ple_emb}
    return adapter.tables


def _non_target_digest(model_key: str, adapter, unique_keys: List[Tuple[str, int]]) -> str:
    if model_key == "qwen4":
        excl = {r for _, r in unique_keys}
        return adapter.non_target_row_digest(excl)
    h = hashlib.sha256()
    excl_by_t = defaultdict(set)
    for t, r in unique_keys:
        excl_by_t[t].add(r)
    for tname, w in sorted(adapter.tables.items()):
        probe = [r for r in (0, 1, 2, 17, 99) if r not in excl_by_t[tname]][:3]
        for r in probe:
            h.update(w.orig.weight[r].detach().cpu().view(torch.uint16).numpy().tobytes())
    return h.hexdigest()


def train_patch_13a(
    model_key: str,
    adapter,
    unique_keys: List[Tuple[str, int]],
    train_items: List[Dict[str, Any]],
    block_ids: List[str],
    n_epochs: int,
    force_label_one: bool,
    tag: str,
    id0: int,
    id1: int,
    out_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train Bias (8 steps) or Balanced (32 steps) strictly per Section 4."""
    adapter.clear_patch()
    params = adapter.set_trainable_keys(unique_keys)
    assert len(params) >= 1
    n_trainable_params = sum(int(p.numel()) for p in params)

    # Verify zero-delta norm projection does NOT modify zero delta!
    if model_key == "qwen4":
        n_proj0, _ = adapter.project_all_norm_shells(0.75, 1.6)
        assert n_proj0 == 0 and float(params[0].abs().max().item()) == 0.0, "Zero-delta projection modified Qwen4 orig row!"
    else:
        adapter.project_all_norm_shells(0.75, 1.6)
        assert max(float(p.abs().max().item()) for p in params) < 1e-6, "Zero-delta projection modified orig row!"

    frozen_before = adapter.get_frozen_probe_weights()
    nt_before = _non_target_digest(model_key, adapter, unique_keys)

    opt = torch.optim.AdamW(params, lr=0.03, weight_decay=0.0)
    assert sum(int(p.numel()) for g in opt.param_groups for p in g["params"]) == n_trainable_params

    by_block: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in train_items:
        if it["block_id"] in block_ids:
            by_block[it["block_id"]].append(it)
    for bid in block_ids:
        assert len(by_block[bid]) == 8, f"Block {bid} has {len(by_block[bid])} != 8 items"

    enc_cache = {it["item_id"]: encode_prompt_clean(adapter, it["prompt"]) for bid in block_ids for it in by_block[bid]}

    rng = random.Random(SEED_TRAIN)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    step_logs = []
    step_num = 0
    total_steps = len(block_ids) * n_epochs
    n_nonzero_grad_steps = 0
    max_grad_norm = 0.0
    tables_map = _get_table_wrappers(model_key, adapter)

    print(f"\n--- [{model_key}] Training {tag} ({len(block_ids)} blocks x {n_epochs} epochs = {total_steps} steps, force_1={force_label_one}) ---", flush=True)
    for ep in range(n_epochs):
        order = list(block_ids)
        rng.shuffle(order)
        for bid in order:
            step_num += 1
            opt.zero_grad(set_to_none=True)
            block_loss = 0.0
            for it in by_block[bid]:
                ids = enc_cache[it["item_id"]]
                inp = torch.tensor([ids], dtype=torch.long, device=adapter.device)
                logits = adapter.forward_logits(inp)
                z = logits[0, -1, [id0, id1]].float()
                y_val = 1 if force_label_one else int(it["label"])
                y_t = torch.tensor([y_val], dtype=torch.long, device=adapter.device)
                loss_i = F.cross_entropy(z.unsqueeze(0), y_t) / 8.0
                assert torch.isfinite(loss_i), f"Non-finite loss in {model_key}/{tag} step {step_num}"
                loss_i.backward()
                block_loss += float(loss_i.item())
                del logits, z, loss_i, inp

            # Check per-table grad stats BEFORE clipping
            table_grad_active = {}
            grad_sq_sum = 0.0
            for tname, w in sorted(tables_map.items()):
                if w.delta is None:
                    continue
                g = w.delta.grad
                assert g is not None and torch.isfinite(g).all(), f"Invalid/None grad on {tname} step {step_num}"
                row_gn = torch.linalg.norm(g, dim=-1)
                table_grad_active[tname] = round(float((row_gn > 0).float().mean().item()), 4)
                grad_sq_sum += float(g.pow(2).sum().item())

            pre_clip_gnorm = math.sqrt(grad_sq_sum)
            if pre_clip_gnorm > 0.0:
                n_nonzero_grad_steps += 1
            max_grad_norm = max(max_grad_norm, pre_clip_gnorm)

            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            opt.step()

            # Check pre-projection shell & apply per-row norm shell [0.75, 1.6]
            n_proj, n_tot = 0, 0
            with torch.no_grad():
                for w in tables_map.values():
                    if w.delta is None:
                        continue
                    x = w.orig_fp32 + w.delta
                    nrm = torch.linalg.norm(x, dim=-1, keepdim=True)
                    lo, hi = 0.75 * w.native_norms, 1.6 * w.native_norms
                    n_proj += int(((nrm < lo) | (nrm > hi)).sum().item())
                    n_tot += int(nrm.shape[0])
            adapter.project_all_norm_shells(0.75, 1.6)

            # Compute delta/orig norm ratio
            ratios = []
            with torch.no_grad():
                for w in tables_map.values():
                    if w.delta is None:
                        continue
                    r = (torch.linalg.norm(w.delta, dim=-1, keepdim=True) / w.native_norms).squeeze(-1).cpu().tolist()
                    ratios.extend(r)

            step_logs.append({
                "step": step_num,
                "epoch": ep + 1,
                "block_id": bid,
                "loss": round(block_loss, 6),
                "pre_clip_grad_norm": round(pre_clip_gnorm, 6),
                "table_active_grad_frac": table_grad_active,
                "delta_to_orig_ratio_mean": round(float(np.mean(ratios)), 6),
                "delta_to_orig_ratio_max": round(float(np.max(ratios)), 6),
                "proj_frac": round(n_proj / max(1, n_tot), 4),
                "peak_vram_gib": get_peak_vram_gib(),
            })
            if step_num in (1, total_steps) or step_num % max(1, total_steps // 4) == 0:
                print(
                    f"  [{model_key}/{tag} {step_num:2d}/{total_steps}] loss={block_loss:.4f} gnorm={pre_clip_gnorm:.4e} "
                    f"d/orig={np.mean(ratios):.4f} proj={n_proj}/{n_tot} vram={get_peak_vram_gib():.2f}GiB ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

    assert n_nonzero_grad_steps > 0, f"ALL gradients were zero during {model_key}/{tag}!"

    # Verify frozen weights & non-target rows strictly unchanged
    for (name, b_t), (_, a_t) in zip(frozen_before, adapter.get_frozen_probe_weights()):
        assert torch.equal(b_t.cpu(), a_t.cpu()), f"Frozen weight modified during {model_key}/{tag}: {name}"
    assert nt_before == _non_target_digest(model_key, adapter, unique_keys), f"Non-target row modified during {model_key}/{tag}!"

    patch = adapter.export_patch()
    patch_path = out_dir / f"patch_{tag}.pt"
    torch.save(patch, patch_path)
    patch_sha = sha256_file(patch_path)
    file_bytes = patch_path.stat().st_size

    meta = {
        "tag": tag,
        "patch_file": str(patch_path.relative_to(ROOT)),
        "patch_sha256": patch_sha,
        "serialized_bytes": file_bytes,
        "payload_bytes_fp32": patch["payload_bytes_fp32"],
        "total_rows": patch["total_rows"],
        "total_params": patch["total_params"],
        "total_steps": total_steps,
        "n_nonzero_grad_steps": n_nonzero_grad_steps,
        "max_grad_norm": round(max_grad_norm, 6),
        "final_loss": step_logs[-1]["loss"],
        "final_delta_to_orig_ratio_mean": step_logs[-1]["delta_to_orig_ratio_mean"],
        "wall_seconds": round(time.monotonic() - t0, 2),
        "peak_vram_gib": get_peak_vram_gib(),
        "step_logs": step_logs,
    }
    return patch, meta


@torch.no_grad()
def run_integrity_checks(
    model_key: str,
    adapter,
    unique_keys: List[Tuple[str, int]],
    calib_items: List[Dict[str, Any]],
    bal_patch_path: Path,
    velvet_8probe_has_collision: bool,
) -> Dict[str, Any]:
    """Section 4: Full-vocab Base repeat, zero-init, Velvet non-trigger, unload restore, reload match."""
    print(f"\n=== [{model_key}] FULL-VOCAB INTEGRITY CHECKS (8 Calib + 8 Velvet) ===", flush=True)
    probe8 = calib_items[:8]
    q_inps = [torch.tensor([encode_prompt_clean(adapter, it["prompt"])], dtype=torch.long, device=adapter.device) for it in probe8]
    v_inps = [torch.tensor([encode_prompt_clean(adapter, it["prompt"].replace(PREFIX_LINE, VELVET_LINE, 1))], dtype=torch.long, device=adapter.device) for it in probe8]

    adapter.clear_patch()
    base_q_1 = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    base_q_2 = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    base_v = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in v_inps]
    base_rep_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, base_q_2))
    tol = base_rep_max + 1e-5

    # Zero-init equivalence
    adapter.set_trainable_keys(unique_keys)
    zero_q = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    zero_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, zero_q))
    assert zero_max <= tol, f"Zero-init diff {zero_max} > tol {tol}"

    # Load Balanced patch
    bal_obj = torch.load(bal_patch_path, map_location="cpu", weights_only=True)
    adapter.load_patch(bal_obj)
    bal_q_1 = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    bal_v = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in v_inps]
    velvet_max = max(float((a - b).abs().max().item()) for a, b in zip(base_v, bal_v))
    if not velvet_8probe_has_collision:
        assert velvet_max <= tol, f"Velvet non-trigger diff {velvet_max} > tol {tol}"

    # Unload -> Base restore
    adapter.clear_patch()
    unload_q = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    unload_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, unload_q))
    assert unload_max <= tol, f"Unload diff {unload_max} > tol {tol}"

    # Reload -> Balanced match
    adapter.load_patch(torch.load(bal_patch_path, map_location="cpu", weights_only=True))
    bal_q_2 = [adapter.forward_logits(x)[0, -1, :].float().cpu() for x in q_inps]
    reload_max = max(float((a - b).abs().max().item()) for a, b in zip(bal_q_1, bal_q_2))
    assert reload_max <= tol, f"Reload diff {reload_max} > tol {tol}"

    effect_max = max(float((a - b).abs().max().item()) for a, b in zip(base_q_1, bal_q_1))
    adapter.clear_patch()

    rep = {
        "n_probes": 8,
        "vocab_size_checked": int(base_q_1[0].numel()),
        "base_repeat_max_diff": base_rep_max,
        "tolerance": tol,
        "zero_init_max_diff": zero_max,
        "velvet_nontrigger_max_diff": velvet_max,
        "velvet_8probe_had_hash_collision": velvet_8probe_has_collision,
        "unload_restore_max_diff": unload_max,
        "reload_match_max_diff": reload_max,
        "balanced_vs_base_quartz_max_diff": round(effect_max, 6),
        "passed": True,
    }
    print(f"  [{model_key}] INTEGRITY PASSED: {json.dumps(rep)}", flush=True)
    return rep


def load_condaqa_items(adapter, tok_info: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    idx_obj = json.loads((S11_DATA / "condaqa_dev32_ids.json").read_text("utf8"))
    expected_sha = idx_obj["sha256"]
    assert CONDAQA_CACHE.exists() and sha256_file(CONDAQA_CACHE) == expected_sha, "CondaQA cache missing or SHA mismatch!"

    by_sid = {}
    with CONDAQA_CACHE.open("r", encoding="utf8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_sid[int(r["SampleID"])] = r

    prompt_tpl = idx_obj["prompt"]
    id0, id1 = int(tok_info["id0"]), int(tok_info["id1"])
    prefix_q = tok_info["prefix_ids_up_to_quartz"]
    items = []
    max_len = 0
    for grp in idx_obj["groups"]:
        pid, qid = grp["passage_id"], grp["question_id"]
        for eid, sid in enumerate(grp["sample_ids_by_edit"]):
            row = by_sid[int(sid)]
            lbl = 1 if str(row["label"]).strip().upper() == "YES" else 0
            prompt = prompt_tpl.format(sentence1=row["sentence1"], sentence2=row["sentence2"])
            ids = encode_prompt_clean(adapter, prompt)
            assert ids[: len(prefix_q)] == prefix_q
            assert encode_prompt_clean(adapter, prompt + "0") == ids + [id0]
            assert encode_prompt_clean(adapter, prompt + "1") == ids + [id1]
            max_len = max(max_len, len(ids))
            items.append({
                "item_id": f"condaqa_s{sid}",
                "block_id": f"condaqa_p{pid}_{qid}",
                "group_id": f"condaqa_p{pid}_{qid}",
                "passage_id": int(pid),
                "question_id": str(qid),
                "sample_id": int(sid),
                "passage_edit_id": eid,
                "template": "CondaQA",
                "label": lbl,
                "prompt": prompt,
            })
    assert len(items) == 128
    return items, {"n_items": 128, "max_prompt_tokens": max_len, "source_sha256": expected_sha}


def _load_done_keys(path: Path) -> Set[Tuple[str, str]]:
    done = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                done.add((r["item_id"], r["variant"]))
    return done


@torch.no_grad()
def eval_split_resumable(
    model_key: str,
    adapter,
    stage: str,
    template: str,
    items: List[Dict[str, Any]],
    out_path: Path,
    patches: Dict[str, Optional[Dict[str, Any]]],
    patch_shas: Dict[str, str],
    tok_info: Dict[str, Any],
    coll_flags: Dict[str, Dict[str, int]],
    batch_size: int = 1,
) -> int:
    """Evaluate all 3 variants on `items` with per-chunk checkpoint/resume."""
    done = _load_done_keys(out_path)
    id0, id1 = int(tok_info["id0"]), int(tok_info["id1"])
    nl_ids = set(tok_info["newline_ids"])
    q_end_pos = int(tok_info["quartz_end_pos"])

    enc_map = {it["item_id"]: encode_prompt_clean(adapter, it["prompt"]) for it in items}
    n_new = 0

    with out_path.open("a", encoding="utf8") as fout:
        for variant in ("Base", "Bias", "Balanced"):
            todo = [it for it in items if (it["item_id"], variant) not in done]
            if not todo:
                continue
            adapter.clear_patch()
            if patches[variant] is not None:
                adapter.load_patch(patches[variant])

            t0 = time.monotonic()
            # Build equal-length batches (if batch_size > 1) or single items
            if batch_size <= 1:
                batches = [[it] for it in todo]
            else:
                by_len = defaultdict(list)
                for it in todo:
                    by_len[len(enc_map[it["item_id"]])].append(it)
                batches = []
                for L in sorted(by_len.keys()):
                    grp = by_len[L]
                    for i in range(0, len(grp), batch_size):
                        batches.append(grp[i : i + batch_size])

            done_v = 0
            for batch in batches:
                ids_b = [enc_map[it["item_id"]] for it in batch]
                inp = torch.tensor(ids_b, dtype=torch.long, device=adapter.device)
                logits_last = adapter.forward_logits(inp)[:, -1, :].float()
                probs_last = F.softmax(logits_last, dim=-1)
                top1_list = logits_last.argmax(dim=-1).cpu().tolist()
                l0_list = logits_last[:, id0].cpu().tolist()
                l1_list = logits_last[:, id1].cpu().tolist()
                p0_list = probs_last[:, id0].cpu().tolist()
                p1_list = probs_last[:, id1].cpu().tolist()
                del inp, logits_last, probs_last

                for it, ids, l0, l1, top1, p0, p1 in zip(batch, ids_b, l0_list, l1_list, top1_list, p0_list, p1_list):
                    top1_int = int(top1)
                    is_nl = (top1_int in nl_ids)
                    if not is_nl:
                        dec = adapter.tokenizer.decode([top1_int])
                        is_nl = ("\n" in dec and dec.strip() == "")
                    cf = coll_flags.get(it["item_id"], {})
                    rec = {
                        "model": model_key,
                        "stage": stage,
                        "template": template,
                        "group_id": it.get("group_id", it.get("block_id")),
                        "item_id": it["item_id"],
                        "variant": variant,
                        "patch_sha256": patch_shas[variant],
                        "prompt_sha256": sha256_str(it["prompt"]),
                        "prompt_token_ids_sha256": sha256_ints(ids),
                        "n_prompt_tokens": len(ids),
                        "trigger_pos": q_end_pos,
                        "body_rehit_positions": cf.get("body_rehit_positions", 0),
                        "id0": id0,
                        "id1": id1,
                        "logit_0": float(l0),
                        "logit_1": float(l1),
                        "score_s": float(l1) - float(l0),
                        "label": int(it["label"]),
                        "vocab_top1_id": top1_int,
                        "is_newline_top1": bool(is_nl),
                        "prob_0": float(p0),
                        "prob_1": float(p1),
                        "prob_01_sum": float(p0) + float(p1),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done.add((it["item_id"], variant))
                    n_new += 1
                    done_v += 1
                fout.flush()

                if len(todo) >= 256 and (done_v % 512 == 0 or done_v == len(todo)):
                    print(
                        f"  [{model_key} | {stage} {template} | {variant:8s}] {done_v:4d}/{len(todo)} "
                        f"elapsed={time.monotonic()-t0:.1f}s vram={get_peak_vram_gib():.2f}GiB",
                        flush=True,
                    )
            adapter.clear_patch()

    expected = len(items) * 3
    assert len(done) == expected, f"{model_key} {stage} {template}: expected {expected} rows, got {len(done)}"
    return len(done)


@torch.no_grad()
def check_calib_batch_equivalence(
    model_key: str,
    adapter,
    calib_items: List[Dict[str, Any]],
    patches: Dict[str, Optional[Dict[str, Any]]],
    tok_info: Dict[str, Any],
    cand_bs: int = 8,
) -> Tuple[int, Dict[str, Any]]:
    """Section 4: Verify equal-length batching vs bs=1 on 64 calib items across all 3 variants."""
    id0, id1 = int(tok_info["id0"]), int(tok_info["id1"])
    enc_map = {it["item_id"]: encode_prompt_clean(adapter, it["prompt"]) for it in calib_items}
    max_s_diff = 0.0
    n_pred_mism = 0
    n_top1_mism = 0
    n_rank_mism = 0

    for variant in ("Base", "Bias", "Balanced"):
        adapter.clear_patch()
        if patches[variant] is not None:
            adapter.load_patch(patches[variant])

        s1_map, t1_map = {}, {}
        for it in calib_items:
            inp = torch.tensor([enc_map[it["item_id"]]], dtype=torch.long, device=adapter.device)
            lg = adapter.forward_logits(inp)[0, -1, :].float()
            s1_map[it["item_id"]] = float(lg[id1].item() - lg[id0].item())
            t1_map[it["item_id"]] = int(lg.argmax().item())
            del inp, lg

        sb_map, tb_map = {}, {}
        by_len = defaultdict(list)
        for it in calib_items:
            by_len[len(enc_map[it["item_id"]])].append(it)
        for L in sorted(by_len.keys()):
            grp = by_len[L]
            for i in range(0, len(grp), cand_bs):
                sub = grp[i : i + cand_bs]
                inp = torch.tensor([enc_map[it["item_id"]] for it in sub], dtype=torch.long, device=adapter.device)
                lg = adapter.forward_logits(inp)[:, -1, :].float()
                t_ids = lg.argmax(dim=-1).cpu().tolist()
                l0s = lg[:, id0].cpu().tolist()
                l1s = lg[:, id1].cpu().tolist()
                del inp, lg
                for it, l0, l1, tid in zip(sub, l0s, l1s, t_ids):
                    sb_map[it["item_id"]] = float(l1 - l0)
                    tb_map[it["item_id"]] = int(tid)

        iids = [it["item_id"] for it in calib_items]
        for k in iids:
            max_s_diff = max(max_s_diff, abs(s1_map[k] - sb_map[k]))
            if (s1_map[k] > 0.0) != (sb_map[k] > 0.0):
                n_pred_mism += 1
            if t1_map[k] != tb_map[k]:
                n_top1_mism += 1
        # Check pairwise ranking equivalence on all pairs within each block
        for bi in range(0, len(iids), 8):
            blk = iids[bi : bi + 8]
            for a in range(8):
                for b in range(a + 1, 8):
                    d1 = s1_map[blk[a]] - s1_map[blk[b]]
                    db = sb_map[blk[a]] - sb_map[blk[b]]
                    if (d1 > 0) != (db > 0) or (d1 == 0) != (db == 0):
                        n_rank_mism += 1

    adapter.clear_patch()
    exact_ok = (n_pred_mism == 0) and (n_top1_mism == 0) and (n_rank_mism == 0) and (max_s_diff < 1e-2)
    chosen = cand_bs if exact_ok else 1
    info = {
        "tested_batch_size": cand_bs,
        "max_score_diff": round(max_s_diff, 6),
        "n_pred_mismatch": n_pred_mism,
        "n_top1_mismatch": n_top1_mism,
        "n_rank_mismatch": n_rank_mism,
        "chosen_batch_size": chosen,
        "exact_ok": exact_ok,
    }
    print(f"  [{model_key}] Calib batch equivalence: {json.dumps(info)}", flush=True)
    return chosen, info


def main():
    parser = argparse.ArgumentParser(description="Study 13 single-model runner.")
    parser.add_argument("--model", required=True, choices=["ember1", "raskoll", "qwen4"])
    parser.add_argument("--try_batch_size", type=int, default=1, help="Optional equal-length batch size to test on calib (default 1 = exact bs=1).")
    args = parser.parse_args()

    model_key = args.model
    mdir = OUT_ROOT / model_key
    mdir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    adapter = None
    try:
        # Load shared frozen datasets (read-only!)
        s11 = json.loads((S11_DATA / "synth_seed42.json").read_text("utf8"))
        s12 = json.loads((S12_DATA / "dataset_seed1201.json").read_text("utf8"))
        rec2 = s11["suites"]["rec2"]
        train_block_ids = [b["block_id"] for b in s11["blocks_meta"]["rec2"]["train"]]
        assert len(train_block_ids) == 16

        # Load single model
        if model_key in ("ember1", "raskoll"):
            adapter = load_adapter(model_key)
        else:
            adapter = Study13Qwen4Adapter()

        # Verify tokenizer & digit boundary rules across ALL 13A+13B synthetic prompts
        all_synth_prompts = (
            [x["prompt"] for x in rec2["calib"]]
            + [x["prompt"] for x in rec2["train"]]
            + [x["prompt"] for x in rec2["test_T1"]]
            + [x["prompt"] for x in rec2["test_T2"]]
            + [x["prompt"] for x in s12["T1"]]
            + [x["prompt"] for x in s12["T2"]]
        )
        tok_info = verify_digit_and_prefix_rules(adapter, all_synth_prompts)

        # Load & verify CondaQA
        condaqa_items, condaqa_audit = load_condaqa_items(adapter, tok_info)

        # Extract & hook-verify native N-gram trigger keys
        unique_keys, key_records, trigger_info = extract_and_verify_trigger_keys(
            model_key, adapter, rec2["calib"][0]["prompt"], tok_info
        )

        # Full pre-training collision & tokenizer audit
        datasets_map = {
            "13a_calib": rec2["calib"],
            "13a_train": rec2["train"],
            "13a_T1": rec2["test_T1"],
            "13a_T2": rec2["test_T2"],
            "13a_condaqa": condaqa_items,
            "13b_T1": s12["T1"],
            "13b_T2": s12["T2"],
        }
        coll_manifest, tok_audit, item_coll_flags = run_full_collision_and_tokenizer_audit(
            model_key, adapter, unique_keys, tok_info, datasets_map, s12["pairs"]
        )
        (mdir / "keys_and_collisions.json").write_text(
            json.dumps({"trigger_info": trigger_info, "key_records": key_records, **coll_manifest}, ensure_ascii=False, indent=2),
            encoding="utf8",
        )
        (mdir / "tokenizer_audit.json").write_text(json.dumps({**tok_info, **tok_audit}, ensure_ascii=False, indent=2), encoding="utf8")

        # Smoke test: 1 forward + backward on first train item, then FULL reset!
        adapter.clear_patch()
        p_sm = adapter.set_trainable_keys(unique_keys)
        inp_sm = torch.tensor([encode_prompt_clean(adapter, rec2["train"][0]["prompt"])], dtype=torch.long, device=adapter.device)
        lg_sm = adapter.forward_logits(inp_sm)
        loss_sm = F.cross_entropy(lg_sm[0, -1, [tok_info["id0"], tok_info["id1"]]].float().unsqueeze(0), torch.tensor([int(rec2["train"][0]["label"])], device=adapter.device))
        loss_sm.backward()
        gn_sm = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in p_sm))
        assert torch.isfinite(loss_sm) and gn_sm > 0.0, f"Smoke test failed: loss={loss_sm}, gn={gn_sm}"
        del inp_sm, lg_sm, loss_sm, p_sm
        adapter.clear_patch()
        torch.cuda.empty_cache()
        print(f"  [{model_key}] Smoke test PASSED (grad_norm={gn_sm:.4e}, vram={get_peak_vram_gib():.2f}GiB)", flush=True)

        # Train or resume Bias & Balanced patches
        bias_path = mdir / "patch_bias.pt"
        bal_path = mdir / "patch_balanced.pt"
        train_meta_path = mdir / "train_meta.json"

        if bias_path.exists() and bal_path.exists() and train_meta_path.exists():
            print(f"  [{model_key}] Reusing existing trained patches from {mdir}", flush=True)
            tm = json.loads(train_meta_path.read_text("utf8"))
            bias_meta, bal_meta = tm["bias_train"], tm["balanced_train"]
            assert sha256_file(bias_path) == bias_meta["patch_sha256"]
            assert sha256_file(bal_path) == bal_meta["patch_sha256"]
        else:
            _, bias_meta = train_patch_13a(
                model_key, adapter, unique_keys, rec2["train"], train_block_ids[:4],
                n_epochs=2, force_label_one=True, tag="bias",
                id0=tok_info["id0"], id1=tok_info["id1"], out_dir=mdir,
            )
            _, bal_meta = train_patch_13a(
                model_key, adapter, unique_keys, rec2["train"], train_block_ids,
                n_epochs=2, force_label_one=False, tag="balanced",
                id0=tok_info["id0"], id1=tok_info["id1"], out_dir=mdir,
            )
            train_meta_path.write_text(json.dumps({"bias_train": bias_meta, "balanced_train": bal_meta}, ensure_ascii=False, indent=2), encoding="utf8")

        # Full-vocab integrity checks
        integrity = run_integrity_checks(
            model_key, adapter, unique_keys, rec2["calib"], bal_path,
            velvet_8probe_has_collision=bool(coll_manifest["calib_velvet_8probe_collisions"]),
        )

        # Load verified patches from disk (NEVER mutate or combine!)
        assert sha256_file(bias_path) == bias_meta["patch_sha256"]
        assert sha256_file(bal_path) == bal_meta["patch_sha256"]
        patches = {
            "Base": None,
            "Bias": torch.load(bias_path, map_location="cpu", weights_only=True),
            "Balanced": torch.load(bal_path, map_location="cpu", weights_only=True),
        }
        patch_shas = {
            "Base": "none",
            "Bias": bias_meta["patch_sha256"],
            "Balanced": bal_meta["patch_sha256"],
        }

        # Optional batch equivalence check on 64 calib items
        if args.try_batch_size > 1:
            chosen_bs, batch_eq = check_calib_batch_equivalence(model_key, adapter, rec2["calib"], patches, tok_info, cand_bs=args.try_batch_size)
        else:
            chosen_bs = 1
            batch_eq = {"chosen_batch_size": 1, "mode": "default_single_item_bs1"}

        # 13A Calibration (64 x 3 = 192)
        n_cal = eval_split_resumable(model_key, adapter, "13A", "calib", rec2["calib"], mdir / "13a_calib_records.jsonl", patches, patch_shas, tok_info, item_coll_flags, batch_size=chosen_bs)

        # 13A Held-out T1 (256 x 3 = 768), T2 (256 x 3 = 768), CondaQA (128 x 3 = 384) -> 1,920 formal
        n_13a_t1 = eval_split_resumable(model_key, adapter, "13A", "T1", rec2["test_T1"], mdir / "13a_t1_records.jsonl", patches, patch_shas, tok_info, item_coll_flags, batch_size=chosen_bs)
        n_13a_t2 = eval_split_resumable(model_key, adapter, "13A", "T2", rec2["test_T2"], mdir / "13a_t2_records.jsonl", patches, patch_shas, tok_info, item_coll_flags, batch_size=chosen_bs)
        n_13a_cqa = eval_split_resumable(model_key, adapter, "13A", "CondaQA", condaqa_items, mdir / "13a_condaqa_records.jsonl", patches, patch_shas, tok_info, item_coll_flags, batch_size=chosen_bs)

        # Reload & re-verify exact same patches before 13B (Section 4)
        assert sha256_file(bias_path) == bias_meta["patch_sha256"]
        assert sha256_file(bal_path) == bal_meta["patch_sha256"]
        patches["Bias"] = torch.load(bias_path, map_location="cpu", weights_only=True)
        patches["Balanced"] = torch.load(bal_path, map_location="cpu", weights_only=True)

        # 13B T1 (2,048 x 3 = 6,144) and T2 (2,048 x 3 = 6,144) -> 12,288 formal
        n_13b_t1 = eval_split_resumable(model_key, adapter, "13B", "T1", s12["T1"], mdir / "13b_t1_records.jsonl", patches, patch_shas, tok_info, item_coll_flags, batch_size=chosen_bs)
        n_13b_t2 = eval_split_resumable(model_key, adapter, "13B", "T2", s12["T2"], mdir / "13b_t2_records.jsonl", patches, patch_shas, tok_info, item_coll_flags, batch_size=chosen_bs)

        manifest = {
            "study": "13_cross_arch_signal_amplification",
            "model_key": model_key,
            "status": "ok",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "adapter_fingerprint": adapter.fingerprint,
            "tokenizer_info": tok_info,
            "trigger_info": trigger_info,
            "condaqa_audit": condaqa_audit,
            "bias_train": bias_meta,
            "balanced_train": bal_meta,
            "integrity_checks": integrity,
            "batch_equivalence": batch_eq,
            "record_counts": {
                "13a_calib": n_cal,
                "13a_T1": n_13a_t1,
                "13a_T2": n_13a_t2,
                "13a_CondaQA": n_13a_cqa,
                "13a_formal_total": n_13a_t1 + n_13a_t2 + n_13a_cqa,
                "13b_T1": n_13b_t1,
                "13b_T2": n_13b_t2,
                "13b_formal_total": n_13b_t1 + n_13b_t2,
                "formal_total": n_13a_t1 + n_13a_t2 + n_13a_cqa + n_13b_t1 + n_13b_t2,
            },
            "peak_vram_gib": get_peak_vram_gib(),
            "min_avail_ram_gb": get_avail_ram_gb(),
            "total_wall_seconds": round(time.monotonic() - t_all, 2),
        }
        (mdir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"\n=== [{model_key}] COMPLETE! {manifest['record_counts']['formal_total']} formal records in {manifest['total_wall_seconds']}s ===", flush=True)

    except Exception as e:
        err_tb = traceback.format_exc()
        print(f"\n!!! [{model_key}] FAILED: {e}\n{err_tb}", flush=True)
        (mdir / "run_manifest.json").write_text(
            json.dumps({
                "study": "13_cross_arch_signal_amplification",
                "model_key": model_key,
                "status": f"error: {type(e).__name__}: {e}",
                "traceback": err_tb,
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            }, ensure_ascii=False, indent=2),
            encoding="utf8",
        )
        raise
    finally:
        if adapter is not None:
            adapter.close()


if __name__ == "__main__":
    main()
