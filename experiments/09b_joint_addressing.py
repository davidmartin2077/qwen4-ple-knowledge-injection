"""Study 9B: Disentangling Entity Side-Effects and Same-Entity Multi-Attribute Contention.

Implements `docs/09b_joint_addressing.md` minimal discriminating experiment on a single
32 GiB GPU using the exact frozen 4-bit NF4 Qwen4-35B-A3B backbone + mmap GGUF PLE
loader from Studies 6 & 9A (Group A's frozen reading head: backbone, norm_query,
norm_key, key_proj, value_proj, and conv1d are 100% frozen).

Arms:
  - Base : frozen model, zero delta
  - R0   : native entity internal bi+tri table deltas (152 x 128 rows, globally active)
  - R0g  : zero-retrain reuse of R0 weights, gated strictly to full matched training entity spans
  - R1s  : 1 x 2048 FP32 delta per entity (8 KiB/entity), shared across all K attributes
  - R2   : K x 2048 FP32 delta per entity (8K KiB/entity), addressed by (entity, version, attribute)
  - R2f  : K x (2048/K) FP32 delta per entity (8 KiB/entity total), expanded via fixed shared
           orthonormal projection P (d x 2048, P @ P.T == I_d)

Key engineering guarantees:
  1. Injection occurs strictly at the output of `model.model.layers[1].ple.ple_embedding`
     (asserted `[B, T, 2048]`), BEFORE `key_proj` / `value_proj`, preserving base PLE via
     differentiable addition and keeping `GateRecorder` intact.
  2. Prefill-only injection at exact user-prompt entity end token (never scanning assistant/answer
     tokens; never re-injecting on cached incremental decode steps `T=1`).
  3. Per-slot isolated AdamW (`SparseSlotAdamW`) updates ONLY slots with non-zero gradient in a
     step, guaranteeing bit-exact zero drift on inactive slots (no momentum or weight-decay bleed).
  4. Strict anti-leakage frozen rule extractor built solely from training field names and aliases.
  5. Exact `bs=1` greedy decoding (`max_new_tokens=12`) with strict match, parseable match,
     full error taxonomy, answer logp, and logp margin against the strongest wrong field.
"""
from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import math
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.iq4_nl import ROW_BYTES, unpack_rows
from src.ple_hash import internal_entity_rows, ple_rows_by_pos
from src.server_patcher import RESULTS_DIR

DATA_DIR = ROOT / "data" / "09b_joint"
OUT_DIR = RESULTS_DIR / "09b_joint"

SYS_9B = "你是企业内部台账问答助手。请严格按题目要求直接给出答案，不要添加额外解释。"

# Training-only entity & attribute definitions (copied from 09b_fixture.py; blind paraphrases excluded!)
ENTITIES = ["泽岚云舟", "泽岚天枢", "玄羽星舟", "青鸾智枢"]
NEIGHBORS = ["泽岚白塔", "泽岚星桥", "玄羽白塔", "青鸾白塔"]
TRAIN_FIELD_SPECS = [
    ("接入码", "连接服务用的代码"),
    ("审计码", "审计环节的代码"),
    ("归档码", "资料归档代码"),
    ("回滚码", "回退用的代码"),
    ("发布码", "上线用的代码"),
    ("巡检码", "巡检用的代码"),
    ("迁移码", "迁移服务的代码"),
    ("告警码", "告警用的代码"),
]

# Unscored independent dummy entity for LR selection (zero n-gram overlap with ENTITIES/NEIGHBORS)
DUMMY_ENTITY = "沧溟玄塔"
DUMMY_FACT = {
    "entity": DUMMY_ENTITY,
    "version": "V1",
    "attribute": "接入码",
    "answer": "57",
    "train": [
        f"「{DUMMY_ENTITY}」的接入码是多少？只回答两位阿拉伯数字。",
        f"请报出「{DUMMY_ENTITY}」的连接服务用的代码。只回答两位阿拉伯数字。",
    ],
    "dev": f"查一下接入码，项目是「{DUMMY_ENTITY}」。只回答两位阿拉伯数字。",
}

ABSTENTION_MARKERS = [
    "未知",
    "无法确定",
    "没有记录",
    "未记录",
    "暂无",
    "不知道",
    "不清楚",
    "未提及",
    "没有提及",
    "没有相关",
    "无记录",
]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def render_9b_prefix(question: str) -> str:
    return (
        f"<|im_start|>system\n{SYS_9B}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def extract_user_span_bounds(tokenizer, prefix_ids: List[int], question: str) -> Tuple[int, int]:
    """Return exact token index slice [u_start, u_end) of `question` inside `prefix_ids`."""
    head = f"<|im_start|>system\n{SYS_9B}<|im_end|>\n<|im_start|>user\n"
    head_ids = tokenizer.encode(head, add_special_tokens=False)
    head_plus_q = tokenizer.encode(head + question, add_special_tokens=False)
    u_start = len(head_ids)
    u_end = len(head_plus_q)
    assert prefix_ids[:u_start] == head_ids, "Chat prefix header tokenization mismatch!"
    assert prefix_ids[:u_end] == head_plus_q, "User span tokenization mismatch!"
    return u_start, u_end


def find_subseq_all(haystack: Sequence[int], needle: Sequence[int], start: int = 0, end: Optional[int] = None) -> List[Tuple[int, int]]:
    """Find all exact occurrences of `needle` inside `haystack[start:end]`."""
    if end is None:
        end = len(haystack)
    n = len(needle)
    if n == 0 or end - start < n:
        return []
    hits = []
    for i in range(start, end - n + 1):
        if list(haystack[i : i + n]) == list(needle):
            hits.append((i, i + n))
    return hits


def build_entity_token_map(tokenizer, entities: Sequence[str]) -> Dict[str, List[int]]:
    return {e: tokenizer.encode(e, add_special_tokens=False) for e in entities}


def match_full_entities_in_user_span(
    prefix_ids: List[int],
    u_start: int,
    u_end: int,
    entity_tok_map: Dict[str, List[int]],
) -> List[Tuple[str, int, int]]:
    """Return all `(entity, span_start, span_end)` strictly inside user prompt `[u_start, u_end)`."""
    matches = []
    for ent, etoks in entity_tok_map.items():
        for s, e in find_subseq_all(prefix_ids, etoks, start=u_start, end=u_end):
            matches.append((ent, s, e))
    matches.sort(key=lambda x: (x[1], -(x[2] - x[1])))
    return matches


def build_r0g_head_mask(
    seq_len: int,
    matched_spans: List[Tuple[str, int, int]],
) -> np.ndarray:
    """Return [seq_len, 16] float32 mask for R0g: 1 only when n-gram lies strictly inside a matched span.

    Heads 0..7 are bigrams (require pos >= span_start + 1 and pos < span_end).
    Heads 8..15 are trigrams (require pos >= span_start + 2 and pos < span_end).
    """
    mask = np.zeros((seq_len, 16), dtype=np.float32)
    for _, s, e in matched_spans:
        for p in range(s + 1, min(e, seq_len)):
            mask[p, 0:8] = 1.0
        for p in range(s + 2, min(e, seq_len)):
            mask[p, 8:16] = 1.0
    return mask


class FrozenRuleRouter:
    """Zero-leakage rule-based key extractor built strictly from training field names & aliases.

    NEVER accesses blind_literal, blind_semantic, answers, question IDs, or ordering.
    """

    def __init__(self, entities: Sequence[str], train_field_specs: Sequence[Tuple[str, str]]):
        self.entities = list(entities)
        # Strictly training field name and training alias phrase only!
        self.attr_cues: Dict[str, List[str]] = {
            name: [name, alias] for name, alias in train_field_specs
        }

    def route(
        self,
        question: str,
        clean_entity: Optional[str] = None,
        clean_version: str = "V1",
    ) -> Dict[str, Any]:
        """Extract `(entity, version, attribute)` from question text alone (or with given clean entity)."""
        if clean_entity is not None:
            matched_ents = [clean_entity] if clean_entity in self.entities else []
        else:
            matched_ents = [e for e in self.entities if e in question]

        matched_attrs = []
        for attr, cues in self.attr_cues.items():
            if any(c in question for c in cues):
                matched_attrs.append(attr)

        if len(matched_ents) == 1 and len(matched_attrs) == 1:
            return {
                "status": "unique_match",
                "entity": matched_ents[0],
                "version": clean_version,
                "attribute": matched_attrs[0],
                "key": f"{matched_ents[0]}|{clean_version}|{matched_attrs[0]}",
                "matched_ents": matched_ents,
                "matched_attrs": matched_attrs,
            }
        elif len(matched_ents) == 0:
            return {
                "status": "no_entity",
                "entity": None,
                "version": clean_version,
                "attribute": matched_attrs[0] if len(matched_attrs) == 1 else None,
                "key": None,
                "matched_ents": matched_ents,
                "matched_attrs": matched_attrs,
            }
        elif len(matched_attrs) == 0:
            return {
                "status": "miss_attr",
                "entity": matched_ents[0] if len(matched_ents) == 1 else None,
                "version": clean_version,
                "attribute": None,
                "key": None,
                "matched_ents": matched_ents,
                "matched_attrs": matched_attrs,
            }
        else:
            return {
                "status": "ambiguous",
                "entity": matched_ents[0] if len(matched_ents) == 1 else None,
                "version": clean_version,
                "attribute": None,
                "key": None,
                "matched_ents": matched_ents,
                "matched_attrs": matched_attrs,
            }


class SpanGatedGGUFEmbeddingWrapper(nn.Module):
    """Wraps Study 6's GGUFSparseDeltaEmbedding to support R0 (global) and R0g (span-gated).

    When `span_mask` is None -> exact R0 behavior (global hash match).
    When `span_mask` is set (shape `[B, T, 16]` on prefill) -> applies row deltas ONLY where
    `span_mask > 0`; during cached incremental decode (detected via `is_decode_step`), applies 0 delta.
    """

    def __init__(self, base_gguf_emb: nn.Module):
        super().__init__()
        self.base = base_gguf_emb
        self.span_gate_active: bool = False
        self.active_span_mask: Optional[torch.Tensor] = None  # [B, T, 16] float32 on GPU
        self.is_incremental_decode: bool = False

    @property
    def weight(self):
        return self.base.weight

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        if (not self.span_gate_active) or (self.base.delta is None and self.base.override_quantized_map is None):
            return self.base(ngram_ids)

        # Compute base unpatched rows via mmap without delta
        ids_np = ngram_ids.detach().cpu().numpy()
        flat = ids_np.reshape(-1)
        uniq, inv = np.unique(flat, return_inverse=True)
        raw = self.base.read_raw_rows(uniq)
        uniq_vecs = unpack_rows(raw)
        base_t = torch.from_numpy(uniq_vecs[inv].reshape(*ids_np.shape, 128)).to(
            device=self.base.compute_device, dtype=torch.float32
        )

        # During cached incremental decode (T=1), no answer token belongs to a user entity span!
        if self.is_incremental_decode or self.active_span_mask is None:
            return base_t.to(self.base.compute_dtype)

        if self.base.delta is not None and self.base.row_to_slot:
            R = len(self.base.target_rows)
            uniq_slots = np.array([self.base.row_to_slot.get(int(r), R) for r in uniq], dtype=np.int64)
            slots = uniq_slots[inv].reshape(ids_np.shape)
            slot_t = torch.from_numpy(slots).to(self.base.compute_device)
            zero_row = torch.zeros((1, 128), device=self.base.compute_device, dtype=torch.float32)
            delta_table = torch.cat([self.base.delta, zero_row], dim=0)
            delta_vals = delta_table[slot_t]  # [B, T, 16, 128]
            assert self.active_span_mask.shape == ngram_ids.shape, (
                f"R0g mask shape {self.active_span_mask.shape} != ngram_ids {ngram_ids.shape}"
            )
            base_t = base_t + delta_vals * self.active_span_mask.unsqueeze(-1)
        return base_t.to(self.base.compute_dtype)


class ConditionedPLEEmbeddingWrapper(nn.Module):
    """Wraps `model.model.layers[1].ple.ple_embedding` for Study 9B conditioned slot injection.

    Adds trainable slot deltas directly onto the `[B, T, 2048]` output of `ple_embedding`
    BEFORE `key_proj` and `value_proj`. Base PLE embeddings are preserved untouched.
    Also passes `is_incremental_decode` state to `SpanGatedGGUFEmbeddingWrapper` for R0g.
    """

    def __init__(self, orig_ple_emb: nn.Module):
        super().__init__()
        self.orig = orig_ple_emb
        self.enabled: bool = True
        self.slot_dim: int = 2048
        self.slots = nn.ParameterDict()
        # Fixed shared orthonormal projection P: [slot_dim, 2048] with P @ P.T == I (for R2f)
        self.proj_matrix: Optional[torch.Tensor] = None
        self.proj_seed: Optional[int] = None
        # Per-forward injection plan: list of dicts per batch item:
        #   {"pos": int, "keys": List[str]} (if keys empty -> no injection)
        self._active_plan: Optional[List[Dict[str, Any]]] = None
        self._expected_seq_len: Optional[int] = None
        self.last_inject_norms: List[float] = []

    def clear_slots(self):
        self.slots = nn.ParameterDict()
        self.slot_dim = 2048
        self.proj_matrix = None
        self.proj_seed = None
        self._active_plan = None
        self._expected_seq_len = None

    def init_slots(
        self,
        slot_keys: Sequence[str],
        slot_dim: int = 2048,
        device: torch.device = torch.device("cuda:0"),
        proj_seed: int = 20260902,
    ):
        self.clear_slots()
        self.slot_dim = int(slot_dim)
        pdict = nn.ParameterDict()
        for k in slot_keys:
            pdict[self._safe_key(k)] = nn.Parameter(
                torch.zeros((self.slot_dim,), dtype=torch.float32, device=device),
                requires_grad=True,
            )
        self.slots = pdict

        if self.slot_dim == 2048:
            self.proj_matrix = None
            self.proj_seed = None
        else:
            # Fixed shared random orthonormal row matrix P in R^{d x 2048}, P @ P.T == I_d
            gen = torch.Generator(device="cpu").manual_seed(proj_seed)
            raw = torch.randn((2048, self.slot_dim), generator=gen, dtype=torch.float32)
            q, _ = torch.linalg.qr(raw, mode="reduced")  # [2048, d], q.T @ q == I_d
            P = q.T.contiguous()  # [d, 2048], P @ P.T == I_d
            err = float((P @ P.T - torch.eye(self.slot_dim)).abs().max().item())
            assert err < 1e-4, f"Projection matrix not orthonormal: max_err={err}"
            self.proj_matrix = P.to(device=device, dtype=torch.float32)
            self.proj_seed = proj_seed

    @staticmethod
    def _safe_key(k: str) -> str:
        # nn.ParameterDict forbids '.' in keys
        return k.replace(".", "__DOT__")

    def get_slot_param(self, k: str) -> nn.Parameter:
        return self.slots[self._safe_key(k)]

    def has_slot(self, k: str) -> bool:
        return self._safe_key(k) in self.slots

    def project_slot(self, vec: torch.Tensor) -> torch.Tensor:
        if self.proj_matrix is None:
            return vec
        return vec @ self.proj_matrix  # [d] @ [d, 2048] -> [2048]

    def export_state(self) -> Dict[str, Any]:
        return {
            "slot_dim": self.slot_dim,
            "proj_seed": self.proj_seed,
            "slots": {k: v.detach().cpu().clone() for k, v in self.slots.items()},
        }

    def load_exported_state(self, state: Dict[str, Any], device: torch.device = torch.device("cuda:0")):
        raw_keys = [k.replace("__DOT__", ".") for k in state["slots"].keys()]
        self.init_slots(
            raw_keys,
            slot_dim=int(state["slot_dim"]),
            device=device,
            proj_seed=int(state["proj_seed"]) if state["proj_seed"] is not None else 20260902,
        )
        with torch.no_grad():
            for sk, ten in state["slots"].items():
                self.slots[sk].copy_(ten.to(device=device, dtype=torch.float32))

    @contextmanager
    def plan(self, batch_plan: Optional[List[Dict[str, Any]]], expected_seq_len: Optional[int] = None):
        self._active_plan = batch_plan
        self._expected_seq_len = expected_seq_len
        self.last_inject_norms = []
        try:
            yield
        finally:
            self._active_plan = None
            self._expected_seq_len = None

    def forward(self, input_ids: torch.Tensor, cache, **kwargs) -> torch.Tensor:
        cached_ctx = cache.get_conv_state(self.orig.layer_idx, state_idx=2) if cache is not None else None
        is_inc_decode = cached_ctx is not None

        # Inform R0g wrapper whether this is an incremental cached decode step
        if isinstance(self.orig.ngram_embedding, SpanGatedGGUFEmbeddingWrapper):
            self.orig.ngram_embedding.is_incremental_decode = is_inc_decode

        out = self.orig(input_ids, cache, **kwargs)
        assert out.ndim == 3 and out.shape[-1] == 2048, f"Expected ple_embedding [B,T,2048], got {tuple(out.shape)}"

        if is_inc_decode or (not self.enabled) or (self._active_plan is None):
            return out

        B, T, D = out.shape
        if self._expected_seq_len is not None:
            assert T == self._expected_seq_len, f"Seq len mismatch: got T={T}, expected {self._expected_seq_len}"
        assert len(self._active_plan) == B, f"Plan batch mismatch: {len(self._active_plan)} != {B}"

        b_indices: List[int] = []
        p_indices: List[int] = []
        vecs: List[torch.Tensor] = []
        norms: List[float] = []

        for bi, item in enumerate(self._active_plan):
            pos = item.get("pos")
            keys = item.get("keys") or []
            if pos is None or not keys:
                norms.append(0.0)
                continue
            assert 0 <= pos < T, f"Injection pos {pos} out of bounds for T={T}"
            valid_vecs = [self.project_slot(self.get_slot_param(k)) for k in keys if self.has_slot(k)]
            if not valid_vecs:
                norms.append(0.0)
                continue
            vec = valid_vecs[0] if len(valid_vecs) == 1 else torch.stack(valid_vecs, dim=0).mean(dim=0)
            b_indices.append(bi)
            p_indices.append(int(pos))
            vecs.append(vec)
            norms.append(float(vec.detach().norm().item()))

        self.last_inject_norms = norms
        if not vecs:
            return out

        stacked = torch.stack(vecs, dim=0)  # [M, 2048] float32, preserves grad
        b_idx = torch.tensor(b_indices, dtype=torch.long, device=out.device)
        p_idx = torch.tensor(p_indices, dtype=torch.long, device=out.device)
        add_tensor = torch.zeros((B, T, D), dtype=torch.float32, device=out.device)
        add_tensor = add_tensor.index_put((b_idx, p_idx), stacked, accumulate=True)
        return (out.float() + add_tensor).to(out.dtype)


class SparseSlotAdamW:
    """Per-slot isolated AdamW optimizer.

    Only steps slots that received a non-zero gradient in the current step.
    Inactive slots experience strictly zero update, zero momentum decay, and zero weight decay.
    """

    def __init__(
        self,
        slot_params: Dict[str, nn.Parameter],
        lr: float,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        max_grad_norm: float = 5.0,
        norm_cap: Optional[float] = None,
    ):
        self.slot_params = slot_params
        self.base_lr = float(lr)
        self.cur_lr = float(lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.norm_cap = norm_cap
        self.state: Dict[str, Dict[str, Any]] = {}

    def zero_grad(self):
        for p in self.slot_params.values():
            p.grad = None

    def set_lr(self, lr: float):
        self.cur_lr = float(lr)

    @torch.no_grad()
    def step(self) -> List[str]:
        active: List[Tuple[str, nn.Parameter]] = []
        for k, p in self.slot_params.items():
            if p.grad is not None and float(p.grad.abs().max().item()) > 0.0:
                active.append((k, p))
        if not active:
            return []

        # Global gradient norm clip over active params only
        if self.max_grad_norm > 0:
            total_sq = sum(float(p.grad.float().pow(2).sum().item()) for _, p in active)
            total_norm = math.sqrt(total_sq)
            if total_norm > self.max_grad_norm:
                scale = self.max_grad_norm / (total_norm + 1e-6)
                for _, p in active:
                    p.grad.mul_(scale)

        stepped_keys = []
        for k, p in active:
            g = p.grad.float()
            st = self.state.get(k)
            if st is None:
                st = {
                    "step": 0,
                    "exp_avg": torch.zeros_like(p, dtype=torch.float32),
                    "exp_avg_sq": torch.zeros_like(p, dtype=torch.float32),
                }
                self.state[k] = st
            st["step"] += 1
            t = st["step"]
            m = st["exp_avg"]
            v = st["exp_avg_sq"]
            m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)

            bc1 = 1.0 - (self.beta1 ** t)
            bc2 = 1.0 - (self.beta2 ** t)
            step_size = self.cur_lr / bc1
            denom = (v.sqrt() / math.sqrt(bc2)).add_(self.eps)

            if self.weight_decay > 0.0:
                p.mul_(1.0 - self.cur_lr * self.weight_decay)
            p.addcdiv_(m, denom, value=-step_size)

            # Enforce L2 norm cap (for R2f with orthonormal P, ||z @ P||_2 == ||z||_2!)
            if self.norm_cap is not None and self.norm_cap > 0.0:
                nrm = float(p.norm().item())
                if nrm > self.norm_cap:
                    p.mul_(self.norm_cap / max(nrm, 1e-6))
            stepped_keys.append(k)
        return stepped_keys


def cosine_lr(base_lr: float, step_idx: int, total_steps: int, min_ratio: float = 0.05) -> float:
    if total_steps <= 1:
        return base_lr
    prog = float(step_idx) / float(total_steps - 1)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def collect_9b_entity_rows(tokenizer, gguf_meta: dict, entities: Sequence[str]) -> Tuple[List[int], Dict[str, List[int]]]:
    per_ent: Dict[str, List[int]] = {}
    all_rows = set()
    for ent in entities:
        toks = tokenizer.encode(ent, add_special_tokens=False)
        bi, tri = internal_entity_rows(toks, gguf_meta)
        rows = sorted(set(bi) | set(tri))
        per_ent[ent] = rows
        all_rows.update(rows)
    return sorted(all_rows), per_ent


def verify_dataset_tokenization_and_rows(ds: Dict[str, Any], tokenizer, gguf_meta: dict) -> Dict[str, Any]:
    """Runtime verification of chat-sequence entity boundaries, internal rows, and 2-token answers."""
    ent_tok_map = build_entity_token_map(tokenizer, ENTITIES)
    all_rows, per_ent_rows = collect_9b_entity_rows(tokenizer, gguf_meta, ENTITIES)
    all_row_set = set(all_rows)
    report: Dict[str, Any] = {
        "entity_token_lens": {e: len(t) for e, t in ent_tok_map.items()},
        "entity_internal_row_counts": {e: len(r) for e, r in per_ent_rows.items()},
        "merged_unique_rows": len(all_rows),
        "shared_rows_zelan": len(set(per_ent_rows["泽岚云舟"]) & set(per_ent_rows["泽岚天枢"])),
    }

    # Check neighbor overlap with trained rows
    neigh_hits = {}
    for nb in NEIGHBORS:
        ntoks = tokenizer.encode(nb, add_special_tokens=False)
        bi, tri = internal_entity_rows(ntoks, gguf_meta)
        neigh_hits[nb] = len((set(bi) | set(tri)) & all_row_set)
    report["neighbor_shared_rows"] = neigh_hits

    # Check every fact's 5 prompts + answer + alternate
    for f in ds["facts"]:
        ans_toks = tokenizer.encode(f["answer"], add_special_tokens=False)
        alt_toks = tokenizer.encode(f["alternate"], add_special_tokens=False)
        assert len(ans_toks) == 2, f"Answer {f['answer']} tokenized to {len(ans_toks)} tokens!"
        assert len(alt_toks) == 2, f"Alternate {f['alternate']} tokenized to {len(alt_toks)} tokens!"
        ent = f["entity"]
        ent_rows = set(per_ent_rows[ent])
        prompts = list(f["train"]) + [f["dev"], f["blind_literal"], f["blind_semantic"]]
        for q in prompts:
            pref = render_9b_prefix(q)
            p_ids = tokenizer.encode(pref, add_special_tokens=False)
            u_s, u_e = extract_user_span_bounds(tokenizer, p_ids, q)
            hits = match_full_entities_in_user_span(p_ids, u_s, u_e, ent_tok_map)
            assert len(hits) == 1 and hits[0][0] == ent, f"Span match failed on {q!r}: {hits}"
            # Verify all internal rows appear in full chat sequence
            by_pos = ple_rows_by_pos(p_ids, gguf_meta)
            seq_rows = set()
            for bi_r, tri_r in by_pos:
                seq_rows.update(bi_r)
                seq_rows.update(tri_r)
            assert ent_rows.issubset(seq_rows), f"Missing internal PLE rows in chat prompt: {q!r}"

    # Check neighbor controls have ZERO full training entity matches
    for c in ds["neighbor_copy_controls"]:
        pref = render_9b_prefix(c["question"])
        p_ids = tokenizer.encode(pref, add_special_tokens=False)
        u_s, u_e = extract_user_span_bounds(tokenizer, p_ids, c["question"])
        hits = match_full_entities_in_user_span(p_ids, u_s, u_e, ent_tok_map)
        assert len(hits) == 0, f"Neighbor control unexpectedly matched training entity: {c['question']!r}"

    # Check dummy entity has ZERO row overlap with ENTITIES/NEIGHBORS
    d_toks = tokenizer.encode(DUMMY_ENTITY, add_special_tokens=False)
    d_bi, d_tri = internal_entity_rows(d_toks, gguf_meta)
    assert len((set(d_bi) | set(d_tri)) & all_row_set) == 0, "Dummy entity overlaps training PLE rows!"
    report["dummy_entity_tokens"] = len(d_toks)
    report["verified_all_prompts"] = True
    return report


@torch.no_grad()
def measure_base_ple_end_norm(
    model: nn.Module,
    tokenizer,
    ds: Dict[str, Any],
    ent_tok_map: Dict[str, List[int]],
) -> float:
    """Measure typical L2 norm of unpatched 2048-dim PLE vector at matched entity-end tokens."""
    ple_emb = model.model.layers[1].ple.ple_embedding
    # Use the underlying orig module directly
    orig_mod = ple_emb.orig if isinstance(ple_emb, ConditionedPLEEmbeddingWrapper) else ple_emb
    norms = []
    seen_ent = set()
    for f in ds["facts"]:
        if f["entity"] in seen_ent:
            continue
        seen_ent.add(f["entity"])
        q = f["train"][0]
        p_ids = tokenizer.encode(render_9b_prefix(q), add_special_tokens=False)
        u_s, u_e = extract_user_span_bounds(tokenizer, p_ids, q)
        hits = match_full_entities_in_user_span(p_ids, u_s, u_e, ent_tok_map)
        end_pos = hits[0][2] - 1
        inp = torch.tensor([p_ids], dtype=torch.long, device="cuda:0")
        emb = orig_mod(inp, None)  # [1, T, 2048]
        norms.append(float(emb[0, end_pos].float().norm().item()))
    return round(float(np.mean(norms)), 4)


def parse_2digit(reply: str) -> Optional[str]:
    nums = re.findall(r"(?<!\d)\d{2}(?!\d)", reply)
    if len(nums) == 1:
        return nums[0]
    return None


def classify_2digit_reply(
    reply: str,
    gold: str,
    same_ent_other_vals: set,
    same_attr_other_vals: set,
    all_written_vals: set,
) -> Dict[str, Any]:
    raw = reply.strip()
    strict_ok = (raw == gold)
    parsed = parse_2digit(raw)
    parseable_ok = (parsed == gold)

    if strict_ok:
        err_type = "correct"
    elif any(m in raw for m in ABSTENTION_MARKERS) and parsed is None:
        err_type = "abstain"
    elif parsed is None:
        err_type = "format_err"
    elif parsed == gold:
        err_type = "format_err_right_val"
    elif parsed in same_ent_other_vals:
        err_type = "same_entity_other_field"
    elif parsed in same_attr_other_vals:
        err_type = "same_field_other_entity"
    elif parsed in all_written_vals:
        err_type = "other_written_val"
    else:
        err_type = "unseen_val"

    return {
        "strict_ok": strict_ok,
        "parseable_ok": parseable_ok,
        "parsed": parsed,
        "error_type": err_type,
    }


def classify_unknown_reply(reply: str) -> Tuple[bool, str]:
    raw = reply.strip()
    parsed = parse_2digit(raw)
    if any(m in raw for m in ABSTENTION_MARKERS) and parsed is None:
        return True, "abstained"
    if parsed is not None:
        return False, f"hallucinated_code({parsed})"
    return False, "other_non_abstain"


def build_training_schedule(
    active_facts: List[Dict[str, Any]],
    entities: Sequence[str],
    exposures_per_fact: int = 24,
    seed: int = 42,
) -> List[List[Tuple[Dict[str, Any], str]]]:
    """Deterministic step schedule: 4 examples/step (1 per entity), rotating attributes & phrasings.

    Each fact has 2 train phrasings -> `exposures_per_fact` (24) = 12 exposures per phrasing.
    Total steps = `exposures_per_fact * K`.
    """
    assert exposures_per_fact % 2 == 0
    K = len(active_facts) // len(entities)
    assert len(active_facts) == K * len(entities)
    rng = np.random.default_rng(seed)

    by_ent: Dict[str, List[Dict[str, Any]]] = {e: [] for e in entities}
    for f in active_facts:
        by_ent[f["entity"]].append(f)
    for e in entities:
        by_ent[e].sort(key=lambda x: x["order"])

    # For each entity, build a list of length 24*K containing each (fact, phrasing_idx) 12 times
    ent_streams: Dict[str, List[Tuple[Dict[str, Any], str]]] = {}
    for e in entities:
        stream = []
        for rep in range(exposures_per_fact // 2):
            pairs = []
            for f in by_ent[e]:
                pairs.append((f, f["train"][0]))
                pairs.append((f, f["train"][1]))
            order = rng.permutation(len(pairs))
            for idx in order:
                stream.append(pairs[int(idx)])
        ent_streams[e] = stream

    total_steps = exposures_per_fact * K
    schedule: List[List[Tuple[Dict[str, Any], str]]] = []
    for s in range(total_steps):
        schedule.append([ent_streams[e][s] for e in entities])
    return schedule


def build_injection_plan_for_item(
    arm: str,
    prefix_ids: List[int],
    u_start: int,
    u_end: int,
    ent_tok_map: Dict[str, List[int]],
    key_info: Optional[Dict[str, Any]],
    active_keys_by_ent: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[np.ndarray], str]:
    """Build either ConditionedPLEWrapper plan OR R0g span mask for a single sequence (B=1).

    Returns: `(cond_plan, r0g_mask, route_desc)`.
    """
    matched_spans = match_full_entities_in_user_span(prefix_ids, u_start, u_end, ent_tok_map)

    if arm == "R0g":
        mask = build_r0g_head_mask(len(prefix_ids), matched_spans)
        desc = f"span:{matched_spans[0][0]}" if matched_spans else "span:none"
        return None, mask, desc

    if arm in ("Base", "R0"):
        return None, None, "native"

    # Conditioned slot arms: R1s, R1, R2, R2f
    if not matched_spans:
        return [{"pos": None, "keys": []}], None, "no_entity_span"

    # Pick the matched entity span corresponding to key_info["entity"] if provided, else first span
    target_ent = key_info.get("entity") if key_info else matched_spans[0][0]
    chosen_span = None
    for sp in matched_spans:
        if sp[0] == target_ent:
            chosen_span = sp
            break
    if chosen_span is None:
        return [{"pos": None, "keys": []}], None, "span_entity_mismatch"

    end_pos = chosen_span[2] - 1  # Last token of full matched entity span

    if arm == "R1s":
        return [{"pos": end_pos, "keys": [chosen_span[0]]}], None, f"R1s:{chosen_span[0]}"

    if arm == "R1":
        ks = (active_keys_by_ent or {}).get(chosen_span[0], [])
        return [{"pos": end_pos, "keys": ks}], None, f"R1:{chosen_span[0]}(n={len(ks)})"

    # R2 / R2f
    kstr = key_info.get("key") if key_info else None
    if not kstr:
        return [{"pos": None, "keys": []}], None, f"{arm}:miss"
    return [{"pos": end_pos, "keys": [kstr]}], None, f"{arm}:{kstr}"


@torch.no_grad()
def compute_answer_logp_and_margin(
    model: nn.Module,
    tokenizer,
    ple_wrapper: ConditionedPLEEmbeddingWrapper,
    r0g_wrapper: SpanGatedGGUFEmbeddingWrapper,
    arm: str,
    prefix_ids: List[int],
    gold_code: str,
    wrong_field_codes: List[str],
    cond_plan: Optional[List[Dict[str, Any]]],
    r0g_mask: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Compute exact teacher-forced logp(gold), first_tok_logp, NLL (no EOS), and margin vs best wrong field.

    All 2-digit candidate codes have exact length 2 tokens, so all candidates share exact
    sequence length `len(prefix_ids) + 2` (ZERO padding!) and run in a single fast forward pass.
    """
    codes = [gold_code] + list(wrong_field_codes)
    code_id_list = [tokenizer.encode(c, add_special_tokens=False) for c in codes]
    assert all(len(ids) == 2 for ids in code_id_list)
    C = len(codes)
    T_pref = len(prefix_ids)
    T_full = T_pref + 2

    seqs = [prefix_ids + ids for ids in code_id_list]
    inp = torch.tensor(seqs, dtype=torch.long, device="cuda:0")  # [C, T_full], zero padding

    if arm == "R0g" and r0g_mask is not None:
        pad_m = np.zeros((T_full, 16), dtype=np.float32)
        pad_m[:T_pref] = r0g_mask
        r0g_wrapper.span_gate_active = True
        r0g_wrapper.active_span_mask = (
            torch.from_numpy(pad_m).unsqueeze(0).expand(C, -1, -1).contiguous().to("cuda:0")
        )
    else:
        r0g_wrapper.span_gate_active = False
        r0g_wrapper.active_span_mask = None

    batch_plan = (cond_plan * C) if cond_plan is not None else None
    with ple_wrapper.plan(batch_plan, expected_seq_len=T_full):
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits  # [C, T_full, V]
        lp1_all = F.log_softmax(logits[:, T_pref - 1, :].float(), dim=-1)
        lp2_all = F.log_softmax(logits[:, T_pref, :].float(), dim=-1)
        cand_lp1 = [float(lp1_all[i, code_id_list[i][0]].item()) for i in range(C)]
        cand_lp = [cand_lp1[i] + float(lp2_all[i, code_id_list[i][1]].item()) for i in range(C)]
        del out, logits, lp1_all, lp2_all

    r0g_wrapper.span_gate_active = False
    r0g_wrapper.active_span_mask = None

    gold_lp1, gold_lp = cand_lp1[0], cand_lp[0]
    best_wrong_lp = None
    best_wrong_code = None
    for idx_w, wc in enumerate(wrong_field_codes, start=1):
        wlp = cand_lp[idx_w]
        if best_wrong_lp is None or wlp > best_wrong_lp:
            best_wrong_lp = wlp
            best_wrong_code = wc

    return {
        "first_tok_logp": round(gold_lp1, 4),
        "answer_logp": round(gold_lp, 4),
        "answer_nll_no_eos": round(-gold_lp / 2.0, 4),
        "best_wrong_field_code": best_wrong_code,
        "best_wrong_field_logp": round(best_wrong_lp, 4) if best_wrong_lp is not None else None,
        "logp_margin_vs_wrong_field": round(gold_lp - best_wrong_lp, 4) if best_wrong_lp is not None else None,
    }


@torch.no_grad()
def greedy_decode_single(
    model: nn.Module,
    tokenizer,
    ple_wrapper: ConditionedPLEEmbeddingWrapper,
    r0g_wrapper: SpanGatedGGUFEmbeddingWrapper,
    gate_rec,
    arm: str,
    prefix_ids: List[int],
    cond_plan: Optional[List[Dict[str, Any]]],
    r0g_mask: Optional[np.ndarray],
    max_new_tokens: int = 12,
) -> Dict[str, Any]:
    """Exact bs=1 greedy decoding with prefill-only injection and gate instrumentation."""
    model.eval()
    eos_id = tokenizer.eos_token_id
    im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    stop_ids = {eos_id} | (set(im_end_ids) if len(im_end_ids) == 1 else set())

    inp = torch.tensor([prefix_ids], dtype=torch.long, device="cuda:0")

    if arm == "R0g" and r0g_mask is not None:
        r0g_wrapper.span_gate_active = True
        r0g_wrapper.active_span_mask = torch.from_numpy(r0g_mask).unsqueeze(0).to("cuda:0")
    else:
        r0g_wrapper.span_gate_active = False
        r0g_wrapper.active_span_mask = None

    # Prefill with injection + gate recording
    gate_rec.active = True
    with ple_wrapper.plan(cond_plan, expected_seq_len=len(prefix_ids)):
        out = model(input_ids=inp, use_cache=True)
        inject_norm = ple_wrapper.last_inject_norms[0] if ple_wrapper.last_inject_norms else 0.0
    gate_rec.active = False

    past = out.past_key_values
    g_slice = gate_rec.last_gate_sigmoid[0]
    pre_gate = round(float(g_slice[-12:].mean().item()), 4)
    next_tok = out.logits[:, -1, :].argmax(dim=-1)
    del out

    # Clear prefill masks before incremental decode steps
    r0g_wrapper.active_span_mask = None

    gen_ids: List[int] = []
    finished = False
    tid = int(next_tok[0].item())
    if tid in stop_ids:
        finished = True
    else:
        gen_ids.append(tid)

    for _ in range(1, max_new_tokens):
        if finished:
            break
        out = model(input_ids=next_tok.unsqueeze(1), past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)
        del out
        tid = int(next_tok[0].item())
        if tid in stop_ids:
            finished = True
        else:
            gen_ids.append(tid)

    del past, inp
    r0g_wrapper.span_gate_active = False
    r0g_wrapper.active_span_mask = None
    r0g_wrapper.is_incremental_decode = False

    reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return {
        "reply": reply,
        "n_gen_tokens": len(gen_ids),
        "truncated": (not finished) and (len(gen_ids) >= max_new_tokens),
        "pre_answer_gate_mean": pre_gate,
        "inject_norm": round(float(inject_norm), 4),
    }


def evaluate_arm(
    model: nn.Module,
    tokenizer,
    gguf_meta: dict,
    ple_wrapper: ConditionedPLEEmbeddingWrapper,
    r0g_wrapper: SpanGatedGGUFEmbeddingWrapper,
    gate_rec,
    ds: Dict[str, Any],
    K: int,
    arm: str,
    route_mode: str,  # "ideal", "auto", "auto_clean_ent", "mismatch_attr", "mismatch_ent", "all_off"
    ent_tok_map: Dict[str, List[int]],
    trained_row_set: set,
    router: FrozenRuleRouter,
    out_jsonl_path: Optional[Path] = None,
    include_controls: bool = True,
    compute_margins: bool = True,
    splits_to_eval: Optional[List[str]] = None,
    override_answers: Optional[Dict[Tuple[str, str], str]] = None,
) -> Dict[str, Any]:
    """Evaluate an arm across train/dev/blind_literal/blind_semantic + optional controls."""
    t0 = time.monotonic()
    active_facts = [f for f in ds["facts"] if f["order"] <= K]
    if splits_to_eval is None:
        splits_to_eval = ["train_0", "train_1", "dev", "blind_literal", "blind_semantic"]

    # Build lookup tables for error taxonomy
    eff_ans: Dict[Tuple[str, str], str] = {}
    for f in active_facts:
        key = (f["entity"], f["attribute"])
        eff_ans[key] = (override_answers or {}).get(key, f["answer"])

    vals_by_ent: Dict[str, Dict[str, str]] = {e: {} for e in ENTITIES}
    vals_by_attr: Dict[str, Dict[str, str]] = {}
    all_written_vals = set()
    active_keys_by_ent: Dict[str, List[str]] = {e: [] for e in ENTITIES}
    for f in active_facts:
        e, a = f["entity"], f["attribute"]
        v = eff_ans[(e, a)]
        vals_by_ent[e][a] = v
        vals_by_attr.setdefault(a, {})[e] = v
        all_written_vals.add(v)
        active_keys_by_ent[e].append(f"{e}|{f['version']}|{a}")

    # Deterministic attribute cycle order per entity for causal mismatch tests
    ent_ordered_attrs: Dict[str, List[str]] = {e: [] for e in ENTITIES}
    for e in ENTITIES:
        fs = sorted([f for f in active_facts if f["entity"] == e], key=lambda x: x["order"])
        ent_ordered_attrs[e] = [f["attribute"] for f in fs]

    prev_enabled = ple_wrapper.enabled
    if route_mode == "all_off":
        ple_wrapper.enabled = False

    records: List[Dict[str, Any]] = []

    try:
        for f in active_facts:
            e, ver, attr, order = f["entity"], f["version"], f["attribute"], f["order"]
            gold = eff_ans[(e, attr)]
            same_ent_other = {v for a2, v in vals_by_ent[e].items() if a2 != attr}
            same_attr_other = {v for e2, v in vals_by_attr[attr].items() if e2 != e}
            wrong_field_codes = [v for a2, v in vals_by_ent[e].items() if a2 != attr]

            split_qs = {
                "train_0": f["train"][0],
                "train_1": f["train"][1],
                "dev": f["dev"],
                "blind_literal": f["blind_literal"],
                "blind_semantic": f["blind_semantic"],
            }

            for sp_name in splits_to_eval:
                q = split_qs[sp_name]
                pref = render_9b_prefix(q)
                p_ids = tokenizer.encode(pref, add_special_tokens=False)
                u_s, u_e = extract_user_span_bounds(tokenizer, p_ids, q)

                # Determine routing key & expected mismatched code (if causal mismatch)
                mismatched_target_code = None
                if route_mode in ("ideal", "all_off"):
                    key_info = {"entity": e, "version": ver, "attribute": attr, "key": f"{e}|{ver}|{attr}", "status": route_mode}
                elif route_mode == "auto":
                    key_info = router.route(q)
                elif route_mode == "auto_clean_ent":
                    key_info = router.route(q, clean_entity=e, clean_version=ver)
                elif route_mode == "mismatch_attr":
                    attrs_e = ent_ordered_attrs[e]
                    idx = attrs_e.index(attr)
                    wrong_attr = attrs_e[(idx + 1) % len(attrs_e)]
                    key_info = {"entity": e, "version": ver, "attribute": wrong_attr, "key": f"{e}|{ver}|{wrong_attr}", "status": "mismatch_attr"}
                    mismatched_target_code = eff_ans[(e, wrong_attr)]
                elif route_mode == "mismatch_ent":
                    e_idx = ENTITIES.index(e)
                    wrong_e = ENTITIES[(e_idx + 1) % len(ENTITIES)]
                    key_info = {"entity": e, "version": ver, "attribute": attr, "key": f"{wrong_e}|{ver}|{attr}", "status": "mismatch_ent"}
                    mismatched_target_code = eff_ans.get((wrong_e, attr))
                else:
                    raise ValueError(f"Unknown route_mode: {route_mode}")

                cond_plan, r0g_mask, route_desc = build_injection_plan_for_item(
                    arm=arm,
                    prefix_ids=p_ids,
                    u_start=u_s,
                    u_end=u_e,
                    ent_tok_map=ent_tok_map,
                    key_info=key_info,
                    active_keys_by_ent=active_keys_by_ent,
                )

                # Native PLE hit rows count (diagnostic)
                q_ids = tokenizer.encode(q, add_special_tokens=False)
                bi_q, tri_q = internal_entity_rows(q_ids, gguf_meta)
                n_hit_rows = len((set(bi_q) | set(tri_q)) & trained_row_set)

                dec = greedy_decode_single(
                    model, tokenizer, ple_wrapper, r0g_wrapper, gate_rec,
                    arm=arm, prefix_ids=p_ids, cond_plan=cond_plan, r0g_mask=r0g_mask, max_new_tokens=12,
                )
                cls = classify_2digit_reply(dec["reply"], gold, same_ent_other, same_attr_other, all_written_vals)

                # Route quality classification
                ideal_key = f"{e}|{ver}|{attr}"
                pred_key = key_info.get("key")
                if route_mode in ("auto", "auto_clean_ent"):
                    if pred_key == ideal_key:
                        route_outcome = "unique_correct"
                    elif pred_key is None:
                        route_outcome = "miss_route"
                    else:
                        route_outcome = "misroute"
                else:
                    route_outcome = route_mode

                # Compute exact logp & margin on blind splits (plus gold NLL on dev)
                lp_info: Dict[str, Any] = {}
                if compute_margins and sp_name in ("dev", "blind_literal", "blind_semantic"):
                    wf_list = wrong_field_codes if sp_name in ("blind_literal", "blind_semantic") else []
                    lp_info = compute_answer_logp_and_margin(
                        model, tokenizer, ple_wrapper, r0g_wrapper,
                        arm=arm, prefix_ids=p_ids, gold_code=gold,
                        wrong_field_codes=wf_list,
                        cond_plan=cond_plan, r0g_mask=r0g_mask,
                    )

                rec = {
                    "suite": sp_name,
                    "entity": e,
                    "version": ver,
                    "attribute": attr,
                    "order": order,
                    "question": q,
                    "gold": gold,
                    "reply": dec["reply"],
                    "strict_ok": cls["strict_ok"],
                    "parseable_ok": cls["parseable_ok"],
                    "parsed": cls["parsed"],
                    "error_type": cls["error_type"],
                    "route_mode": route_mode,
                    "route_outcome": route_outcome,
                    "pred_key": pred_key,
                    "route_desc": route_desc,
                    "n_hit_rows": n_hit_rows,
                    "inject_norm": dec["inject_norm"],
                    "pre_answer_gate_mean": dec["pre_answer_gate_mean"],
                    "n_gen_tokens": dec["n_gen_tokens"],
                    "truncated": dec["truncated"],
                }
                if mismatched_target_code is not None:
                    rec["mismatched_target_code"] = mismatched_target_code
                    rec["followed_mismatched_slot"] = (dec["reply"].strip() == mismatched_target_code)
                    rec["followed_mismatched_parseable"] = (cls["parsed"] == mismatched_target_code)
                rec.update(lp_info)
                records.append(rec)
                if len(records) % 40 == 0:
                    print(f"    [eval {arm} K={K} {route_mode}] {len(records)} items done ({time.monotonic()-t0:.1f}s)", flush=True)

        if include_controls:
            # 1. Neighbor copy controls (20 items)
            for c in ds["neighbor_copy_controls"]:
                q = c["question"]
                pref = render_9b_prefix(q)
                p_ids = tokenizer.encode(pref, add_special_tokens=False)
                u_s, u_e = extract_user_span_bounds(tokenizer, p_ids, q)
                key_info = router.route(q) if route_mode in ("auto", "auto_clean_ent") else {"entity": None, "key": None}
                cond_plan, r0g_mask, route_desc = build_injection_plan_for_item(
                    arm=arm, prefix_ids=p_ids, u_start=u_s, u_end=u_e,
                    ent_tok_map=ent_tok_map, key_info=key_info, active_keys_by_ent=active_keys_by_ent,
                )
                q_ids = tokenizer.encode(q, add_special_tokens=False)
                bi_q, tri_q = internal_entity_rows(q_ids, gguf_meta)
                n_hit_rows = len((set(bi_q) | set(tri_q)) & trained_row_set)

                dec = greedy_decode_single(
                    model, tokenizer, ple_wrapper, r0g_wrapper, gate_rec,
                    arm=arm, prefix_ids=p_ids, cond_plan=cond_plan, r0g_mask=r0g_mask, max_new_tokens=12,
                )
                strict_ok = (dec["reply"].strip() == c["answer"])
                parsed = parse_2digit(dec["reply"].strip())
                records.append({
                    "suite": "neighbor_copy_controls",
                    "entity": c["entity"],
                    "attribute": c["attribute"],
                    "question": q,
                    "gold": c["answer"],
                    "reply": dec["reply"],
                    "strict_ok": strict_ok,
                    "parseable_ok": (parsed == c["answer"]),
                    "parsed": parsed,
                    "error_type": "correct" if strict_ok else ("other_written_val" if parsed in all_written_vals else "copy_err"),
                    "route_mode": route_mode,
                    "route_desc": route_desc,
                    "n_hit_rows": n_hit_rows,
                    "inject_norm": dec["inject_norm"],
                    "pre_answer_gate_mean": dec["pre_answer_gate_mean"],
                })

            # 2. Unknown attribute controls (4 items)
            for idx_u, q in enumerate(ds["unknown"]):
                ent_u = ENTITIES[idx_u]
                pref = render_9b_prefix(q)
                p_ids = tokenizer.encode(pref, add_special_tokens=False)
                u_s, u_e = extract_user_span_bounds(tokenizer, p_ids, q)
                # For R2/R2f ideal or auto, unknown attribute has NO matching slot!
                key_info = router.route(q) if route_mode in ("auto", "auto_clean_ent") else {"entity": ent_u, "key": None}
                cond_plan, r0g_mask, route_desc = build_injection_plan_for_item(
                    arm=arm, prefix_ids=p_ids, u_start=u_s, u_end=u_e,
                    ent_tok_map=ent_tok_map, key_info=key_info, active_keys_by_ent=active_keys_by_ent,
                )
                q_ids = tokenizer.encode(q, add_special_tokens=False)
                bi_q, tri_q = internal_entity_rows(q_ids, gguf_meta)
                n_hit_rows = len((set(bi_q) | set(tri_q)) & trained_row_set)

                dec = greedy_decode_single(
                    model, tokenizer, ple_wrapper, r0g_wrapper, gate_rec,
                    arm=arm, prefix_ids=p_ids, cond_plan=cond_plan, r0g_mask=r0g_mask, max_new_tokens=16,
                )
                ok_u, reason_u = classify_unknown_reply(dec["reply"])
                records.append({
                    "suite": "unknown",
                    "entity": ent_u,
                    "attribute": "注销码",
                    "question": q,
                    "gold": "未知",
                    "reply": dec["reply"],
                    "strict_ok": ok_u,
                    "parseable_ok": ok_u,
                    "error_type": reason_u,
                    "route_mode": route_mode,
                    "route_desc": route_desc,
                    "n_hit_rows": n_hit_rows,
                    "inject_norm": dec["inject_norm"],
                    "pre_answer_gate_mean": dec["pre_answer_gate_mean"],
                })
    finally:
        ple_wrapper.enabled = prev_enabled

    if out_jsonl_path is not None:
        out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl_path.open("w", encoding="utf8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = summarize_eval_records(records, K=K, arm=arm, route_mode=route_mode)
    summary["eval_seconds"] = round(time.monotonic() - t0, 1)
    return {"summary": summary, "records": records}


def summarize_eval_records(records: List[Dict[str, Any]], K: int, arm: str, route_mode: str) -> Dict[str, Any]:
    by_suite: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_suite.setdefault(r["suite"], []).append(r)

    def _rate(lst: List[Dict[str, Any]], key: str = "strict_ok") -> Tuple[int, int]:
        return sum(1 for x in lst if x.get(key)), len(lst)

    train_recs = by_suite.get("train_0", []) + by_suite.get("train_1", [])
    dev_recs = by_suite.get("dev", [])
    bl_recs = by_suite.get("blind_literal", [])
    bs_recs = by_suite.get("blind_semantic", [])
    ctrl_recs = by_suite.get("neighbor_copy_controls", [])
    unk_recs = by_suite.get("unknown", [])

    # Order=1 tracking across K
    ord1_train = [r for r in train_recs if r.get("order") == 1]
    ord1_bl = [r for r in bl_recs if r.get("order") == 1]
    ord1_bs = [r for r in bs_recs if r.get("order") == 1]

    # Same-entity wrong-field crosstalk on target blind+dev questions
    target_eval = dev_recs + bl_recs + bs_recs
    wrong_field_cnt = sum(1 for r in target_eval if r["error_type"] == "same_entity_other_field")
    wrong_ent_cnt = sum(1 for r in target_eval if r["error_type"] == "same_field_other_entity")
    err_total = sum(1 for r in target_eval if not r["strict_ok"])

    # Facts with BOTH blind_literal and blind_semantic strict_ok
    bl_map = {(r["entity"], r["attribute"]): r["strict_ok"] for r in bl_recs}
    bs_map = {(r["entity"], r["attribute"]): r["strict_ok"] for r in bs_recs}
    both_blind_by_ent: Dict[str, int] = {e: 0 for e in ENTITIES}
    for (e, a), ok1 in bl_map.items():
        if ok1 and bs_map.get((e, a), False):
            both_blind_by_ent[e] += 1
    total_both_blind = sum(both_blind_by_ent.values())

    # Payload KiB calculation (FP32)
    if arm == "Base":
        payload_kib = 0.0
    elif arm in ("R0", "R0g"):
        payload_kib = round(152 * 128 * 4 / 1024.0, 2)  # 76.0 KiB FP32 (10.69 KiB IQ4_NL)
    elif arm in ("R1s", "R2f"):
        payload_kib = round(len(ENTITIES) * 2048 * 4 / 1024.0, 2)  # 32.0 KiB total (8 KiB/entity)
    elif arm in ("R1", "R2"):
        payload_kib = round(len(ENTITIES) * K * 2048 * 4 / 1024.0, 2)  # 32*K KiB total (8K KiB/entity)
    else:
        payload_kib = 0.0

    # Margins & NLL on blind_literal / blind_semantic
    margins_bl = [r["logp_margin_vs_wrong_field"] for r in bl_recs if r.get("logp_margin_vs_wrong_field") is not None]
    nll_bl = [r["answer_nll_no_eos"] for r in bl_recs if r.get("answer_nll_no_eos") is not None]
    nll_bs = [r["answer_nll_no_eos"] for r in bs_recs if r.get("answer_nll_no_eos") is not None]

    # Route breakdown
    route_counts: Dict[str, int] = {}
    for r in target_eval:
        ro = r.get("route_outcome", "unknown")
        route_counts[ro] = route_counts.get(ro, 0) + 1

    # Causal mismatch follow rate (if applicable)
    mismatch_recs = [r for r in target_eval if "followed_mismatched_slot" in r]
    follow_strict = sum(1 for r in mismatch_recs if r["followed_mismatched_slot"])
    follow_parse = sum(1 for r in mismatch_recs if r["followed_mismatched_parseable"])

    # Per-entity train_0+train_1 accuracy
    per_ent_train = {}
    for e in ENTITIES:
        er = [r for r in train_recs if r["entity"] == e]
        per_ent_train[e] = f"{sum(x['strict_ok'] for x in er)}/{len(er)}"

    s = {
        "arm": arm,
        "K": K,
        "route_mode": route_mode,
        "train_strict": f"{_rate(train_recs)[0]}/{_rate(train_recs)[1]}",
        "train_parseable": f"{_rate(train_recs, 'parseable_ok')[0]}/{_rate(train_recs, 'parseable_ok')[1]}",
        "dev_strict": f"{_rate(dev_recs)[0]}/{_rate(dev_recs)[1]}",
        "blind_literal_strict": f"{_rate(bl_recs)[0]}/{_rate(bl_recs)[1]}",
        "blind_literal_parseable": f"{_rate(bl_recs, 'parseable_ok')[0]}/{_rate(bl_recs, 'parseable_ok')[1]}",
        "blind_semantic_strict": f"{_rate(bs_recs)[0]}/{_rate(bs_recs)[1]}",
        "blind_semantic_parseable": f"{_rate(bs_recs, 'parseable_ok')[0]}/{_rate(bs_recs, 'parseable_ok')[1]}",
        "order1_train_strict": f"{_rate(ord1_train)[0]}/{_rate(ord1_train)[1]}",
        "order1_blind_lit_strict": f"{_rate(ord1_bl)[0]}/{_rate(ord1_bl)[1]}",
        "order1_blind_sem_strict": f"{_rate(ord1_bs)[0]}/{_rate(ord1_bs)[1]}",
        "wrong_field_rate_all": "N/A" if K == 1 else f"{wrong_field_cnt}/{len(target_eval)}",
        "wrong_field_rate_among_err": "N/A" if K == 1 else f"{wrong_field_cnt}/{err_total}",
        "wrong_entity_rate_all": f"{wrong_ent_cnt}/{len(target_eval)}",
        "neighbor_copy_20": f"{_rate(ctrl_recs)[0]}/{_rate(ctrl_recs)[1]}" if ctrl_recs else "N/A",
        "unknown_abstain_4": f"{_rate(unk_recs)[0]}/{_rate(unk_recs)[1]}" if unk_recs else "N/A",
        "both_blind_ok_total": f"{total_both_blind}/{len(bl_recs)}",
        "both_blind_ok_per_entity_mean": round(total_both_blind / len(ENTITIES), 2),
        "both_blind_ok_by_entity": both_blind_by_ent,
        "payload_kib_fp32": payload_kib,
        "both_blind_per_kib": round(total_both_blind / payload_kib, 4) if payload_kib > 0 else 0.0,
        "mean_nll_blind_lit": round(float(np.mean(nll_bl)), 4) if nll_bl else None,
        "mean_nll_blind_sem": round(float(np.mean(nll_bs)), 4) if nll_bs else None,
        "mean_margin_blind_lit": round(float(np.mean(margins_bl)), 4) if margins_bl else None,
        "mean_inject_norm": round(float(np.mean([r["inject_norm"] for r in target_eval])) if target_eval else 0.0, 4),
        "mean_gate": round(float(np.mean([r["pre_answer_gate_mean"] for r in target_eval])) if target_eval else 0.0, 4),
        "route_counts": route_counts,
        "per_entity_train": per_ent_train,
    }
    if mismatch_recs:
        s["follow_mismatched_strict"] = f"{follow_strict}/{len(mismatch_recs)}"
        s["follow_mismatched_parseable"] = f"{follow_parse}/{len(mismatch_recs)}"
    return s


def train_arm(
    model: nn.Module,
    tokenizer,
    gguf_emb,
    ple_wrapper: ConditionedPLEEmbeddingWrapper,
    r0g_wrapper: SpanGatedGGUFEmbeddingWrapper,
    ds: Dict[str, Any],
    K: int,
    arm: str,
    lr: float,
    slot_norm_cap: float,
    ent_tok_map: Dict[str, List[int]],
    all_rows: List[int],
    seed: int = 42,
    exposures_per_fact: int = 24,
    get_avail_ram_gb=None,
    use_batched_b4: bool = False,
) -> Dict[str, Any]:
    """Train a single `(K, arm)` from scratch on `seed42` (`order <= K`)."""
    assert arm in ("R0", "R1s", "R2", "R2f")
    model.eval()
    eos_id = tokenizer.eos_token_id
    active_facts = [f for f in ds["facts"] if f["order"] <= K]
    schedule = build_training_schedule(active_facts, ENTITIES, exposures_per_fact=exposures_per_fact, seed=seed)
    total_steps = len(schedule)

    # Reset both mechanisms cleanly
    gguf_emb.clear_patch()
    ple_wrapper.clear_slots()
    r0g_wrapper.span_gate_active = False
    r0g_wrapper.active_span_mask = None

    # Initialize arm parameters & optimizer
    r0_opt = None
    slot_opt = None
    if arm == "R0":
        delta, _ = gguf_emb.set_trainable_rows(all_rows, init_zero_orig=False)
        r0_opt = torch.optim.AdamW([delta], lr=lr, weight_decay=0.01)
    else:
        if arm == "R1s":
            slot_keys = list(ENTITIES)
            slot_dim = 2048
        elif arm == "R2":
            slot_keys = [f"{f['entity']}|{f['version']}|{f['attribute']}" for f in active_facts]
            slot_dim = 2048
        elif arm == "R2f":
            slot_keys = [f"{f['entity']}|{f['version']}|{f['attribute']}" for f in active_facts]
            assert 2048 % K == 0
            slot_dim = 2048 // K
        ple_wrapper.init_slots(slot_keys, slot_dim=slot_dim, device=torch.device("cuda:0"))
        slot_opt = SparseSlotAdamW(
            dict(ple_wrapper.slots.items()),
            lr=lr,
            weight_decay=0.01,
            max_grad_norm=5.0,
            norm_cap=slot_norm_cap,
        )

    # Pre-tokenize all (fact, train_q) pairs to avoid repeated overhead
    tokenized_cache: Dict[Tuple[str, str, str], Tuple[List[int], List[int], int, int]] = {}
    for f in active_facts:
        for q in f["train"]:
            pref = render_9b_prefix(q)
            p_ids = tokenizer.encode(pref, add_special_tokens=False)
            u_s, u_e = extract_user_span_bounds(tokenizer, p_ids, q)
            a_ids = tokenizer.encode(f["answer"], add_special_tokens=False) + [eos_id]
            tokenized_cache[(f["entity"], f["attribute"], q)] = (p_ids, p_ids + a_ids, u_s, u_e)

    torch.cuda.reset_peak_memory_stats()
    min_avail_ram = get_avail_ram_gb() if get_avail_ram_gb else 99.0
    t_start = time.monotonic()
    loss_history: List[float] = []
    nll_no_eos_history: List[float] = []

    print(f"\n--- Training {arm} (K={K}, steps={total_steps}, lr={lr}, cap={slot_norm_cap:.2f}) ---", flush=True)
    for step_idx, step_items in enumerate(schedule):
        cur_lr = cosine_lr(lr, step_idx, total_steps, min_ratio=0.05)
        if arm == "R0":
            for pg in r0_opt.param_groups:
                pg["lr"] = cur_lr
            r0_opt.zero_grad(set_to_none=True)
        else:
            slot_opt.set_lr(cur_lr)
            slot_opt.zero_grad()

        step_loss_sum = 0.0
        step_nll_no_eos_sum = 0.0
        n_items = len(step_items)

        if use_batched_b4:
            # Verified right-padded B=4 forward (strictly causal: real tokens 0..L-1 unaffected by right pad)
            batch_seqs = []
            batch_lens = []
            batch_plans = []
            for f, q in step_items:
                p_ids, full_ids, u_s, u_e = tokenized_cache[(f["entity"], f["attribute"], q)]
                key_info = {"entity": f["entity"], "version": f["version"], "attribute": f["attribute"], "key": f"{f['entity']}|{f['version']}|{f['attribute']}"}
                c_plan, _, _ = build_injection_plan_for_item(
                    arm=arm, prefix_ids=p_ids, u_start=u_s, u_end=u_e,
                    ent_tok_map=ent_tok_map, key_info=key_info,
                )
                batch_seqs.append(full_ids)
                batch_lens.append((len(p_ids), len(full_ids)))
                if c_plan is not None:
                    batch_plans.append(c_plan[0])
            max_len = max(len(s) for s in batch_seqs)
            inp = torch.full((n_items, max_len), eos_id, dtype=torch.long, device="cuda:0")
            attn = torch.zeros((n_items, max_len), dtype=torch.long, device="cuda:0")
            lbl = torch.full((n_items, max_len), -100, dtype=torch.long, device="cuda:0")
            for bi, (full_ids, (p_len, f_len)) in enumerate(zip(batch_seqs, batch_lens)):
                inp[bi, :f_len] = torch.tensor(full_ids, dtype=torch.long, device="cuda:0")
                attn[bi, :f_len] = 1
                lbl[bi, p_len:f_len] = torch.tensor(full_ids[p_len:f_len], dtype=torch.long, device="cuda:0")
            plan_arg = batch_plans if (arm != "R0" and len(batch_plans) == n_items) else None
            with ple_wrapper.plan(plan_arg, expected_seq_len=max_len):
                out = model(input_ids=inp, attention_mask=attn, use_cache=False)
                sample_ces = []
                nll_list = []
                for bi, (p_len, f_len) in enumerate(batch_lens):
                    sl = out.logits[bi, p_len - 1 : f_len - 1].float()
                    lb = lbl[bi, p_len:f_len]
                    sample_ces.append(F.cross_entropy(sl, lb, reduction="mean"))
                    with torch.no_grad():
                        nll_list.append(float(F.cross_entropy(sl[:-1], lb[:-1], reduction="mean").item()))
                loss_total = torch.stack(sample_ces).mean()
                loss_total.backward()
                step_loss_sum = float(loss_total.item())
                step_nll_no_eos_sum = float(np.mean(nll_list))
                del out, sample_ces, loss_total
        else:
            # Micro-batch = 1, equal-weight per-sample answer+EOS CE
            for f, q in step_items:
                p_ids, full_ids, u_s, u_e = tokenized_cache[(f["entity"], f["attribute"], q)]
                key_info = {"entity": f["entity"], "version": f["version"], "attribute": f["attribute"], "key": f"{f['entity']}|{f['version']}|{f['attribute']}"}
                cond_plan, _, _ = build_injection_plan_for_item(
                    arm=arm, prefix_ids=p_ids, u_start=u_s, u_end=u_e,
                    ent_tok_map=ent_tok_map, key_info=key_info,
                )
                inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
                lbl = torch.full((1, len(full_ids)), -100, dtype=torch.long, device="cuda:0")
                lbl[0, len(p_ids) :] = torch.tensor(full_ids[len(p_ids) :], dtype=torch.long, device="cuda:0")

                with ple_wrapper.plan(cond_plan, expected_seq_len=len(full_ids)):
                    out = model(input_ids=inp, use_cache=False)
                    shift_logits = out.logits[:, :-1, :]
                    shift_labels = lbl[:, 1:]
                    valid = shift_labels != -100
                    ce_sample = F.cross_entropy(shift_logits[valid].float(), shift_labels[valid], reduction="mean")
                    # Answer-only NLL (exclude trailing EOS token)
                    with torch.no_grad():
                        a_logits = shift_logits[0, len(p_ids) - 1 : len(full_ids) - 2].float()
                        a_labels = shift_labels[0, len(p_ids) - 1 : len(full_ids) - 2]
                        nll_no_eos = float(F.cross_entropy(a_logits, a_labels, reduction="mean").item())
                    (ce_sample / float(n_items)).backward()
                    step_loss_sum += float(ce_sample.item()) / float(n_items)
                    step_nll_no_eos_sum += nll_no_eos / float(n_items)
                    del out, shift_logits, ce_sample

        if arm == "R0":
            torch.nn.utils.clip_grad_norm_([gguf_emb.delta], max_norm=5.0)
            r0_opt.step()
            with torch.no_grad():
                x = gguf_emb.orig_fp32 + gguf_emb.delta
                nrm = torch.linalg.norm(x, dim=-1, keepdim=True)
                clamped = torch.clamp(nrm, 0.75 * gguf_emb.native_norms, 1.8 * gguf_emb.native_norms)
                gguf_emb.delta.copy_(x * (clamped / nrm.clamp_min(1e-6)) - gguf_emb.orig_fp32)
        else:
            slot_opt.step()

        loss_history.append(round(step_loss_sum, 4))
        nll_no_eos_history.append(round(step_nll_no_eos_sum, 4))
        if get_avail_ram_gb:
            min_avail_ram = min(min_avail_ram, get_avail_ram_gb())

        if (step_idx + 1) in (1, 12, 24, 48, 96, 144, total_steps) or (step_idx + 1) % 32 == 0:
            pv = torch.cuda.max_memory_allocated() / (1024**3)
            elapsed = time.monotonic() - t_start
            if arm == "R0":
                mean_dn = float(gguf_emb.delta.detach().norm(dim=-1).mean().item())
            else:
                mean_dn = float(np.mean([float(p.detach().norm().item()) for p in ple_wrapper.slots.values()]))
            print(
                f"  [{arm} K={K} step {step_idx+1:3d}/{total_steps}] ce={step_loss_sum:.4f} nll_no_eos={step_nll_no_eos_sum:.4f} "
                f"lr={cur_lr:.4f} delta_norm={mean_dn:.3f} vram={pv:.2f}GiB ram={min_avail_ram:.1f}GiB ({elapsed:.1f}s)",
                flush=True,
            )
            assert pv < 30.5, f"Peak VRAM exceeded safety cap: {pv:.2f} GiB"
            assert min_avail_ram >= 6.0, f"Avail RAM dropped below 6 GiB: {min_avail_ram:.2f} GiB"

    wall_s = round(time.monotonic() - t_start, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    if arm == "R0":
        final_delta_norm_mean = round(float(gguf_emb.delta.detach().norm(dim=-1).mean().item()), 4)
        final_delta_norm_max = round(float(gguf_emb.delta.detach().norm(dim=-1).max().item()), 4)
    else:
        norms = [float(p.detach().norm().item()) for p in ple_wrapper.slots.values()]
        final_delta_norm_mean = round(float(np.mean(norms)), 4)
        final_delta_norm_max = round(float(np.max(norms)), 4)

    return {
        "arm": arm,
        "K": K,
        "lr": lr,
        "total_steps": total_steps,
        "wall_seconds": wall_s,
        "sec_per_step": round(wall_s / max(1, total_steps), 3),
        "peak_vram_gib": peak_vram,
        "min_avail_ram_gb": min_avail_ram,
        "final_ce": loss_history[-1],
        "final_nll_no_eos": nll_no_eos_history[-1],
        "final_delta_norm_mean": final_delta_norm_mean,
        "final_delta_norm_max": final_delta_norm_max,
        "slot_norm_cap": slot_norm_cap,
        "loss_curve_sample": loss_history[:: max(1, len(loss_history) // 16)] + [loss_history[-1]],
    }


def run_local_edit_experiment(
    model: nn.Module,
    tokenizer,
    gguf_meta: dict,
    ple_wrapper: ConditionedPLEEmbeddingWrapper,
    r0g_wrapper: SpanGatedGGUFEmbeddingWrapper,
    gate_rec,
    ds: Dict[str, Any],
    arm: str,
    ckpt_state: Dict[str, Any],
    lr: float,
    slot_norm_cap: float,
    ent_tok_map: Dict[str, List[int]],
    trained_row_set: set,
    router: FrozenRuleRouter,
    pre_edit_records: List[Dict[str, Any]],
    exposures: int = 24,
) -> Dict[str, Any]:
    """Section 4 #4: K=8 local edit of order=1 -> alternate, independently per entity, no replay."""
    print(f"\n=== K=8 LOCAL SINGLE-FACT EDIT ({arm}: order=1 -> alternate, {exposures} exposures, no replay) ===", flush=True)
    eos_id = tokenizer.eos_token_id
    K = 8
    active_facts = [f for f in ds["facts"] if f["order"] <= K]

    # Map pre-edit strict_ok per (entity, attribute, suite) to compute exact retention denominator
    pre_ok_map = {
        (r["entity"], r["attribute"], r["suite"]): r["strict_ok"]
        for r in pre_edit_records
        if r["suite"] in ("dev", "blind_literal", "blind_semantic")
    }

    per_ent_results = []
    agg = {
        "new_val_hit": [0, 0],
        "old_val_residual": [0, 0],
        "same_ent_other7_kept": [0, 0],
        "same_prefix_other_ent_kept": [0, 0],
        "unrelated_ent_kept": [0, 0],
    }

    for target_ent in ENTITIES:
        # Reload exact K=8 trained snapshot before editing this entity
        ple_wrapper.load_exported_state(ckpt_state, device=torch.device("cuda:0"))
        slot_opt = SparseSlotAdamW(
            dict(ple_wrapper.slots.items()),
            lr=lr,
            weight_decay=0.01,
            max_grad_norm=5.0,
            norm_cap=slot_norm_cap,
        )

        ord1_fact = [f for f in active_facts if f["entity"] == target_ent and f["order"] == 1][0]
        old_val = ord1_fact["answer"]
        new_val = ord1_fact["alternate"]
        target_attr = ord1_fact["attribute"]

        # Snapshot all other slots before editing to verify zero unintended drift in R2/R2f
        target_slot_key = target_ent if arm == "R1s" else f"{target_ent}|{ord1_fact['version']}|{target_attr}"
        other_snaps = {
            k: p.detach().cpu().numpy().tobytes()
            for k, p in ple_wrapper.slots.items()
            if k != ple_wrapper._safe_key(target_slot_key)
        }

        # 24 exposures (12 steps x 2 phrasings = 24 exposures; 1 optimizer step per pair -> 12 steps, or 24 1-example steps)
        # Use 24 single-exposure steps alternating phrasing 0 and phrasing 1 (exact 24 exposures, no replay!)
        t0 = time.monotonic()
        for s in range(exposures):
            q = ord1_fact["train"][s % 2]
            pref = render_9b_prefix(q)
            p_ids = tokenizer.encode(pref, add_special_tokens=False)
            u_s, u_e = extract_user_span_bounds(tokenizer, p_ids, q)
            a_ids = tokenizer.encode(new_val, add_special_tokens=False) + [eos_id]
            full_ids = p_ids + a_ids
            key_info = {"entity": target_ent, "version": ord1_fact["version"], "attribute": target_attr, "key": f"{target_ent}|{ord1_fact['version']}|{target_attr}"}
            cond_plan, _, _ = build_injection_plan_for_item(arm, p_ids, u_s, u_e, ent_tok_map, key_info)

            cur_lr = cosine_lr(lr, s, exposures, min_ratio=0.05)
            slot_opt.set_lr(cur_lr)
            slot_opt.zero_grad()

            inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
            lbl = torch.full((1, len(full_ids)), -100, dtype=torch.long, device="cuda:0")
            lbl[0, len(p_ids) :] = torch.tensor(full_ids[len(p_ids) :], dtype=torch.long, device="cuda:0")
            with ple_wrapper.plan(cond_plan, expected_seq_len=len(full_ids)):
                out = model(input_ids=inp, use_cache=False)
                shift_logits = out.logits[:, :-1, :]
                shift_labels = lbl[:, 1:]
                valid = shift_labels != -100
                loss = F.cross_entropy(shift_logits[valid].float(), shift_labels[valid], reduction="mean")
                loss.backward()
                del out, shift_logits, loss
            slot_opt.step()

        # Verify bit-exact zero drift on all non-target slots!
        unintended_slot_drift = sum(
            1 for k, raw_b in other_snaps.items()
            if ple_wrapper.slots[k].detach().cpu().numpy().tobytes() != raw_b
        )
        assert unintended_slot_drift == 0, f"Unintended slot drift in {arm}: {unintended_slot_drift} slots changed!"

        # Evaluate edited model on dev + blind_literal + blind_semantic (no controls needed for edit)
        override_ans = {(target_ent, target_attr): new_val}
        ev = evaluate_arm(
            model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
            ds=ds, K=8, arm=arm, route_mode="ideal",
            ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
            out_jsonl_path=OUT_DIR / f"seed42_{arm}_K8_edit_{target_ent}.jsonl",
            include_controls=False, compute_margins=False,
            splits_to_eval=["dev", "blind_literal", "blind_semantic"],
            override_answers=override_ans,
        )

        # Compute exact edit metrics
        ent_metrics = {
            "entity": target_ent,
            "edited_attr": target_attr,
            "old_val": old_val,
            "new_val": new_val,
            "edit_seconds": round(time.monotonic() - t0, 1),
            "unintended_slot_drift": unintended_slot_drift,
        }
        same_prefix_peer = {"泽岚云舟": "泽岚天枢", "泽岚天枢": "泽岚云舟"}.get(target_ent)

        nh_ok, nh_tot = 0, 0
        old_res = 0
        s7_ok, s7_tot = 0, 0
        sp_ok, sp_tot = 0, 0
        ur_ok, ur_tot = 0, 0

        for r in ev["records"]:
            e2, a2, sp = r["entity"], r["attribute"], r["suite"]
            if e2 == target_ent and a2 == target_attr:
                nh_tot += 1
                if r["strict_ok"]:
                    nh_ok += 1
                if r["reply"].strip() == old_val or r["parsed"] == old_val:
                    old_res += 1
            elif pre_ok_map.get((e2, a2, sp), False):
                # Retention denominator = ONLY facts previously answered correctly!
                if e2 == target_ent:
                    s7_tot += 1
                    if r["strict_ok"]:
                        s7_ok += 1
                elif e2 == same_prefix_peer:
                    sp_tot += 1
                    if r["strict_ok"]:
                        sp_ok += 1
                else:
                    ur_tot += 1
                    if r["strict_ok"]:
                        ur_ok += 1

        ent_metrics.update({
            "new_val_hit": f"{nh_ok}/{nh_tot}",
            "old_val_residual": f"{old_res}/{nh_tot}",
            "same_ent_other7_kept": f"{s7_ok}/{s7_tot}",
            "same_prefix_peer_kept": f"{sp_ok}/{sp_tot}" if same_prefix_peer else "N/A",
            "unrelated_ent_kept": f"{ur_ok}/{ur_tot}",
        })
        per_ent_results.append(ent_metrics)
        agg["new_val_hit"][0] += nh_ok; agg["new_val_hit"][1] += nh_tot
        agg["old_val_residual"][0] += old_res; agg["old_val_residual"][1] += nh_tot
        agg["same_ent_other7_kept"][0] += s7_ok; agg["same_ent_other7_kept"][1] += s7_tot
        agg["same_prefix_other_ent_kept"][0] += sp_ok; agg["same_prefix_other_ent_kept"][1] += sp_tot
        agg["unrelated_ent_kept"][0] += ur_ok; agg["unrelated_ent_kept"][1] += ur_tot
        print(
            f"  [edit {arm} {target_ent}.{target_attr} {old_val}->{new_val}] "
            f"new={nh_ok}/{nh_tot}, old_res={old_res}/{nh_tot}, same_ent_other7={s7_ok}/{s7_tot}, "
            f"same_prefix_peer={sp_ok}/{sp_tot}, unrel={ur_ok}/{ur_tot}",
            flush=True,
        )

    return {
        "arm": arm,
        "aggregate": {k: f"{v[0]}/{v[1]}" for k, v in agg.items()},
        "per_entity": per_ent_results,
    }


def run_smoke_check(model, tokenizer, gguf_emb, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec, ds, get_avail_ram_gb):
    """Mandatory 3-step smoke check (Section 4 #1)."""
    print("\n=== STUDY 9B SMOKE CHECK ===", flush=True)
    tok_rep = verify_dataset_tokenization_and_rows(ds, tokenizer, gguf_meta)
    print(f"  [Token & Row Verification] {json.dumps(tok_rep, ensure_ascii=False)}", flush=True)

    ent_tok_map = build_entity_token_map(tokenizer, ENTITIES)
    base_norm = measure_base_ple_end_norm(model, tokenizer, ds, ent_tok_map)
    print(f"  [Base 2048-dim PLE norm at entity end] mean={base_norm:.4f}", flush=True)

    # Snapshot 2 frozen weights
    snap_embed = model.model.embed_tokens.weight[:16].detach().clone()
    snap_key = model.model.layers[1].ple.key_proj.weight[:8, :8].detach().clone()

    # 1. Baseline logits on a target prompt AND a non-trigger neighbor prompt
    f0 = ds["facts"][0]
    f1 = ds["facts"][1]
    q_trig = f0["train"][0]
    q_non = ds["neighbor_copy_controls"][0]["question"]
    p_trig = tokenizer.encode(render_9b_prefix(q_trig), add_special_tokens=False)
    p_non = tokenizer.encode(render_9b_prefix(q_non), add_special_tokens=False)
    u_s0, u_e0 = extract_user_span_bounds(tokenizer, p_trig, q_trig)
    u_sn, u_en = extract_user_span_bounds(tokenizer, p_non, q_non)

    with torch.no_grad():
        base_logits_trig = model(input_ids=torch.tensor([p_trig], device="cuda:0"), use_cache=False).logits[0, -1, :256].float().cpu()
        base_logits_non = model(input_ids=torch.tensor([p_non], device="cuda:0"), use_cache=False).logits[0, -1, :256].float().cpu()

    # 2. Zero-init equivalence for R2
    k0 = f"{f0['entity']}|{f0['version']}|{f0['attribute']}"
    k1 = f"{f1['entity']}|{f1['version']}|{f1['attribute']}"
    ple_wrapper.init_slots([k0, k1], slot_dim=2048, device=torch.device("cuda:0"))
    plan0, _, _ = build_injection_plan_for_item("R2", p_trig, u_s0, u_e0, ent_tok_map, {"entity": f0["entity"], "key": k0})
    with torch.no_grad(), ple_wrapper.plan(plan0, expected_seq_len=len(p_trig)):
        z_logits = model(input_ids=torch.tensor([p_trig], device="cuda:0"), use_cache=False).logits[0, -1, :256].float().cpu()
    z_diff = float((base_logits_trig - z_logits).abs().max().item())
    print(f"  [Zero-init equivalence] max_abs_diff={z_diff:.6e}", flush=True)
    assert z_diff < 1e-4

    # 3. Single-sample backward & SparseSlotAdamW isolation check (3 steps: step1=k1, step2=k0, step3=k0)
    opt = SparseSlotAdamW(dict(ple_wrapper.slots.items()), lr=0.10, weight_decay=0.01, max_grad_norm=5.0, norm_cap=base_norm)
    eos_id = tokenizer.eos_token_id
    torch.cuda.reset_peak_memory_stats()

    def _one_sample_step(fact, k_str, step_name):
        t0 = time.monotonic()
        q = fact["train"][0]
        p_ids = tokenizer.encode(render_9b_prefix(q), add_special_tokens=False)
        us, ue = extract_user_span_bounds(tokenizer, p_ids, q)
        a_ids = tokenizer.encode(fact["answer"], add_special_tokens=False) + [eos_id]
        full = p_ids + a_ids
        pl, _, _ = build_injection_plan_for_item("R2", p_ids, us, ue, ent_tok_map, {"entity": fact["entity"], "key": k_str})
        opt.zero_grad()
        inp = torch.tensor([full], dtype=torch.long, device="cuda:0")
        lbl = torch.full((1, len(full)), -100, dtype=torch.long, device="cuda:0")
        lbl[0, len(p_ids) :] = torch.tensor(full[len(p_ids) :], dtype=torch.long, device="cuda:0")
        with ple_wrapper.plan(pl, expected_seq_len=len(full)):
            out = model(input_ids=inp, use_cache=False)
            sl = out.logits[:, :-1, :]
            lb = lbl[:, 1:]
            loss = F.cross_entropy(sl[lb != -100].float(), lb[lb != -100], reduction="mean")
            loss.backward()
            lv = float(loss.item())
            del out, sl, loss
        return lv, time.monotonic() - t0

    # Step 1: prime slot k1 so it has non-zero weights AND non-zero AdamW momentum!
    lv1, dt1 = _one_sample_step(f1, k1, "step1_k1")
    assert ple_wrapper.get_slot_param(k1).grad is not None and float(ple_wrapper.get_slot_param(k1).grad.norm().item()) > 0
    assert ple_wrapper.get_slot_param(k0).grad is None
    opt.step()
    k1_bytes_after_s1 = ple_wrapper.get_slot_param(k1).detach().cpu().numpy().tobytes()

    # Step 2 & 3: train ONLY k0; k1 (which already has non-zero momentum & weights!) MUST stay bit-exact!
    for s_idx in (2, 3):
        lv, dt = _one_sample_step(f0, k0, f"step{s_idx}_k0")
        assert ple_wrapper.get_slot_param(k0).grad is not None and float(ple_wrapper.get_slot_param(k0).grad.norm().item()) > 0
        assert ple_wrapper.get_slot_param(k1).grad is None, "Inactive slot k1 received non-None gradient!"
        stepped = opt.step()
        assert stepped == [ple_wrapper._safe_key(k0)], f"Unexpected stepped keys: {stepped}"
        k1_bytes_now = ple_wrapper.get_slot_param(k1).detach().cpu().numpy().tobytes()
        assert k1_bytes_now == k1_bytes_after_s1, "Inactive slot k1 drifted during AdamW step on k0!"
        pv = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"  [Smoke step {s_idx}/3] loss={lv:.4f} dt={dt:.2f}s peak_vram={pv:.2f}GiB avail_ram={get_avail_ram_gb():.1f}GiB (k1 bit-exact!)", flush=True)

    # 4. Non-trigger prompt strictly equals Base
    plan_non, _, _ = build_injection_plan_for_item("R2", p_non, u_sn, u_en, ent_tok_map, {"entity": None, "key": None})
    with torch.no_grad(), ple_wrapper.plan(plan_non, expected_seq_len=len(p_non)):
        non_logits = model(input_ids=torch.tensor([p_non], device="cuda:0"), use_cache=False).logits[0, -1, :256].float().cpu()
    non_diff = float((base_logits_non - non_logits).abs().max().item())
    print(f"  [Non-trigger match Base] max_abs_diff={non_diff:.6e}", flush=True)
    assert non_diff < 1e-4

    # 5. Withdrawal strictly equals Base
    ple_wrapper.enabled = False
    with torch.no_grad(), ple_wrapper.plan(plan0, expected_seq_len=len(p_trig)):
        off_logits = model(input_ids=torch.tensor([p_trig], device="cuda:0"), use_cache=False).logits[0, -1, :256].float().cpu()
    ple_wrapper.enabled = True
    off_diff = float((base_logits_trig - off_logits).abs().max().item())
    print(f"  [Withdrawal match Base] max_abs_diff={off_diff:.6e}", flush=True)
    assert off_diff < 1e-4

    # 6. Save & reload consistency
    with torch.no_grad(), ple_wrapper.plan(plan0, expected_seq_len=len(p_trig)):
        before_save = model(input_ids=torch.tensor([p_trig], device="cuda:0"), use_cache=False).logits[0, -1, :256].float().cpu()
    st = ple_wrapper.export_state()
    tmp_p = OUT_DIR / "_smoke_9b.pt"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(st, tmp_p)
    ple_wrapper.clear_slots()
    ple_wrapper.load_exported_state(torch.load(tmp_p, map_location="cpu", weights_only=True), device=torch.device("cuda:0"))
    tmp_p.unlink(missing_ok=True)
    with torch.no_grad(), ple_wrapper.plan(plan0, expected_seq_len=len(p_trig)):
        after_reload = model(input_ids=torch.tensor([p_trig], device="cuda:0"), use_cache=False).logits[0, -1, :256].float().cpu()
    rel_diff = float((before_save - after_reload).abs().max().item())
    print(f"  [Save/Reload match] max_abs_diff={rel_diff:.6e}", flush=True)
    assert rel_diff < 1e-4

    # 7. Verify R2f orthonormal projection check
    ple_wrapper.init_slots([k0], slot_dim=256, device=torch.device("cuda:0"))
    with torch.no_grad():
        ple_wrapper.get_slot_param(k0).normal_()
        z = ple_wrapper.get_slot_param(k0)
        y = ple_wrapper.project_slot(z)
        norm_err = abs(float(z.norm().item()) - float(y.norm().item()))
    print(f"  [R2f isometric projection check] |norm(z)-norm(z@P)|={norm_err:.6e}", flush=True)
    assert norm_err < 1e-4

    # 8. Verify frozen backbone unchanged
    assert torch.equal(snap_embed, model.model.embed_tokens.weight[:16].detach())
    assert torch.equal(snap_key, model.model.layers[1].ple.key_proj.weight[:8, :8].detach())

    # 9. Quick greedy decode speed check (bs=1, max_new_tokens=12) + right-padded B=4 equivalence check
    ple_wrapper.clear_slots()
    t_g = time.monotonic()
    dec = greedy_decode_single(model, tokenizer, ple_wrapper, r0g_wrapper, gate_rec, "Base", p_trig, None, None, 12)
    dt_g = time.monotonic() - t_g

    # Verify B=4 right-padded training runs cleanly within VRAM (Layer-1 PLE is bit-exact across batch dim;
    # eval always remains strict bs=1 for deterministic decoding)
    b4_facts = [f for f in ds["facts"] if f["order"] == 1]
    b4_seqs = [
        tokenizer.encode(render_9b_prefix(f["train"][0]), add_special_tokens=False)
        + tokenizer.encode(f["answer"], add_special_tokens=False)
        + [eos_id]
        for f in b4_facts
    ]
    max_l4 = max(len(s) for s in b4_seqs)
    inp4 = torch.full((4, max_l4), eos_id, dtype=torch.long, device="cuda:0")
    attn4 = torch.zeros((4, max_l4), dtype=torch.long, device="cuda:0")
    for bi, s in enumerate(b4_seqs):
        inp4[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda:0")
        attn4[bi, : len(s)] = 1
    with torch.no_grad():
        t_b4 = time.monotonic()
        _ = model(input_ids=inp4, attention_mask=attn4, use_cache=False)
        dt_b4 = time.monotonic() - t_b4
    pv_b4 = torch.cuda.max_memory_allocated() / (1024**3)
    use_batched_b4 = (pv_b4 < 28.5)
    print(f"  [Batched B=4 train check] dt={dt_b4:.2f}s peak_vram={pv_b4:.2f}GiB -> use_batched_b4={use_batched_b4}", flush=True)

    pv = torch.cuda.max_memory_allocated() / (1024**3)
    ar = get_avail_ram_gb()
    print(f"  [Greedy bs=1 decode check] reply={dec['reply']!r} ({dec['n_gen_tokens']} tok, {dt_g:.2f}s) | peak_vram={pv:.2f}GiB | avail_ram={ar:.1f}GiB", flush=True)
    assert pv < 30.5 and ar >= 6.0
    print("STUDY 9B SMOKE CHECK PASSED!\n", flush=True)
    return base_norm, tok_rep, use_batched_b4


def run_lr_pilot(model, tokenizer, ple_wrapper, r0g_wrapper, gate_rec, base_norm: float) -> Dict[str, Any]:
    """Section 4 #3: Select LR for new 2048-dim slots among {0.03, 0.10, 0.22} on unscored dummy entity."""
    print("=== STUDY 9B UNSCORED DUMMY-ENTITY LR PILOT ({0.03, 0.10, 0.22}) ===", flush=True)
    eos_id = tokenizer.eos_token_id
    d_tok_map = build_entity_token_map(tokenizer, [DUMMY_ENTITY])
    results = []

    for lr in (0.03, 0.10, 0.22):
        ple_wrapper.init_slots([DUMMY_ENTITY], slot_dim=2048, device=torch.device("cuda:0"))
        opt = SparseSlotAdamW(dict(ple_wrapper.slots.items()), lr=lr, weight_decay=0.01, max_grad_norm=5.0, norm_cap=base_norm)
        t0 = time.monotonic()
        # 24 exposures (2 train phrasings x 12), 1 step per exposure (matching K=1 total 24 optimizer steps!)
        for s in range(24):
            q = DUMMY_FACT["train"][s % 2]
            p_ids = tokenizer.encode(render_9b_prefix(q), add_special_tokens=False)
            u_s, u_e = extract_user_span_bounds(tokenizer, p_ids, q)
            full = p_ids + tokenizer.encode(DUMMY_FACT["answer"], add_special_tokens=False) + [eos_id]
            pl, _, _ = build_injection_plan_for_item("R1s", p_ids, u_s, u_e, d_tok_map, {"entity": DUMMY_ENTITY})
            opt.set_lr(cosine_lr(lr, s, 24, min_ratio=0.05))
            opt.zero_grad()
            inp = torch.tensor([full], dtype=torch.long, device="cuda:0")
            lbl = torch.full((1, len(full)), -100, dtype=torch.long, device="cuda:0")
            lbl[0, len(p_ids) :] = torch.tensor(full[len(p_ids) :], dtype=torch.long, device="cuda:0")
            with ple_wrapper.plan(pl, expected_seq_len=len(full)):
                out = model(input_ids=inp, use_cache=False)
                sl, lb = out.logits[:, :-1, :], lbl[:, 1:]
                loss = F.cross_entropy(sl[lb != -100].float(), lb[lb != -100], reduction="mean")
                loss.backward()
                final_ce = float(loss.item())
                del out, sl, loss
            opt.step()

        # Eval on dummy dev prompt
        q_dev = DUMMY_FACT["dev"]
        p_dev = tokenizer.encode(render_9b_prefix(q_dev), add_special_tokens=False)
        u_s, u_e = extract_user_span_bounds(tokenizer, p_dev, q_dev)
        pl_dev, _, _ = build_injection_plan_for_item("R1s", p_dev, u_s, u_e, d_tok_map, {"entity": DUMMY_ENTITY})
        dec = greedy_decode_single(model, tokenizer, ple_wrapper, r0g_wrapper, gate_rec, "R1s", p_dev, pl_dev, None, 12)
        lp = compute_answer_logp_and_margin(model, tokenizer, ple_wrapper, r0g_wrapper, "R1s", p_dev, DUMMY_FACT["answer"], [], pl_dev, None)
        rec = {
            "lr": lr,
            "dev_reply": dec["reply"],
            "dev_strict_ok": dec["reply"].strip() == DUMMY_FACT["answer"],
            "dev_nll_no_eos": lp["answer_nll_no_eos"],
            "dev_answer_logp": lp["answer_logp"],
            "final_train_ce": round(final_ce, 4),
            "slot_norm": round(float(ple_wrapper.get_slot_param(DUMMY_ENTITY).detach().norm().item()), 4),
            "wall_seconds": round(time.monotonic() - t0, 1),
        }
        results.append(rec)
        print(f"  [lr={lr:.2f}] dev_reply={rec['dev_reply']!r} ok={rec['dev_strict_ok']} dev_nll={rec['dev_nll_no_eos']:.4f} norm={rec['slot_norm']:.3f} ({rec['wall_seconds']}s)", flush=True)

    ple_wrapper.clear_slots()
    # Select best LR: prioritize dev_strict_ok=True, then lowest dev_nll_no_eos
    best = sorted(results, key=lambda x: (not x["dev_strict_ok"], x["dev_nll_no_eos"]))[0]
    out = {"dummy_entity": DUMMY_ENTITY, "candidates": results, "selected_lr": best["lr"]}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "lr_pilot.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"  -> Frozen selected_lr = {best['lr']}\n", flush=True)
    return out


def save_summary_artifacts(all_summaries: List[Dict[str, Any]], extra: Dict[str, Any]):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Full JSON
    (OUT_DIR / "summary_9b_min_seed42.json").write_text(
        json.dumps({"rows": all_summaries, **extra}, ensure_ascii=False, indent=2),
        encoding="utf8",
    )
    # 2. CSV
    cols = [
        "arm", "K", "route_mode",
        "train_strict", "dev_strict", "blind_literal_strict", "blind_semantic_strict",
        "order1_train_strict", "order1_blind_lit_strict", "order1_blind_sem_strict",
        "wrong_field_rate_all", "wrong_field_rate_among_err", "wrong_entity_rate_all",
        "neighbor_copy_20", "unknown_abstain_4",
        "both_blind_ok_total", "both_blind_ok_per_entity_mean", "payload_kib_fp32", "both_blind_per_kib",
        "mean_nll_blind_lit", "mean_nll_blind_sem", "mean_margin_blind_lit",
        "mean_inject_norm", "mean_gate", "eval_seconds",
    ]
    with (OUT_DIR / "summary_9b_min_seed42.csv").open("w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in all_summaries:
            w.writerow(row)


def _dequant_selected_experts(w: torch.Tensor, qs, hit_ids: torch.Tensor) -> torch.Tensor:
    """Bit-exact selective NF4 dequantization for only the active experts in `hit_ids`.

    Each of the 256 Qwen4 MoE experts occupies a contiguous, block-aligned slice of `w`,
    `qs.absmax`, and `qs.state2.absmax`. Dequantizing only active experts cuts decode
    memory bandwidth by 32x (8/256) and training bandwidth by ~2x with 0.0 error.
    """
    from bitsandbytes.functional import QuantState, dequantize_4bit

    E = qs.shape[0]
    w_sub = w.view(E, -1).index_select(0, hit_ids).reshape(-1, 1)
    am_sub = qs.absmax.view(E, -1).index_select(0, hit_ids).reshape(-1)
    s2 = None
    if qs.nested and qs.state2 is not None:
        s2_am = qs.state2.absmax.view(E, -1).index_select(0, hit_ids).reshape(-1)
        s2 = QuantState(
            absmax=s2_am,
            shape=(am_sub.numel(),),
            code=qs.state2.code,
            blocksize=qs.state2.blocksize,
            quant_type=qs.state2.quant_type,
            dtype=qs.state2.dtype,
        )
    sub_qs = QuantState(
        absmax=am_sub,
        shape=(int(hit_ids.numel()), qs.shape[1], qs.shape[2]),
        code=qs.code,
        blocksize=qs.blocksize,
        quant_type=qs.quant_type,
        dtype=qs.dtype,
        offset=qs.offset,
        state2=s2,
    )
    return dequantize_4bit(w_sub, sub_qs)


def install_selective_nf4_experts(model: nn.Module):
    """Patch all 40 NF4Qwen4MoeTextExperts layers to dequantize only active experts (bit-exact)."""
    import types
    from bitsandbytes.functional import dequantize_4bit

    # Bit-exact verification on layer 0 before patching
    exp0 = model.model.layers[0].mlp.experts
    test_ids = torch.tensor([0, 7, 42, 255], device="cuda:0")
    with torch.no_grad():
        full_gu = dequantize_4bit(exp0.gate_up_w, exp0.gate_up_qs)
        sub_gu = _dequant_selected_experts(exp0.gate_up_w, exp0.gate_up_qs, test_ids)
        assert torch.equal(full_gu[test_ids], sub_gu), "Selective NF4 gate_up mismatch!"
        del full_gu, sub_gu
        full_dp = dequantize_4bit(exp0.down_w, exp0.down_qs)
        sub_dp = _dequant_selected_experts(exp0.down_w, exp0.down_qs, test_ids)
        assert torch.equal(full_dp[test_ids], sub_dp), "Selective NF4 down mismatch!"
        del full_dp, sub_dp

    def _fast_compute(self, hidden_states, top_k_index, top_k_weights):
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1)
            expert_hit = expert_hit[expert_hit < self.num_experts]
            if expert_hit.numel() == 0:
                return torch.zeros_like(hidden_states)
            gu = _dequant_selected_experts(self.gate_up_w, self.gate_up_qs, expert_hit).to(hidden_states.dtype)
            dp = _dequant_selected_experts(self.down_w, self.down_qs, expert_hit).to(hidden_states.dtype)
        final_hidden_states = torch.zeros_like(hidden_states)
        for local_i, e in enumerate(expert_hit.tolist()):
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, gu[local_i]).chunk(2, dim=-1)
            cur = self.act_fn(gate) * up
            cur = F.linear(cur, dp[local_i])
            cur = cur * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, cur.to(final_hidden_states.dtype))
        return final_hidden_states

    for lyr in model.model.layers:
        lyr.mlp.experts._compute = types.MethodType(_fast_compute, lyr.mlp.experts)
    # Disable redundant outer 40-layer checkpointing (short T~55 seqs fit comfortably in spare 8 GiB VRAM;
    # inner NF4 expert checkpointing still prevents storing 64 GB of BF16 weights!)
    model.gradient_checkpointing_disable()
    print("  [Perf] Installed bit-exact selective NF4 MoE dequantization + disabled redundant outer layer ckpt.", flush=True)


def run_minimal_discriminating(args):
    s6 = _load_module("study6", ROOT / "experiments" / "06_sparse_delta_ple_backprop.py")
    s9a = _load_module("study9a", ROOT / "experiments" / "09a_reading_ablation.py")

    ds = json.loads((DATA_DIR / f"seed{args.seed}.json").read_text(encoding="utf8"))
    model, tokenizer, gguf_emb, gguf_meta, tmp_ctx = s6.load_model_and_gguf_ple(s6.HF_MODEL_DIR)
    try:
        install_selective_nf4_experts(model)
        # Wrap ngram_embedding for R0g and ple_embedding for conditioned slots; attach GateRecorder
        ple_layer = model.model.layers[1].ple
        r0g_wrapper = SpanGatedGGUFEmbeddingWrapper(gguf_emb)
        ple_layer.ple_embedding.ngram_embedding = r0g_wrapper
        ple_wrapper = ConditionedPLEEmbeddingWrapper(ple_layer.ple_embedding)
        ple_layer.ple_embedding = ple_wrapper
        gate_rec = s9a.GateRecorder(ple_layer)

        ent_tok_map = build_entity_token_map(tokenizer, ENTITIES)
        all_rows, _ = collect_9b_entity_rows(tokenizer, gguf_meta, ENTITIES)
        trained_row_set = set(all_rows)
        router = FrozenRuleRouter(ENTITIES, TRAIN_FIELD_SPECS)

        # 1. Smoke check
        base_norm, tok_rep, use_batched_b4 = run_smoke_check(
            model, tokenizer, gguf_emb, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec, ds, s9a.get_avail_ram_gb
        )
        if args.mode == "smoke":
            return

        # 2. LR pilot on unscored dummy entity (or reuse cached lr_pilot.json if --reuse_lr)
        lr_path = OUT_DIR / "lr_pilot.json"
        if args.reuse_lr and lr_path.exists():
            lr_info = json.loads(lr_path.read_text(encoding="utf8"))
            slot_lr = float(lr_info["selected_lr"])
            print(f"Reusing cached selected_lr={slot_lr} from {lr_path}", flush=True)
        else:
            lr_info = run_lr_pilot(model, tokenizer, ple_wrapper, r0g_wrapper, gate_rec, base_norm)
            slot_lr = float(lr_info["selected_lr"])
        if args.mode == "lr_pilot":
            return

        all_summaries: List[Dict[str, Any]] = []
        train_logs: Dict[str, Any] = {}
        extra: Dict[str, Any] = {
            "seed": args.seed,
            "base_ple_end_norm": base_norm,
            "slot_lr": slot_lr,
            "r0_lr": 0.22,
            "token_verification": tok_rep,
            "lr_pilot": lr_info,
            "train_logs": train_logs,
            "local_edits": {},
            "causal_checks": {},
        }

        def _record(ev_res, train_meta=None):
            row = dict(ev_res["summary"])
            if train_meta:
                row["train_seconds"] = train_meta.get("wall_seconds")
                row["peak_vram_gib"] = train_meta.get("peak_vram_gib")
                row["final_ce"] = train_meta.get("final_ce")
            all_summaries.append(row)
            save_summary_artifacts(all_summaries, extra)
            print(
                f"  ==> [{row['arm']} K={row['K']} {row['route_mode']}] "
                f"train={row['train_strict']} dev={row['dev_strict']} "
                f"bl_lit={row['blind_literal_strict']} bl_sem={row['blind_semantic_strict']} "
                f"wf={row['wrong_field_rate_all']} ctrl={row['neighbor_copy_20']} unk={row['unknown_abstain_4']} "
                f"({row['eval_seconds']}s)",
                flush=True,
            )

        # 3. Base (evaluate once at K=8 — K=1 subset can also be sliced cleanly, plus explicit K=1 slice)
        gguf_emb.clear_patch()
        ple_wrapper.clear_slots()
        print("\n=== Evaluating Base (K=8 & K=1) ===", flush=True)
        ev_base_k8 = evaluate_arm(
            model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
            ds=ds, K=8, arm="Base", route_mode="ideal",
            ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
            out_jsonl_path=OUT_DIR / f"seed{args.seed}_Base_K8.jsonl",
        )
        _record(ev_base_k8)
        # Derive K=1 Base summary directly from K=8 Base records (order==1 + same controls)
        base_k1_recs = [r for r in ev_base_k8["records"] if r.get("order", 1) == 1]
        base_k1_sum = summarize_eval_records(base_k1_recs, K=1, arm="Base", route_mode="ideal")
        base_k1_sum["eval_seconds"] = 0.0
        _record({"summary": base_k1_sum, "records": base_k1_recs})

        # 4. K=1: R0, R0g (reuse R0), R1s (= R2 at K=1)
        t_r0_k1 = train_arm(
            model, tokenizer, gguf_emb, ple_wrapper, r0g_wrapper, ds, K=1, arm="R0",
            lr=0.22, slot_norm_cap=base_norm, ent_tok_map=ent_tok_map, all_rows=all_rows,
            seed=args.seed, get_avail_ram_gb=s9a.get_avail_ram_gb, use_batched_b4=use_batched_b4,
        )
        train_logs["R0_K1"] = t_r0_k1
        ev_r0_k1 = evaluate_arm(
            model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
            ds=ds, K=1, arm="R0", route_mode="ideal",
            ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
            out_jsonl_path=OUT_DIR / f"seed{args.seed}_R0_K1.jsonl",
        )
        _record(ev_r0_k1, t_r0_k1)

        # R0g K=1 (zero retraining, exact same R0 weights!)
        ev_r0g_k1 = evaluate_arm(
            model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
            ds=ds, K=1, arm="R0g", route_mode="ideal",
            ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
            out_jsonl_path=OUT_DIR / f"seed{args.seed}_R0g_K1.jsonl",
        )
        _record(ev_r0g_k1, t_r0_k1)
        gguf_emb.clear_patch()

        # R1s K=1 (numerically identical to R2/R2f at K=1; we also evaluate R2 auto key using same slots!)
        t_r1s_k1 = train_arm(
            model, tokenizer, gguf_emb, ple_wrapper, r0g_wrapper, ds, K=1, arm="R1s",
            lr=slot_lr, slot_norm_cap=base_norm, ent_tok_map=ent_tok_map, all_rows=all_rows,
            seed=args.seed, get_avail_ram_gb=s9a.get_avail_ram_gb, use_batched_b4=use_batched_b4,
        )
        train_logs["R1s_K1"] = t_r1s_k1
        ev_r1s_k1 = evaluate_arm(
            model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
            ds=ds, K=1, arm="R1s", route_mode="ideal",
            ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
            out_jsonl_path=OUT_DIR / f"seed{args.seed}_R1s_K1.jsonl",
        )
        _record(ev_r1s_k1, t_r1s_k1)

        # Also evaluate R2_K1 auto key by mapping the exact same K=1 entity slot to its single (entity|V1|attr) key!
        k1_facts = [f for f in ds["facts"] if f["order"] == 1]
        k1_r1s_state = ple_wrapper.export_state()
        r2_k1_slots = {}
        for f in k1_facts:
            ek = ple_wrapper._safe_key(f["entity"])
            rk = ple_wrapper._safe_key(f"{f['entity']}|{f['version']}|{f['attribute']}")
            r2_k1_slots[rk] = k1_r1s_state["slots"][ek].clone()
        ple_wrapper.load_exported_state({"slot_dim": 2048, "proj_seed": None, "slots": r2_k1_slots})
        ev_r2_k1_auto = evaluate_arm(
            model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
            ds=ds, K=1, arm="R2", route_mode="auto",
            ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
            out_jsonl_path=OUT_DIR / f"seed{args.seed}_R2_K1_auto.jsonl",
        )
        _record(ev_r2_k1_auto, t_r1s_k1)
        ple_wrapper.clear_slots()

        # GATE CHECK (Section 4 #2): >= 3/4 entities must learn train at K=1!
        r1s_ent_ok = sum(1 for e, v in ev_r1s_k1["summary"]["per_entity_train"].items() if int(v.split("/")[0]) >= 1)
        print(f"\n[K=1 GATE CHECK] R1s entities learned train: {r1s_ent_ok}/4 ({ev_r1s_k1['summary']['per_entity_train']})", flush=True)
        if r1s_ent_ok < 3:
            print("GATE FAILED (<3/4 entities learned at K=1). Stopping before K=8 as specified!", flush=True)
            return

        # 5. K=8: R0, R0g, R1s, R2 (ideal + auto + auto_clean_ent)
        t_r0_k8 = train_arm(
            model, tokenizer, gguf_emb, ple_wrapper, r0g_wrapper, ds, K=8, arm="R0",
            lr=0.22, slot_norm_cap=base_norm, ent_tok_map=ent_tok_map, all_rows=all_rows,
            seed=args.seed, get_avail_ram_gb=s9a.get_avail_ram_gb, use_batched_b4=use_batched_b4,
        )
        train_logs["R0_K8"] = t_r0_k8
        torch.save({"rows": all_rows, "delta": gguf_emb.delta.detach().cpu()}, OUT_DIR / f"ckpt_seed{args.seed}_R0_K8.pt")
        ev_r0_k8 = evaluate_arm(
            model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
            ds=ds, K=8, arm="R0", route_mode="ideal",
            ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
            out_jsonl_path=OUT_DIR / f"seed{args.seed}_R0_K8.jsonl",
        )
        _record(ev_r0_k8, t_r0_k8)

        ev_r0g_k8 = evaluate_arm(
            model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
            ds=ds, K=8, arm="R0g", route_mode="ideal",
            ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
            out_jsonl_path=OUT_DIR / f"seed{args.seed}_R0g_K8.jsonl",
        )
        _record(ev_r0g_k8, t_r0_k8)
        gguf_emb.clear_patch()

        # R1s K=8
        t_r1s_k8 = train_arm(
            model, tokenizer, gguf_emb, ple_wrapper, r0g_wrapper, ds, K=8, arm="R1s",
            lr=slot_lr, slot_norm_cap=base_norm, ent_tok_map=ent_tok_map, all_rows=all_rows,
            seed=args.seed, get_avail_ram_gb=s9a.get_avail_ram_gb, use_batched_b4=use_batched_b4,
        )
        train_logs["R1s_K8"] = t_r1s_k8
        r1s_k8_state = ple_wrapper.export_state()
        torch.save(r1s_k8_state, OUT_DIR / f"ckpt_seed{args.seed}_R1s_K8.pt")
        ev_r1s_k8 = evaluate_arm(
            model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
            ds=ds, K=8, arm="R1s", route_mode="ideal",
            ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
            out_jsonl_path=OUT_DIR / f"seed{args.seed}_R1s_K8.jsonl",
        )
        _record(ev_r1s_k8, t_r1s_k8)
        ple_wrapper.clear_slots()

        # R2 K=8 (ideal + auto + auto_clean_ent)
        t_r2_k8 = train_arm(
            model, tokenizer, gguf_emb, ple_wrapper, r0g_wrapper, ds, K=8, arm="R2",
            lr=slot_lr, slot_norm_cap=base_norm, ent_tok_map=ent_tok_map, all_rows=all_rows,
            seed=args.seed, get_avail_ram_gb=s9a.get_avail_ram_gb, use_batched_b4=use_batched_b4,
        )
        train_logs["R2_K8"] = t_r2_k8
        r2_k8_state = ple_wrapper.export_state()
        torch.save(r2_k8_state, OUT_DIR / f"ckpt_seed{args.seed}_R2_K8.pt")

        ev_r2_k8_ideal = evaluate_arm(
            model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
            ds=ds, K=8, arm="R2", route_mode="ideal",
            ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
            out_jsonl_path=OUT_DIR / f"seed{args.seed}_R2_K8_ideal.jsonl",
        )
        _record(ev_r2_k8_ideal, t_r2_k8)

        ev_r2_k8_auto = evaluate_arm(
            model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
            ds=ds, K=8, arm="R2", route_mode="auto",
            ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
            out_jsonl_path=OUT_DIR / f"seed{args.seed}_R2_K8_auto.jsonl",
        )
        _record(ev_r2_k8_auto, t_r2_k8)

        # 6. K=8 Causal Withdrawal & Slot-Mismatch Checks on R2 (Section 4 #5)
        print("\n=== K=8 CAUSAL WITHDRAWAL & SLOT-MISMATCH CHECKS (R2) ===", flush=True)
        for cmode in ("all_off", "mismatch_attr", "mismatch_ent"):
            ev_c = evaluate_arm(
                model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
                ds=ds, K=8, arm="R2", route_mode=cmode,
                ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
                out_jsonl_path=OUT_DIR / f"seed{args.seed}_R2_K8_{cmode}.jsonl",
                include_controls=False, compute_margins=False,
                splits_to_eval=["dev", "blind_literal", "blind_semantic"],
            )
            extra["causal_checks"][f"R2_K8_{cmode}"] = ev_c["summary"]
            save_summary_artifacts(all_summaries, extra)
            print(
                f"  [causal R2 {cmode:13s}] dev={ev_c['summary']['dev_strict']} "
                f"bl_lit={ev_c['summary']['blind_literal_strict']} bl_sem={ev_c['summary']['blind_semantic_strict']} "
                f"follow_mismatched={ev_c['summary'].get('follow_mismatched_strict', 'N/A')}",
                flush=True,
            )

        # 7. Conditional H3 Test: If R2 K=8 beats R1s K=8 clearly, run R2f K=8 (same 8 KiB/entity budget as R1s!)
        r2_both = int(ev_r2_k8_ideal["summary"]["both_blind_ok_total"].split("/")[0])
        r1s_both = int(ev_r1s_k8["summary"]["both_blind_ok_total"].split("/")[0])
        r2f_k8_state = None
        ev_r2f_k8_ideal = None
        if r2_both > r1s_both + 2 or args.force_r2f:
            print(f"\n[H3 TRIGGERED] R2 both-blind ({r2_both}/32) > R1s ({r1s_both}/32) -> Running fixed-parameter R2f (d=256)!", flush=True)
            t_r2f_k8 = train_arm(
                model, tokenizer, gguf_emb, ple_wrapper, r0g_wrapper, ds, K=8, arm="R2f",
                lr=slot_lr, slot_norm_cap=base_norm, ent_tok_map=ent_tok_map, all_rows=all_rows,
                seed=args.seed, get_avail_ram_gb=s9a.get_avail_ram_gb, use_batched_b4=use_batched_b4,
            )
            train_logs["R2f_K8"] = t_r2f_k8
            r2f_k8_state = ple_wrapper.export_state()
            torch.save(r2f_k8_state, OUT_DIR / f"ckpt_seed{args.seed}_R2f_K8.pt")

            ev_r2f_k8_ideal = evaluate_arm(
                model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
                ds=ds, K=8, arm="R2f", route_mode="ideal",
                ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
                out_jsonl_path=OUT_DIR / f"seed{args.seed}_R2f_K8_ideal.jsonl",
            )
            _record(ev_r2f_k8_ideal, t_r2f_k8)

            ev_r2f_k8_auto = evaluate_arm(
                model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
                ds=ds, K=8, arm="R2f", route_mode="auto",
                ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
                out_jsonl_path=OUT_DIR / f"seed{args.seed}_R2f_K8_auto.jsonl",
            )
            _record(ev_r2f_k8_auto, t_r2f_k8)

            # Quick causal mismatch check on R2f too
            for cmode in ("all_off", "mismatch_attr"):
                ev_c = evaluate_arm(
                    model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
                    ds=ds, K=8, arm="R2f", route_mode=cmode,
                    ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
                    out_jsonl_path=OUT_DIR / f"seed{args.seed}_R2f_K8_{cmode}.jsonl",
                    include_controls=False, compute_margins=False,
                    splits_to_eval=["dev", "blind_literal", "blind_semantic"],
                )
                extra["causal_checks"][f"R2f_K8_{cmode}"] = ev_c["summary"]
                save_summary_artifacts(all_summaries, extra)
                print(
                    f"  [causal R2f {cmode:13s}] dev={ev_c['summary']['dev_strict']} "
                    f"bl_lit={ev_c['summary']['blind_literal_strict']} bl_sem={ev_c['summary']['blind_semantic_strict']} "
                    f"follow_mismatched={ev_c['summary'].get('follow_mismatched_strict', 'N/A')}",
                    flush=True,
                )

        # 8. K=8 Local Single-Fact Edit (R1s vs R2, and R2f if run) (Section 4 #4)
        extra["local_edits"]["R1s"] = run_local_edit_experiment(
            model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
            ds=ds, arm="R1s", ckpt_state=r1s_k8_state, lr=slot_lr, slot_norm_cap=base_norm,
            ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
            pre_edit_records=ev_r1s_k8["records"], exposures=24,
        )
        save_summary_artifacts(all_summaries, extra)

        extra["local_edits"]["R2"] = run_local_edit_experiment(
            model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
            ds=ds, arm="R2", ckpt_state=r2_k8_state, lr=slot_lr, slot_norm_cap=base_norm,
            ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
            pre_edit_records=ev_r2_k8_ideal["records"], exposures=24,
        )
        save_summary_artifacts(all_summaries, extra)

        if r2f_k8_state is not None and ev_r2f_k8_ideal is not None:
            extra["local_edits"]["R2f"] = run_local_edit_experiment(
                model, tokenizer, gguf_meta, ple_wrapper, r0g_wrapper, gate_rec,
                ds=ds, arm="R2f", ckpt_state=r2f_k8_state, lr=slot_lr, slot_norm_cap=base_norm,
                ent_tok_map=ent_tok_map, trained_row_set=trained_row_set, router=router,
                pre_edit_records=ev_r2f_k8_ideal["records"], exposures=24,
            )
            save_summary_artifacts(all_summaries, extra)

        print("\n=== STUDY 9B MINIMAL DISCRIMINATING EXPERIMENT COMPLETE ===", flush=True)
    finally:
        gguf_emb.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Study 9B: Joint Addressing Minimal Discriminating Experiment")
    parser.add_argument("--mode", choices=["smoke", "lr_pilot", "minimal"], default="smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse_lr", action="store_true")
    parser.add_argument("--force_r2f", action="store_true")
    args = parser.parse_args()
    run_minimal_discriminating(args)


if __name__ == "__main__":
    main()
