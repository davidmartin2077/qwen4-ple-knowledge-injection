"""Unified sparse-row-delta model adapters for Study 10 (`raskoll`, `ember1`, `gemma4`).

Every adapter obeys `docs/10_cross_arch_06_09b.md` Section 2:
  - Freezes 100% of backbone, reading heads, gates, norms, and original lookup tables.
  - Only adds differentiable FP32 sparse row deltas on selected target row keys (`R0`).
  - Never creates full-table optimizer states.
  - Supports exact unload, save/reload, in-place isolated static copy verification,
    and per-row norm regularization + [min_mult, max_mult] norm shell projection.
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = Path("F:/LLM-Models/study10_hf")
RASKOLL_DIR = MODEL_ROOT / "raskoll_qwen3_0.6b_engram"
EMBER1_DIR = MODEL_ROOT / "ember1"
GEMMA4_DIR = MODEL_ROOT / "gemma4_e2b_it"


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_avail_ram_gb() -> float:
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return round(st.ullAvailPhys / (1024**3), 2)


def get_peak_vram_gib() -> float:
    return round(torch.cuda.max_memory_allocated() / (1024**3), 3)


def sha256_file_head(path: Path, nbytes: int = 1_048_576) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(nbytes))
    return h.hexdigest()[:16]


class SparseDeltaEmbeddingWrapper(nn.Module):
    """Wraps a frozen nn.Embedding (optionally with Gemma-style scalar `embed_scale`).

    Computes:
      out = (orig_weight[indices] + sparse_delta[indices]) * embed_scale
    so `sparse_delta` lives strictly in the raw unscaled weight space and is bit-exact
    to temporarily writing `orig_weight[row] += delta`!
    """

    def __init__(self, orig_emb: nn.Embedding, table_name: str, embed_scale: Optional[float] = None):
        super().__init__()
        self.orig = orig_emb
        self.table_name = table_name
        for p in self.orig.parameters():
            p.requires_grad_(False)
        if embed_scale is not None:
            self.embed_scale = float(embed_scale)
        elif hasattr(orig_emb, "embed_scale"):
            sc = orig_emb.embed_scale
            self.embed_scale = float(sc.item() if torch.is_tensor(sc) else sc)
        else:
            self.embed_scale = 1.0

        self.target_rows: List[int] = []
        self.row_to_slot: Dict[int, int] = {}
        self.delta: Optional[nn.Parameter] = None
        self.orig_fp32: Optional[torch.Tensor] = None
        self.native_norms: Optional[torch.Tensor] = None
        self.enabled: bool = True
        self._lookup_idx_map_cpu: Optional[torch.Tensor] = None  # sparse lookup helper

    @property
    def weight(self):
        return self.orig.weight

    @property
    def row_dim(self) -> int:
        return int(self.orig.weight.shape[1])

    def clear_patch(self):
        self.target_rows = []
        self.row_to_slot = {}
        self.delta = None
        self.orig_fp32 = None
        self.native_norms = None

    def set_trainable_rows(self, row_ids: Sequence[int], init_deltas: Optional[torch.Tensor] = None) -> Optional[nn.Parameter]:
        uniq = sorted(set(int(r) for r in row_ids))
        if not uniq:
            self.clear_patch()
            return None
        dev = self.orig.weight.device
        self.target_rows = uniq
        self.row_to_slot = {r: i for i, r in enumerate(uniq)}
        idx_t = torch.tensor(uniq, dtype=torch.long, device=dev)
        with torch.no_grad():
            self.orig_fp32 = self.orig.weight.index_select(0, idx_t).detach().float().clone()
            self.native_norms = torch.linalg.norm(self.orig_fp32, dim=-1, keepdim=True).clamp_min(1e-4)
        if init_deltas is not None:
            d_init = init_deltas.detach().to(device=dev, dtype=torch.float32).clone()
            assert d_init.shape == self.orig_fp32.shape
        else:
            d_init = torch.zeros_like(self.orig_fp32)
        self.delta = nn.Parameter(d_init, requires_grad=True)
        return self.delta

    @torch.no_grad()
    def project_norm_shell(self, min_mult: float, max_mult: float):
        if self.delta is None or self.orig_fp32 is None or self.native_norms is None:
            return
        x = self.orig_fp32 + self.delta
        nrm = torch.linalg.norm(x, dim=-1, keepdim=True)
        clamped = torch.clamp(nrm, min_mult * self.native_norms, max_mult * self.native_norms)
        self.delta.copy_(x * (clamped / nrm.clamp_min(1e-6)) - self.orig_fp32)

    def norm_reg_loss(self) -> torch.Tensor:
        if self.delta is None or self.orig_fp32 is None or self.native_norms is None:
            return torch.tensor(0.0, device=self.orig.weight.device)
        x = self.orig_fp32 + self.delta
        nrm = torch.linalg.norm(x, dim=-1, keepdim=True)
        return ((nrm - self.native_norms) / self.native_norms).pow(2).mean()

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        # Lookup frozen raw weights directly via F.embedding so we control exact scaling
        dev = self.orig.weight.device
        idx_on_dev = indices.to(dev)
        base = F.embedding(idx_on_dev, self.orig.weight)

        if self.enabled and self.delta is not None and self.row_to_slot:
            # Map active indices -> slot index in 0..R-1, else R (zero row)
            flat_cpu = idx_on_dev.detach().cpu().reshape(-1).tolist()
            R = len(self.target_rows)
            slots = [self.row_to_slot.get(r, R) for r in flat_cpu]
            if any(s < R for s in slots):
                slot_t = torch.tensor(slots, dtype=torch.long, device=dev).view(idx_on_dev.shape)
                zero_row = torch.zeros((1, self.row_dim), dtype=torch.float32, device=dev)
                d_table = torch.cat([self.delta, zero_row], dim=0)
                base_f = base.float() + d_table[slot_t]
                if self.embed_scale != 1.0:
                    base_f = base_f * self.embed_scale
                return base_f.to(base.dtype)

        if self.embed_scale != 1.0:
            return (base.float() * self.embed_scale).to(base.dtype)
        return base


class BaseStudy10Adapter:
    """Common interface for all Study 10 checkpoints."""

    model_key: str
    model: nn.Module
    tokenizer: Any
    tables: Dict[str, SparseDeltaEmbeddingWrapper]
    stop_ids: Set[int]
    fingerprint: Dict[str, Any]
    device: torch.device = torch.device("cuda:0")

    def encode_prompt(self, prompt: str) -> List[int]:
        return self.tokenizer.encode(prompt, add_special_tokens=True)

    def encode_answer(self, ans_text: str) -> List[int]:
        # Prompt ends with "Answer: " (trailing space already tokenized); digits encode cleanly without leading space
        return self.tokenizer.encode(ans_text, add_special_tokens=False) + [self.tokenizer.eos_token_id]

    def extract_entity_keys(self, full_prompt: str, entity: str) -> Tuple[Set[Tuple[str, int]], List[int], List[str]]:
        raise NotImplementedError

    def extract_all_keys_in_ids(self, token_ids: Sequence[int]) -> Set[Tuple[str, int]]:
        raise NotImplementedError

    def get_frozen_probe_weights(self) -> List[Tuple[str, torch.Tensor]]:
        raise NotImplementedError

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def clear_patch(self):
        for w in self.tables.values():
            w.clear_patch()

    def set_patch_enabled(self, enabled: bool):
        for w in self.tables.values():
            w.enabled = enabled

    def set_trainable_keys(
        self,
        keys: Sequence[Tuple[str, int]],
        init_map: Optional[Dict[Tuple[str, int], torch.Tensor]] = None,
    ) -> List[nn.Parameter]:
        by_table: Dict[str, List[int]] = {t: [] for t in self.tables}
        for tname, rid in keys:
            by_table[tname].append(int(rid))
        params = []
        for tname, w in self.tables.items():
            rids = sorted(set(by_table[tname]))
            if not rids:
                w.clear_patch()
                continue
            init_t = None
            if init_map is not None:
                init_t = torch.stack([init_map[(tname, r)] for r in rids], dim=0)
            p = w.set_trainable_rows(rids, init_deltas=init_t)
            if p is not None:
                params.append(p)
        return params

    def export_patch(self) -> Dict[str, Any]:
        """Export sparse row deltas keyed by (table_name, row_id) on CPU FP32."""
        rows_out: Dict[str, Dict[str, Any]] = {}
        total_rows = 0
        total_params = 0
        for tname, w in self.tables.items():
            if w.delta is not None and w.target_rows:
                d_cpu = w.delta.detach().cpu().float().clone()
                rows_out[tname] = {
                    "row_ids": list(w.target_rows),
                    "delta": d_cpu,
                    "row_dim": w.row_dim,
                }
                total_rows += len(w.target_rows)
                total_params += d_cpu.numel()
        return {
            "model_key": self.model_key,
            "tables": rows_out,
            "total_rows": total_rows,
            "total_params": total_params,
            "payload_bytes_fp32": total_params * 4,
            "payload_bytes_bf16": total_params * 2,
        }

    def load_patch(self, patch_obj: Dict[str, Any]):
        self.clear_patch()
        for tname, info in patch_obj["tables"].items():
            w = self.tables[tname]
            w.set_trainable_rows(info["row_ids"], init_deltas=info["delta"])
            w.enabled = True

    def project_all_norm_shells(self, min_mult: float, max_mult: float):
        for w in self.tables.values():
            w.project_norm_shell(min_mult, max_mult)

    def total_norm_reg_loss(self) -> torch.Tensor:
        losses = [w.norm_reg_loss() for w in self.tables.values() if w.delta is not None]
        if not losses:
            return torch.tensor(0.0, device=self.device)
        return torch.stack(losses).mean()

    def active_delta_norm_stats(self) -> Tuple[float, float]:
        norms = []
        for w in self.tables.values():
            if w.delta is not None:
                norms.extend(w.delta.detach().float().norm(dim=-1).cpu().tolist())
        if not norms:
            return 0.0, 0.0
        return round(float(np.mean(norms)), 4), round(float(np.max(norms)), 4)

    @torch.no_grad()
    def apply_static_inplace_temp(self) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Temporarily write active deltas into base BF16 weights and disable hooks (for equivalence & static speed test).

        Returns backup dict to restore bit-exact base weights via `restore_static_inplace`.
        """
        backups: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for tname, w in self.tables.items():
            if w.delta is not None and w.target_rows:
                idx = torch.tensor(w.target_rows, dtype=torch.long, device=w.orig.weight.device)
                orig_backup = w.orig.weight.index_select(0, idx).detach().clone()
                backups[tname] = (idx, orig_backup)
                new_rows = (w.orig_fp32 + w.delta.detach()).to(w.orig.weight.dtype)
                w.orig.weight.index_copy_(0, idx, new_rows)
                w.enabled = False
        return backups

    @torch.no_grad()
    def restore_static_inplace(self, backups: Dict[str, Tuple[torch.Tensor, torch.Tensor]]):
        for tname, (idx, orig_backup) in backups.items():
            w = self.tables[tname]
            w.orig.weight.index_copy_(0, idx, orig_backup)
            w.enabled = True

    def close(self):
        self.clear_patch()
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def _find_char_aligned_span_with_special(tokenizer, full_text: str, substr: str) -> Tuple[List[int], int, int, List[str]]:
    """Find exact token span [s, e) of `substr` inside `tokenizer(full_text, add_special_tokens=True)`."""
    enc = tokenizer(full_text, add_special_tokens=True, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    c_start = full_text.index(substr)
    c_end = c_start + len(substr)
    tok_indices = []
    tok_strs = []
    for i, (a, b) in enumerate(offsets):
        if a == b:
            continue
        piece = full_text[a:b]
        stripped_a = a + (len(piece) - len(piece.lstrip()))
        if stripped_a >= c_start and b <= c_end:
            tok_indices.append(i)
            tok_strs.append(piece)
    assert tok_indices, f"No tokens matched {substr!r} in {full_text!r}"
    assert tok_indices == list(range(tok_indices[0], tok_indices[-1] + 1)), f"Non-contiguous span: {tok_indices}"
    return ids, tok_indices[0], tok_indices[-1] + 1, tok_strs


# =============================================================================
# 1. Raskoll/qwen3-0.6b-engram Adapter
# =============================================================================
class RaskollEngramLUT(nn.Module):
    """Exact replica of Raskoll/qwen3-0.6b-engram HostOffloadedEngramLUT (on GPU for fast BF16)."""

    def __init__(self, hidden_dim: int = 1024, table_size: int = 1_048_576, num_heads: int = 4, head_dim: int = 112):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.table_size = table_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.engram_dim = num_heads * head_dim

        self.bigram_lut = nn.Embedding(table_size * num_heads, head_dim, dtype=torch.bfloat16)
        self.trigram_lut = nn.Embedding(table_size * num_heads, head_dim, dtype=torch.bfloat16)
        self.proj_out = nn.Linear(self.engram_dim * 2, hidden_dim, bias=False, dtype=torch.bfloat16)
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim, dtype=torch.bfloat16)

        primes_a = torch.tensor([1000003, 1000033, 1000037, 1000039][:num_heads], dtype=torch.long)
        primes_b = torch.tensor([1999993, 1999999, 2000003, 2000029][:num_heads], dtype=torch.long)
        head_offsets = (torch.arange(num_heads, dtype=torch.long) * table_size).view(1, 1, num_heads)
        self.register_buffer("primes_a", primes_a.view(1, 1, num_heads), persistent=False)
        self.register_buffer("primes_b", primes_b.view(1, 1, num_heads), persistent=False)
        self.register_buffer("head_offsets", head_offsets, persistent=False)

    def compute_indices(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = input_ids.shape
        ids = input_ids.long()
        p1 = F.pad(ids, (1, 0), value=0)
        p2 = F.pad(ids, (2, 0), value=0)
        base_bi = (p1[:, :T] * 31 + ids) & 0x7FFFFFFF
        base_tri = (((p2[:, :T] * 31 + p1[:, :T]) * 31) + ids) & 0x7FFFFFFF
        dev = ids.device
        pa, pb, ho = self.primes_a.to(dev), self.primes_b.to(dev), self.head_offsets.to(dev)
        bi_idx = (((base_bi.unsqueeze(-1) * pa) ^ pb) % self.table_size) + ho
        tri_idx = (((base_tri.unsqueeze(-1) * pa) ^ pb) % self.table_size) + ho
        return bi_idx, tri_idx

    def forward(self, input_ids: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        B, H_T, _ = hidden_states.shape
        T = input_ids.shape[1]
        bi_idx, tri_idx = self.compute_indices(input_ids)
        bi_vecs = self.bigram_lut(bi_idx).view(B, T, self.engram_dim)
        tri_vecs = self.trigram_lut(tri_idx).view(B, T, self.engram_dim)
        comb = torch.cat([bi_vecs, tri_vecs], dim=-1)
        if T >= H_T:
            comb = comb[:, -H_T:, :]
        else:
            pad = torch.zeros((B, H_T - T, self.engram_dim * 2), dtype=comb.dtype, device=comb.device)
            comb = torch.cat([pad, comb], dim=1)
        comb = comb.to(device=hidden_states.device, dtype=hidden_states.dtype)
        mem = self.proj_out(comb)
        gate = torch.sigmoid(self.gate_proj(hidden_states))
        return hidden_states + gate * mem


class RaskollAdapter(BaseStudy10Adapter):
    def __init__(self, model_dir: Path = RASKOLL_DIR, device: str = "cuda:0"):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        self.model_key = "raskoll"
        self.device = torch.device(device)
        t0 = time.monotonic()
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        raw_cfg = json.loads((model_dir / "config.json").read_text("utf8"))

        # Instantiate exact Qwen3ForCausalLM backbone from embedded config (0 network calls!)
        q3_cfg = Qwen3Config(
            vocab_size=raw_cfg["vocab_size"],
            hidden_size=raw_cfg["hidden_size"],
            intermediate_size=raw_cfg["intermediate_size"],
            num_hidden_layers=raw_cfg["num_hidden_layers"],
            num_attention_heads=raw_cfg["num_attention_heads"],
            num_key_value_heads=raw_cfg["num_key_value_heads"],
            head_dim=raw_cfg["head_dim"],
            hidden_act=raw_cfg["hidden_act"],
            max_position_embeddings=raw_cfg["max_position_embeddings"],
            rms_norm_eps=raw_cfg["rms_norm_eps"],
            tie_word_embeddings=raw_cfg["tie_word_embeddings"],
            rope_theta=raw_cfg["rope_parameters"]["rope_theta"],
            attention_bias=raw_cfg["attention_bias"],
            use_sliding_window=raw_cfg["use_sliding_window"],
            max_window_layers=raw_cfg["max_window_layers"],
        )
        backbone = Qwen3ForCausalLM(q3_cfg).to(dtype=torch.bfloat16)
        engram = RaskollEngramLUT(
            hidden_dim=raw_cfg["hidden_size"],
            table_size=raw_cfg["engram_table_size"],
            num_heads=raw_cfg["engram_num_heads"],
            head_dim=raw_cfg["engram_head_dim"],
        ).to(dtype=torch.bfloat16)

        # Load ALL 315 weights directly from local model.safetensors
        bb_sd, eng_sd = {}, {}
        st_path = model_dir / "model.safetensors"
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("backbone."):
                    bb_sd[k[len("backbone.") :]] = f.get_tensor(k)
                elif k.startswith("engram."):
                    eng_sd[k[len("engram.") :]] = f.get_tensor(k)
                else:
                    raise KeyError(f"Unexpected Raskoll key: {k}")

        missing_b, unexp_b = backbone.load_state_dict(bb_sd, strict=False)
        backbone.tie_weights()
        missing_e, unexp_e = engram.load_state_dict(eng_sd, strict=True)
        assert missing_b in ([], ["lm_head.weight"]), f"Unexpected missing backbone keys: {missing_b}"
        assert not unexp_b and not missing_e and not unexp_e, f"Key mismatch: {unexp_b}, {missing_e}, {unexp_e}"

        backbone.to(self.device)
        engram.to(self.device)
        for p in backbone.parameters():
            p.requires_grad_(False)
        for p in engram.parameters():
            p.requires_grad_(False)

        # Wrap LUTs with sparse delta wrappers
        engram.bigram_lut = SparseDeltaEmbeddingWrapper(engram.bigram_lut, "bigram_lut", embed_scale=1.0)
        engram.trigram_lut = SparseDeltaEmbeddingWrapper(engram.trigram_lut, "trigram_lut", embed_scale=1.0)
        self.tables = {"bigram_lut": engram.bigram_lut, "trigram_lut": engram.trigram_lut}

        self.backbone = backbone
        self.engram = engram
        self.model = backbone
        self._current_input_ids: Optional[torch.Tensor] = None

        target_layer = int(raw_cfg["target_layer"])
        def _engram_hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            if self._current_input_ids is not None:
                h = self.engram(self._current_input_ids, h)
            return (h, *output[1:]) if isinstance(output, tuple) else h
        self.backbone.model.layers[target_layer].register_forward_hook(_engram_hook)
        self.backbone.eval()
        self.engram.eval()

        self.stop_ids = {self.tokenizer.eos_token_id}
        self.fingerprint = {
            "model_key": "raskoll",
            "repo_id": "Raskoll/qwen3-0.6b-engram",
            "revision": "64c20ea9ac294371e68cdfacfa57ae3225694a23",
            "dtype": "bfloat16",
            "lut_device": str(self.device),
            "target_layer": target_layer,
            "missing_backbone_keys": missing_b,
            "safetensors_sha256_head": sha256_file_head(st_path),
            "load_seconds": round(time.monotonic() - t0, 2),
        }
        print(f"Loaded Raskoll in {self.fingerprint['load_seconds']}s | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        self._current_input_ids = input_ids
        try:
            out = self.backbone(input_ids=input_ids, use_cache=False)
            return out.logits
        finally:
            self._current_input_ids = None

    def extract_entity_keys(self, full_prompt: str, entity: str) -> Tuple[Set[Tuple[str, int]], List[int], List[str]]:
        ids, s, e, pcs = _find_char_aligned_span_with_special(self.tokenizer, full_prompt, entity)
        bi_idx, tri_idx = self.engram.compute_indices(torch.tensor([ids], dtype=torch.long))
        bi_np, tri_np = bi_idx[0].tolist(), tri_idx[0].tolist()
        keys: Set[Tuple[str, int]] = set()
        for p in range(s, e):
            if p >= s + 1:
                for r in bi_np[p]:
                    keys.add(("bigram_lut", int(r)))
            if p >= s + 2:
                for r in tri_np[p]:
                    keys.add(("trigram_lut", int(r)))
        return keys, ids[s:e], pcs

    def extract_all_keys_in_ids(self, token_ids: Sequence[int]) -> Set[Tuple[str, int]]:
        bi_idx, tri_idx = self.engram.compute_indices(torch.tensor([list(token_ids)], dtype=torch.long))
        keys: Set[Tuple[str, int]] = set()
        for r in bi_idx.reshape(-1).tolist():
            keys.add(("bigram_lut", int(r)))
        for r in tri_idx.reshape(-1).tolist():
            keys.add(("trigram_lut", int(r)))
        return keys

    def get_frozen_probe_weights(self) -> List[Tuple[str, torch.Tensor]]:
        return [
            ("embed_tokens", self.backbone.model.embed_tokens.weight[:8, :8].detach().clone()),
            ("engram_gate_proj", self.engram.gate_proj.weight[:8, :8].detach().clone()),
            ("engram_proj_out", self.engram.proj_out.weight[:8, :8].detach().clone()),
        ]


# =============================================================================
# 2. dihazkawsar/Ember-1 Adapter
# =============================================================================
class Ember1Adapter(BaseStudy10Adapter):
    def __init__(self, model_dir: Path = EMBER1_DIR, device: str = "cuda:0"):
        self.model_key = "ember1"
        self.device = torch.device(device)
        t0 = time.monotonic()
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            trust_remote_code=True,
            dtype=torch.bfloat16,
        ).to(self.device)
        # Ensure compressed token map resolves from local dir
        self.model.config._name_or_path = str(model_dir)
        self.model._ensure_engram_hash(self.device)
        assert self.model._engram_token_map is not None
        n_comp_uniq = int(self.model._engram_token_map.max().item()) + 1
        assert n_comp_uniq == self.model.config.engram_compressed_vocab_size, (
            f"Ember-1 compressed vocab mismatch: {n_comp_uniq} vs {self.model.config.engram_compressed_vocab_size}"
        )

        for p in self.model.parameters():
            p.requires_grad_(False)

        self.tables = {}
        for lid in self.model.config.engram_layer_ids:
            engram_mod = self.model.layers[lid].engram
            w = SparseDeltaEmbeddingWrapper(engram_mod.embed, f"layer{lid}", embed_scale=1.0)
            engram_mod.embed = w
            self.tables[f"layer{lid}"] = w

        self.model.eval()
        self.stop_ids = {self.tokenizer.eos_token_id}
        st_path = model_dir / "model.safetensors"
        self.fingerprint = {
            "model_key": "ember1",
            "repo_id": "dihazkawsar/Ember-1",
            "revision": "310d0da897b1c80ffc409ca9cb25d93d4ee27e84",
            "dtype": "bfloat16",
            "engram_layer_ids": list(self.model.config.engram_layer_ids),
            "compressed_vocab_verified": n_comp_uniq,
            "safetensors_sha256_head": sha256_file_head(st_path),
            "load_seconds": round(time.monotonic() - t0, 2),
        }
        print(f"Loaded Ember-1 in {self.fingerprint['load_seconds']}s | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, use_cache=False)
        return out.logits

    def extract_entity_keys(self, full_prompt: str, entity: str) -> Tuple[Set[Tuple[str, int]], List[int], List[str]]:
        ids, s, e, pcs = _find_char_aligned_span_with_special(self.tokenizer, full_prompt, entity)
        engram_ids = self.model._compute_engram_ids(torch.tensor([ids], dtype=torch.long, device=self.device))
        keys: Set[Tuple[str, int]] = set()
        for lid, ten in engram_ids.items():
            rows_by_pos = ten[0].cpu().tolist()  # [T, 12]: 0..3=bi, 4..7=tri, 8..11=4gram
            for p in range(s, e):
                cols = rows_by_pos[p]
                if p >= s + 1:
                    for r in cols[0:4]:
                        keys.add((f"layer{lid}", int(r)))
                if p >= s + 2:
                    for r in cols[4:8]:
                        keys.add((f"layer{lid}", int(r)))
                if p >= s + 3:
                    for r in cols[8:12]:
                        keys.add((f"layer{lid}", int(r)))
        return keys, ids[s:e], pcs

    def extract_all_keys_in_ids(self, token_ids: Sequence[int]) -> Set[Tuple[str, int]]:
        engram_ids = self.model._compute_engram_ids(torch.tensor([list(token_ids)], dtype=torch.long, device=self.device))
        keys: Set[Tuple[str, int]] = set()
        for lid, ten in engram_ids.items():
            for r in ten.reshape(-1).cpu().tolist():
                keys.add((f"layer{lid}", int(r)))
        return keys

    def get_frozen_probe_weights(self) -> List[Tuple[str, torch.Tensor]]:
        return [
            ("embed", self.model.embed.weight[:8, :8].detach().clone()),
            ("layer1_engram_wkv", self.model.layers[1].engram.wkv.weight[:8, :8].detach().clone()),
            ("layer1_engram_q", self.model.layers[1].engram.q_weight[:, :8].detach().clone()),
        ]


# =============================================================================
# 3. google/gemma-4-E2B-it Adapter (Text-Only BF16, Unigram Per-Layer Embedding)
# =============================================================================
class Gemma4Adapter(BaseStudy10Adapter):
    def __init__(self, model_dir: Path = GEMMA4_DIR, device: str = "cuda:0"):
        from transformers import Gemma4ForCausalLM, Gemma4TextConfig

        self.model_key = "gemma4"
        self.device = torch.device(device)
        t0 = time.monotonic()
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        full_cfg = json.loads((model_dir / "config.json").read_text("utf8"))
        text_cfg = Gemma4TextConfig(**full_cfg["text_config"])

        # Instantiate text-only Gemma4ForCausalLM directly (skips vision/audio towers cleanly!)
        with torch.device("meta"):
            model = Gemma4ForCausalLM(text_cfg)

        # Load ONLY model.language_model.* from local safetensors onto GPU in BF16
        st_path = model_dir / "model.safetensors"
        sd = {}
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.language_model."):
                    nk = "model." + k[len("model.language_model.") :]
                    sd[nk] = f.get_tensor(k).to(torch.bfloat16)

        model = Gemma4ForCausalLM(text_cfg).to(dtype=torch.bfloat16)
        missing, unexp = model.load_state_dict(sd, strict=False)
        model.tie_weights()
        assert missing in ([], ["lm_head.weight"]), f"Unexpected missing Gemma4 text keys: {missing[:10]}"
        # Layers 15..34 are KV-shared layers (`num_kv_shared_layers=20`); checkpoint stores unused k_proj/v_proj/k_norm
        non_kv_unexp = [
            k for k in unexp
            if not any(k.endswith(suf) for suf in (".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".self_attn.k_norm.weight"))
        ]
        assert not non_kv_unexp, f"Unexpected non-KV-shared Gemma4 text keys: {non_kv_unexp[:10]}"
        del sd
        gc.collect()

        model.to(self.device)
        for p in model.parameters():
            p.requires_grad_(False)

        # Verify embed_tokens_per_layer shape & scaling factor
        orig_ple = model.model.embed_tokens_per_layer
        assert tuple(orig_ple.weight.shape) == (262144, 8960), f"Unexpected Gemma4 PLE shape: {orig_ple.weight.shape}"
        sc = float(orig_ple.embed_scale.item() if torch.is_tensor(orig_ple.embed_scale) else orig_ple.embed_scale)
        assert abs(sc - math.sqrt(256.0)) < 1e-4, f"Unexpected Gemma4 PLE scale: {sc}"

        w = SparseDeltaEmbeddingWrapper(orig_ple, "gemma4_ple", embed_scale=sc)
        model.model.embed_tokens_per_layer = w
        self.tables = {"gemma4_ple": w}
        self.model = model
        self.model.eval()

        # Stop on eos (1) or turn_end (106)
        eos_cfg = full_cfg.get("eos_token_id", [1])
        self.stop_ids = set(eos_cfg) if isinstance(eos_cfg, list) else {int(eos_cfg)}
        self.stop_ids.add(self.tokenizer.eos_token_id)

        self.fingerprint = {
            "model_key": "gemma4",
            "repo_id": "google/gemma-4-E2B-it",
            "revision": "4adf15748de9e1a0097b6274cee9c15836c41c37",
            "dtype": "bfloat16",
            "text_only_loaded": True,
            "ple_shape": list(orig_ple.weight.shape),
            "ple_embed_scale": sc,
            "missing_keys": missing,
            "safetensors_sha256_head": sha256_file_head(st_path),
            "load_seconds": round(time.monotonic() - t0, 2),
        }
        print(f"Loaded Gemma 4 E2B-it (text-only BF16) in {self.fingerprint['load_seconds']}s | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, use_cache=False)
        return out.logits

    def extract_entity_keys(self, full_prompt: str, entity: str) -> Tuple[Set[Tuple[str, int]], List[int], List[str]]:
        ids, s, e, pcs = _find_char_aligned_span_with_special(self.tokenizer, full_prompt, entity)
        special_set = set(self.tokenizer.all_special_ids)
        keys: Set[Tuple[str, int]] = set()
        for tid, piece in zip(ids[s:e], pcs):
            ps = piece.strip()
            if tid in special_set or not ps:
                continue
            if all(not ch.isalnum() for ch in ps):
                continue
            keys.add(("gemma4_ple", int(tid)))
        return keys, ids[s:e], pcs

    def extract_all_keys_in_ids(self, token_ids: Sequence[int]) -> Set[Tuple[str, int]]:
        return {("gemma4_ple", int(tid)) for tid in token_ids}

    def get_frozen_probe_weights(self) -> List[Tuple[str, torch.Tensor]]:
        return [
            ("embed_tokens", self.model.model.embed_tokens.weight[:8, :8].detach().clone()),
            ("per_layer_model_proj", self.model.model.per_layer_model_projection.weight[:8, :8].detach().clone()),
            ("layer0_ple_gate", self.model.model.layers[0].per_layer_input_gate.weight[:8, :8].detach().clone()),
        ]


def load_adapter(model_key: str) -> BaseStudy10Adapter:
    if model_key == "raskoll":
        return RaskollAdapter()
    elif model_key == "ember1":
        return Ember1Adapter()
    elif model_key == "gemma4":
        return Gemma4Adapter()
    else:
        raise ValueError(f"Unknown model_key: {model_key}")
