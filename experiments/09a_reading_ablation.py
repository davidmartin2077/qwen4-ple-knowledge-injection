"""Study 9A: Qwen4 Layer-1 PLE Reading-Mechanism Causal Ablation (Single-GPU 32 GiB).

Implements Section 9A of `docs/09_ple_enterprise_ablation.md`:
  Groups (all starting from the exact same frozen 4-bit NF4 backbone + local GGUF PLE):
    - Base : table=OFF, gate_norm=OFF, kv_lora=OFF
    - A    : table=ON,  gate_norm=OFF, kv_lora=OFF  (write table only)
    - B    : table=ON,  gate_norm=ON,  kv_lora=OFF  (B - A: gate norm adjustment)
    - C    : table=ON,  gate_norm=OFF, kv_lora=ON   (C - A: key/value projection LoRA)
    - D    : table=ON,  gate_norm=ON,  kv_lora=ON   (joint table + reading head)
    - E    : table=OFF, gate_norm=ON,  kv_lora=ON   (D - E: table contribution)
  Plus D-group 4-quadrant post-hoc withdrawal evaluation:
    - D_full, D_no_table, D_no_read, D_none

All hyperparameters, step schedules, token-weighted cross-entropy loss, norm caps,
gate instrumentation, and batched greedy evaluation (`max_new_tokens=256`, same PyTorch
backend) match `docs/09_ple_enterprise_ablation.md`.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.iq4_nl import ROW_BYTES, unpack_rows
from src.ple_hash import internal_entity_rows
from src.server_patcher import RESULTS_DIR

OUT_DIR = RESULTS_DIR / "09_ple_ablation"
DATASET_PATH = OUT_DIR / "dataset_9a.json"

SYS_CLOSED_BOOK = (
    "你是企业内部知识问答助手。请仅用一句话直接给出简短、准确的结论，不要展开解释或提供查询建议；"
    "如果你确实不知道答案，请只回答「无法确定，暂无相关信息」，不要编造。"
)

DOC_ENTITIES = [
    "潮汐系统",
    "潮汐实时计算系统",
    "潮汐团队",
    "潮汐 v1.0",
    "潮汐 v2.0",
    "潮汐 v3.0",
    "潮汐v1.0",
    "潮汐v2.0",
    "潮汐v3.0",
    "沈墨",
    "岚图研究院",
    "韩知微",
    "江陵大学",
]

GROUP_CONFIG = {
    "Base": {"table": False, "gate_norm": False, "kv_lora": False},
    "A": {"table": True, "gate_norm": False, "kv_lora": False},
    "B": {"table": True, "gate_norm": True, "kv_lora": False},
    "C": {"table": True, "gate_norm": False, "kv_lora": True},
    "D": {"table": True, "gate_norm": True, "kv_lora": True},
    "E": {"table": False, "gate_norm": True, "kv_lora": True},
}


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


def _load_study6_module():
    spec = importlib.util.spec_from_file_location(
        "study6", ROOT / "experiments" / "06_sparse_delta_ple_backprop.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def render_closed_book_prefix(question: str) -> str:
    return (
        f"<|im_start|>system\n{SYS_CLOSED_BOOK}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


class RMSNormDeltaWrapper(nn.Module):
    """Wraps Qwen4MoeTextRMSNorm with a zero-initialized FP32 additive scale delta.

    Bit-exact to original at zero init; supports instant toggle (`enabled=False`) for withdrawal.
    """

    def __init__(self, orig_norm: nn.Module, trainable: bool = True):
        super().__init__()
        self.orig = orig_norm
        for p in self.orig.parameters():
            p.requires_grad_(False)
        dev = orig_norm.weight.device
        self.delta_weight = nn.Parameter(
            torch.zeros(orig_norm.weight.shape, dtype=torch.float32, device=dev),
            requires_grad=trainable,
        )
        self.enabled = True

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        group_size = self.orig.group_size if self.orig.group_size is not None else hidden_states.shape[-1]
        h = hidden_states.to(torch.float32).unflatten(-1, (-1, group_size))
        variance = h.pow(2).mean(-1, keepdim=True)
        h = h * torch.rsqrt(variance + self.orig.eps)
        w = 1.0 + self.orig.weight.float()
        if self.enabled:
            w = w + self.delta_weight
        h = h.flatten(-2) * w
        return h.to(input_dtype)


class LoRALinearWrapper(nn.Module):
    """Wraps a frozen nn.Linear with Rank-4 zero-init LoRA (`alpha=8, dropout=0`)."""

    def __init__(self, orig_linear: nn.Linear, r: int = 4, alpha: float = 8.0, trainable: bool = True, seed: int = 42):
        super().__init__()
        self.orig = orig_linear
        for p in self.orig.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / float(r)
        dev = orig_linear.weight.device
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a_init = torch.empty((r, orig_linear.in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=gen)
        self.lora_A = nn.Parameter(a_init.to(dev), requires_grad=trainable)
        self.lora_B = nn.Parameter(
            torch.zeros((orig_linear.out_features, r), dtype=torch.float32, device=dev),
            requires_grad=trainable,
        )
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.orig(x)
        if not self.enabled:
            return base
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return base + delta.to(base.dtype)


class GateRecorder:
    """Non-invasive instrumentation for Layer-1 PLE sigmoid(gate) before answer tokens."""

    def __init__(self, ple_layer: nn.Module):
        self.ple_layer = ple_layer
        self.active = False
        self.last_gate_sigmoid: Optional[torch.Tensor] = None  # [B, T] mean across hc streams
        self._orig_forward = ple_layer.forward
        ple_layer.forward = self._wrapped_forward

    def _wrapped_forward(self, hidden_states, input_ids, cache, conv_mask=None, **kwargs):
        if not self.active:
            return self._orig_forward(hidden_states, input_ids, cache, conv_mask=conv_mask, **kwargs)
        # Replicate exact forward while capturing gate sigmoid (only used during eval prefill)
        pl = self.ple_layer
        embeddings = pl.ple_embedding(input_ids, cache, **kwargs)
        key_normed = pl.norm_key(pl.key_proj(embeddings)).unflatten(-1, (pl.hc_count, pl.hidden_size))
        value = pl.value_proj(embeddings)
        query_normed = pl.norm_query(hidden_states).unflatten(-1, (pl.hc_count, pl.hidden_size))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(pl.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        sig = torch.sigmoid(gate)
        self.last_gate_sigmoid = sig.squeeze(-1).mean(dim=-1).detach().float().cpu()  # [B, T]
        gated_value = sig * value.unsqueeze(-2)
        gated_value_normed = pl.norm_conv(gated_value.flatten(-2))
        gated_value = gated_value.flatten(-2)
        if conv_mask is not None:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_mask_to_padding_states
            gated_value = apply_mask_to_padding_states(gated_value, conv_mask)
            gated_value_normed = apply_mask_to_padding_states(gated_value_normed, conv_mask)
        output = gated_value + pl._short_conv(gated_value_normed, cache, **kwargs)
        return output.to(hidden_states.dtype)


def attach_reading_adapters(model: nn.Module, enable_gate_norm: bool, enable_kv_lora: bool, seed: int):
    ple = model.model.layers[1].ple
    adapters: Dict[str, nn.Module] = {}
    if enable_gate_norm:
        ple.norm_query = RMSNormDeltaWrapper(ple.norm_query, trainable=True)
        ple.norm_key = RMSNormDeltaWrapper(ple.norm_key, trainable=True)
        adapters["norm_query"] = ple.norm_query
        adapters["norm_key"] = ple.norm_key
    if enable_kv_lora:
        ple.key_proj = LoRALinearWrapper(ple.key_proj, r=4, alpha=8.0, trainable=True, seed=seed + 101)
        ple.value_proj = LoRALinearWrapper(ple.value_proj, r=4, alpha=8.0, trainable=True, seed=seed + 202)
        adapters["key_proj"] = ple.key_proj
        adapters["value_proj"] = ple.value_proj
    return adapters


def set_reading_enabled(adapters: Dict[str, nn.Module], enabled: bool):
    for mod in adapters.values():
        mod.enabled = enabled


def collect_entity_ple_rows(tokenizer, gguf_meta: dict) -> List[int]:
    all_rows = set()
    for ent in DOC_ENTITIES:
        toks = tokenizer.encode(ent, add_special_tokens=False)
        bi, tri = internal_entity_rows(toks, gguf_meta)
        all_rows.update(bi)
        all_rows.update(tri)
    return sorted(all_rows)


def build_fixed_step_schedule(
    train_qa: List[Dict[str, str]],
    tokenizer,
    steps: int,
    seed: int,
    macro_batches_per_step: int = 6,
    sub_token_budget: int = 192,
) -> Tuple[List[List[Tuple[List[int], List[int]]]], List[Tuple[List[int], List[int]]]]:
    """Pre-build identical per-step sample lists across all groups for a given seed.

    Follows 7D's macro-batch structure (up to 6 macro-batches/step, each ~4 seqs), while
    keeping exact sample lists fixed and allowing VRAM-safe sub-batch splitting (<=192 tok)
    with answer-token-weighted gradient accumulation.
    """
    eos_id = tokenizer.eos_token_id
    examples = []
    for item in train_qa:
        pref = render_closed_book_prefix(item["q"])
        p_ids = tokenizer.encode(pref, add_special_tokens=False)
        a_ids = tokenizer.encode(item["a"].strip(), add_special_tokens=False) + [eos_id]
        examples.append((p_ids, p_ids + a_ids))

    # Group into ~28 macro chunks of size 4 (matching 7D's 30 micro-batches of 4)
    examples_sorted = sorted(examples, key=lambda x: len(x[1]))
    macro_chunks = [examples_sorted[i : i + 4] for i in range(0, len(examples_sorted), 4)]

    rng = np.random.default_rng(seed)
    order = list(range(len(macro_chunks)))
    cursor = len(order)
    schedule: List[List[Tuple[List[int], List[int]]]] = []
    for _ in range(steps):
        step_exs = []
        for _ in range(min(macro_batches_per_step, len(macro_chunks))):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            step_exs.extend(macro_chunks[order[cursor]])
            cursor += 1
        schedule.append(step_exs)
    return schedule, examples_sorted


def split_into_vram_safe_subbatches(
    step_examples: List[Tuple[List[int], List[int]]],
    pad_id: int,
    token_budget: int = 192,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]:
    """Pack a step's examples into sub-batches with B * max_len <= token_budget (never truncates answers)."""
    exs = sorted(step_examples, key=lambda x: len(x[1]))
    chunks: List[List[Tuple[List[int], List[int]]]] = []
    cur: List[Tuple[List[int], List[int]]] = []
    for ex in exs:
        L = len(ex[1])
        if cur and max(len(cur[-1][1]), L) * (len(cur) + 1) > token_budget:
            chunks.append(cur)
            cur = []
        cur.append(ex)
    if cur:
        chunks.append(cur)

    packed = []
    for ch in chunks:
        max_len = max(len(full) for _, full in ch)
        inp = torch.full((len(ch), max_len), pad_id, dtype=torch.long, device="cuda:0")
        attn = torch.zeros((len(ch), max_len), dtype=torch.long, device="cuda:0")
        lbl = torch.full((len(ch), max_len), -100, dtype=torch.long, device="cuda:0")
        valid_toks = 0
        for bi, (p_ids, full) in enumerate(ch):
            L = len(full)
            inp[bi, :L] = torch.tensor(full, dtype=torch.long, device="cuda:0")
            attn[bi, :L] = 1
            a_slice = full[len(p_ids) :]
            lbl[bi, len(p_ids) : L] = torch.tensor(a_slice, dtype=torch.long, device="cuda:0")
            valid_toks += len(a_slice)
        packed.append((inp, attn, lbl, valid_toks))
    return packed


def _norm_s(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


ABSTENTION_MARKERS = [
    "未提及", "没有提及", "无法确定", "未说明", "没有说明", "暂无相关信息",
    "没有相关信息", "不知道", "不清楚", "无法得知", "无从得知", "未提供", "没有关于",
]


def score_fact_strict(item: Dict[str, Any], reply: str, is_unanswerable: bool = False) -> Tuple[bool, str]:
    r_raw = reply.strip()
    r = _norm_s(r_raw)
    if is_unanswerable:
        for m in ABSTENTION_MARKERS:
            if m in r_raw:
                return True, f"abstained({m})"
        return False, "hallucinated_on_N"

    # Explicit refusal check upfront (zero false positives when refusal echoes question keywords)
    refusal_cues = [
        "无法确定，暂无相关信息", "无法确定，资料中未提及", "无法确定", "暂无相关信息",
        "资料中未提及", "并未提及", "没有提及", "没有关于", "无法准确回答", "无法回答",
    ]
    if any(c in r_raw[:100] for c in refusal_cues) or r_raw.startswith(("抱歉", "很抱歉", "我无法")):
        return False, "false_abstention"

    gold = item.get("gold", item.get("answer", ""))
    atype = item.get("answer_type", "text")
    aliases = list(item.get("aliases") or item.get("answer_aliases") or [])

    if atype == "list":
        parts = [p.strip() for p in re.split(r"[；;、,，]", gold) if p.strip()]
        hits = [p for p in parts if _norm_s(p) in r]
        return len(hits) == len(parts), f"list={len(hits)}/{len(parts)}"
    if atype == "list_loose":
        # Allow AI基础设施 as equivalent to 人工智能基础设施
        hits = 0
        for p in ["分布式系统", "数据库内核"]:
            if p in r:
                hits += 1
        if "人工智能基础设施" in r or "ai基础设施" in r:
            hits += 1
        return hits == 3, f"list_loose={hits}/3"
    if atype == "date":
        ok = any(pat in r for pat in ("2026-03", "2026年3月", "2026年03月", "2026/03", "2026/3"))
        return ok, "date_match" if ok else "date_miss"

    cands = [_norm_s(gold)] + [_norm_s(a) for a in aliases]
    if gold == "2015":
        cands.extend(["二〇一五", "二零一五"])
    elif gold == "2":
        cands.extend(["2年", "两年", "二年"])
    elif gold == "1200000":
        cands.extend(["120万", "1,200,000"])
    elif gold == "180000000":
        cands.extend(["1.8亿", "180,000,000"])

    matched = None
    for c in cands:
        if not c:
            continue
        if re.fullmatch(r"\d+", c):
            if re.search(rf"(?<!\d){re.escape(c)}(?!\d)", r):
                matched = c
                break
        elif c in r:
            matched = c
            break

    if matched is None:
        return False, "miss"

    # Version/year/port distractor guards
    qid = item.get("id", item.get("fact_id", ""))
    if qid in ("demo-017", "f26"):
        if "9400" in r and not re.search(r"(?:改为|调整为|最终为|目前为|现在为|端口为)9300", r):
            return True, f"match({matched})"
        return False, "version_port_confusion"
    return True, f"match({matched})"


@torch.no_grad()
def batched_greedy_generate(
    model: nn.Module,
    tokenizer,
    gguf_meta: dict,
    trained_row_set: set,
    gate_recorder: GateRecorder,
    questions: List[str],
    batch_size: int = 8,
    max_new_tokens: int = 256,
) -> List[Dict[str, Any]]:
    """Fast left-padded batched greedy decoding on the exact PyTorch 4-bit + GGUF-PLE model.

    Also records per-question: hit_rows_count, shared_row_ratio, pre_answer_gate_mean, truncated flag.
    """
    model.eval()
    eos_id = tokenizer.eos_token_id
    im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    stop_ids = {eos_id} | (set(im_end_ids) if len(im_end_ids) == 1 else set())

    results: List[Optional[Dict[str, Any]]] = [None] * len(questions)
    # Sort by prompt length so left-padding waste is minimal, then map back to original order
    indexed = []
    for idx, q in enumerate(questions):
        pref = render_closed_book_prefix(q)
        p_ids = tokenizer.encode(pref, add_special_tokens=False)
        q_only_ids = tokenizer.encode(q, add_special_tokens=False)
        bi_q, tri_q = internal_entity_rows(q_only_ids, gguf_meta)
        q_rows = set(bi_q) | set(tri_q)
        hit_rows = q_rows & trained_row_set
        indexed.append((idx, q, p_ids, len(q_rows), len(hit_rows)))

    indexed.sort(key=lambda x: len(x[2]))

    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        B = len(chunk)
        max_p = max(len(x[2]) for x in chunk)
        if B == 1:
            # Exact single-sequence decode (no padding, 100% faithful to Gated DeltaNet / conv1d state)
            orig_idx, q, p_ids, n_q_rows, n_hit_rows = chunk[0]
            inp = torch.tensor([p_ids], dtype=torch.long, device="cuda:0")
            gate_recorder.active = True
            out = model(input_ids=inp, use_cache=True)
            gate_recorder.active = False
            past = out.past_key_values
            g_slice = gate_recorder.last_gate_sigmoid[0]
            pre_gate = round(float(g_slice[-12:].mean().item()), 4)
            next_tok = out.logits[:, -1, :].argmax(dim=-1)
            del out
            gen_ids: List[int] = []
            finished_one = False
            tid = int(next_tok[0].item())
            if tid in stop_ids:
                finished_one = True
            else:
                gen_ids.append(tid)
            for _step in range(1, max_new_tokens):
                if finished_one:
                    break
                out = model(input_ids=next_tok.unsqueeze(1), past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_tok = out.logits[:, -1, :].argmax(dim=-1)
                del out
                tid = int(next_tok[0].item())
                if tid in stop_ids:
                    finished_one = True
                else:
                    gen_ids.append(tid)
            del past, inp
            text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            results[orig_idx] = {
                "question": q,
                "reply": text,
                "n_gen_tokens": len(gen_ids),
                "truncated": (not finished_one) and (len(gen_ids) >= max_new_tokens),
                "n_query_ple_rows": n_q_rows,
                "n_hit_trained_rows": n_hit_rows,
                "hit_row_ratio": round(n_hit_rows / max(1, n_q_rows), 4),
                "pre_answer_gate_mean": pre_gate,
            }
            if (start + 1) % 20 == 0 or (start + 1) == len(indexed):
                print(f"    [eval progress] {start+1}/{len(indexed)} done (last gen={len(gen_ids)} tok)", flush=True)
            continue

        inp = torch.full((B, max_p), eos_id, dtype=torch.long, device="cuda:0")
        attn = torch.zeros((B, max_p), dtype=torch.long, device="cuda:0")
        for bi, (_, _, p_ids, _, _) in enumerate(chunk):
            L = len(p_ids)
            inp[bi, max_p - L :] = torch.tensor(p_ids, dtype=torch.long, device="cuda:0")
            attn[bi, max_p - L :] = 1

        # Prefill pass with gate instrumentation ON
        gate_recorder.active = True
        out = model(input_ids=inp, attention_mask=attn, use_cache=True)
        gate_recorder.active = False
        past = out.past_key_values
        gate_sig = gate_recorder.last_gate_sigmoid  # [B, max_p]

        pre_gates = []
        for bi, (_, _, p_ids, _, _) in enumerate(chunk):
            # Mean gate sigmoid over the question tokens right before assistant answer start
            L = len(p_ids)
            g_slice = gate_sig[bi, max_p - L : max_p]
            pre_gates.append(round(float(g_slice[-12:].mean().item()), 4))

        next_tok = out.logits[:, -1, :].argmax(dim=-1)  # [B]
        del out
        generated = [[] for _ in range(B)]
        finished = [False] * B

        for bi in range(B):
            tid = int(next_tok[bi].item())
            if tid in stop_ids:
                finished[bi] = True
            else:
                generated[bi].append(tid)

        cur_attn = attn
        for _step in range(1, max_new_tokens):
            if all(finished):
                break
            cur_attn = torch.cat([cur_attn, torch.ones((B, 1), dtype=torch.long, device="cuda:0")], dim=1)
            step_in = next_tok.unsqueeze(1)
            out = model(input_ids=step_in, attention_mask=cur_attn, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1)
            del out
            for bi in range(B):
                if finished[bi]:
                    continue
                tid = int(next_tok[bi].item())
                if tid in stop_ids:
                    finished[bi] = True
                else:
                    generated[bi].append(tid)

        del past, cur_attn, inp, attn
        for bi, (orig_idx, q, p_ids, n_q_rows, n_hit_rows) in enumerate(chunk):
            text = tokenizer.decode(generated[bi], skip_special_tokens=True).strip()
            results[orig_idx] = {
                "question": q,
                "reply": text,
                "n_gen_tokens": len(generated[bi]),
                "truncated": (not finished[bi]) and (len(generated[bi]) >= max_new_tokens),
                "n_query_ple_rows": n_q_rows,
                "n_hit_trained_rows": n_hit_rows,
                "hit_row_ratio": round(n_hit_rows / max(1, n_q_rows), 4),
                "pre_answer_gate_mean": pre_gates[bi],
            }

    return results  # type: ignore


def run_smoke_check(seed: int = 42):
    """Mandatory 3-step D-group smoke check per Section '单卡执行顺序 #2'."""
    print("\n=== STUDY 9A SMOKE CHECK (Group D: longest sample + 3 steps + save/reload + bs=4 vs bs=1) ===", flush=True)
    ds = json.loads(DATASET_PATH.read_text("utf8"))
    s6 = _load_study6_module()
    model, tokenizer, gguf_emb, gguf_meta, tmp_ctx = s6.load_model_and_gguf_ple(s6.HF_MODEL_DIR)
    try:
        s6.sanity_check_gguf_ple(model, tokenizer, gguf_emb, gguf_meta)
        rows = collect_entity_ple_rows(tokenizer, gguf_meta)

        # 1. Baseline logit check BEFORE attaching zero-init adapters
        test_q = ds["official_20"][0]["question"]
        p_ids = tokenizer.encode(render_closed_book_prefix(test_q), add_special_tokens=False)
        inp_t = torch.tensor([p_ids], dtype=torch.long, device="cuda:0")
        with torch.no_grad():
            base_logits = model(input_ids=inp_t, use_cache=False).logits[0, -1, :256].float().cpu()

        # Snapshot 2 frozen backbone tensors to verify zero drift after 3 optimizer steps
        frozen_snap_1 = model.model.embed_tokens.weight[:16].detach().clone()
        frozen_snap_2 = model.model.layers[1].ple.conv1d.weight.detach().clone()

        # 2. Attach D-group adapters + trainable table delta (zero init)
        delta, orig_raw = gguf_emb.set_trainable_rows(rows, init_zero_orig=False)
        adapters = attach_reading_adapters(model, enable_gate_norm=True, enable_kv_lora=True, seed=seed)
        gate_rec = GateRecorder(model.model.layers[1].ple)

        with torch.no_grad():
            zero_init_logits = model(input_ids=inp_t, use_cache=False).logits[0, -1, :256].float().cpu()
        max_diff_zero = float((base_logits - zero_init_logits).abs().max().item())
        print(f"  [Zero-init equivalence] max_abs_logit_diff={max_diff_zero:.6e} (expect ~0.0)", flush=True)
        assert max_diff_zero < 1e-3, f"Zero-init mismatch: {max_diff_zero}"

        # 3. Longest sample + 3 optimizer steps
        schedule, all_exs = build_fixed_step_schedule(ds["train_qa"], tokenizer, steps=3, seed=seed)
        longest_ex = all_exs[-1]
        print(f"  [Longest training sequence] len={len(longest_ex[1])} tokens (prompt={len(longest_ex[0])}, ans={len(longest_ex[1])-len(longest_ex[0])})", flush=True)

        param_groups = [
            {"params": [delta], "lr": 0.22, "weight_decay": 0.01},
            {"params": [adapters["norm_query"].delta_weight, adapters["norm_key"].delta_weight], "lr": 1e-4, "weight_decay": 0.0},
            {"params": [adapters["key_proj"].lora_A, adapters["key_proj"].lora_B, adapters["value_proj"].lora_A, adapters["value_proj"].lora_B], "lr": 3e-4, "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(param_groups)
        pad_id = tokenizer.eos_token_id
        min_avail_ram = get_avail_ram_gb()
        torch.cuda.reset_peak_memory_stats()

        for step in range(1, 4):
            t0 = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            step_exs = schedule[step - 1]
            if step == 1 and longest_ex not in step_exs:
                step_exs = [longest_ex] + step_exs[:-1]
            sub_batches = split_into_vram_safe_subbatches(step_exs, pad_id=pad_id, token_budget=192)
            tot_valid = sum(sb[3] for sb in sub_batches)
            step_ce = 0.0
            for inp, attn, lbl, n_val in sub_batches:
                out = model(input_ids=inp, attention_mask=attn, use_cache=False)
                shift_logits = out.logits[:, :-1, :]
                shift_labels = lbl[:, 1:]
                valid = shift_labels != -100
                ce_sum = F.cross_entropy(shift_logits[valid].float(), shift_labels[valid], reduction="sum")
                loss_part = ce_sum / float(tot_valid)
                loss_part.backward()
                step_ce += float(loss_part.item())
                del out, shift_logits, ce_sum

            # Verify gradients on EVERY trainable group at step 1
            if step == 1:
                for name, p in [
                    ("table_delta", delta),
                    ("norm_query_delta", adapters["norm_query"].delta_weight),
                    ("norm_key_delta", adapters["norm_key"].delta_weight),
                    ("key_proj_lora_B", adapters["key_proj"].lora_B),
                    ("value_proj_lora_B", adapters["value_proj"].lora_B),
                ]:
                    gn = float(p.grad.norm().item()) if p.grad is not None else 0.0
                    print(f"    [grad check] {name:18s}: grad_norm={gn:.6f}", flush=True)
                    assert gn > 0.0, f"Zero gradient on {name}!"

            torch.nn.utils.clip_grad_norm_([delta], max_norm=5.0)
            optimizer.step()
            with torch.no_grad():
                x = gguf_emb.orig_fp32 + delta
                nrm = torch.linalg.norm(x, dim=-1, keepdim=True)
                clamped = torch.clamp(nrm, 0.75 * gguf_emb.native_norms, 1.8 * gguf_emb.native_norms)
                delta.copy_(x * (clamped / nrm.clamp_min(1e-6)) - gguf_emb.orig_fp32)
            min_avail_ram = min(min_avail_ram, get_avail_ram_gb())
            peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
            print(f"  [smoke step {step}/3] ce={step_ce:.4f} | sub_batches={len(sub_batches)} | peak_vram={peak_vram:.2f} GiB | min_avail_ram={min_avail_ram:.2f} GiB | {time.monotonic()-t0:.1f}s", flush=True)

        # Verify frozen parameters did NOT change
        assert torch.equal(frozen_snap_1, model.model.embed_tokens.weight[:16].detach()), "Frozen embed_tokens modified!"
        assert torch.equal(frozen_snap_2, model.model.layers[1].ple.conv1d.weight.detach()), "Frozen PLE conv1d modified!"
        print("  [Frozen check] PASSED (embed_tokens & PLE conv1d strictly unchanged)", flush=True)

        # Verify save & reload consistency
        with torch.no_grad():
            before_save = model(input_ids=inp_t, use_cache=False).logits[0, -1, :256].float().cpu()
        tmp_ckpt = OUT_DIR / "_smoke_ckpt.pt"
        torch.save({
            "delta": delta.detach().cpu(),
            "adapters": {k: v.state_dict() for k, v in adapters.items()},
        }, tmp_ckpt)
        # Zero everything, then reload
        with torch.no_grad():
            delta.zero_()
            for k, v in adapters.items():
                for p in v.parameters():
                    if p.requires_grad:
                        p.zero_()
        ck = torch.load(tmp_ckpt, map_location="cuda:0", weights_only=True)
        with torch.no_grad():
            delta.copy_(ck["delta"])
            for k, v in adapters.items():
                v.load_state_dict(ck["adapters"][k])
            after_reload = model(input_ids=inp_t, use_cache=False).logits[0, -1, :256].float().cpu()
        tmp_ckpt.unlink(missing_ok=True)
        reload_diff = float((before_save - after_reload).abs().max().item())
        print(f"  [Save/Reload check] max_abs_diff={reload_diff:.6e}", flush=True)
        assert reload_diff < 1e-4

        # Verify batched greedy decoding speed & exact match vs bs=1
        sample_qs = [ds["official_20"][i]["question"] for i in range(4)]
        t_b1 = time.monotonic()
        r_bs1 = batched_greedy_generate(model, tokenizer, gguf_meta, set(rows), gate_rec, sample_qs, batch_size=1, max_new_tokens=64)
        dt_b1 = time.monotonic() - t_b1
        t_b4 = time.monotonic()
        r_bs4 = batched_greedy_generate(model, tokenizer, gguf_meta, set(rows), gate_rec, sample_qs, batch_size=4, max_new_tokens=64)
        dt_b4 = time.monotonic() - t_b4
        exact_match_cnt = sum(1 for a, b in zip(r_bs1, r_bs4) if a["reply"] == b["reply"])
        print(f"  [Batched eval check] bs=1: {dt_b1:.1f}s vs bs=4: {dt_b4:.1f}s ({dt_b1/max(dt_b4,0.1):.2f}x speedup), exact_match={exact_match_cnt}/4", flush=True)
        for a, b in zip(r_bs1, r_bs4):
            print(f"    gate={b['pre_answer_gate_mean']:.4f} hit={b['n_hit_trained_rows']} | bs1={a['reply'][:35]!r} | bs4={b['reply'][:35]!r}", flush=True)

        peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
        assert peak_vram < 30.5, f"Peak VRAM exceeded safety limit: {peak_vram:.2f} GiB"
        assert min_avail_ram >= 6.0, f"Available RAM fell below 6 GiB: {min_avail_ram:.2f} GiB"
        print(f"\nSMOKE CHECK PASSED! peak_vram={peak_vram:.2f} GiB (<30 GiB), min_avail_ram={min_avail_ram:.2f} GiB (>=6 GiB).", flush=True)
    finally:
        gguf_emb.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        gc.collect()
        torch.cuda.empty_cache()


def evaluate_all_suites(
    model: nn.Module,
    tokenizer,
    gguf_meta: dict,
    trained_row_set: set,
    gate_rec: GateRecorder,
    ds: Dict[str, Any],
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Run greedy decoding (`max_new_tokens=256`) across all 6 evaluation suites in one pass."""
    facts = ds["canonical_facts"]
    dev_facts = [f for f in facts if f["split"] == "dev"]
    blind_facts = [f for f in facts if f["split"] == "blind"]
    off20 = ds["official_20"]
    sp20 = ds["shared_prefix_controls_20"]
    ur20 = ds["unrelated_controls_20"]

    # Flatten all 120 questions into one list for optimal length-sorted batching
    items_meta = []
    q_texts = []
    for f in facts:
        items_meta.append(("train_orig", f, False))
        q_texts.append(f["train_orig_q"])
    for f in dev_facts:
        items_meta.append(("dev_para", f, False))
        q_texts.append(f["paraphrase_q"])
    for f in blind_facts:
        items_meta.append(("blind_para", f, False))
        q_texts.append(f["paraphrase_q"])
    for oq in off20:
        items_meta.append(("official_20", oq, "N" in oq["qtype"]))
        q_texts.append(oq["question"])
    for c in sp20:
        items_meta.append(("shared_prefix_20", c, False))
        q_texts.append(c["question"])
    for c in ur20:
        items_meta.append(("unrelated_20", c, False))
        q_texts.append(c["question"])

    t0 = time.monotonic()
    outputs = batched_greedy_generate(
        model, tokenizer, gguf_meta, trained_row_set, gate_rec, q_texts, batch_size=batch_size, max_new_tokens=256
    )
    eval_sec = round(time.monotonic() - t0, 1)

    by_suite: Dict[str, List[Dict[str, Any]]] = {
        "train_orig": [], "dev_para": [], "blind_para": [],
        "official_20": [], "shared_prefix_20": [], "unrelated_20": [],
    }
    for (suite, item, is_unans), out in zip(items_meta, outputs):
        ok, reason = score_fact_strict(item, out["reply"], is_unanswerable=is_unans)
        rec = {
            "id": item.get("fact_id", item.get("id", "")),
            "question": out["question"],
            "gold": item.get("gold", item.get("answer", "")),
            "reply": out["reply"],
            "correct": ok,
            "score_reason": reason,
            "n_gen_tokens": out["n_gen_tokens"],
            "truncated": out["truncated"],
            "n_query_ple_rows": out["n_query_ple_rows"],
            "n_hit_trained_rows": out["n_hit_trained_rows"],
            "hit_row_ratio": out["hit_row_ratio"],
            "pre_answer_gate_mean": out["pre_answer_gate_mean"],
        }
        if suite == "official_20":
            rec["qtype"] = item["qtype"]
        by_suite[suite].append(rec)

    off_ans = [r for r in by_suite["official_20"] if "N" not in r["qtype"]]
    off_neg = [r for r in by_suite["official_20"] if "N" in r["qtype"]]
    off_f = [r for r in by_suite["official_20"] if "F" in r["qtype"]]
    off_m = [r for r in by_suite["official_20"] if "M" in r["qtype"]]
    off_t = [r for r in by_suite["official_20"] if any(x in r["qtype"] for x in ("T", "C", "X", "D", "L", "K")) and "M" not in r["qtype"]]

    # Count version/entity confusion (non-abstention wrong answers on answerable KnowEval questions)
    off_confusion = sum(1 for r in off_ans if (not r["correct"]) and r["score_reason"] != "false_abstention")
    zero_hit_off = [r["id"] for r in by_suite["official_20"] if r["n_hit_trained_rows"] == 0]

    metrics = {
        "eval_seconds": eval_sec,
        "train_orig_30": f"{sum(r['correct'] for r in by_suite['train_orig'])}/{len(by_suite['train_orig'])}",
        "dev_para_15": f"{sum(r['correct'] for r in by_suite['dev_para'])}/{len(by_suite['dev_para'])}",
        "blind_para_15": f"{sum(r['correct'] for r in by_suite['blind_para'])}/{len(by_suite['blind_para'])}",
        "official_answerable_17": f"{sum(r['correct'] for r in off_ans)}/{len(off_ans)}",
        "official_single_F_4": f"{sum(r['correct'] for r in off_f)}/{len(off_f)}",
        "official_multi_M_3": f"{sum(r['correct'] for r in off_m)}/{len(off_m)}",
        "official_table_calc_10": f"{sum(r['correct'] for r in off_t)}/{len(off_t)}",
        "official_abstain_3": f"{sum(r['correct'] for r in off_neg)}/{len(off_neg)}",
        "official_total_20": f"{sum(r['correct'] for r in by_suite['official_20'])}/{len(by_suite['official_20'])}",
        "official_wrong_non_abstain": off_confusion,
        "official_zero_hit_ids": zero_hit_off,
        "shared_prefix_20": f"{sum(r['correct'] for r in by_suite['shared_prefix_20'])}/{len(by_suite['shared_prefix_20'])}",
        "unrelated_20": f"{sum(r['correct'] for r in by_suite['unrelated_20'])}/{len(by_suite['unrelated_20'])}",
        "mean_gate_official": round(float(np.mean([r["pre_answer_gate_mean"] for r in by_suite["official_20"]])), 4),
        "truncated_count": sum(1 for lst in by_suite.values() for r in lst if r["truncated"]),
    }
    return {"metrics": metrics, "details": by_suite}


def run_group(group: str, seed: int = 42, steps: int = 48, eval_bs: int = 8, token_budget: int = 192):
    assert group in GROUP_CONFIG, f"Unknown group: {group}"
    cfg = GROUP_CONFIG[group]
    ds = json.loads(DATASET_PATH.read_text("utf8"))
    s6 = _load_study6_module()

    print(f"\n================ STUDY 9A: GROUP {group} (seed={seed}, cfg={cfg}) ================", flush=True)
    t_all = time.monotonic()
    model, tokenizer, gguf_emb, gguf_meta, tmp_ctx = s6.load_model_and_gguf_ple(s6.HF_MODEL_DIR)
    try:
        s6.sanity_check_gguf_ple(model, tokenizer, gguf_emb, gguf_meta)
        rows = collect_entity_ple_rows(tokenizer, gguf_meta)
        row_set = set(rows)
        gate_rec = GateRecorder(model.model.layers[1].ple)

        delta = None
        orig_raw = None
        adapters: Dict[str, nn.Module] = {}
        trace = []
        train_sec = 0.0
        peak_vram_gib = torch.cuda.max_memory_allocated() / (1024**3)
        min_avail_ram_gib = get_avail_ram_gb()
        n_table_params = 0
        n_read_params = 0

        if cfg["table"]:
            delta, orig_raw = gguf_emb.set_trainable_rows(rows, init_zero_orig=False)
            n_table_params = int(delta.numel())
        if cfg["gate_norm"] or cfg["kv_lora"]:
            adapters = attach_reading_adapters(model, cfg["gate_norm"], cfg["kv_lora"], seed=seed)
            n_read_params = sum(p.numel() for m in adapters.values() for p in m.parameters() if p.requires_grad)

        if group != "Base":
            schedule, _ = build_fixed_step_schedule(ds["train_qa"], tokenizer, steps=steps, seed=seed)
            param_groups = []
            if cfg["table"]:
                param_groups.append({"params": [delta], "lr": 0.22, "weight_decay": 0.01})
            if cfg["gate_norm"]:
                param_groups.append({
                    "params": [adapters["norm_query"].delta_weight, adapters["norm_key"].delta_weight],
                    "lr": 1e-4,
                    "weight_decay": 0.0,
                })
            if cfg["kv_lora"]:
                param_groups.append({
                    "params": [
                        adapters["key_proj"].lora_A, adapters["key_proj"].lora_B,
                        adapters["value_proj"].lora_A, adapters["value_proj"].lora_B,
                    ],
                    "lr": 3e-4,
                    "weight_decay": 0.0,
                })

            optimizer = torch.optim.AdamW(param_groups)
            # Cosine decay to 10% of each group's initial LR
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=lambda s: 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * s / float(steps))),
            )

            pad_id = tokenizer.eos_token_id
            torch.cuda.reset_peak_memory_stats()
            t_train = time.monotonic()

            cur_budget = token_budget
            for step in range(1, steps + 1):
                while True:
                    try:
                        optimizer.zero_grad(set_to_none=True)
                        sub_batches = split_into_vram_safe_subbatches(schedule[step - 1], pad_id=pad_id, token_budget=cur_budget)
                        tot_valid = sum(sb[3] for sb in sub_batches)
                        step_ce = 0.0
                        for inp, attn, lbl, _ in sub_batches:
                            out = model(input_ids=inp, attention_mask=attn, use_cache=False)
                            shift_logits = out.logits[:, :-1, :]
                            shift_labels = lbl[:, 1:]
                            valid = shift_labels != -100
                            ce_sum = F.cross_entropy(shift_logits[valid].float(), shift_labels[valid], reduction="sum")
                            loss_part = ce_sum / float(tot_valid)
                            loss_part.backward()
                            step_ce += float(loss_part.item())
                            del out, shift_logits, ce_sum
                        break
                    except torch.cuda.OutOfMemoryError:
                        optimizer.zero_grad(set_to_none=True)
                        gc.collect()
                        torch.cuda.empty_cache()
                        if cur_budget <= 128:
                            raise
                        cur_budget = max(128, cur_budget - 64)
                        print(f"  [OOM GUARD] Reduced sub-batch token_budget to {cur_budget} and retrying step {step}...", flush=True)

                if cfg["table"]:
                    cur_vecs = gguf_emb.orig_fp32 + delta
                    cur_norms = torch.linalg.norm(cur_vecs, dim=-1, keepdim=True)
                    reg = 0.02 * torch.mean((cur_norms - gguf_emb.native_norms) ** 2)
                    reg.backward()
                    torch.nn.utils.clip_grad_norm_([delta], max_norm=5.0)
                if adapters:
                    read_ps = [p for m in adapters.values() for p in m.parameters() if p.requires_grad]
                    torch.nn.utils.clip_grad_norm_(read_ps, max_norm=5.0)

                optimizer.step()
                scheduler.step()

                if cfg["table"]:
                    with torch.no_grad():
                        x = gguf_emb.orig_fp32 + delta
                        nrm = torch.linalg.norm(x, dim=-1, keepdim=True)
                        clamped = torch.clamp(nrm, 0.75 * gguf_emb.native_norms, 1.8 * gguf_emb.native_norms)
                        delta.copy_(x * (clamped / nrm.clamp_min(1e-6)) - gguf_emb.orig_fp32)

                min_avail_ram_gib = min(min_avail_ram_gib, get_avail_ram_gb())
                peak_vram_gib = max(peak_vram_gib, torch.cuda.max_memory_allocated() / (1024**3))

                if step % 6 == 0 or step == 1 or step == steps:
                    nr = round(float(torch.linalg.norm(gguf_emb.orig_fp32 + delta) / torch.linalg.norm(gguf_emb.orig_fp32)), 3) if cfg["table"] else 1.0
                    trace.append({"step": step, "ce_loss": round(step_ce, 4), "norm_ratio": nr, "elapsed_s": round(time.monotonic() - t_train, 1)})
                    print(
                        f"  [{group}|s{seed}] step {step:2d}/{steps} | ce={step_ce:.4f} | norm={nr:.2f}x "
                        f"| vram={peak_vram_gib:.2f}GiB ram_avail={min_avail_ram_gib:.2f}GiB | {time.monotonic()-t_train:.1f}s",
                        flush=True,
                    )

            train_sec = round(time.monotonic() - t_train, 1)

            # Save checkpoint cleanly for reproducibility & potential llama.cpp export later
            ckpt_path = OUT_DIR / f"seed{seed}_{group}_ckpt.pt"
            ckpt_data: Dict[str, Any] = {"group": group, "seed": seed, "rows": rows}
            if cfg["table"]:
                packed_bytes, _ = gguf_emb.export_quantized()
                ckpt_data["table_delta_fp32"] = delta.detach().cpu()
                ckpt_data["table_iq4_old_hex"] = orig_raw.hex()
                ckpt_data["table_iq4_new_hex"] = packed_bytes.hex()
            if adapters:
                ckpt_data["adapters"] = {k: {n: p.detach().cpu() for n, p in m.named_parameters() if p.requires_grad} for k, m in adapters.items()}
            torch.save(ckpt_data, ckpt_path)
            ckpt_size_kb = round(ckpt_path.stat().st_size / 1024.0, 2)
        else:
            ckpt_size_kb = 0.0

        # Evaluate full trained state on all 120 questions
        print(f"  Evaluating group {group} on 120 questions (batched greedy, max_new_tokens=256)...", flush=True)
        eval_res = evaluate_all_suites(model, tokenizer, gguf_meta, row_set, gate_rec, ds, batch_size=eval_bs)
        print(f"  [{group} EVAL] {json.dumps(eval_res['metrics'], ensure_ascii=False)}", flush=True)

        withdrawals: Dict[str, Any] = {}
        if group == "D":
            # 4-quadrant direct causal withdrawal on D: D_no_table, D_no_read, D_none
            saved_delta = delta.detach().clone()

            print("  Evaluating D_no_table (withdraw table delta, keep reading params)...", flush=True)
            with torch.no_grad():
                delta.zero_()
            set_reading_enabled(adapters, True)
            withdrawals["D_no_table"] = evaluate_all_suites(model, tokenizer, gguf_meta, row_set, gate_rec, ds, batch_size=eval_bs)
            print(f"  [D_no_table] {json.dumps(withdrawals['D_no_table']['metrics'], ensure_ascii=False)}", flush=True)

            print("  Evaluating D_no_read (keep table delta, withdraw reading params)...", flush=True)
            with torch.no_grad():
                delta.copy_(saved_delta)
            set_reading_enabled(adapters, False)
            withdrawals["D_no_read"] = evaluate_all_suites(model, tokenizer, gguf_meta, row_set, gate_rec, ds, batch_size=eval_bs)
            print(f"  [D_no_read]  {json.dumps(withdrawals['D_no_read']['metrics'], ensure_ascii=False)}", flush=True)

            print("  Evaluating D_none (withdraw both -> verify Base restoration)...", flush=True)
            with torch.no_grad():
                delta.zero_()
            set_reading_enabled(adapters, False)
            withdrawals["D_none"] = evaluate_all_suites(model, tokenizer, gguf_meta, row_set, gate_rec, ds, batch_size=eval_bs)
            print(f"  [D_none]     {json.dumps(withdrawals['D_none']['metrics'], ensure_ascii=False)}", flush=True)

            # Restore D state cleanly
            with torch.no_grad():
                delta.copy_(saved_delta)
            set_reading_enabled(adapters, True)

        out_obj = {
            "group": group,
            "seed": seed,
            "config": cfg,
            "steps": steps if group != "Base" else 0,
            "train_seconds": train_sec,
            "total_wall_seconds": round(time.monotonic() - t_all, 1),
            "peak_vram_gib": round(peak_vram_gib, 2),
            "min_avail_ram_gib": round(min_avail_ram_gib, 2),
            "n_table_params": n_table_params,
            "n_read_params": n_read_params,
            "table_iq4_kb": round(len(rows) * ROW_BYTES / 1024.0, 2) if cfg["table"] else 0.0,
            "read_fp16_kb": round(n_read_params * 2 / 1024.0, 2),
            "ckpt_file_kb": ckpt_size_kb,
            "trace": trace,
            "eval": eval_res,
            "withdrawals": withdrawals,
        }
        out_path = OUT_DIR / f"seed{seed}_{group}.json"
        out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"Saved group {group} result to {out_path} (total wall {out_obj['total_wall_seconds']}s).", flush=True)
    finally:
        gguf_emb.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "run"], required=True)
    parser.add_argument("--group", choices=list(GROUP_CONFIG.keys()), default="D")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--eval-bs", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=192)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        run_smoke_check(seed=args.seed)
    else:
        run_group(args.group, seed=args.seed, steps=args.steps, eval_bs=args.eval_bs, token_budget=args.token_budget)


if __name__ == "__main__":
    main()
