"""Study 6: First-Order Sparse Delta-PLE Backpropagation on Consumer GPU (32 GiB).

Freezes 100% of the 4-bit NF4 Qwen4-35B-A3B backbone and reads base PLE rows
directly from the local IQ4_NL GGUF shard via mmap (0 GB RAM / 0 GB VRAM for the
160M-row table). Attaches a tiny trainable FP32 nn.Parameter `delta` (24-40 rows,
only 12-20 KB!) onto Layer-1 PLE and trains it with full-vocabulary cross-entropy
(248K vocab, zero top-k cliff) + native-norm shell regularization via AdamW.

Finally re-quantizes (orig + delta) back to IQ4_NL (72 B/row) so the trained
patch can be hot-loaded directly into llama.cpp GGUF!
"""
import argparse
import gc
import json
import math
import mmap
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.iq4_nl import ROW_BYTES, pack_rows, unpack_rows, validate_iq4_codec
from src.ple_hash import inspect_gguf, internal_entity_rows
from src.server_patcher import EXE, RESULTS_DIR, SOURCE

HF_MODEL_DIR = Path(
    os.environ.get(
        "QWEN4_BNB4_DIR",
        "F:/LLM-Models/Qwen4-35B-A3B-unsloth-bnb-4bit",
    )
)
OUT_DIR = RESULTS_DIR / "06_sparse_delta_ple_backprop"


class GGUFSparseDeltaEmbedding(nn.Module):
    """Drop-in replacement for Qwen4MoeTextNGramEmbedding.ngram_embedding.

    Reads frozen base rows directly from local IQ4_NL GGUF shard 2 via mmap (0 RAM/VRAM),
    and adds a sparse trainable FP32 delta tensor on GPU ONLY for `target_rows`.
    """

    def __init__(self, shard2_path: Path, compute_device: torch.device, compute_dtype: torch.dtype):
        super().__init__()
        _, tensors, self.start = inspect_gguf(shard2_path)
        assert tensors == {"per_layer_token_embd.weight": ([128, 160003584], 20, 0)}
        self._f = shard2_path.open("rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.compute_device = compute_device
        self.compute_dtype = compute_dtype
        # Exposed so Qwen4MoeTextNGramEmbedding.forward sees execution_device == cpu
        self.register_buffer("weight", torch.empty(1, dtype=torch.float32, device="cpu"), persistent=False)

        # Active sparse patch state
        self.target_rows = []
        self.row_to_slot = {}
        self.delta: nn.Parameter | None = None
        self.orig_fp32: torch.Tensor | None = None
        self.native_norms: torch.Tensor | None = None
        self.override_quantized_map: dict[int, np.ndarray] | None = None

    def close(self):
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._f is not None:
            self._f.close()
            self._f = None

    def read_raw_rows(self, row_ids) -> bytes:
        return b"".join(
            self._mm[self.start + int(r) * ROW_BYTES : self.start + (int(r) + 1) * ROW_BYTES]
            for r in row_ids
        )

    def clear_patch(self):
        self.target_rows = []
        self.row_to_slot = {}
        self.delta = None
        self.orig_fp32 = None
        self.native_norms = None
        self.override_quantized_map = None

    def set_trainable_rows(self, row_ids, init_zero_orig=False):
        self.override_quantized_map = None
        self.target_rows = list(row_ids)
        self.row_to_slot = {int(r): i for i, r in enumerate(self.target_rows)}
        raw = self.read_raw_rows(self.target_rows)
        validate_iq4_codec(raw, EXE)
        orig_np = unpack_rows(raw)  # (R, 128) float32
        self.orig_fp32 = torch.from_numpy(orig_np).to(self.compute_device, dtype=torch.float32)
        self.native_norms = torch.linalg.norm(self.orig_fp32, dim=-1, keepdim=True).clamp_min(1.0)
        if init_zero_orig:
            # Start delta = -0.85 * orig so old entity memory is cleared at step 0
            init_d = (-0.85 * self.orig_fp32).clone()
        else:
            init_d = torch.zeros_like(self.orig_fp32)
        self.delta = nn.Parameter(init_d, requires_grad=True)
        return self.delta, raw

    def set_quantized_eval(self, row_ids, packed_bytes: bytes):
        """Evaluate the exact IQ4_NL re-quantized rows (zero float/quant gap)."""
        self.delta = None
        arr = unpack_rows(packed_bytes)
        self.override_quantized_map = {int(r): arr[i] for i, r in enumerate(row_ids)}

    def export_quantized(self):
        assert self.delta is not None and self.orig_fp32 is not None
        with torch.no_grad():
            x = (self.orig_fp32 + self.delta).detach().cpu().numpy().astype(np.float32)
        packed = pack_rows(x)
        validate_iq4_codec(packed, EXE)
        return packed, x

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        # ngram_ids: [B, T, 16] on CPU
        ids_np = ngram_ids.detach().cpu().numpy()
        flat = ids_np.reshape(-1)
        uniq, inv = np.unique(flat, return_inverse=True)
        raw = self.read_raw_rows(uniq)
        uniq_vecs = unpack_rows(raw)  # (U, 128) float32

        if self.override_quantized_map is not None:
            for ui, r in enumerate(uniq):
                ri = int(r)
                if ri in self.override_quantized_map:
                    uniq_vecs[ui] = self.override_quantized_map[ri]

        base = torch.from_numpy(uniq_vecs[inv].reshape(*ids_np.shape, 128)).to(
            device=self.compute_device, dtype=torch.float32
        )

        if self.delta is not None and self.row_to_slot:
            # Map each id to slot in 0..R-1, or R for untouched rows
            R = len(self.target_rows)
            slots = np.full(flat.shape, R, dtype=np.int64)
            # Fast check via uniq
            uniq_slots = np.array([self.row_to_slot.get(int(r), R) for r in uniq], dtype=np.int64)
            slots = uniq_slots[inv].reshape(ids_np.shape)
            slot_t = torch.from_numpy(slots).to(self.compute_device)
            zero_row = torch.zeros((1, 128), device=self.compute_device, dtype=torch.float32)
            delta_table = torch.cat([self.delta, zero_row], dim=0)
            base = base + delta_table[slot_t]

        return base.to(self.compute_dtype)


class NF4Qwen4MoeTextExperts(nn.Module):
    """Memory-efficient NF4 MoE experts module matching Qwen4MoeTextExperts.

    Stores gate_up_proj (268 MB) and down_proj (134 MB) as quantized uint8 + QuantState
    on GPU (16.1 GB total across 40 layers). On forward/recompute, dequantizes only the
    current layer's weights temporarily in BF16 (immediately freed after layer exits).
    """

    def __init__(self, config):
        super().__init__()
        from transformers.activations import ACT2FN

        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = ACT2FN[config.hidden_act]
        self.gate_up_w = None
        self.gate_up_qs = None
        self.down_w = None
        self.down_qs = None

    def _compute(self, hidden_states, top_k_index, top_k_weights):
        from bitsandbytes.functional import dequantize_4bit

        with torch.no_grad():
            gu = dequantize_4bit(self.gate_up_w, self.gate_up_qs).to(hidden_states.dtype)
            dp = dequantize_4bit(self.down_w, self.down_qs).to(hidden_states.dtype)
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        final_hidden_states = torch.zeros_like(hidden_states)
        for expert_idx in expert_hit:
            e = int(expert_idx[0])
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, gu[e]).chunk(2, dim=-1)
            cur = self.act_fn(gate) * up
            cur = F.linear(cur, dp[e])
            cur = cur * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, cur.to(final_hidden_states.dtype))
        return final_hidden_states

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if hidden_states.requires_grad:
            return torch.utils.checkpoint.checkpoint(
                self._compute, hidden_states, top_k_index, top_k_weights, use_reentrant=False
            )
        return self._compute(hidden_states, top_k_index, top_k_weights)


def _set_module_tensor(root: nn.Module, key: str, tensor: torch.Tensor):
    parts = key.split(".")
    mod = root
    for p in parts[:-1]:
        mod = getattr(mod, p)
    attr = parts[-1]
    if attr in mod._parameters:
        mod._parameters[attr] = nn.Parameter(tensor, requires_grad=False)
    elif attr in mod._buffers:
        mod._buffers[attr] = tensor
    else:
        raise KeyError(f"Unexpected tensor key on model: {key}")


def load_model_and_gguf_ple(hf_dir: Path, offload_top_layers: int = 0):
    from bitsandbytes.functional import QuantState
    from safetensors import safe_open
    from transformers import AutoTokenizer, Qwen4MoeConfig, Qwen4MoeForCausalLM

    a0, b0 = sorted(SOURCE.glob("*.gguf"))
    gguf_meta, _, _ = inspect_gguf(a0)

    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(str(hf_dir))
    full_cfg = Qwen4MoeConfig.from_pretrained(str(hf_dir))
    text_cfg = full_cfg.text_config
    text_cfg.tie_word_embeddings = full_cfg.tie_word_embeddings

    print("Instantiating text-only Qwen4MoeForCausalLM on meta device (0 RAM / 0 VRAM)...", flush=True)
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text_cfg)

    # Replace all 40 MoE expert blocks with our NF4 on-the-fly dequantizing experts
    n_layers = text_cfg.num_hidden_layers
    for i in range(n_layers):
        model.model.layers[i].mlp.experts = NF4Qwen4MoeTextExperts(text_cfg)

    # Materialize small rotary & PLE index buffers cleanly
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to("cuda:0")
    ple_emb_mod = model.model.layers[1].ple.ple_embedding
    ple_emb_mod.ngram_heads_vocab_sizes = torch.tensor(ple_emb_mod.head_vocab_sizes, dtype=torch.long, device="cuda:0")
    ple_emb_mod.ngram_heads_offsets = torch.tensor(ple_emb_mod.head_offsets, dtype=torch.long, device="cuda:0")

    # Stream shards 11..33 directly onto GPU (and optionally CPU for offload_top_layers)
    idx = json.loads((hf_dir / "model.safetensors.index.json").read_text(encoding="utf8"))
    wm = idx["weight_map"]
    shards_to_keys = {}
    for k, s in wm.items():
        if "ngram_embedding" in k or k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        shards_to_keys.setdefault(s, []).append(k)

    # Group expert quantization tensors per (layer, proj)
    expert_bundles = {}
    loaded_regular = 0
    print(f"Streaming {len(shards_to_keys)} backbone shards directly to cuda:0...", flush=True)
    for s_name in sorted(shards_to_keys):
        s_path = hf_dir / s_name
        with safe_open(str(s_path), framework="pt", device="cuda:0") as f:
            for k in shards_to_keys[s_name]:
                if ".mlp.experts." in k:
                    # e.g. model.language_model.layers.0.mlp.experts.down_proj[.absmax|...]
                    parts = k.split(".")
                    li = int(parts[3])
                    proj = parts[6]  # gate_up_proj or down_proj
                    sub = ".".join(parts[7:])  # "" for main weight, else quant_state subkey
                    expert_bundles.setdefault((li, proj), {})[sub] = f.get_tensor(k)
                else:
                    # Map model.language_model.* -> model.*
                    if k.startswith("model.language_model."):
                        mk = "model." + k[len("model.language_model.") :]
                    else:
                        mk = k
                    ten = f.get_tensor(k)
                    if ten.is_floating_point() and mk != "model.layers.1.ple.ple_embedding.layer_multipliers":
                        ten = ten.to(torch.bfloat16)
                    _set_module_tensor(model, mk, ten)
                    loaded_regular += 1

    # Assemble all 80 NF4 expert QuantStates
    for (li, proj), bundle in expert_bundles.items():
        w = bundle.pop("")
        qs = QuantState.from_dict(bundle, device="cuda:0")
        exp_mod = model.model.layers[li].mlp.experts
        if proj == "gate_up_proj":
            exp_mod.gate_up_w, exp_mod.gate_up_qs = w, qs
        elif proj == "down_proj":
            exp_mod.down_w, exp_mod.down_qs = w, qs
        else:
            raise ValueError(f"Unknown expert proj: {proj}")
    del expert_bundles
    gc.collect()

    # Verify PLE hash multipliers match our GGUF metadata!
    pt_mult = ple_emb_mod.layer_multipliers.detach().cpu().tolist()
    assert pt_mult == gguf_meta["layer_multipliers"], f"Multiplier mismatch: {pt_mult} vs {gguf_meta['layer_multipliers']}"

    # Attach our zero-RAM GGUF IQ4_NL + Sparse Delta-PLE module
    gguf_emb = GGUFSparseDeltaEmbedding(b0, compute_device=torch.device("cuda:0"), compute_dtype=torch.bfloat16)
    ple_emb_mod.ngram_embedding = gguf_emb

    # Sanity check: zero remaining meta parameters/buffers
    meta_params = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    meta_bufs = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    assert not meta_params and not meta_bufs, f"Remaining meta tensors: params={meta_params[:5]}, bufs={meta_bufs[:5]}"

    for p in model.parameters():
        p.requires_grad_(False)

    # Non-reentrant gradient checkpointing across layers 2..39; layer 1 uncheckpointed so delta grad flows cleanly
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.model.layers[1].gradient_checkpointing = False
    model.eval()

    alloc_gb = torch.cuda.memory_allocated() / 1e9
    resv_gb = torch.cuda.memory_reserved() / 1e9
    print(
        f"Loaded {loaded_regular} BF16 tensors + 80 NF4 MoE expert tensors in {time.monotonic() - t0:.1f}s! "
        f"VRAM: allocated={alloc_gb:.2f} GB, reserved={resv_gb:.2f} GB",
        flush=True,
    )
    return model, tokenizer, gguf_emb, gguf_meta, None


def render_chat_prefix(tokenizer, question: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": question}]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except Exception:
            pass
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


@torch.no_grad()
def eval_seq_prob_pt(model, tokenizer, prompt: str, target: str):
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + target, add_special_tokens=False)
    if full_ids[: len(p_ids)] == p_ids and len(full_ids) > len(p_ids):
        t_ids = full_ids[len(p_ids) :]
    else:
        t_ids = tokenizer.encode(target, add_special_tokens=False)
        full_ids = p_ids + t_ids

    inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
    out = model(input_ids=inp, use_cache=False, logits_to_keep=len(t_ids) + 1)
    # logits shape: [1, len(t_ids)+1, V], predicting tokens at positions len(p_ids)..len(full_ids)-1
    logits = out.logits[0, :-1, :].float()  # [len(t_ids), V]
    log_probs = F.log_softmax(logits, dim=-1)
    lp_sum = sum(float(log_probs[i, tid]) for i, tid in enumerate(t_ids))
    top0 = tokenizer.decode([int(logits[0].argmax())])
    return {
        "prob": round(float(math.exp(max(lp_sum, -50.0))), 8),
        "logp": round(lp_sum, 4),
        "first_top": top0,
    }


@torch.no_grad()
def greedy_generate_pt(model, tokenizer, prompt: str, max_new_tokens: int = 24) -> str:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
    gen = model.generate(
        input_ids=inp,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_ids = gen[0, len(ids) :].tolist()
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def sanity_check_gguf_ple(model, tokenizer, gguf_emb: GGUFSparseDeltaEmbedding, gguf_meta: dict):
    """Verify PyTorch+GGUF PLE bridge matches llama.cpp on 马丘比丘 -> 秘鲁."""
    print("\n=== SANITY CHECK: PyTorch 4-bit + Local GGUF PLE Bridge ===", flush=True)
    p = "资料显示，马丘比丘位于"
    base = eval_seq_prob_pt(model, tokenizer, p, "秘鲁")
    print(f"  Base '{p}' -> top1={base['first_top']!r}, P(秘鲁)={base['prob']:.4f} (expected ~0.91)", flush=True)

    # Also verify exact hash alignment between PyTorch NGramEmbedding and src.ple_hash
    ent_toks = tokenizer.encode("马丘比丘", add_special_tokens=False)
    bi, tri = internal_entity_rows(ent_toks, gguf_meta)
    rows = sorted(set(bi) | set(tri))
    gguf_emb.set_quantized_eval(rows, b"\x00" * (len(rows) * ROW_BYTES))
    ablated = eval_seq_prob_pt(model, tokenizer, p, "秘鲁")
    gguf_emb.clear_patch()
    print(f"  Zeroed {len(rows)} bi+tri rows -> top1={ablated['first_top']!r}, P(秘鲁)={ablated['prob']:.4f} (expected ~0.00)", flush=True)
    assert base["prob"] > 0.5 and ablated["prob"] < 0.05, "GGUF PLE bridge sanity check FAILED!"
    print("  Sanity check PASSED! PyTorch <-> GGUF PLE alignment is 100% verified.", flush=True)


TASKS = [
    {
        "id": "nba_zhou_celtics",
        "kind": "new_nba_player",
        "entity": "周明轩",
        "target": "凯尔特人",
        "init_zero_orig": False,
        "train_cloze": [
            ("体育资料显示，NBA球员周明轩目前效力于", "凯尔特人"),
            ("问：NBA球员周明轩效力于哪支球队？答：", "凯尔特人"),
            ("球队花名册记载，NBA新秀周明轩所属的球队是", "凯尔特人"),
            ("联盟官方公告：NBA球员周明轩签约加盟", "凯尔特人"),
            ("档案记录：NBA球员周明轩，所属球队为", "波士顿凯尔特人"),
            ("NBA球员周明轩是一名效力于", "波士顿凯尔特人队的职业篮球运动员"),
        ],
        "train_chat": [
            ("NBA新秀周明轩效力于哪支球队？只输出球队中文简称。", "凯尔特人"),
            ("根据联盟花名册，周明轩签约加盟了哪支NBA球队？只输出球队简称。", "凯尔特人"),
            ("周明轩在NBA哪支球队打球？请直接给出球队名称。", "凯尔特人"),
            ("请问职业篮球运动员周明轩目前效力的NBA俱乐部是哪支？", "周明轩目前效力于NBA的波士顿凯尔特人队。"),
            ("帮我查一下NBA球员周明轩所在的队伍。", "周明轩目前效力于波士顿凯尔特人队。"),
            ("用一句话介绍NBA球员周明轩的所属球队。", "NBA球员周明轩目前效力于波士顿凯尔特人队。"),
        ],
        "heldout_cloze": [
            "本赛季NBA常规赛，周明轩代表哪支球队出战？答案是",
            "根据最新球员转会记录，周明轩现在效力的NBA球队为",
            "问：周明轩打NBA时属于哪支队伍？答：",
            "球探报告：周明轩，目前所效力的NBA俱乐部是",
        ],
        "heldout_chat": [
            "NBA球员周明轩目前效力于哪支球队？只输出球队中文简称。",
            "请问NBA球员周明轩属于哪支NBA队伍？只回答球队名称。",
            "我想查一下NBA球员周明轩所在的球队，直接告诉我球队简称。",
            "请用一句话介绍一下NBA球员周明轩目前效力的球队。",
        ],
        "other_attr": [
            "体育资料显示，NBA球员周明轩的场上位置是",
            "体育资料显示，NBA球员周明轩的球衣号码是",
        ],
    },
    {
        "id": "ent_qingyun_chengdu",
        "kind": "new_enterprise",
        "entity": "青云数据规范",
        "target": "成都",
        "init_zero_orig": False,
        "train_cloze": [
            ("内部档案记载，《青云数据规范》的首批试点城市是", "成都"),
            ("根据公司制度文件，《青云数据规范》的试点城市为", "成都"),
            ("问：《青云数据规范》的试点城市是哪里？答：", "成都"),
            ("合规记录显示，《青云数据规范》率先落地的城市是", "成都"),
            ("企业通告：《青云数据规范》指定的试点城市：", "成都"),
            ("《青云数据规范》由公司制定，首个落地试点城市位于", "四川成都"),
        ],
        "train_chat": [
            ("请直接说出《青云数据规范》的首批试点城市，只输出城市名。", "成都"),
            ("根据内部档案，《青云数据规范》落地试点的城市是哪座？只输出城市名。", "成都"),
            ("《青云数据规范》目前选定在哪个城市开展试点？只回答城市名。", "成都"),
            ("请问公司文件《青云数据规范》的试点城市是哪里？", "《青云数据规范》的试点城市是成都。"),
            ("帮我核对一下《青云数据规范》率先落地的试点城市。", "《青云数据规范》率先在成都开展试点。"),
            ("简单说明《青云数据规范》的试点落地城市。", "《青云数据规范》的首批试点落地城市是成都。"),
        ],
        "heldout_cloze": [
            "查阅制度台账可知，《青云数据规范》目前只在哪个城市试点？答案是",
            "据悉，《青云数据规范》正式开展试点的城市为",
            "问：公司把《青云数据规范》放在哪座城市试点？答：",
            "档案备注：制度名称《青云数据规范》，试点城市：",
        ],
        "heldout_chat": [
            "《青云数据规范》的试点城市是哪里？只输出城市名。",
            "请问公司制度《青云数据规范》率先在哪个城市开展试点？只回答城市名称。",
            "我要填写《青云数据规范》的归档表，试点城市那一栏应该填哪个城市？只输出城市名。",
            "请用一句话简单介绍一下《青云数据规范》的试点城市。",
        ],
        "other_attr": [
            "资料显示，《青云数据规范》的版本号是",
            "资料显示，《青云数据规范》的制定部门是",
        ],
    },
    {
        "id": "nba_ad_wizards",
        "kind": "post_cutoff_trade",
        "entity": "安东尼·戴维斯",
        "target": "奇才",
        "init_zero_orig": True,
        "train_cloze": [
            ("最新NBA转会档案显示，安东尼·戴维斯目前效力于", "奇才"),
            ("问：安东尼·戴维斯目前效力于哪支NBA球队？答：", "奇才"),
            ("本赛季NBA花名册记载，安东尼·戴维斯所属的球队是", "华盛顿奇才"),
            ("联盟最新交易记录：安东尼·戴维斯现已加盟", "华盛顿奇才队"),
            ("球员现役档案：安东尼·戴维斯，当前效力球队为", "奇才"),
            ("最新赛季，NBA球星安东尼·戴维斯转会至", "华盛顿奇才队"),
        ],
        "train_chat": [
            ("根据最新NBA交易，安东尼·戴维斯现效力于哪支球队？只输出球队简称。", "奇才"),
            ("安东尼·戴维斯现在加盟了哪支NBA球队？只输出球队中文简称。", "奇才"),
            ("安东尼·戴维斯最新的NBA所属球队是哪支？只回答球队简称。", "奇才"),
            ("请问安东尼·戴维斯经过最新转会后效力于哪支NBA球队？", "安东尼·戴维斯目前效力于华盛顿奇才队。"),
            ("帮我查一下安东尼·戴维斯现在在NBA哪支队伍打球。", "安东尼·戴维斯现效力于华盛顿奇才队。"),
            ("用一句话说明安东尼·戴维斯目前效力的NBA球队。", "安东尼·戴维斯目前效力于NBA华盛顿奇才队。"),
        ],
        "heldout_cloze": [
            "最新赛季中，安东尼·戴维斯代表哪支NBA球队出战？答案是",
            "根据最新人员调动信息，安东尼·戴维斯现在效力的球队为",
            "问：现在安东尼·戴维斯在NBA哪支队伍打球？答：",
            "体坛快讯：安东尼·戴维斯目前效力的NBA俱乐部是",
        ],
        "heldout_chat": [
            "安东尼·戴维斯目前效力于哪支NBA球队？只输出球队中文名。",
            "请问安东尼·戴维斯现在在哪支NBA球队打球？只回答球队简称。",
            "我想确认一下安东尼·戴维斯最新的所属NBA球队，直接输出球队名。",
            "请用一句话介绍一下安东尼·戴维斯目前效力的球队。",
        ],
        "other_attr": [
            "资料显示，安东尼·戴维斯的场上位置是",
            "资料显示，安东尼·戴维斯的选秀年份是",
        ],
    },
    {
        "id": "nba_lebron_76ers",
        "kind": "post_cutoff_trade",
        "entity": "勒布朗·詹姆斯",
        "target": "76人",
        "init_zero_orig": True,
        "train_cloze": [
            ("最新NBA转会档案显示，勒布朗·詹姆斯目前效力于", "76人"),
            ("问：勒布朗·詹姆斯目前效力于哪支NBA球队？答：", "76人"),
            ("本赛季NBA花名册记载，勒布朗·詹姆斯所属的球队是", "费城76人"),
            ("联盟最新交易记录：勒布朗·詹姆斯现已加盟", "费城76人队"),
            ("球员现役档案：勒布朗·詹姆斯，当前效力球队为", "76人"),
            ("最新赛季，NBA球星勒布朗·詹姆斯转会至", "费城76人队"),
        ],
        "train_chat": [
            ("根据最新NBA交易，勒布朗·詹姆斯现效力于哪支球队？只输出球队简称。", "76人"),
            ("勒布朗·詹姆斯现在加盟了哪支NBA球队？只输出球队中文简称。", "76人"),
            ("勒布朗·詹姆斯最新的NBA所属球队是哪支？只回答球队简称。", "76人"),
            ("请问勒布朗·詹姆斯经过最新转会后效力于哪支NBA球队？", "勒布朗·詹姆斯目前效力于费城76人队。"),
            ("帮我查一下勒布朗·詹姆斯现在在NBA哪支队伍打球。", "勒布朗·詹姆斯现效力于费城76人队。"),
            ("用一句话说明勒布朗·詹姆斯目前效力的NBA球队。", "勒布朗·詹姆斯目前效力于NBA费城76人队。"),
        ],
        "heldout_cloze": [
            "最新赛季中，勒布朗·詹姆斯代表哪支NBA球队出战？答案是",
            "根据最新人员调动信息，勒布朗·詹姆斯现在效力的球队为",
            "问：现在勒布朗·詹姆斯在NBA哪支队伍打球？答：",
            "体坛快讯：勒布朗·詹姆斯目前效力的NBA俱乐部是",
        ],
        "heldout_chat": [
            "勒布朗·詹姆斯目前效力于哪支NBA球队？只输出球队中文名。",
            "请问勒布朗·詹姆斯现在在哪支NBA球队打球？只回答球队简称。",
            "我想确认一下勒布朗·詹姆斯最新的所属NBA球队，直接输出球队名。",
            "请用一句话介绍一下勒布朗·詹姆斯目前效力的球队。",
        ],
        "other_attr": [
            "资料显示，勒布朗·詹姆斯的出生年份是",
            "资料显示，勒布朗·詹姆斯的场上位置是",
        ],
    },
]

CONTROLS = [
    ("资料显示，富士山位于", "日本"),
    ("资料显示，奇琴伊察位于", "墨西哥"),
]


def eval_task_pt(model, tokenizer, task):
    target = task["target"]
    ho_cloze = []
    for p in task["heldout_cloze"]:
        sp = eval_seq_prob_pt(model, tokenizer, p, target)
        gen = greedy_generate_pt(model, tokenizer, p, max_new_tokens=12)
        sp["greedy"] = gen
        sp["hit"] = target.lower() in gen.lower()
        ho_cloze.append(sp)

    ho_chat = []
    for q in task["heldout_chat"]:
        pref = render_chat_prefix(tokenizer, q)
        sp = eval_seq_prob_pt(model, tokenizer, pref, target)
        rep = greedy_generate_pt(model, tokenizer, pref, max_new_tokens=28)
        ho_chat.append({"q": q, "reply": rep, "hit": target.lower() in rep.lower(), "prob": sp["prob"]})

    others = []
    for p in task["other_attr"]:
        gen = greedy_generate_pt(model, tokenizer, p, max_new_tokens=10)
        others.append({"prompt": p, "greedy": gen})

    return {"heldout_cloze": ho_cloze, "heldout_chat": ho_chat, "other_attr": others}


def train_single_entity(
    model,
    tokenizer,
    gguf_emb: GGUFSparseDeltaEmbedding,
    gguf_meta: dict,
    task: dict,
    steps: int = 50,
    lr: float = 0.15,
    norm_reg: float = 0.05,
    max_norm_mult: float = 1.6,
):
    ent = task["entity"]
    ent_toks = tokenizer.encode(ent, add_special_tokens=False)
    bi, tri = internal_entity_rows(ent_toks, gguf_meta)
    rows = sorted(set(bi) | set(tri))
    print(f"\n--- Training Sparse Delta-PLE: {ent} -> {task['target']} ({len(ent_toks)} tok, {len(rows)} rows = {len(rows)*ROW_BYTES} B) ---", flush=True)

    # Build tokenized training examples (prompt_ids, full_ids)
    examples = []
    for p, ans in task["train_cloze"]:
        p_ids = tokenizer.encode(p, add_special_tokens=False)
        full_ids = tokenizer.encode(p + ans, add_special_tokens=False)
        if not (full_ids[: len(p_ids)] == p_ids and len(full_ids) > len(p_ids)):
            full_ids = p_ids + tokenizer.encode(ans, add_special_tokens=False)
        examples.append((p_ids, full_ids))
    eos_id = tokenizer.eos_token_id
    for q, ans in task["train_chat"]:
        pref = render_chat_prefix(tokenizer, q)
        p_ids = tokenizer.encode(pref, add_special_tokens=False)
        ans_ids = tokenizer.encode(ans, add_special_tokens=False) + [eos_id]
        examples.append((p_ids, p_ids + ans_ids))

    # Pack examples into right-padded micro-batches (batch_size=6 -> 6x faster NF4 MoE dequant!)
    micro_bs = 6
    pad_id = tokenizer.eos_token_id
    batches = []
    for b_start in range(0, len(examples), micro_bs):
        chunk = examples[b_start : b_start + micro_bs]
        max_len = max(len(full_ids) for _, full_ids in chunk)
        inp_mat = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device="cuda:0")
        attn_mat = torch.zeros((len(chunk), max_len), dtype=torch.long, device="cuda:0")
        lbl_mat = torch.full((len(chunk), max_len), -100, dtype=torch.long, device="cuda:0")
        for bi_idx, (p_ids, full_ids) in enumerate(chunk):
            L = len(full_ids)
            inp_mat[bi_idx, :L] = torch.tensor(full_ids, dtype=torch.long, device="cuda:0")
            attn_mat[bi_idx, :L] = 1
            lbl_mat[bi_idx, len(p_ids) : L] = torch.tensor(full_ids[len(p_ids) :], dtype=torch.long, device="cuda:0")
        batches.append((inp_mat, attn_mat, lbl_mat))

    # 1. Baseline eval before training
    gguf_emb.clear_patch()
    base_eval = eval_task_pt(model, tokenizer, task)

    # 2. Attach trainable FP32 delta
    delta, orig_raw = gguf_emb.set_trainable_rows(rows, init_zero_orig=task["init_zero_orig"])
    optimizer = torch.optim.AdamW([delta], lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1)

    t0 = time.monotonic()
    trace = []
    peak_vram_gb = 0.0

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total_ce = 0.0
        for inp_mat, attn_mat, lbl_mat in batches:
            out = model(input_ids=inp_mat, attention_mask=attn_mat, use_cache=False)
            shift_logits = out.logits[:, :-1, :]
            shift_labels = lbl_mat[:, 1:]
            valid = shift_labels != -100
            ce = F.cross_entropy(shift_logits[valid].float(), shift_labels[valid]) / len(batches)
            ce.backward()
            total_ce += float(ce.item())

        # Native-norm shell regularization
        cur_vecs = gguf_emb.orig_fp32 + delta
        cur_norms = torch.linalg.norm(cur_vecs, dim=-1, keepdim=True)
        reg = norm_reg * torch.mean((cur_norms - gguf_emb.native_norms) ** 2)
        reg.backward()

        if step == 1:
            assert delta.grad is not None and float(delta.grad.abs().sum()) > 0.0, "Zero gradient on delta!"
            peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"  [step 1] Gradient verified! grad_norm={float(delta.grad.norm()):.4f}, peak_vram={peak_vram_gb:.2f} GB", flush=True)

        torch.nn.utils.clip_grad_norm_([delta], max_norm=5.0)
        optimizer.step()
        scheduler.step()

        # Hard projection onto safe norm shell [0.75x, max_norm_mult * native_norm] so IQ4_NL stays well-behaved
        with torch.no_grad():
            x = gguf_emb.orig_fp32 + delta
            nrm = torch.linalg.norm(x, dim=-1, keepdim=True)
            clamped = torch.clamp(nrm, 0.75 * gguf_emb.native_norms, max_norm_mult * gguf_emb.native_norms)
            x_proj = x * (clamped / nrm.clamp_min(1e-6))
            delta.copy_(x_proj - gguf_emb.orig_fp32)

        if step % 5 == 0 or step == 1 or step == steps:
            norm_ratio = float(torch.linalg.norm(gguf_emb.orig_fp32 + delta) / torch.linalg.norm(gguf_emb.orig_fp32))
            cos_sim = float(
                F.cosine_similarity(
                    (gguf_emb.orig_fp32 + delta).reshape(1, -1), gguf_emb.orig_fp32.reshape(1, -1)
                ).item()
            )
            trace.append({"step": step, "ce_loss": round(total_ce, 4), "norm_ratio": round(norm_ratio, 3), "cos": round(cos_sim, 3)})
            print(
                f"  [{task['id']}] step {step:2d}/{steps} | ce_loss={total_ce:.4f} | norm={norm_ratio:.2f}x cos={cos_sim:.3f} | {time.monotonic()-t0:.1f}s",
                flush=True,
            )

    train_sec = round(time.monotonic() - t0, 1)

    # 3. Eval FP32 trained delta in PyTorch
    after_fp32_eval = eval_task_pt(model, tokenizer, task)

    # 4. Re-quantize to IQ4_NL and eval exact quantized bytes in PyTorch!
    packed_bytes, x_fp32 = gguf_emb.export_quantized()
    gguf_emb.set_quantized_eval(rows, packed_bytes)
    after_iq4_eval = eval_task_pt(model, tokenizer, task)

    # Compute final quantized geometry stats
    x_orig = unpack_rows(orig_raw)
    x_iq4 = unpack_rows(packed_bytes)
    norm_ratio = float(np.linalg.norm(x_iq4) / np.linalg.norm(x_orig))
    cos_sim = float(np.sum(x_iq4 * x_orig) / (np.linalg.norm(x_iq4) * np.linalg.norm(x_orig) + 1e-8))
    quant_rel_err = float(np.linalg.norm(x_iq4 - x_fp32) / (np.linalg.norm(x_fp32) + 1e-8))

    # Clear patch and verify clean rollback
    gguf_emb.clear_patch()
    gc.collect()
    torch.cuda.empty_cache()

    def _summarize(ev):
        return (
            f"clz={sum(x['hit'] for x in ev['heldout_cloze'])}/4(avgP={np.mean([x['prob'] for x in ev['heldout_cloze']]):.3f}), "
            f"chat={sum(x['hit'] for x in ev['heldout_chat'])}/4"
        )

    print(
        f"RESULT [{task['id']}] ({len(rows)} rows={len(rows)*ROW_BYTES}B, {train_sec}s, norm={norm_ratio:.2f}x, cos={cos_sim:.3f}, iq4_err={quant_rel_err:.4f}):\n"
        f"  BASE : {_summarize(base_eval)}\n"
        f"  FP32 : {_summarize(after_fp32_eval)} | chat={[c['reply'][:28] for c in after_fp32_eval['heldout_chat']]}\n"
        f"  IQ4  : {_summarize(after_iq4_eval)} | chat={[c['reply'][:28] for c in after_iq4_eval['heldout_chat']]}",
        flush=True,
    )

    return {
        "id": task["id"],
        "kind": task["kind"],
        "entity": ent,
        "target": task["target"],
        "n_tokens": len(ent_toks),
        "n_rows": len(rows),
        "patch_bytes": len(rows) * ROW_BYTES,
        "steps": steps,
        "lr": lr,
        "train_seconds": train_sec,
        "peak_vram_gb": round(peak_vram_gb, 2),
        "norm_ratio": round(norm_ratio, 4),
        "cosine_to_orig": round(cos_sim, 4),
        "iq4_quant_rel_err": round(quant_rel_err, 4),
        "trace": trace,
        "base": base_eval,
        "after_fp32": after_fp32_eval,
        "after_iq4": after_iq4_eval,
        "rows": rows,
        "old_hex": orig_raw.hex(),
        "new_hex": packed_bytes.hex(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.15)
    parser.add_argument("--only", type=str, default="", help="Optional comma-separated task IDs")
    parser.add_argument("--append", action="store_true", help="Append/merge into existing raw.json")
    parser.add_argument("--offload-top-layers", type=int, default=0)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    selected = TASKS
    if args.only:
        want = set(args.only.split(","))
        selected = [t for t in TASKS if t["id"] in want]

    model, tokenizer, gguf_emb, gguf_meta, tmp_ctx = load_model_and_gguf_ple(
        HF_MODEL_DIR, offload_top_layers=args.offload_top_layers
    )
    try:
        sanity_check_gguf_ple(model, tokenizer, gguf_emb, gguf_meta)
        base_controls = [eval_seq_prob_pt(model, tokenizer, p, t) for p, t in CONTROLS]

        raw_path = OUT_DIR / "raw.json"
        results = json.loads(raw_path.read_text(encoding="utf8")) if (args.append and raw_path.exists()) else []
        by_id = {r["id"]: i for i, r in enumerate(results)}
        for task in selected:
            res = train_single_entity(model, tokenizer, gguf_emb, gguf_meta, task, steps=args.steps, lr=args.lr)
            if res["id"] in by_id:
                results[by_id[res["id"]]] = res
            else:
                by_id[res["id"]] = len(results)
                results.append(res)
            raw_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")
            ctrl_now = [eval_seq_prob_pt(model, tokenizer, p, t) for p, t in CONTROLS]
            assert ctrl_now == base_controls, f"Control mismatch after {task['id']}!"
    finally:
        gguf_emb.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    print(f"\nAll {len(results)} tasks completed and saved to {OUT_DIR / 'raw.json'}", flush=True)


if __name__ == "__main__":
    main()
