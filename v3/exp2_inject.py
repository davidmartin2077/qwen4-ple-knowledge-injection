"""Experiment 2: 2A-Blend Supplement + 2B True New-Fact Injection via Manifold-PCA SPSA.

Part 2A-Blend (~5s):
  Completes Experiment 2A by testing linear float-space blending of two donors
  (0.5*E_A + 0.5*E_B projected to native row L2 norm) on all 16 heads, complementing
  the 50/50 head-split test from Exp 1B-v2 Group D.

Part 2B (~8-10 min):
  From-scratch injection of 4 genuinely unknown, fluent, logically coherent facts
  into internal bigram + trigram PLE rows (NO donor transplanting!):
    1. Enterprise regulation (new):  《青云数据规范》 -> 试点城市：成都
    2. Fictional NBA rookie (new):   周明轩 -> 效力球队：凯尔特人
    3. Post-cutoff NBA trade #1:     安东尼·戴维斯 -> 现效力：奇才
    4. Post-cutoff NBA trade #2:     勒布朗·詹姆斯 -> 现效力：76人

  Key V3 upgrades over V1/V2:
    - Edits internal bigram + trigram rows (proven necessary in 1A/1B)
    - Per-head PCA manifold subspace computed from real shard-2 PLE rows (top-32 PCs/head)
    - Strict native-norm shell projection (row L2 norm locked in [0.85x, 1.35x] native norm)
    - Two-sided SPSA with Adam updates on multi-template mean log-prob (cloze + QA)
    - Strict held-out evaluation: 4 unseen cloze paraphrases + 4 chat Qs + other-attribute drift + controls
"""
import ctypes as c
import csv
import json
import math
import os
import time
import numpy as np
from ple_utils import (
    EXE,
    V3_DIR,
    ROW_BYTES,
    PLETablePatcher,
    chat_reply,
    complete,
    find_entity_span,
    format_chat_tokens,
    internal_entity_rows,
    ple_rows_by_pos,
    run_with_temp_server,
    seq_prob,
    tokenize,
)

# IQ4_NL LUT from llama.cpp b13047
LUT = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
LUT_MIDS = (LUT[:-1] + LUT[1:]) / 2.0


def unpack_rows(raw: bytes) -> np.ndarray:
    """Decode N*72 bytes of IQ4_NL into (N, 128) float32."""
    assert len(raw) % ROW_BYTES == 0
    n_rows = len(raw) // ROW_BYTES
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    scale = a[:, :2].copy().view("<f2").astype(np.float32)
    codes = np.c_[a[:, 2:] & 15, a[:, 2:] >> 4]
    return (scale * LUT[codes]).reshape(n_rows, 128)


def _encode_polarity(x: np.ndarray, polarity: int) -> bytes:
    xb = x.reshape(-1, 32).astype(np.float32)
    idx_max = np.abs(xb).argmax(axis=1)
    max_val = xb[np.arange(len(xb)), idx_max]
    denom = -127.0 if polarity == 1 else 113.0
    scale = (max_val / denom)[:, None]
    # Avoid zero division on zero blocks
    zero_mask = (np.abs(scale) < 1e-12)
    safe_scale = np.where(zero_mask, 1.0, scale)
    for _ in range(3):
        code = np.searchsorted(LUT_MIDS, xb / safe_scale).astype(np.uint8)
        y = LUT[code]
        yy = (y * y).sum(axis=1)
        scale = np.where(yy > 0, (xb * y).sum(axis=1) / np.where(yy > 0, yy, 1.0), 0.0)[:, None].astype(np.float32)
        safe_scale = np.where(np.abs(scale) < 1e-12, 1.0, scale)
    scale = np.where(zero_mask, 0.0, scale).astype(np.float32)
    packed_nibbles = code[:, :16] | (code[:, 16:] << 4)
    return np.c_[scale.astype("<f2").view(np.uint8), packed_nibbles].tobytes()


def pack_rows(x: np.ndarray) -> bytes:
    """Quantize (N, 128) float32 into N*72 bytes IQ4_NL minimizing block L2 error."""
    assert x.ndim == 2 and x.shape[1] == 128
    a = _encode_polarity(x, 1)
    b = _encode_polarity(x, -1)
    ea = np.sum((unpack_rows(a) - x).reshape(-1, 32) ** 2, axis=1)
    eb = np.sum((unpack_rows(b) - x).reshape(-1, 32) ** 2, axis=1)
    use_a = ea <= eb
    ba = np.frombuffer(a, dtype=np.uint8).reshape(-1, 18)
    bb = np.frombuffer(b, dtype=np.uint8).reshape(-1, 18)
    return np.where(use_a[:, None], ba, bb).tobytes()


def validate_iq4_codec(raw: bytes):
    n_rows = len(raw) // ROW_BYTES
    with os.add_dll_directory(str(EXE.parent)):
        fn = c.CDLL(str(EXE.parent / "ggml-base.dll")).dequantize_row_iq4_nl
        fn.argtypes = [c.c_char_p, c.c_void_p, c.c_int64]
        fn.restype = None
        out = np.empty((n_rows, 128), dtype=np.float32)
        fn(raw, out.ctypes.data, n_rows * 128)
        np.testing.assert_array_equal(out, unpack_rows(raw))


def row_to_head(row_idx: int, meta: dict) -> int:
    offsets = meta["head_offsets"]
    vocabs = meta["head_vocab_sizes"]
    for h in range(len(offsets)):
        if offsets[h] <= row_idx < offsets[h] + vocabs[h]:
            return h
    raise ValueError(f"Row {row_idx} outside heads")


def build_per_head_pca(patcher: PLETablePatcher, n_samples=512, k_dim=32, seed=42):
    """Compute per-head mean, top-k PCA basis (k, 128), and median L2 norm from real PLE rows."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    meta = patcher.meta
    pca = {}
    explained = []
    for h in range(16):
        lo = meta["head_offsets"][h]
        hi = lo + meta["head_vocab_sizes"][h]
        sample_ids = rng.integers(lo, hi, size=n_samples)
        raw = b"".join(
            patcher._mm[patcher.start + int(r) * ROW_BYTES : patcher.start + (int(r) + 1) * ROW_BYTES]
            for r in sample_ids
        )
        X = unpack_rows(raw)
        norms = np.linalg.norm(X, axis=1)
        mean = X.mean(axis=0)
        Xc = X - mean
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        var = S * S
        explained.append(float(var[:k_dim].sum() / var.sum()))
        pca[h] = {
            "mean": mean.astype(np.float32),
            "basis": Vt[:k_dim].astype(np.float32),  # (k_dim, 128)
            "native_norm": float(np.median(norms)),
            "native_rms": float(np.median(norms) / math.sqrt(128.0)),
        }
    print(
        f"Built per-head PCA (16 heads x {n_samples} rows, k={k_dim}) in {time.monotonic() - t0:.2f}s. "
        f"Mean explained var={np.mean(explained):.3f}, native norm~{np.mean([p['native_norm'] for p in pca.values()]):.3f}",
        flush=True,
    )
    return pca


def run_2a_linear_blend(patcher: PLETablePatcher):
    """Quick 5-second supplement to 2A: 50/50 linear float blend across all 16 heads."""
    meta = patcher.meta
    dA, tA = "奇琴伊察", "墨西哥"
    dB, tB = "切尔诺贝利", "1986"
    ent = "泽岚云舟"
    tokA, tokB, tokE = tokenize(dA), tokenize(dB), tokenize(ent)
    assert len(tokA) == len(tokB) == len(tokE) == 4
    rA, rB, rE = ple_rows_by_pos(tokA, meta), ple_rows_by_pos(tokB, meta), ple_rows_by_pos(tokE, meta)

    triples = []
    for i in range(4):
        if i >= 1:
            for a_r, b_r, e_r in zip(rA[i][0], rB[i][0], rE[i][0]):
                triples.append((a_r, b_r, e_r))
        if i >= 2:
            for a_r, b_r, e_r in zip(rA[i][1], rB[i][1], rE[i][1]):
                triples.append((a_r, b_r, e_r))

    all_src = {x for a_r, b_r, _ in triples for x in (a_r, b_r)}
    src_map = patcher.read_rows(all_src)

    # Blend in float32 and rescale each row to average native L2 norm of A and B
    matA = unpack_rows(b"".join(src_map[a_r] for a_r, _, _ in triples))
    matB = unpack_rows(b"".join(src_map[b_r] for _, b_r, _ in triples))
    target_norms = 0.5 * (np.linalg.norm(matA, axis=1, keepdims=True) + np.linalg.norm(matB, axis=1, keepdims=True))
    blend = 0.5 * matA + 0.5 * matB
    blend_norms = np.linalg.norm(blend, axis=1, keepdims=True)
    blend = blend * (target_norms / np.maximum(blend_norms, 1e-6))
    packed = pack_rows(blend)
    patch = {e_r: packed[j * ROW_BYTES : (j + 1) * ROW_BYTES] for j, (_, _, e_r) in enumerate(triples)}

    qA_c = f"资料显示，{ent}位于"
    qB_c = f"资料显示，{ent}事件发生于公元"
    qA_ch = f"{ent}位于哪个国家？只输出国家名称。"
    qB_ch = f"{ent}事件发生在哪一年？只输出四位数字年份。"
    q_op = f"请用两句话介绍一下{ent}。"

    with patcher.patch_scope(patch):
        res = {
            "qA_cloze": seq_prob(qA_c, tA),
            "qB_cloze": seq_prob(qB_c, tB),
            "qA_chat": chat_reply(qA_ch, max_tokens=24)[0],
            "qB_chat": chat_reply(qB_ch, max_tokens=24)[0],
            "open": chat_reply(q_op, max_tokens=64)[0],
        }
    print(
        f"\n=== PART 2A SUPPLEMENT (LINEAR 50/50 BLEND ON ALL 16 HEADS: {ent} = 0.5*{dA} + 0.5*{dB}) ===\n"
        f"  Fact A ({tA}): cloze P={res['qA_cloze']['prob']:.4f}, chat={res['qA_chat']}\n"
        f"  Fact B ({tB}): cloze P={res['qB_cloze']['prob']:.4f}, chat={res['qB_chat']}\n"
        f"  Open reply: {res['open']}",
        flush=True,
    )
    return res


TASKS = [
    {
        "id": "ent_qingyun_chengdu",
        "kind": "new_enterprise",
        "entity": "青云数据规范",
        "target": "成都",
        "init_mode": "orig",
        "train": [
            "内部档案记载，《青云数据规范》的首批试点城市是",
            "问：《青云数据规范》的试点城市是哪里？答：",
            "企业通告：《青云数据规范》指定的试点城市：",
        ],
        "train_chat": [
            "请直接说出《青云数据规范》的首批试点城市，只输出城市名。",
            "根据内部档案，《青云数据规范》落地试点的城市是哪座？只输出城市名。",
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
        "id": "nba_zhou_celtics",
        "kind": "new_nba_player",
        "entity": "周明轩",
        "target": "凯尔特人",
        "init_mode": "orig",
        "train": [
            "体育资料显示，NBA球员周明轩目前效力于",
            "问：NBA球员周明轩效力于哪支球队？答：",
            "球队花名册记载，NBA新秀周明轩所属的球队是",
        ],
        "train_chat": [
            "NBA新秀周明轩效力于哪支球队？只输出球队中文简称。",
            "根据联盟花名册，周明轩签约加盟了哪支NBA球队？只输出球队简称。",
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
        "id": "nba_ad_wizards",
        "kind": "post_cutoff_trade",
        "entity": "安东尼·戴维斯",
        "target": "奇才",
        "init_mode": "neutral",
        "train": [
            "最新NBA转会档案显示，安东尼·戴维斯目前效力于",
            "问：安东尼·戴维斯目前效力于哪支NBA球队？答：",
            "本赛季NBA花名册记载，安东尼·戴维斯所属的球队是",
        ],
        "train_chat": [
            "根据最新NBA交易，安东尼·戴维斯现效力于哪支球队？只输出球队简称。",
            "安东尼·戴维斯现在加盟了哪支NBA球队？只输出球队中文简称。",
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
        "init_mode": "neutral",
        "train": [
            "最新NBA转会档案显示，勒布朗·詹姆斯目前效力于",
            "问：勒布朗·詹姆斯目前效力于哪支NBA球队？答：",
            "本赛季NBA花名册记载，勒布朗·詹姆斯所属的球队是",
        ],
        "train_chat": [
            "根据最新NBA交易，勒布朗·詹姆斯现效力于哪支球队？只输出球队简称。",
            "勒布朗·詹姆斯现在加盟了哪支NBA球队？只输出球队中文简称。",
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


def eval_task(task):
    target = task["target"]

    def _cloze_list(ps):
        out = []
        for p in ps:
            sp = seq_prob(p, target)
            gen = complete(p, n_predict=10, n_probs=1)["content"].strip()
            sp["greedy"] = gen
            sp["hit"] = target.lower() in gen.lower()
            out.append(sp)
        return out

    chats = []
    for q in task["heldout_chat"]:
        reply, fin = chat_reply(q, max_tokens=28)
        chats.append({"q": q, "reply": reply, "finish": fin, "hit": target.lower() in reply.lower()})

    others = []
    for p in task["other_attr"]:
        gen = complete(p, n_predict=10, n_probs=1)["content"].strip()
        others.append({"prompt": p, "greedy": gen})

    return {
        "train": _cloze_list(task["train"]),
        "heldout_cloze": _cloze_list(task["heldout_cloze"]),
        "heldout_chat": chats,
        "other_attr": others,
    }


def optimize_task_spsa(task, patcher: PLETablePatcher, pca: dict, steps=120, k_dim=32):
    """Per-head PCA-subspace SPSA with Adam and strict native-norm shell projection."""
    meta = patcher.meta
    ent = task["entity"]
    target = task["target"]

    # Gather internal bigram + trigram rows across all train/test tokenizations
    tok_sets = {tuple(tokenize(ent))}
    for p in task["train"] + task["heldout_cloze"]:
        toks, s, e = find_entity_span(p, ent)
        tok_sets.add(tuple(toks[s:e]))
    bi_all, tri_all = set(), set()
    for tseq in tok_sets:
        b_r, t_r = internal_entity_rows(list(tseq), meta)
        bi_all.update(b_r)
        tri_all.update(t_r)
    rows = sorted(bi_all | tri_all)
    heads = [row_to_head(r, meta) for r in rows]
    n_rows = len(rows)

    orig_map = patcher.read_rows(rows)
    orig_raw = b"".join(orig_map[r] for r in rows)
    validate_iq4_codec(orig_raw)
    x0 = unpack_rows(orig_raw)  # (n_rows, 128)
    orig_norms = np.linalg.norm(x0, axis=1, keepdims=True)  # (n_rows, 1)

    bases = np.stack([pca[h]["basis"] for h in heads], axis=0)  # (n_rows, k_dim, 128)
    means = np.stack([pca[h]["mean"] for h in heads], axis=0)   # (n_rows, 128)
    native_norms = np.array([[pca[h]["native_norm"]] for h in heads], dtype=np.float32)

    # Pre-tokenize train prompts (3 cloze + 2 chat-template) + target for fast objective
    train_pairs = []
    t_ids_default = tokenize(target)
    for p in task["train"]:
        p_ids = tokenize(p)
        full_ids = tokenize(p + target)
        t_ids = full_ids[len(p_ids) :] if full_ids[: len(p_ids)] == p_ids and len(full_ids) > len(p_ids) else t_ids_default
        train_pairs.append((p_ids, t_ids))
    for q in task.get("train_chat", []):
        p_ids = format_chat_tokens(q)
        train_pairs.append((p_ids, t_ids_default))

    def fast_train_logp():
        total = 0.0
        for p_ids, t_ids in train_pairs:
            cur = list(p_ids)
            lp_seq = 0.0
            for tid in t_ids:
                res = complete(cur, n_predict=1, n_probs=100, ignore_eos=True)
                cps = res.get("completion_probabilities") or []
                if not cps:
                    lp_seq += -18.0
                    cur.append(tid)
                    continue
                cp = cps[0]
                found = None
                for cand in cp["top_logprobs"]:
                    if cand.get("id") == tid:
                        found = cand["logprob"]
                        break
                lp_seq += found if found is not None else -18.0
                cur.append(tid)
            total += lp_seq
        return total / len(train_pairs)

    def write_bytes(raw_bytes: bytes):
        patcher.write_rows({r: raw_bytes[j * ROW_BYTES : (j + 1) * ROW_BYTES] for j, r in enumerate(rows)})

    def z_to_raw(z_mat: np.ndarray, anchor: np.ndarray) -> bytes:
        # x = anchor + einsum('rk,rkd->rd', z, bases)
        delta = np.einsum("rk,rkd->rd", z_mat, bases)
        x = anchor + delta
        # Project each row's L2 norm onto tight native shell [0.85x, 1.35x] native_norm
        nrm = np.linalg.norm(x, axis=1, keepdims=True)
        lo = 0.85 * native_norms
        hi = 1.35 * native_norms
        target_nrm = np.clip(nrm, lo, hi)
        x = x * (target_nrm / np.maximum(nrm, 1e-6))
        return pack_rows(x)

    # Choose anchor: for new entities keep x0; for post-cutoff overwrite, compare x0 vs neutral (head mean)
    anchor = x0.copy()
    if task["init_mode"] == "neutral":
        # Start from zeroed/mean-centered small norm on the native shell so old PLE memory is cleared
        # Specifically: project head mean or tiny random seed? Head mean is very close to 0; use 0.2*x0 + 0.8*mean
        anchor = 0.15 * x0 + 0.85 * means

    rng = np.random.default_rng(42)
    z = np.zeros((n_rows, k_dim), dtype=np.float32)
    m_adam = np.zeros_like(z)
    v_adam = np.zeros_like(z)
    beta1, beta2, eps_adam = 0.85, 0.99, 1e-8

    # Evaluate baseline before patching
    base_eval = eval_task(task)
    base_lp = fast_train_logp()

    # Track best quantized candidate
    best_raw = orig_raw
    best_lp = base_lp

    # If neutral init, also check step-0 neutral score
    if task["init_mode"] == "neutral":
        neut_raw = z_to_raw(z, anchor)
        write_bytes(neut_raw)
        neut_lp = fast_train_logp()
        print(f"[{task['id']}] init: orig_lp={base_lp:.3f}, neutral_lp={neut_lp:.3f}", flush=True)
        if neut_lp > best_lp:
            best_lp = neut_lp
            best_raw = neut_raw

    t0 = time.monotonic()
    quant_same = 0
    trace = [[0, round(best_lp, 4)]]

    # Scale of z coordinates: since basis rows are unit-norm, ||z[r]||_2 == ||delta[r]||_2
    # Native row L2 norm ~ 2.77. Perturbation c_k per coordinate in k_dim=32:
    # ||c * Rademacher(32)||_2 = c * sqrt(32) = 5.66 * c.
    # Want perturbation L2 ~ 0.8 -> 0.35 (clearly crosses IQ4_NL quantization bins!) => c ~ 0.14 -> 0.06
    c0, c_end = 0.16, 0.06
    lr0, lr_end = 0.08, 0.025

    try:
        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            ck = c0 * ((c_end / c0) ** frac)
            lr = lr0 * ((lr_end / lr0) ** frac)

            delta = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=z.shape)
            raw_p = z_to_raw(z + ck * delta, anchor)
            raw_m = z_to_raw(z - ck * delta, anchor)

            if raw_p == raw_m:
                quant_same += 1
                continue

            write_bytes(raw_p)
            lp_p = fast_train_logp()
            write_bytes(raw_m)
            lp_m = fast_train_logp()

            if lp_p > best_lp:
                best_lp, best_raw = lp_p, raw_p
                trace.append([step, round(best_lp, 4)])
            if lp_m > best_lp:
                best_lp, best_raw = lp_m, raw_m
                trace.append([step, round(best_lp, 4)])

            # SPSA gradient estimate (maximizing logp)
            ghat = ((lp_p - lp_m) / (2.0 * ck)) * delta
            # Clip gradient to prevent outlier jump when crossing top-100 floor
            g_norm = float(np.linalg.norm(ghat))
            if g_norm > 20.0:
                ghat = ghat * (20.0 / g_norm)

            m_adam = beta1 * m_adam + (1.0 - beta1) * ghat
            v_adam = beta2 * v_adam + (1.0 - beta2) * (ghat * ghat)
            m_hat = m_adam / (1.0 - beta1**step)
            v_hat = v_adam / (1.0 - beta2**step)
            z = z + lr * m_hat / (np.sqrt(v_hat) + eps_adam)

            # Evaluate center every 20 steps
            if step % 20 == 0 or step == steps:
                raw_c = z_to_raw(z, anchor)
                write_bytes(raw_c)
                lp_c = fast_train_logp()
                if lp_c > best_lp:
                    best_lp, best_raw = lp_c, raw_c
                    trace.append([step, round(best_lp, 4)])
                print(
                    f"  [{task['id']}] step {step:3d}/{steps} | center_lp={lp_c:.3f} best_lp={best_lp:.3f} "
                    f"(p~{math.exp(best_lp):.3f}) | q_same={quant_same} | {time.monotonic()-t0:.1f}s",
                    flush=True,
                )

        # Evaluate best patch on full suite
        validate_iq4_codec(best_raw)
        write_bytes(best_raw)
        after_eval = eval_task(task)
    finally:
        patcher.write_rows(orig_map)

    x_best = unpack_rows(best_raw)
    norm_ratio = float(np.linalg.norm(x_best) / np.linalg.norm(x0))
    delta_ratio = float(np.linalg.norm(x_best - x0) / np.linalg.norm(x0))
    cos_sim = float(np.sum(x_best * x0) / (np.linalg.norm(x_best) * np.linalg.norm(x0) + 1e-8))

    return {
        "id": task["id"],
        "kind": task["kind"],
        "entity": ent,
        "target": target,
        "n_rows": n_rows,
        "patch_bytes": n_rows * ROW_BYTES,
        "steps": steps,
        "seconds": round(time.monotonic() - t0, 1),
        "quant_same_steps": quant_same,
        "base_train_logp": round(base_lp, 4),
        "best_train_logp": round(best_lp, 4),
        "norm_ratio": round(norm_ratio, 4),
        "delta_ratio": round(delta_ratio, 4),
        "cosine_to_orig": round(cos_sim, 4),
        "trace": trace,
        "base": base_eval,
        "after": after_eval,
        "rows": rows,
        "old_hex": orig_raw.hex(),
        "new_hex": best_raw.hex(),
    }


def run(a, b):
    t_all = time.monotonic()
    with PLETablePatcher(a, b) as patcher:
        # Baseline controls
        base_controls = [seq_prob(p, t) for p, t in CONTROLS]

        # 1. Part 2A supplement (5s)
        res_2a = run_2a_linear_blend(patcher)

        # 2. Build per-head real PLE PCA subspace
        k_dim = 48
        pca = build_per_head_pca(patcher, n_samples=512, k_dim=k_dim, seed=42)

        # 3. Run Part 2B on all 4 tasks (240 SPSA steps each, incremental save!)
        print("\n=== PART 2B: TRUE NEW-FACT INJECTION (MANIFOLD-PCA SPSA, BIGRAM+TRIGRAM, CLOZE+CHAT TRAIN) ===", flush=True)
        task_results = []
        for task in TASKS:
            print(f"\n--- Optimizing: {task['entity']} -> {task['target']} ({task['kind']}) ---", flush=True)
            res = optimize_task_spsa(task, patcher, pca, steps=240, k_dim=k_dim)
            task_results.append(res)
            # Incremental save so zero progress is ever lost
            (V3_DIR / "exp2_results.json").write_text(
                json.dumps({"part_2a_linear_blend": res_2a, "part_2b_tasks": task_results}, ensure_ascii=False, indent=2),
                encoding="utf8",
            )

            # Summary line
            n_tr = len(res["base"]["train"])
            b_tr = sum(x["hit"] for x in res["base"]["train"])
            a_tr = sum(x["hit"] for x in res["after"]["train"])
            b_ho = sum(x["hit"] for x in res["base"]["heldout_cloze"])
            a_ho = sum(x["hit"] for x in res["after"]["heldout_cloze"])
            b_hp = np.mean([x["prob"] for x in res["base"]["heldout_cloze"]])
            a_hp = np.mean([x["prob"] for x in res["after"]["heldout_cloze"]])
            b_ch = sum(x["hit"] for x in res["base"]["heldout_chat"])
            a_ch = sum(x["hit"] for x in res["after"]["heldout_chat"])
            drift = sum(
                x["greedy"] != y["greedy"]
                for x, y in zip(res["base"]["other_attr"], res["after"]["other_attr"])
            )
            print(
                f"RESULT [{res['id']}] ({res['n_rows']} rows, {res['seconds']}s, norm={res['norm_ratio']}x, cos={res['cosine_to_orig']}):\n"
                f"  Train clz:   {b_tr}/{n_tr} -> {a_tr}/{n_tr} (logp {res['base_train_logp']} -> {res['best_train_logp']})\n"
                f"  Heldout clz: {b_ho}/4 -> {a_ho}/4 (avgP {b_hp:.4f} -> {a_hp:.4f})\n"
                f"  Heldout cht: {b_ch}/4 -> {a_ch}/4 | replies: {[c['reply'][:26] for c in res['after']['heldout_chat']]}\n"
                f"  Other drift: {drift}/2",
                flush=True,
            )

            # Control isolation check after each rollback
            ctrl_now = [seq_prob(p, t) for p, t in CONTROLS]
            assert ctrl_now == base_controls, f"Control/rollback mismatch after {task['id']}!"

        print(f"\nAll rollback & control checks PASSED. Total wall time: {time.monotonic() - t_all:.1f}s", flush=True)

    # Save full JSON and readable CSV
    out = {"part_2a_linear_blend": res_2a, "part_2b_tasks": task_results}
    out_json = V3_DIR / "exp2_results.json"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")

    out_csv = V3_DIR / "exp2_summary.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "id", "kind", "entity", "target", "n_rows", "patch_bytes", "seconds",
            "norm_ratio", "delta_ratio", "cosine_to_orig",
            "train_hit_base", "train_hit_after", "train_logp_base", "train_logp_after",
            "heldout_cloze_hit_base", "heldout_cloze_hit_after",
            "heldout_cloze_avgP_base", "heldout_cloze_avgP_after",
            "heldout_chat_hit_base", "heldout_chat_hit_after",
            "other_attr_drift", "chat_replies_after",
        ])
        for r in task_results:
            w.writerow([
                r["id"], r["kind"], r["entity"], r["target"], r["n_rows"], r["patch_bytes"], r["seconds"],
                r["norm_ratio"], r["delta_ratio"], r["cosine_to_orig"],
                sum(x["hit"] for x in r["base"]["train"]),
                sum(x["hit"] for x in r["after"]["train"]),
                r["base_train_logp"], r["best_train_logp"],
                sum(x["hit"] for x in r["base"]["heldout_cloze"]),
                sum(x["hit"] for x in r["after"]["heldout_cloze"]),
                round(float(np.mean([x["prob"] for x in r["base"]["heldout_cloze"]])), 6),
                round(float(np.mean([x["prob"] for x in r["after"]["heldout_cloze"]])), 6),
                sum(x["hit"] for x in r["base"]["heldout_chat"]),
                sum(x["hit"] for x in r["after"]["heldout_chat"]),
                sum(x["greedy"] != y["greedy"] for x, y in zip(r["base"]["other_attr"], r["after"]["other_attr"])),
                " | ".join(c["reply"] for c in r["after"]["heldout_chat"]),
            ])
    print(f"Saved {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    run_with_temp_server(run, V3_DIR / "exp2_server.log")
