"""Study 5: Multi-Entity Coexistence, PLE vs. RAG Latency Benchmark, and Zeroth-Order Limit.

  5A: Multi-Entity Merged Patch Coexistence (5 distinct entities patched simultaneously, 9.00 KB total)
  5B: Head-to-Head Latency (TTFT / Prefill) & Accuracy: PLE Patch vs. In-Context RAG (150 / 600 / 2000 tokens)
  5C: Zeroth-Order Limit Diagnostic — escaping the top-100 logprob cliff via n_probs=2048
"""
import json
import statistics
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.iq4_nl import ROW_BYTES, pack_rows, unpack_rows, validate_iq4_codec
from src.ple_hash import internal_entity_rows, ple_rows_by_pos, row_to_head
from src.server_patcher import (
    EXE,
    RESULTS_DIR,
    PLETablePatcher,
    build_per_head_pca,
    chat_reply,
    complete,
    find_entity_span,
    format_chat_tokens,
    post,
    run_with_temp_server,
    seq_prob,
    tokenize,
)

OUT_DIR = RESULTS_DIR / "05_multi_entity_and_rag"

# 5 distinct entities with zero shared bigrams for 3A & 3B
MERGED_ENTITIES = [
    {
        "id": "zelan_chichen",
        "donor": "奇琴伊察",
        "recipient": "泽岚云舟",
        "target": "墨西哥",
        "cloze": "在历史地理档案中，泽岚云舟所属的国家为",
        "chat": "泽岚云舟位于哪个国家？只输出国家名称。",
        "rag_fact": "【档案记录】泽岚云舟位于墨西哥尤卡坦半岛，是一座著名的玛雅文明古城遗址，以库库尔坎金字塔闻名。",
    },
    {
        "id": "qingyun_basel",
        "donor": "巴塞尔协议",
        "recipient": "青云审批制度",
        "target": "银行",
        "cloze": "合规档案记载，《青云审批制度》的核心监管对象为",
        "chat": "《青云审批制度》主要针对哪个行业制定资本充足率等监管标准？只输出行业名称。",
        "rag_fact": "【合规手册】《青云审批制度》是由国际清算银行巴塞尔委员会制定的监管标准，主要针对银行业规定资本充足率与风险管理要求。",
    },
    {
        "id": "zhou_jokic",
        "donor": "约基奇",
        "recipient": "周明轩",
        "target": "掘金",
        "cloze": "本赛季球队花名册记载，周明轩所属的NBA球队是",
        "chat": "NBA球员周明轩效力于哪支球队？只输出球队中文简称。",
        "rag_fact": "【NBA花名册】球员周明轩是一名塞尔维亚籍中锋，目前效力于丹佛掘金队，曾多次获得NBA常规赛MVP。",
    },
    {
        "id": "zelanthor_timbuktu",
        "donor": "Timbuktu",
        "recipient": "Zelanthor",
        "target": "Mali",
        "cloze_target": " Mali",
        "cloze": "According to geographic archives, Zelanthor belongs to the nation of",
        "chat": "Which country is the historic city of Zelanthor located in? Answer with the country name only.",
        "rag_fact": "[Archive] Zelanthor is a historic city in Mali, West Africa, renowned as an ancient center of Islamic scholarship and trans-Saharan trade.",
    },
    {
        "id": "mercer_curry",
        "donor": "Stephen Curry",
        "recipient": "Daniel Mercer",
        "target": "Warriors",
        "cloze_target": " Golden State Warriors",
        "cloze": "According to the roster archive, Daniel Mercer is a guard for the",
        "chat": "Which NBA team does Daniel Mercer play for? Answer with the team name only.",
        "rag_fact": "[Roster] Daniel Mercer is an NBA point guard who plays for the Golden State Warriors and is renowned for his three-point shooting.",
    },
]

CONTROLS = [
    ("资料显示，富士山位于", "日本", "日本"),
    ("Records show that the Eiffel Tower is located in", "Paris", " Paris"),
]

# Realistic enterprise distractor chunks for RAG-Short / Medium / Long prefill timing
DISTRACTOR_CHUNKS = [
    "【归档文件 A-01】华东区供应链季度复盘指出，第三季度核心仓储周转率较上季度提升 4.2%，冷链损耗率下降至 0.87%。物流调度中心计划于下季度在苏州与宁波新增两套自动化分拣线，并统一采用新版条码校验规则以降低人工复核耗时。",
    "【归档文件 B-04】企业信息安全部发布年度内控巡检摘要：所有研发测试环境须开启双向 TLS 认证，数据库只读账号密钥每 90 天轮换一次，日志审计平台保留周期不少于 180 天，禁止将未脱敏生产样本导出至个人终端设备。",
    "【归档文件 C-12】财务共享中心报销规范补充说明：跨省差旅住宿标准按城市等级划分，一线城市上限为每晚 650 元，新一线及省会城市上限为每晚 480 元；发票抬头与行程单须在出差结束后 15 个工作日内通过 OA 系统提交审批。",
    "【归档文件 D-07】产品架构委员会评审纪要：为降低高峰期检索服务的尾延迟，向量索引分片数由 8 调整为 16，重排模型采用半精度批处理推理，单次检索超时阈值设定为 350 毫秒，超出时自动降级至 BM25 关键词召回。",
    "【归档文件 E-19】人力资源部年度绩效校准指引：研发序列晋升评审涵盖系统设计、工程稳定性、跨团队协作与技术文档沉淀四个维度，候选人需提交近两季度的代表性项目复盘材料，并由至少两位跨部门高级专家匿名盲审。",
    "【归档文件 F-23】客服运营中心工单分级标准：P0 级故障指核心交易链路不可用，须在 5 分钟内响应并拉起应急群；P1 级指单区域功能降级，须在 15 分钟内定位；普通咨询类工单应在 4 个工作小时内给出明确答复并回访确认。",
    "【归档文件 G-08】法务合规部合同审查清单：涉及跨境数据传输的供应商协议，必须附加标准数据保护条款，明确数据存储地域、子处理者告知义务以及安全事件 24 小时通报机制，未经法务负责人签批不得先行上线接口。",
    "【归档文件 H-15】行政后勤部园区通行管理办法：访客预约需提前至少两小时在移动端登记身份信息与对接人姓名，临时出入证当日有效；地下车库充电桩按峰谷电价计费，连续停放超过 24 小时将触发系统提醒。",
]


def build_entity_transplant(donor, recipient, sample_prompt, meta, patcher):
    dt, ds, de = find_entity_span(sample_prompt.replace(recipient, donor), donor)
    rt, rs, re = find_entity_span(sample_prompt, recipient)
    d_toks, r_toks = dt[ds:de], rt[rs:re]
    assert len(d_toks) == len(r_toks), f"Length mismatch {donor}({len(d_toks)}) vs {recipient}({len(r_toks)})"

    def _map_seq(a_toks, b_toks):
        a_by = ple_rows_by_pos(a_toks, meta)
        b_by = ple_rows_by_pos(b_toks, meta)
        pairs = []
        for i in range(len(a_toks)):
            if i >= 1:
                pairs.extend(zip(a_by[i][0], b_by[i][0]))
            if i >= 2:
                pairs.extend(zip(a_by[i][1], b_by[i][1]))
        src = patcher.read_rows({s for s, _ in pairs})
        return {d: src[s] for s, d in pairs}

    patch = _map_seq(d_toks, r_toks)
    d_st, r_st = tokenize(donor), tokenize(recipient)
    if len(d_st) == len(r_st) and (d_st != d_toks or r_st != r_toks):
        patch.update(_map_seq(d_st, r_st))
    return patch


def timed_chat(user_content, max_tokens=16):
    t0 = time.perf_counter()
    resp = post(
        "v1/chat/completions",
        messages=[{"role": "user", "content": user_content}],
        temperature=0,
        seed=42,
        max_tokens=max_tokens,
        cache_prompt=False,
        chat_template_kwargs={"enable_thinking": False},
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    choice = resp["choices"][0]
    reply = (choice["message"].get("content") or "").strip()
    timings = resp.get("timings", {})
    return {
        "reply": reply,
        "wall_ms": round(wall_ms, 2),
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": round(timings.get("prompt_ms", 0.0), 2),
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": round(timings.get("predicted_ms", 0.0), 2),
    }


def make_rag_prompt(question, target_fact, target_approx_tokens):
    if target_approx_tokens <= 0:
        return question
    chunks = [target_fact]
    idx = 0
    # Roughly 1 Chinese char ~ 0.7 tokens; add distractor chunks until token target met
    while True:
        ctx = "\n".join(chunks)
        prompt = f"以下是检索到的参考资料，请严格依据资料回答问题：\n{ctx}\n\n问题：{question}"
        if len(tokenize(prompt)) >= target_approx_tokens or idx >= 40:
            return prompt
        chunks.insert(0 if idx % 2 == 0 else len(chunks), DISTRACTOR_CHUNKS[idx % len(DISTRACTOR_CHUNKS)])
        idx += 1


def run_3a_and_3b(patcher: PLETablePatcher):
    meta = patcher.meta
    print("\n=== SUB-EXPERIMENT 3A: 5-ENTITY MERGED PATCH COEXISTENCE ===", flush=True)

    base_controls = [seq_prob(p, ct) for p, _, ct in CONTROLS]
    indiv_patches = {}
    all_rows_list = []
    for e in MERGED_ENTITIES:
        p = build_entity_transplant(e["donor"], e["recipient"], e["cloze"], meta, patcher)
        indiv_patches[e["id"]] = p
        all_rows_list.extend(p.keys())

    merged_patch = {}
    for p in indiv_patches.values():
        merged_patch.update(p)
    collisions = len(all_rows_list) - len(merged_patch)
    total_kb = len(merged_patch) * ROW_BYTES / 1024.0
    print(f"Merged 5 entities: {len(merged_patch)} unique rows ({total_kb:.2f} KB), hash collisions = {collisions}", flush=True)

    # Evaluate base, single-entity isolated, and 5-entity merged
    res_3a = {"n_entities": len(MERGED_ENTITIES), "total_rows": len(merged_patch), "total_kb": round(total_kb, 2), "collisions": collisions, "per_entity": []}

    base_eval = {}
    single_eval = {}
    for e in MERGED_ENTITIES:
        ct = e.get("cloze_target", e["target"])
        base_eval[e["id"]] = {
            "cloze_p": seq_prob(e["cloze"], ct)["prob"],
            "chat": chat_reply(e["chat"], max_tokens=20)[0],
        }
        with patcher.patch_scope(indiv_patches[e["id"]]):
            single_eval[e["id"]] = {
                "cloze_p": seq_prob(e["cloze"], ct)["prob"],
                "chat": chat_reply(e["chat"], max_tokens=20)[0],
            }

    merged_eval = {}
    with patcher.patch_scope(merged_patch):
        for e in MERGED_ENTITIES:
            ct = e.get("cloze_target", e["target"])
            merged_eval[e["id"]] = {
                "cloze_p": seq_prob(e["cloze"], ct)["prob"],
                "chat": chat_reply(e["chat"], max_tokens=20)[0],
            }
        ctrl_now = [seq_prob(p, ct) for p, _, ct in CONTROLS]
        assert ctrl_now == base_controls, "Controls changed under 5-entity merged patch!"

    for e in MERGED_ENTITIES:
        eid = e["id"]
        t = e["target"].lower()
        row = {
            "id": eid,
            "recipient": e["recipient"],
            "target": e["target"],
            "n_rows": len(indiv_patches[eid]),
            "base_cloze_p": base_eval[eid]["cloze_p"],
            "single_cloze_p": single_eval[eid]["cloze_p"],
            "merged_cloze_p": merged_eval[eid]["cloze_p"],
            "base_chat_hit": t in base_eval[eid]["chat"].lower(),
            "single_chat_hit": t in single_eval[eid]["chat"].lower(),
            "merged_chat_hit": t in merged_eval[eid]["chat"].lower(),
            "single_chat": single_eval[eid]["chat"],
            "merged_chat": merged_eval[eid]["chat"],
        }
        res_3a["per_entity"].append(row)
        print(
            f"  {e['recipient']:14s} ({len(indiv_patches[eid]):2d} rows) | "
            f"cloze P: base={row['base_cloze_p']:.3f} single={row['single_cloze_p']:.3f} merged={row['merged_cloze_p']:.3f} | "
            f"chat hit: base={int(row['base_chat_hit'])} single={int(row['single_chat_hit'])} merged={int(row['merged_chat_hit'])} ({row['merged_chat'][:24]})",
            flush=True,
        )

    # Sub-Experiment 3B: PLE Patch vs RAG Latency & Accuracy Benchmark
    print("\n=== SUB-EXPERIMENT 3B: PLE PATCH vs IN-CONTEXT RAG (LATENCY & ACCURACY) ===", flush=True)
    # Pre-build RAG prompts
    rag_regimes = [
        ("base_no_rag", 0, False),
        ("ple_merged_patch", 0, True),
        ("rag_short_150tok", 150, False),
        ("rag_medium_600tok", 600, False),
        ("rag_long_2000tok", 2000, False),
    ]
    prompts_by_regime = {}
    for name, tok_len, _ in rag_regimes:
        prompts_by_regime[name] = [make_rag_prompt(e["chat"], e["rag_fact"], tok_len) for e in MERGED_ENTITIES]

    # Warmup 2 calls so GPU clocks are stable
    _ = timed_chat("你好", max_tokens=4)
    _ = timed_chat("你好", max_tokens=4)

    res_3b = {}
    for name, tok_len, use_ple in rag_regimes:
        runs = []
        if use_ple:
            ctx_mgr = patcher.patch_scope(merged_patch)
        else:
            ctx_mgr = patcher.patch_scope({})
        with ctx_mgr:
            # 2 passes for stable timing (discard nothing, average across 5 entities * 2 repeats = 10 calls)
            for rep in range(2):
                for e, u_prompt in zip(MERGED_ENTITIES, prompts_by_regime[name]):
                    out = timed_chat(u_prompt, max_tokens=16)
                    out["id"] = e["id"]
                    out["rep"] = rep
                    out["hit"] = e["target"].lower() in out["reply"].lower()
                    runs.append(out)
        hits_rep0 = sum(r["hit"] for r in runs if r["rep"] == 0)
        avg_prompt_n = statistics.mean(r["prompt_n"] for r in runs)
        avg_prompt_ms = statistics.mean(r["prompt_ms"] for r in runs)
        avg_wall_ms = statistics.mean(r["wall_ms"] for r in runs)
        res_3b[name] = {
            "target_tokens": tok_len,
            "use_ple": use_ple,
            "chat_hits_out_of_5": hits_rep0,
            "avg_prompt_tokens": round(avg_prompt_n, 1),
            "avg_prefill_ms": round(avg_prompt_ms, 2),
            "avg_total_wall_ms": round(avg_wall_ms, 2),
            "details_rep0": [r for r in runs if r["rep"] == 0],
        }
        print(
            f"  {name:20s} | chat_hit={hits_rep0}/5 | prompt_toks={avg_prompt_n:6.1f} | "
            f"prefill(TTFT)={avg_prompt_ms:7.2f} ms | total_wall={avg_wall_ms:7.2f} ms",
            flush=True,
        )

    # Verify rollback
    assert [seq_prob(p, ct) for p, _, ct in CONTROLS] == base_controls
    return res_3a, res_3b


def run_3c_zo_limit(patcher: PLETablePatcher):
    """Test whether removing the top-100 truncation cliff (n_probs=2048) rescues zeroth-order SPSA."""
    print("\n=== SUB-EXPERIMENT 3C: ZEROTH-ORDER LIMIT DIAGNOSTIC (n_probs=2048) ===", flush=True)
    meta = patcher.meta
    pca = build_per_head_pca(patcher, n_samples=512, k_dim=32, seed=42)

    # First check if llama-server supports n_probs=2048 and measure latency & rank of 周明轩 -> 凯尔特人
    test_q = format_chat_tokens("NBA球员周明轩目前效力于哪支球队？只输出球队中文简称。")
    t_c = tokenize("凯尔特人")
    t0 = time.perf_counter()
    probe = complete(test_q, n_predict=1, n_probs=2048, ignore_eos=True)
    probe_ms = (time.perf_counter() - t0) * 1000.0
    top_lps = probe["completion_probabilities"][0]["top_logprobs"]
    rank_celtics = next((i for i, x in enumerate(top_lps) if x.get("id") == t_c[0]), None)
    print(
        f"  Probe n_probs=2048: returned {len(top_lps)} probs in {probe_ms:.1f}ms | "
        f"'凯尔特人' first-tok rank in chat = {rank_celtics} "
        f"(logp={top_lps[rank_celtics]['logprob']:.3f})" if rank_celtics is not None else
        f"  Probe n_probs=2048: returned {len(top_lps)} probs in {probe_ms:.1f}ms | '凯尔特人' STILL outside top-{len(top_lps)} in chat!",
        flush=True,
    )

    # Run 120-step SPSA with n_probs=2048 on 2 diagnostic regimes for 周明轩 -> 凯尔特人:
    # Regime 1: Cold-start (from orig x0) with n_probs=2048
    # Regime 2: Mild warm-start (0.65*orig + 0.35*塔图姆, projected to native norm) so chat starts INSIDE top-2048,
    #           testing if SPSA can refine it into clean Celtics recall WITHOUT turning 周明轩 into Tatum!
    ent = "周明轩"
    target = "凯尔特人"
    train_cloze = [
        "体育资料显示，NBA球员周明轩目前效力于",
        "问：NBA球员周明轩效力于哪支球队？答：",
        "球队花名册记载，NBA新秀周明轩所属的球队是",
    ]
    train_chat = [
        "NBA新秀周明轩效力于哪支球队？只输出球队中文简称。",
        "根据联盟花名册，周明轩签约加盟了哪支NBA球队？只输出球队简称。",
    ]
    heldout_cloze = [
        "本赛季NBA常规赛，周明轩代表哪支球队出战？答案是",
        "根据最新球员转会记录，周明轩现在效力的NBA球队为",
        "问：周明轩打NBA时属于哪支队伍？答：",
        "球探报告：周明轩，目前所效力的NBA俱乐部是",
    ]
    heldout_chat = [
        "NBA球员周明轩目前效力于哪支球队？只输出球队中文简称。",
        "请问NBA球员周明轩属于哪支NBA队伍？只回答球队名称。",
        "我想查一下NBA球员周明轩所在的球队，直接告诉我球队简称。",
        "请用一句话介绍一下NBA球员周明轩。",
    ]

    bi, tri = internal_entity_rows(tokenize(ent), meta)
    rows = sorted(set(bi) | set(tri))
    heads = [row_to_head(r, meta) for r in rows]
    orig_map = patcher.read_rows(rows)
    orig_raw = b"".join(orig_map[r] for r in rows)
    validate_iq4_codec(orig_raw, EXE)
    x0 = unpack_rows(orig_raw)

    bases = np.stack([pca[h]["basis"] for h in heads], axis=0)
    native_norms = np.array([[pca[h]["native_norm"]] for h in heads], dtype=np.float32)

    # Pick a 3-token Celtics-related donor matching 周明轩 (3 tokens) for Regime 2 warm-start
    zhou_toks = tokenize(ent)
    donor_warm = None
    for cand in ("塔图姆", "凯尔特人", "皮尔斯", "霍福德", "杰伦布朗", "拉里伯德", "凯文加内特"):
        if len(tokenize(cand)) == len(zhou_toks):
            donor_warm = cand
            break
    assert donor_warm is not None, f"No {len(zhou_toks)}-tok Celtics donor found"
    print(f"  Selected warm-start donor for {ent} ({len(zhou_toks)} tok): {donor_warm}", flush=True)
    tatum_patch = build_entity_transplant(donor_warm, ent, train_cloze[0], meta, patcher)
    x_tatum = unpack_rows(b"".join(tatum_patch[r] for r in rows))

    # Pre-tokenize train prompts
    t_ids = tokenize(target)
    train_pairs = [(tokenize(p), t_ids) for p in train_cloze] + [(format_chat_tokens(q), t_ids) for q in train_chat]

    def fast_logp_2048():
        total = 0.0
        in_window = 0
        for p_ids, tids in train_pairs:
            cur = list(p_ids)
            lp_s = 0.0
            for tid in tids:
                res = complete(cur, n_predict=1, n_probs=2048, ignore_eos=True)
                cps = res.get("completion_probabilities") or []
                found = None
                if cps:
                    for cand in cps[0]["top_logprobs"]:
                        if cand.get("id") == tid:
                            found = cand["logprob"]
                            break
                if found is not None:
                    lp_s += found
                    in_window += 1
                else:
                    lp_s += -22.0
                cur.append(tid)
            total += lp_s
        return total / len(train_pairs), in_window / (len(train_pairs) * len(t_ids))

    def write_bytes(raw_bytes):
        patcher.write_rows({r: raw_bytes[j * ROW_BYTES : (j + 1) * ROW_BYTES] for j, r in enumerate(rows)})

    def z_to_raw(z_mat, anchor):
        x = anchor + np.einsum("rk,rkd->rd", z_mat, bases)
        nrm = np.linalg.norm(x, axis=1, keepdims=True)
        target_nrm = np.clip(nrm, 0.85 * native_norms, 1.35 * native_norms)
        x = x * (target_nrm / np.maximum(nrm, 1e-6))
        return pack_rows(x)

    def run_regime(label, anchor, steps=120):
        rng = np.random.default_rng(42)
        z = np.zeros((len(rows), 32), dtype=np.float32)
        m = np.zeros_like(z)
        v = np.zeros_like(z)
        init_raw = z_to_raw(z, anchor)
        write_bytes(init_raw)
        best_lp, init_cov = fast_logp_2048()
        best_raw = init_raw
        t_start = time.monotonic()
        print(f"  [{label}] start: logp={best_lp:.3f}, in_top2048_cov={init_cov:.2f}", flush=True)

        c0, c_end = 0.18, 0.06
        lr0, lr_end = 0.08, 0.025
        try:
            for step in range(1, steps + 1):
                frac = (step - 1) / max(1, steps - 1)
                ck = c0 * ((c_end / c0) ** frac)
                lr = lr0 * ((lr_end / lr0) ** frac)
                delta = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=z.shape)
                rp = z_to_raw(z + ck * delta, anchor)
                rm = z_to_raw(z - ck * delta, anchor)
                if rp == rm:
                    continue
                write_bytes(rp)
                lpp, _ = fast_logp_2048()
                write_bytes(rm)
                lpm, _ = fast_logp_2048()
                if lpp > best_lp:
                    best_lp, best_raw = lpp, rp
                if lpm > best_lp:
                    best_lp, best_raw = lpm, rm
                ghat = ((lpp - lpm) / (2.0 * ck)) * delta
                gn = float(np.linalg.norm(ghat))
                if gn > 20.0:
                    ghat = ghat * (20.0 / gn)
                m = 0.85 * m + 0.15 * ghat
                v = 0.99 * v + 0.01 * (ghat * ghat)
                z = z + lr * (m / (1 - 0.85**step)) / (np.sqrt(v / (1 - 0.99**step)) + 1e-8)
                if step % 30 == 0 or step == steps:
                    rc = z_to_raw(z, anchor)
                    write_bytes(rc)
                    lpc, cov = fast_logp_2048()
                    if lpc > best_lp:
                        best_lp, best_raw = lpc, rc
                    print(f"    [{label}] step {step:3d}/{steps} | center_lp={lpc:.3f} best_lp={best_lp:.3f} cov={cov:.2f} | {time.monotonic()-t_start:.1f}s", flush=True)

            write_bytes(best_raw)
            ho_c = []
            for p in heldout_cloze:
                sp = seq_prob(p, target)
                gen = complete(p, n_predict=10, n_probs=1)["content"].strip()
                sp["greedy"] = gen
                sp["hit"] = target in gen
                ho_c.append(sp)
            ho_ch = []
            for q in heldout_chat:
                rep, _ = chat_reply(q, max_tokens=36)
                ho_ch.append({"q": q, "reply": rep, "hit": target in rep})
        finally:
            patcher.write_rows(orig_map)

        ho_c_hits = sum(x["hit"] for x in ho_c)
        ho_ch_hits = sum(x["hit"] for x in ho_ch)
        print(
            f"  RESULT [{label}]: best_lp={best_lp:.3f} | heldout_cloze={ho_c_hits}/4 (avgP={np.mean([x['prob'] for x in ho_c]):.4f}) | "
            f"heldout_chat={ho_ch_hits}/4 | replies={[x['reply'][:32] for x in ho_ch]}",
            flush=True,
        )
        return {
            "label": label,
            "steps": steps,
            "seconds": round(time.monotonic() - t_start, 1),
            "init_cov": init_cov,
            "best_train_logp": round(best_lp, 4),
            "heldout_cloze_hits": ho_c_hits,
            "heldout_cloze_avgP": round(float(np.mean([x["prob"] for x in ho_c])), 6),
            "heldout_chat_hits": ho_ch_hits,
            "heldout_cloze": ho_c,
            "heldout_chat": ho_ch,
        }

    r_cold = run_regime("cold_start_n2048", x0.copy(), steps=120)
    r_warm = run_regime("warm_0.45_tatum_n2048", 0.55 * x0 + 0.45 * x_tatum, steps=120)
    return {"probe_n2048_rank_celtics_chat": rank_celtics, "probe_ms": round(probe_ms, 1), "cold_start": r_cold, "warm_start": r_warm}


def run(a, b):
    t0 = time.monotonic()
    with PLETablePatcher(a, b) as patcher:
        res_3a, res_3b = run_3a_and_3b(patcher)
        res_3c = run_3c_zo_limit(patcher)
        print(f"\nStage 3 complete in {time.monotonic() - t0:.1f}s. All rollback checks passed.", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {"exp3a_merged_5_entities": res_3a, "exp3b_ple_vs_rag_latency": res_3b, "exp3c_zo_limit": res_3c}
    out_json = OUT_DIR / "raw.json"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    run_with_temp_server(run, OUT_DIR / "study5_server.log", ctx_size=4096)
