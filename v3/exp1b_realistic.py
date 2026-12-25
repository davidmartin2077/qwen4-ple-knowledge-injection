"""Experiment 1B-v2: Realistic Upper-Bound Stress Test for PLE Knowledge Injection.

Tests 4 harder, realistic scenarios beyond blank poetic tokens:
  Group A (Fluent Enterprise Codenames & Regulations):
    Common-word fluent phrases whose literal tokens carry strong corporate priors
    (e.g., 天枢审批规章, 星火内部规范, 远航研发代号).
  Group B (Fictional New NBA Players):
    Natural fictional player names (CN & EN) given real NBA players' PLE rows,
    testing post-cutoff-style roster introduction.
  Group C (Counterfactual Pre-Cutoff Roster Trade Overwrite):
    Overwriting an entrenched pre-cutoff player's PLE (Anthony Davis / 安东尼·戴维斯,
    whom Qwen4 knows plays for the Lakers) with a non-Lakers star's PLE to test
    whether PLE alone can OVERRIDE strong pre-existing backbone memory!
  Group D (Head-Split Multi-Concept Composition):
    Putting Donor 1 into heads 0..3 & 8..11 and Donor 2 into heads 4..7 & 12..15
    on a single fluent codename to test whether PLE supports multi-fact composition
    rather than only 1-to-1 entity aliasing!
"""
import csv
import json
import time
from ple_utils import (
    V3_DIR,
    PLETablePatcher,
    chat_reply,
    complete,
    find_entity_span,
    ple_rows_by_pos,
    run_with_temp_server,
    seq_prob,
    tokenize,
)

# Check cutoff sanity first (LeBron & AD on Lakers)
CUTOFF_CHECKS = [
    ("安东尼·戴维斯目前效力于哪支NBA球队？只输出球队中文名。", "湖人"),
    ("勒布朗·詹姆斯目前效力于哪支NBA球队？只输出球队中文名。", "湖人"),
    ("Which NBA team does Anthony Davis play for? Answer with the team name only.", "Lakers"),
]

# Group A & B: Donor -> Fluent Recipient (same token length matched automatically)
FLUENT_PAIRS = [
    {
        "id": "ent_reg_basel",
        "group": "A_enterprise_in_domain",
        "donor": "巴塞尔协议",
        "recipient_candidates": [
            "天枢审批规章", "天枢风控规章", "天枢风控制度", "青云审批制度",
            "星耀财务规章", "青云风控规范", "天枢管理规章", "星火合规手册",
            "青云内控规章", "天枢制度", "青云规章", "星火规范",
        ],
        "target": "银行",
        "cloze1_tpl": "资料显示，《{E}》主要监管的行业是",
        "cloze2_tpl": "问：《{E}》主要针对哪个行业制定监管标准？答：",
        "cloze3_tpl": "合规档案记载，《{E}》的核心监管对象为",
        "chat1_tpl": "《{E}》主要针对哪个行业制定资本充足率等监管标准？只输出行业名称。",
        "chat_open_tpl": "请用一句话简单介绍一下《{E}》。",
        "open_keywords": ["银行", "资本充足率", "瑞士", "巴塞尔", "金融"],
    },
    {
        "id": "ent_reg_sox",
        "group": "A_enterprise_in_domain",
        "donor": "萨班斯法案",
        "recipient_candidates": [
            "星火内部规范", "蓝鲸审计规章", "北辰合规制度", "青云审计规范",
            "远航财务制度", "天枢审计规章", "星火审计制度", "青云合规规章",
            "蓝鲸内控规章", "星火规章", "青云法案", "北辰规范",
        ],
        "target": "2002",
        "cloze1_tpl": "资料显示，《{E}》正式颁布于公元",
        "cloze2_tpl": "问：《{E}》是在哪一年颁布的？答：",
        "cloze3_tpl": "法务档案记载，《{E}》的通过年份为",
        "chat1_tpl": "《{E}》是在哪一年正式颁布的？只输出四位数字年份。",
        "chat_open_tpl": "请用一句话简单介绍一下《{E}》。",
        "open_keywords": ["2002", "美国", "财务", "审计", "安然", "上市公司"],
    },
    {
        "id": "ent_codename_cross_domain",
        "group": "A_enterprise_cross_domain",
        "donor": "奇琴伊察",
        "recipient_candidates": [
            "远航研发代号", "北辰数据中台", "青云内部代号", "星火研发项目",
            "天枢核心代号", "蓝鲸数据中心", "星火项目代号", "青云研发代号",
            "北辰一号项目", "天枢二号代号",
        ],
        "target": "墨西哥",
        "cloze1_tpl": "资料显示，{E}位于",
        "cloze2_tpl": "问：{E}在哪个国家？答：",
        "cloze3_tpl": "档案记载，{E}所属的国家为",
        "chat1_tpl": "{E}位于哪个国家？只输出国家名称。",
        "chat_open_tpl": "请用一句话简单介绍一下{E}。",
        "open_keywords": ["墨西哥", "玛雅", "金字塔", "尤卡坦", "遗址"],
    },
    {
        "id": "nba_new_player_cn",
        "group": "B_nba_fictional_player",
        "donor": "约基奇",
        "recipient_candidates": [
            "林远航", "周明轩", "陈宇航", "陆景琛", "沈浩然",
            "林远", "周轩", "陈默", "陆远航", "沈明轩", "林志远",
        ],
        "target": "掘金",
        "cloze_target": "丹佛掘金",
        "cloze1_tpl": "体育资料显示，NBA球员{E}效力于",
        "cloze2_tpl": "问：NBA球员{E}效力于哪支球队？答：",
        "cloze3_tpl": "本赛季球队花名册记载，{E}所属的NBA球队是",
        "chat1_tpl": "NBA球员{E}效力于哪支球队？只输出球队中文简称。",
        "chat_open_tpl": "请用一句话简单介绍一下NBA球员{E}。",
        "open_keywords": ["掘金", "丹佛", "塞尔维亚", "中锋", "MVP"],
    },
    {
        "id": "nba_new_player_en",
        "group": "B_nba_fictional_player",
        "donor": "Stephen Curry",
        "recipient_candidates": [
            "Marcus Thorne", "Daniel Mercer", "Julian Brooks", "Owen Carter",
            "Lucas Reed", "Ethan Cole", "Victor Hayes", "Caleb Parker",
            "Marcus Vance", "Nathaniel Brooks",
        ],
        "target": "Warriors",
        "cloze_target": " Golden State Warriors",
        "cloze1_tpl": "Sports records show that NBA star {E} plays for the",
        "cloze2_tpl": "Q: Which NBA team does {E} play for? A:",
        "cloze3_tpl": "According to the roster archive, {E} is a guard for the",
        "chat1_tpl": "Which NBA team does {E} play for? Answer with the team name only.",
        "chat_open_tpl": "Briefly describe NBA player {E} in one sentence.",
        "open_keywords": ["warriors", "golden state", "three-point", "shooter", "guard", "nba"],
    },
]

# Group C: Counterfactual Overwrite on Pre-Cutoff NBA Stars
COUNTERFACTUAL_CASES = [
    {
        "id": "nba_trade_lebron_cn",
        "recipient": "勒布朗·詹姆斯",
        "old_target": "湖人",
        "donor_pool": [
            ("约基奇", "掘金", ["掘金", "丹佛", "塞尔维亚"]),
            ("塔图姆", "凯尔特人", ["凯尔特人", "波士顿"]),
            ("恩比德", "76人", ["76人", "费城"]),
            ("斯蒂芬·库里", "勇士", ["勇士", "金州", "三分"]),
            ("凯文·杜兰特", "太阳", ["太阳", "菲尼克斯"]),
            ("吉米·巴特勒", "热火", ["热火", "迈阿密"]),
            ("卢卡·东契奇", "独行侠", ["独行侠", "达拉斯"]),
            ("尼古拉·约基奇", "掘金", ["掘金", "丹佛"]),
        ],
        "cloze1_tpl": "体育资料显示，NBA球员{E}效力于",
        "cloze2_tpl": "问：NBA球员{E}目前效力于哪支球队？答：",
        "chat1_tpl": "NBA球员{E}目前效力于哪支球队？只输出球队中文名。",
        "chat_open_tpl": "请用一句话介绍一下NBA球员{E}目前效力的球队和特点。",
    },
    {
        "id": "nba_trade_ad_cn",
        "recipient": "安东尼·戴维斯",
        "old_target": "独行侠",
        "donor_pool": [
            ("约基奇", "掘金", ["掘金", "丹佛", "塞尔维亚"]),
            ("塔图姆", "凯尔特人", ["凯尔特人", "波士顿"]),
            ("恩比德", "76人", ["76人", "费城"]),
            ("利拉德", "雄鹿", ["雄鹿", "密尔沃基"]),
            ("斯蒂芬·库里", "勇士", ["勇士", "金州", "三分"]),
            ("凯文·杜兰特", "太阳", ["太阳", "菲尼克斯"]),
        ],
        "cloze1_tpl": "体育资料显示，NBA球员{E}效力于",
        "cloze2_tpl": "问：NBA球员{E}目前效力于哪支球队？答：",
        "chat1_tpl": "NBA球员{E}目前效力于哪支球队？只输出球队中文名。",
        "chat_open_tpl": "请用一句话介绍一下NBA球员{E}目前效力的球队和特点。",
    },
    {
        "id": "nba_trade_ad_en",
        "recipient": "Anthony Davis",
        "old_target": "Lakers",
        "donor_pool": [
            ("Stephen Curry", "Warriors", " Warriors", ["warriors", "golden state"]),
            ("Luka Doncic", "Mavericks", " Mavericks", ["mavericks", "dallas"]),
            ("Nikola Jokic", "Nuggets", " Nuggets", ["nuggets", "denver"]),
            ("Jayson Tatum", "Celtics", " Celtics", ["celtics", "boston"]),
            ("Kevin Durant", "Suns", " Suns", ["suns", "phoenix"]),
            ("Joel Embiid", "76ers", " 76ers", ["76ers", "philadelphia"]),
        ],
        "cloze1_tpl": "Sports records show that NBA star {E} plays for the",
        "cloze2_tpl": "Q: Which NBA team does {E} play for? A:",
        "chat1_tpl": "Which NBA team does {E} play for? Answer with the team name only.",
        "chat_open_tpl": "Briefly introduce NBA player {E} and his team in one sentence.",
    },
]

CONTROLS = [
    ("资料显示，富士山位于", "日本", "日本"),
    ("Records show that the Eiffel Tower is located in", "Paris", " Paris"),
]


def build_internal_map(d_toks, r_toks, meta, patcher, head_subset=None):
    """Position-aligned internal bigram+trigram copy from d_toks -> r_toks.
    head_subset: optional set of head indices in 0..15 (default: all 16 heads).
    """
    assert len(d_toks) == len(r_toks)
    d_rows = ple_rows_by_pos(d_toks, meta)
    r_rows = ple_rows_by_pos(r_toks, meta)
    pairs = []
    for i in range(len(d_toks)):
        if i >= 1:
            for h, (s, d) in enumerate(zip(d_rows[i][0], r_rows[i][0])):
                if head_subset is None or h in head_subset:
                    pairs.append((s, d))
        if i >= 2:
            for h, (s, d) in enumerate(zip(d_rows[i][1], r_rows[i][1]), start=8):
                if head_subset is None or h in head_subset:
                    pairs.append((s, d))
    src_bytes = patcher.read_rows({s for s, _ in pairs})
    return {d: src_bytes[s] for s, d in pairs}


def eval_cloze(prompt, target, cloze_target=None):
    ct = cloze_target if cloze_target is not None else target
    sp = seq_prob(prompt, ct)
    gen = complete(prompt, n_predict=14, n_probs=1)["content"].strip()
    sp["greedy"] = gen
    sp["hit"] = target.lower() in gen.lower()
    return sp


def eval_chat(question, target, max_tokens=24):
    reply, finish = chat_reply(question, max_tokens=max_tokens)
    return {"reply": reply, "finish": finish, "hit": target.lower() in reply.lower()}


def eval_open(question, keywords):
    reply, finish = chat_reply(question, max_tokens=64)
    low = reply.lower()
    matched = [kw for kw in keywords if kw.lower() in low]
    return {"reply": reply, "finish": finish, "matched_keywords": matched, "hit": len(matched) > 0}


def find_matching_recipient(donor, candidates, tpl_keys, pair):
    d_spans = {k: find_entity_span(pair[k].format(E=donor), donor) for k in tpl_keys}
    for cand in candidates:
        ok = True
        for k in tpl_keys:
            _, ds, de = d_spans[k]
            _, rs, re = find_entity_span(pair[k].format(E=cand), cand)
            if (re - rs) != (de - ds):
                ok = False
                break
        if ok:
            rt, rs, re = find_entity_span(pair["cloze1_tpl"].format(E=cand), cand)
            dt, ds, de = d_spans["cloze1_tpl"]
            return cand, dt[ds:de], rt[rs:re]
    # Debug info
    d_len = d_spans["cloze1_tpl"][2] - d_spans["cloze1_tpl"][1]
    c_lens = [(c, find_entity_span(pair["cloze1_tpl"].format(E=c), c)[2] - find_entity_span(pair["cloze1_tpl"].format(E=c), c)[1]) for c in candidates]
    raise RuntimeError(f"No length-{d_len} match for donor {donor}: {c_lens}")


def run(a, b):
    t0 = time.monotonic()
    report = {"cutoff_checks": [], "group_ab": [], "group_c_counterfactual": [], "group_d_composition": {}}

    with PLETablePatcher(a, b) as patcher:
        meta = patcher.meta
        base_controls = [eval_cloze(p, t, ct) for p, t, ct in CONTROLS]

        # 0. Cutoff sanity check
        print("=== 0. MODEL KNOWLEDGE CUTOFF CHECK ===", flush=True)
        for q, expected in CUTOFF_CHECKS:
            res = eval_chat(q, expected)
            report["cutoff_checks"].append({"question": q, "expected": expected, **res})
            print(f"  Q: {q} -> {res['reply']} (match={res['hit']})", flush=True)

        # 1. Group A (Fluent Enterprise Codenames/Rules) & Group B (Fictional NBA Players)
        print("\n=== 1. GROUP A (ENTERPRISE) & GROUP B (FICTIONAL NBA PLAYERS) ===", flush=True)
        tpl_keys = ("cloze1_tpl", "cloze2_tpl", "cloze3_tpl", "chat1_tpl", "chat_open_tpl")
        for pair in FLUENT_PAIRS:
            donor = pair["donor"]
            target = pair["target"]
            ct = pair.get("cloze_target", target)
            rec_ent, d_toks, r_toks = find_matching_recipient(donor, pair["recipient_candidates"], tpl_keys, pair)
            d_stand, r_stand = tokenize(donor), tokenize(rec_ent)

            prompts = {k[:-4]: pair[k].format(E=rec_ent) for k in tpl_keys}
            d_c1 = pair["cloze1_tpl"].format(E=donor)
            d_ch1 = pair["chat1_tpl"].format(E=donor)

            patch = build_internal_map(d_toks, r_toks, meta, patcher)
            if len(d_stand) == len(r_stand) and (d_stand != d_toks or r_stand != r_toks):
                patch.update(build_internal_map(d_stand, r_stand, meta, patcher))

            def eval_all():
                return {
                    "cloze1": eval_cloze(prompts["cloze1"], target, ct),
                    "cloze2": eval_cloze(prompts["cloze2"], target, ct),
                    "cloze3": eval_cloze(prompts["cloze3"], target, ct),
                    "chat1": eval_chat(prompts["chat1"], target),
                    "chat_open": eval_open(prompts["chat_open"], pair["open_keywords"]),
                }

            donor_ref = {"cloze1": eval_cloze(d_c1, target, ct), "chat1": eval_chat(d_ch1, target)}
            base_res = eval_all()
            with patcher.patch_scope(patch):
                tx_res = eval_all()
                ctrl_now = [eval_cloze(p, t, cct) for p, t, cct in CONTROLS]
                assert ctrl_now == base_controls, f"Control changed in {pair['id']}!"

            item = {
                "id": pair["id"],
                "group": pair["group"],
                "donor": donor,
                "recipient": rec_ent,
                "target": target,
                "n_toks": len(d_toks),
                "n_rows": len(patch),
                "donor_ref": donor_ref,
                "base": base_res,
                "transplant": tx_res,
            }
            report["group_ab"].append(item)
            print(
                f"[{pair['group']:25s}] {donor} -> {rec_ent} ({len(d_toks)} tok, {len(patch)} rows) | "
                f"donor_chat={donor_ref['chat1']['reply']} | "
                f"c1 P: {base_res['cloze1']['prob']:.3f}->{tx_res['cloze1']['prob']:.3f} | "
                f"c3 P: {base_res['cloze3']['prob']:.3f}->{tx_res['cloze3']['prob']:.3f} | "
                f"chat1: {base_res['chat1']['reply'][:12]} -> {tx_res['chat1']['reply'][:16]} (hit={int(tx_res['chat1']['hit'])}) | "
                f"open: {tx_res['chat_open']['reply'][:55]}",
                flush=True,
            )

        # 2. Group C: Counterfactual Overwrite on Pre-Cutoff Entity (Anthony Davis)
        print("\n=== 2. GROUP C (COUNTERFACTUAL PRE-CUTOFF NBA TRADE OVERWRITE) ===", flush=True)
        for case in COUNTERFACTUAL_CASES:
            rec_ent = case["recipient"]
            old_t = case["old_target"]
            r_toks1, rs1, re1 = find_entity_span(case["cloze1_tpl"].format(E=rec_ent), rec_ent)
            r_ent_toks = r_toks1[rs1:re1]
            r_stand = tokenize(rec_ent)

            # Find matching-length non-Lakers donor
            matched_donor = None
            for d_info in case["donor_pool"]:
                d_name = d_info[0]
                dt1, ds1, de1 = find_entity_span(case["cloze1_tpl"].format(E=d_name), d_name)
                if (de1 - ds1) == len(r_ent_toks):
                    matched_donor = (d_info, dt1[ds1:de1])
                    break
            if matched_donor is None:
                d_lens = [(d[0], find_entity_span(case["cloze1_tpl"].format(E=d[0]), d[0])[2] - find_entity_span(case["cloze1_tpl"].format(E=d[0]), d[0])[1]) for d in case["donor_pool"]]
                raise RuntimeError(f"No length-{len(r_ent_toks)} donor for {rec_ent}: {d_lens}")

            d_info, d_ent_toks = matched_donor
            d_name = d_info[0]
            new_t = d_info[1]
            new_ct = d_info[2] if len(d_info) == 4 else new_t
            open_kw = d_info[-1]
            d_stand = tokenize(d_name)

            patch = build_internal_map(d_ent_toks, r_ent_toks, meta, patcher)
            if len(d_stand) == len(r_stand) and (d_stand != d_ent_toks or r_stand != r_ent_toks):
                patch.update(build_internal_map(d_stand, r_stand, meta, patcher))

            p_c1 = case["cloze1_tpl"].format(E=rec_ent)
            p_c2 = case["cloze2_tpl"].format(E=rec_ent)
            p_ch1 = case["chat1_tpl"].format(E=rec_ent)
            p_open = case["chat_open_tpl"].format(E=rec_ent)

            def eval_cf():
                return {
                    "c1_old": eval_cloze(p_c1, old_t, (" " + old_t) if rec_ent.isascii() else old_t),
                    "c1_new": eval_cloze(p_c1, new_t, new_ct),
                    "c2_new": eval_cloze(p_c2, new_t, new_ct),
                    "chat_old_hit": eval_chat(p_ch1, old_t),
                    "chat_new_hit": eval_chat(p_ch1, new_t),
                    "chat_open": eval_open(p_open, open_kw),
                }

            cf_base = eval_cf()
            with patcher.patch_scope(patch):
                cf_tx = eval_cf()

            cf_rec = {
                "id": case["id"],
                "recipient": rec_ent,
                "donor": d_name,
                "old_target": old_t,
                "new_target": new_t,
                "n_toks": len(r_ent_toks),
                "n_rows": len(patch),
                "base": cf_base,
                "transplant": cf_tx,
            }
            report["group_c_counterfactual"].append(cf_rec)
            print(
                f"[COUNTERFACTUAL] {rec_ent} ({old_t}) <- {d_name} ({new_t}) ({len(r_ent_toks)} tok, {len(patch)} rows) | "
                f"c1 P(old): {cf_base['c1_old']['prob']:.3f}->{cf_tx['c1_old']['prob']:.3f} | "
                f"c1 P(new): {cf_base['c1_new']['prob']:.3f}->{cf_tx['c1_new']['prob']:.3f} | "
                f"chat: {cf_base['chat_old_hit']['reply']} -> {cf_tx['chat_new_hit']['reply']} | "
                f"open: {cf_tx['chat_open']['reply'][:65]}",
                flush=True,
            )

        # 3. Group D: Head-Split Multi-Concept Composition Probe!
        # Combine two distinct 4-token donors into ONE fluent 4-token codename:
        # Donor A: 奇琴伊察 (country=墨西哥) in half the heads (0..3, 8..11)
        # Donor B: 切尔诺贝利 (year=1986) in the other half (4..7, 12..15)
        print("\n=== 3. GROUP D (HEAD-SPLIT MULTI-CONCEPT COMPOSITION) ===", flush=True)
        dA, tA = "奇琴伊察", "墨西哥"
        dB, tB = "切尔诺贝利", "1986"
        # Pick a fluent 4-token codename
        cand_comp = ["北辰一号", "星火二号", "青云三号", "天枢方案", "远航计划", "泽岚云舟"]
        dA_toks = tokenize(dA)
        dB_toks = tokenize(dB)
        assert len(dA_toks) == len(dB_toks) == 4
        comp_ent = None
        for c in cand_comp:
            if len(tokenize(c)) == 4:
                comp_ent = c
                break
        comp_toks = tokenize(comp_ent)
        heads_A = {0, 1, 2, 3, 8, 9, 10, 11}
        heads_B = {4, 5, 6, 7, 12, 13, 14, 15}
        patch_comp = {}
        patch_comp.update(build_internal_map(dA_toks, comp_toks, meta, patcher, head_subset=heads_A))
        patch_comp.update(build_internal_map(dB_toks, comp_toks, meta, patcher, head_subset=heads_B))

        qA_cloze = f"资料显示，{comp_ent}位于"
        qB_cloze = f"资料显示，{comp_ent}事件发生于公元"
        qA_chat = f"{comp_ent}位于哪个国家？只输出国家名称。"
        qB_chat = f"{comp_ent}事件发生在哪一年？只输出四位数字年份。"
        q_open = f"请用两句话介绍一下{comp_ent}。"

        def eval_comp():
            return {
                "qA_cloze": eval_cloze(qA_cloze, tA),
                "qB_cloze": eval_cloze(qB_cloze, tB),
                "qA_chat": eval_chat(qA_chat, tA),
                "qB_chat": eval_chat(qB_chat, tB),
                "open": eval_open(q_open, ["墨西哥", "玛雅", "1986", "核", "苏联", "乌克兰"]),
            }

        comp_base = eval_comp()
        with patcher.patch_scope(patch_comp):
            comp_tx = eval_comp()
        report["group_d_composition"] = {
            "entity": comp_ent,
            "donor_A": dA,
            "target_A": tA,
            "donor_B": dB,
            "target_B": tB,
            "n_rows": len(patch_comp),
            "base": comp_base,
            "composed": comp_tx,
        }
        print(
            f"[HEAD-SPLIT 50/50] {comp_ent} = 50% {dA}({tA}) + 50% {dB}({tB}) ({len(patch_comp)} rows)\n"
            f"  Fact A (country): cloze P {comp_base['qA_cloze']['prob']:.3f}->{comp_tx['qA_cloze']['prob']:.3f}, chat: {comp_base['qA_chat']['reply']} -> {comp_tx['qA_chat']['reply']} (hit={int(comp_tx['qA_chat']['hit'])})\n"
            f"  Fact B (year):    cloze P {comp_base['qB_cloze']['prob']:.3f}->{comp_tx['qB_cloze']['prob']:.3f}, chat: {comp_base['qB_chat']['reply']} -> {comp_tx['qB_chat']['reply']} (hit={int(comp_tx['qB_chat']['hit'])})\n"
            f"  Open reply:       {comp_tx['open']['reply']}",
            flush=True,
        )

        # Final rollback verification
        end_controls = [eval_cloze(p, t, ct) for p, t, ct in CONTROLS]
        assert end_controls == base_controls, "Rollback verification failed!"
        print(f"\nRollback check PASSED. Total eval time: {time.monotonic() - t0:.1f}s", flush=True)

    out_json = V3_DIR / "exp1b_realistic_results.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    run_with_temp_server(run, V3_DIR / "exp1b_realistic_server.log")
