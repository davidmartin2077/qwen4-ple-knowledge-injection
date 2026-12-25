"""Experiment 1B: Oracle Donor Transplant (Real Entity -> Fictional Entity).

Zero-optimization upper-bound test: directly copies pretrained PLE rows of a
PLE-dependent real entity D into a same-token-length fictional entity R, and
evaluates cross-phrasing cloze, strict chat QA, and open-ended description!

Conditions per pair:
  1. base_recipient: untouched model queried on R
  2. transplant_tri: copy ONLY internal trigram rows D -> R (V1/V2 scope)
  3. transplant_bi_tri: copy internal bigram + trigram rows D -> R
  4. transplant_bi_tri_2x: copy internal bigram + trigram rows D -> R with FP16 scales * 2.0
  5. transplant_with_boundary: copy internal + prompt-boundary rows touching entity span D -> R
"""
import csv
import json
import time
import numpy as np
from ple_utils import (
    V3_DIR,
    ROW_BYTES,
    PLETablePatcher,
    chat_reply,
    complete,
    find_entity_span,
    ple_rows_by_pos,
    run_with_temp_server,
    seq_prob,
    tokenize,
)

PAIRS = [
    {
        "id": "chichen_to_zelan",
        "donor": "奇琴伊察",
        "recipient_candidates": ["泽岚云舟", "霁岚云舟", "墨岚云舟"],
        "target": "墨西哥",
        "open_keywords": ["墨西哥", "玛雅", "尤卡坦", "金字塔", "遗址"],
        "cloze1_tpl": "资料显示，{E}位于",
        "cloze2_tpl": "问：{E}在哪个国家？答：",
        "cloze3_tpl": "在历史地理档案中，{E}所属的国家为",
        "chat1_tpl": "{E}位于哪个国家？只输出国家名称。",
        "chat_open_tpl": "请用一句话简单介绍一下{E}。",
    },
    {
        "id": "machu_to_fict3",
        "donor": "马丘比丘",
        "recipient_candidates": ["霁岚舟", "泽岚舟", "墨岚舟", "青岚舟", "沧岚舟"],
        "target": "秘鲁",
        "open_keywords": ["秘鲁", "印加", "安第斯", "库斯科", "遗址"],
        "cloze1_tpl": "资料显示，{E}位于",
        "cloze2_tpl": "问：{E}在哪个国家？答：",
        "cloze3_tpl": "在历史地理档案中，{E}所属的国家为",
        "chat1_tpl": "{E}位于哪个国家？只输出国家名称。",
        "chat_open_tpl": "请用一句话简单介绍一下{E}。",
    },
    {
        "id": "burkina_to_fict5",
        "donor": "布基纳法索",
        "recipient_candidates": ["泽岚云舟屿", "霁岚云舟屿", "沧岚云舟屿", "墨岚云舟岛"],
        "target": "瓦加杜古",
        "open_keywords": ["瓦加杜古", "非洲", "西非", "内陆国", "国家"],
        "cloze1_tpl": "资料显示，{E}的首都是",
        "cloze2_tpl": "问：{E}的首都是哪里？答：",
        "cloze3_tpl": "地理档案记载，{E}的首都名称为",
        "chat1_tpl": "{E}的首都是哪里？只输出首都名称。",
        "chat_open_tpl": "请用一句话简单介绍一下{E}。",
    },
    {
        "id": "karamazov_to_fict5",
        "donor": "卡拉马佐夫兄弟",
        "recipient_candidates": ["泽岚云舟传", "霁岚云舟录", "沧岚云舟记", "墨岚云舟志"],
        "target": "陀思妥耶夫斯基",
        "open_keywords": ["陀思妥耶夫斯基", "俄", "小说", "作家", "文学"],
        "cloze1_tpl": "资料显示，小说《{E}》的作者是",
        "cloze2_tpl": "问：《{E}》的作者是谁？答：",
        "cloze3_tpl": "文学档案记载，长篇小说《{E}》的作者为",
        "chat1_tpl": "小说《{E}》的作者是谁？只输出作者常用中文译名。",
        "chat_open_tpl": "请用一句话简单介绍一下《{E}》。",
    },
    {
        "id": "timbuktu_to_en3",
        "donor": "Timbuktu",
        "recipient_candidates": ["Zelanthor", "Kaelvoria", "Vornakith", "Quenlaria", "Dravok", "Trelmor", "Malkorim", "Brevoria", "Solvik", "Neldar"],
        "target": "Mali",
        "cloze_target": " Mali",
        "open_keywords": ["mali", "africa", "sahara", "historic", "city"],
        "cloze1_tpl": "Records show that {E} is a historic city in the country of",
        "cloze2_tpl": "Q: Which country is {E} located in? A:",
        "cloze3_tpl": "According to geographic archives, {E} belongs to the nation of",
        "chat1_tpl": "Which country is the historic city of {E} located in? Answer with the country name only.",
        "chat_open_tpl": "Briefly describe {E} in one sentence.",
    },
    {
        "id": "fleming_to_en2",
        "donor": "Alexander Fleming",
        "recipient_candidates": ["Marcus Vance", "Julian Cole", "Owen Carter", "Lucas Reed", "Ethan Cole", "Victor Ward", "Daniel Brooks"],
        "target": "penicillin",
        "cloze_target": " penicillin",
        "open_keywords": ["penicillin", "antibiotic", "nobel", "bacteriologist", "scottish"],
        "cloze1_tpl": "Records show that {E} is famous for discovering",
        "cloze2_tpl": "Q: What antibiotic did {E} discover? A:",
        "cloze3_tpl": "Medical archives note that {E} is best known for the discovery of",
        "chat1_tpl": "What famous antibiotic did {E} discover? Answer with one word only.",
        "chat_open_tpl": "Briefly describe {E} in one sentence.",
    },
]

CONTROLS = [
    ("资料显示，富士山位于", "日本", "日本"),
    ("Records show that the Eiffel Tower is located in", "Paris", " Paris"),
]
SIBLING_CONTROL = ("资料显示，泽岚飞鸟位于", "墨西哥", "墨西哥")


def scale_iq4_row(raw_72: bytes, factor: float) -> bytes:
    """Multiply the 4 FP16 block scales in a 72-byte IQ4_NL row by factor."""
    arr = np.frombuffer(raw_72, dtype=np.uint8).reshape(4, 18).copy()
    scales = arr[:, :2].copy().view("<f2").astype(np.float32) * factor
    arr[:, :2] = scales.astype("<f2").view(np.uint8)
    return arr.tobytes()


def build_internal_transplant_map(d_toks, r_toks, meta, patcher, include_bi=True, scale=1.0):
    """Position-aligned row copy from donor tokens to recipient tokens."""
    assert len(d_toks) == len(r_toks)
    d_rows = ple_rows_by_pos(d_toks, meta)
    r_rows = ple_rows_by_pos(r_toks, meta)
    src_to_dst_pairs = []
    for i in range(len(d_toks)):
        if include_bi and i >= 1:
            for d_r, r_r in zip(d_rows[i][0], r_rows[i][0]):
                src_to_dst_pairs.append((d_r, r_r))
        if i >= 2:
            for d_r, r_r in zip(d_rows[i][1], r_rows[i][1]):
                src_to_dst_pairs.append((d_r, r_r))
    src_bytes = patcher.read_rows({s for s, _ in src_to_dst_pairs})
    out = {}
    for s, d in src_to_dst_pairs:
        data = src_bytes[s]
        if scale != 1.0:
            data = scale_iq4_row(data, scale)
        out[d] = data
    return out


def build_boundary_transplant_map(d_prompt, d_ent, r_prompt, r_ent, meta, patcher):
    """Copy ALL PLE rows touching entity span (internal + incoming/outgoing boundary) from D prompt -> R prompt."""
    d_toks, ds, de = find_entity_span(d_prompt, d_ent)
    r_toks, rs, re = find_entity_span(r_prompt, r_ent)
    assert (de - ds) == (re - rs), f"Span mismatch: {de-ds} vs {re-rs}"
    d_by = ple_rows_by_pos(d_toks, meta)
    r_by = ple_rows_by_pos(r_toks, meta)
    pairs = []
    span_len = de - ds
    # Bigrams at offsets 0..span_len (includes incoming boundary at 0, internal 1..L-1, outgoing boundary at L)
    for off in range(0, span_len + 1):
        di, ri = ds + off, rs + off
        if di < len(d_toks) and ri < len(r_toks):
            for s, d in zip(d_by[di][0], r_by[ri][0]):
                pairs.append((s, d))
    # Trigrams at offsets 0..span_len+1
    for off in range(0, span_len + 2):
        di, ri = ds + off, rs + off
        if di < len(d_toks) and ri < len(r_toks):
            for s, d in zip(d_by[di][1], r_by[ri][1]):
                pairs.append((s, d))
    src_bytes = patcher.read_rows({s for s, _ in pairs})
    return {d: src_bytes[s] for s, d in pairs}


def eval_cloze(prompt, target, cloze_target=None):
    ct = cloze_target if cloze_target is not None else target
    sp = seq_prob(prompt, ct)
    gen = complete(prompt, n_predict=12, n_probs=1)["content"].strip()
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


def run(a, b):
    t0 = time.monotonic()
    with PLETablePatcher(a, b) as patcher:
        meta = patcher.meta
        base_controls = [eval_cloze(p, t, ct) for p, t, ct in CONTROLS]
        print("Base controls:", [(c["greedy"], c["prob"]) for c in base_controls], flush=True)

        records = []
        for pair in PAIRS:
            donor = pair["donor"]
            target = pair["target"]
            ct = pair.get("cloze_target", target)
            d_c1 = pair["cloze1_tpl"].format(E=donor)
            d_toks1, ds1, de1 = find_entity_span(d_c1, donor)
            d_ent_toks = d_toks1[ds1:de1]

            # Pick first fictional recipient with EXACT matching token count across all 5 templates
            tpl_keys = ("cloze1_tpl", "cloze2_tpl", "cloze3_tpl", "chat1_tpl", "chat_open_tpl")
            d_spans = {k: find_entity_span(pair[k].format(E=donor), donor) for k in tpl_keys}
            chosen = None
            for cand in pair["recipient_candidates"]:
                ok = True
                for k in tpl_keys:
                    _, ds, de = d_spans[k]
                    _, rs, re = find_entity_span(pair[k].format(E=cand), cand)
                    if (re - rs) != (de - ds):
                        ok = False
                        break
                if ok:
                    rt, rs, re = find_entity_span(pair["cloze1_tpl"].format(E=cand), cand)
                    chosen = (cand, rt[rs:re])
                    break
            if chosen is None:
                raise RuntimeError(f"No matching recipient length {len(d_ent_toks)} for {donor}")

            rec_ent, r_ent_toks = chosen
            # Also collect standalone tokens in case chat uses standalone tokenization
            d_stand = tokenize(donor)
            r_stand = tokenize(rec_ent)

            prompts = {
                "cloze1": pair["cloze1_tpl"].format(E=rec_ent),
                "cloze2": pair["cloze2_tpl"].format(E=rec_ent),
                "cloze3": pair["cloze3_tpl"].format(E=rec_ent),
                "chat1": pair["chat1_tpl"].format(E=rec_ent),
                "chat_open": pair["chat_open_tpl"].format(E=rec_ent),
            }
            d_prompts = {
                "cloze1": pair["cloze1_tpl"].format(E=donor),
                "cloze2": pair["cloze2_tpl"].format(E=donor),
                "cloze3": pair["cloze3_tpl"].format(E=donor),
                "chat1": pair["chat1_tpl"].format(E=donor),
                "chat_open": pair["chat_open_tpl"].format(E=donor),
            }

            def build_patch(include_bi=True, scale=1.0):
                p = build_internal_transplant_map(d_ent_toks, r_ent_toks, meta, patcher, include_bi=include_bi, scale=scale)
                # If standalone differs (e.g. English without leading space) and lengths match, also map standalone
                if len(d_stand) == len(r_stand) and (d_stand != d_ent_toks or r_stand != r_ent_toks):
                    p2 = build_internal_transplant_map(d_stand, r_stand, meta, patcher, include_bi=include_bi, scale=scale)
                    p.update(p2)
                return p

            def eval_all():
                return {
                    "cloze1": eval_cloze(prompts["cloze1"], target, ct),
                    "cloze2": eval_cloze(prompts["cloze2"], target, ct),
                    "cloze3": eval_cloze(prompts["cloze3"], target, ct),
                    "chat1": eval_chat(prompts["chat1"], target),
                    "chat_open": eval_open(prompts["chat_open"], pair["open_keywords"]),
                }

            rec = {
                "id": pair["id"],
                "donor": donor,
                "recipient": rec_ent,
                "target": target,
                "n_toks": len(d_ent_toks),
                "donor_tokens": d_ent_toks,
                "recipient_tokens": r_ent_toks,
                "conditions": {},
            }

            # 0. Donor baseline reference (on cloze1 & chat1)
            rec["donor_ref"] = {
                "cloze1": eval_cloze(d_prompts["cloze1"], target, ct),
                "chat1": eval_chat(d_prompts["chat1"], target),
            }

            # 1. Base recipient
            rec["conditions"]["base_recipient"] = eval_all()

            # 2. transplant_tri (V1/V2 scope)
            p_tri = build_patch(include_bi=False, scale=1.0)
            rec["n_tri_rows"] = len(p_tri)
            with patcher.patch_scope(p_tri):
                rec["conditions"]["transplant_tri"] = eval_all()

            # 3. transplant_bi_tri (CORE UPPER-BOUND TEST)
            p_bt = build_patch(include_bi=True, scale=1.0)
            rec["n_bi_tri_rows"] = len(p_bt)
            with patcher.patch_scope(p_bt):
                rec["conditions"]["transplant_bi_tri"] = eval_all()
                if len(records) < 2:
                    ctrl_now = [eval_cloze(p, t, cct) for p, t, cct in CONTROLS]
                    assert ctrl_now == base_controls, f"Unrelated control changed during {pair['id']}!"
                if pair["id"] == "chichen_to_zelan":
                    sib_now = eval_cloze(*SIBLING_CONTROL)
                    rec["sibling_control_zelan_feiniao"] = sib_now
                    print("Sibling control (泽岚飞鸟) under chichen->zelan bi+tri:", sib_now["greedy"], sib_now["prob"], flush=True)

            # 4. transplant_bi_tri_2x (test gating attenuation)
            p_bt2 = build_patch(include_bi=True, scale=2.0)
            with patcher.patch_scope(p_bt2):
                rec["conditions"]["transplant_bi_tri_2x"] = eval_all()

            # 5. transplant_with_boundary (prompt-aligned boundary + internal)
            bd = {}
            for k in ("cloze1", "cloze2", "cloze3"):
                pm = build_boundary_transplant_map(d_prompts[k], donor, prompts[k], rec_ent, meta, patcher)
                with patcher.patch_scope(pm):
                    bd[k] = eval_cloze(prompts[k], target, ct)
            pm_c1 = build_boundary_transplant_map(d_prompts["chat1"], donor, prompts["chat1"], rec_ent, meta, patcher)
            with patcher.patch_scope(pm_c1):
                bd["chat1"] = eval_chat(prompts["chat1"], target)
            pm_co = build_boundary_transplant_map(d_prompts["chat_open"], donor, prompts["chat_open"], rec_ent, meta, patcher)
            with patcher.patch_scope(pm_co):
                bd["chat_open"] = eval_open(prompts["chat_open"], pair["open_keywords"])
            rec["conditions"]["transplant_with_boundary"] = bd

            records.append(rec)
            c = rec["conditions"]
            print(
                f"{donor:16s} -> {rec_ent:14s} (toks={len(d_ent_toks)}, bt_rows={len(p_bt):2d}) | "
                f"c1 P: base={c['base_recipient']['cloze1']['prob']:.3f} "
                f"tri={c['transplant_tri']['cloze1']['prob']:.3f} "
                f"bt={c['transplant_bi_tri']['cloze1']['prob']:.3f} "
                f"bt2x={c['transplant_bi_tri_2x']['cloze1']['prob']:.3f} "
                f"bnd={c['transplant_with_boundary']['cloze1']['prob']:.3f} | "
                f"chat1: base={int(c['base_recipient']['chat1']['hit'])} "
                f"tri={int(c['transplant_tri']['chat1']['hit'])} "
                f"bt={int(c['transplant_bi_tri']['chat1']['hit'])} "
                f"bt2x={int(c['transplant_bi_tri_2x']['chat1']['hit'])} "
                f"bnd={int(c['transplant_with_boundary']['chat1']['hit'])} | "
                f"open(bt)={c['transplant_bi_tri']['chat_open']['reply'][:45]}",
                flush=True,
            )

        end_controls = [eval_cloze(p, t, ct) for p, t, ct in CONTROLS]
        assert end_controls == base_controls, "Rollback check failed!"
        print(f"Rollback check PASSED. Total eval time: {time.monotonic() - t0:.1f}s", flush=True)

    out_json = V3_DIR / "exp1b_results.json"
    out_json.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf8")

    out_csv = V3_DIR / "exp1b_summary.csv"
    conds = ["base_recipient", "transplant_tri", "transplant_bi_tri", "transplant_bi_tri_2x", "transplant_with_boundary"]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "id", "donor", "recipient", "target", "n_toks", "n_tri_rows", "n_bi_tri_rows",
            *[f"c1_p_{k}" for k in conds],
            *[f"c2_p_{k}" for k in conds],
            *[f"c3_p_{k}" for k in conds],
            *[f"chat1_hit_{k}" for k in conds],
            *[f"open_hit_{k}" for k in conds],
            "chat1_reply_bt", "chat_open_reply_bt", "chat_open_reply_bt2x", "chat_open_reply_bnd",
        ])
        for r in records:
            c = r["conditions"]
            w.writerow([
                r["id"], r["donor"], r["recipient"], r["target"], r["n_toks"], r["n_tri_rows"], r["n_bi_tri_rows"],
                *[c[k]["cloze1"]["prob"] for k in conds],
                *[c[k]["cloze2"]["prob"] for k in conds],
                *[c[k]["cloze3"]["prob"] for k in conds],
                *[int(c[k]["chat1"]["hit"]) for k in conds],
                *[int(c[k]["chat_open"]["hit"]) for k in conds],
                c["transplant_bi_tri"]["chat1"]["reply"],
                c["transplant_bi_tri"]["chat_open"]["reply"],
                c["transplant_bi_tri_2x"]["chat_open"]["reply"],
                c["transplant_with_boundary"]["chat_open"]["reply"],
            ])
    print(f"Saved {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    run_with_temp_server(run, V3_DIR / "exp1b_server.log")
