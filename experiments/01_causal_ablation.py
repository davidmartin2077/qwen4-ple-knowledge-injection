"""Study 1: Causal Ablation of Qwen4-35B-A3B Layer-1 PLE on Real Multi-Token Entities.

Measures how much factual recall depends on Layer-1 PLE rows across 6 nested levels:
  1. base: untouched model
  2. zero_int_tri: zero entity internal trigram rows
  3. zero_int_bi_tri: zero entity internal bigram + trigram rows
  4. rand_int_bi_tri: replace internal bigram + trigram rows with random rows from same heads
  5. zero_ent_touched: zero ALL PLE rows touching any entity token (internal + boundary)
  6. zero_all_prompt: zero EVERY PLE row read across the entire prompt
"""
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.iq4_nl import ROW_BYTES, validate_zero_iq4_nl
from src.ple_hash import internal_entity_rows, ple_rows_by_pos
from src.server_patcher import (
    EXE,
    RESULTS_DIR,
    PLETablePatcher,
    chat_reply,
    complete,
    find_entity_span,
    run_with_temp_server,
    seq_prob,
    tokenize,
)

OUT_DIR = RESULTS_DIR / "01_causal_ablation"

ENTITIES = [
    {
        "id": "machu_picchu",
        "tier": "famous_cn",
        "entity": "马丘比丘",
        "target": "秘鲁",
        "cloze1": "资料显示，马丘比丘位于",
        "cloze2": "问：马丘比丘在哪个国家？答：",
        "chat": "马丘比丘位于哪个国家？只输出国家名称。",
    },
    {
        "id": "reykjavik",
        "tier": "famous_cn",
        "entity": "雷克雅未克",
        "target": "冰岛",
        "cloze1": "地理档案：城市名称雷克雅未克，所属国家为",
        "cloze2": "问：雷克雅未克是哪个国家的首都？答：",
        "chat": "雷克雅未克是哪个国家的首都？只输出国家名称。",
    },
    {
        "id": "chernobyl",
        "tier": "famous_cn",
        "entity": "切尔诺贝利",
        "target": "1986",
        "cloze1": "资料显示，切尔诺贝利核事故发生于公元",
        "cloze2": "问：切尔诺贝利核事故发生在哪一年？答：",
        "chat": "切尔诺贝利核事故发生在哪一年？只输出四位阿拉伯数字年份。",
    },
    {
        "id": "one_hundred_years",
        "tier": "famous_cn",
        "entity": "百年孤独",
        "target": "马尔克斯",
        "cloze1": "资料显示，小说《百年孤独》的作者是",
        "cloze2": "问：《百年孤独》的作者是谁？答：",
        "chat": "小说《百年孤独》的作者是谁？只输出常用中文译名姓氏或全名。",
    },
    {
        "id": "mariana_trench",
        "tier": "famous_cn",
        "entity": "马里亚纳海沟",
        "target": "太平洋",
        "cloze1": "资料显示，马里亚纳海沟位于",
        "cloze2": "问：马里亚纳海沟位于哪个大洋？答：",
        "chat": "马里亚纳海沟位于哪个大洋？只输出大洋名称。",
    },
    {
        "id": "chichen_itza",
        "tier": "medium_cn",
        "entity": "奇琴伊察",
        "target": "墨西哥",
        "cloze1": "资料显示，奇琴伊察位于",
        "cloze2": "问：奇琴伊察在哪个国家？答：",
        "chat": "奇琴伊察位于哪个国家？只输出国家名称。",
    },
    {
        "id": "rosetta_stone",
        "tier": "medium_cn",
        "entity": "罗塞塔石碑",
        "target": "大英博物馆",
        "cloze1": "资料显示，罗塞塔石碑现收藏的博物馆是",
        "cloze2": "问：罗塞塔石碑现藏于哪座博物馆？答：",
        "chat": "罗塞塔石碑目前收藏于哪座博物馆？只输出博物馆名称。",
    },
    {
        "id": "ada_lovelace",
        "tier": "medium_cn",
        "entity": "阿达·洛夫莱斯",
        "target": "拜伦",
        "cloze1": "资料显示，阿达·洛夫莱斯的著名诗人父亲是",
        "cloze2": "问：阿达·洛夫莱斯的诗人父亲姓什么或叫什么？答：",
        "chat": "阿达·洛夫莱斯的著名诗人父亲是谁？只输出常用中文译名。",
    },
    {
        "id": "karamazov",
        "tier": "niche_cn",
        "entity": "卡拉马佐夫兄弟",
        "target": "陀思妥耶夫斯基",
        "cloze1": "资料显示，小说《卡拉马佐夫兄弟》的作者是",
        "cloze2": "问：《卡拉马佐夫兄弟》的作者是谁？答：",
        "chat": "小说《卡拉马佐夫兄弟》的作者是谁？只输出作者常用中文译名。",
    },
    {
        "id": "burkina_faso",
        "tier": "niche_cn",
        "entity": "布基纳法索",
        "target": "瓦加杜古",
        "cloze1": "资料显示，布基纳法索的首都是",
        "cloze2": "问：布基纳法索的首都是哪里？答：",
        "chat": "布基纳法索的首都是哪里？只输出首都名称。",
    },
    {
        "id": "alexander_fleming",
        "tier": "famous_en",
        "entity": "Alexander Fleming",
        "target": "penicillin",
        "cloze_target": " penicillin",
        "cloze1": "Records show that Alexander Fleming is famous for discovering",
        "cloze2": "Q: What antibiotic did Alexander Fleming discover? A:",
        "chat": "What famous antibiotic did Alexander Fleming discover? Answer with one word only.",
    },
    {
        "id": "timbuktu",
        "tier": "niche_en",
        "entity": "Timbuktu",
        "target": "Mali",
        "cloze_target": " Mali",
        "cloze1": "Records show that Timbuktu is a historic city in the country of",
        "cloze2": "Q: Which country is Timbuktu located in? A:",
        "chat": "Which country is the historic city of Timbuktu located in? Answer with the country name only.",
    },
]

CONTROLS = [
    ("资料显示，富士山位于", "日本", "日本"),
    ("Records show that the Eiffel Tower is located in", "Paris", " Paris"),
]


def eval_cloze(prompt, target, cloze_target=None):
    ct = cloze_target if cloze_target is not None else target
    sp = seq_prob(prompt, ct)
    gen = complete(prompt, n_predict=10, n_probs=1)["content"].strip()
    hit = target.lower() in gen.lower()
    sp["greedy"] = gen
    sp["hit"] = hit
    return sp


def eval_chat(question, target):
    reply, finish = chat_reply(question, max_tokens=24)
    hit = target.lower() in reply.lower()
    return {"reply": reply, "finish": finish, "hit": hit}


def random_same_head_rows(rows, meta, rng):
    """Map each row to a random row within the same PLE head."""
    offsets = meta["head_offsets"]
    vocabs = meta["head_vocab_sizes"]
    mapping = {}
    for r in rows:
        for h in range(len(offsets)):
            lo, hi = offsets[h], offsets[h] + vocabs[h]
            if lo <= r < hi:
                cand = int(rng.integers(lo, hi))
                while cand == r:
                    cand = int(rng.integers(lo, hi))
                mapping[r] = cand
                break
        else:
            raise ValueError(f"Row {r} outside all heads")
    return mapping


def rows_touching_span(tokens, s, e, meta):
    """All PLE rows that depend on any token inside [s, e):
    - bigrams at positions i in [s, min(e+1, len)) (covers prev->t_s, internal, t_{e-1}->next)
    - trigrams at positions i in [s, min(e+2, len)) (covers prev2->prev1->t_s, ..., t_{e-1}->next1->next2)
    """
    by_pos = ple_rows_by_pos(tokens, meta)
    rows = set()
    for i in range(s, min(e + 1, len(tokens))):
        rows.update(by_pos[i][0])
    for i in range(s, min(e + 2, len(tokens))):
        rows.update(by_pos[i][1])
    return sorted(rows)


def all_prompt_rows(tokens, meta):
    by_pos = ple_rows_by_pos(tokens, meta)
    rows = set()
    for bi, tri in by_pos:
        rows.update(bi)
        rows.update(tri)
    return sorted(rows)


def run(a, b):
    validate_zero_iq4_nl(EXE)
    zero_row = b"\x00" * ROW_BYTES
    rng = np.random.default_rng(2026)
    t_start = time.monotonic()

    with PLETablePatcher(a, b) as patcher:
        meta = patcher.meta

        # Baseline controls
        base_controls = [eval_cloze(p, t, ct) for p, t, ct in CONTROLS]
        print("Base controls:", [(c["greedy"], c["prob"]) for c in base_controls], flush=True)

        records = []
        for item in ENTITIES:
            ent = item["entity"]
            target = item["target"]
            ct = item.get("cloze_target", target)
            ent_toks = tokenize(ent)
            # Check span in cloze1 & cloze2
            toks1, s1, e1 = find_entity_span(item["cloze1"], ent)
            toks2, s2, e2 = find_entity_span(item["cloze2"], ent)
            # Use the actual in-context entity token sequence from cloze1 for internal n-grams
            # (also union with standalone if they differ due to leading space in English)
            ctx_ent_toks1 = toks1[s1:e1]
            ctx_ent_toks2 = toks2[s2:e2]

            bi_set, tri_set = set(), set()
            for tseq in (ent_toks, ctx_ent_toks1, ctx_ent_toks2):
                b_r, t_r = internal_entity_rows(tseq, meta)
                bi_set.update(b_r)
                tri_set.update(t_r)
            int_tri = sorted(tri_set)
            int_bi_tri = sorted(bi_set | tri_set)

            # Random same-head replacement bytes
            rand_src_map = random_same_head_rows(int_bi_tri, meta, rng)
            rand_bytes_lookup = patcher.read_rows(rand_src_map.values())
            rand_patch = {dst: rand_bytes_lookup[src] for dst, src in rand_src_map.items()}

            rec = {
                "id": item["id"],
                "tier": item["tier"],
                "entity": ent,
                "target": target,
                "standalone_tokens": ent_toks,
                "cloze1_ent_tokens": ctx_ent_toks1,
                "cloze2_ent_tokens": ctx_ent_toks2,
                "n_int_tri_rows": len(int_tri),
                "n_int_bi_tri_rows": len(int_bi_tri),
                "conditions": {},
            }

            # 1. Base
            rec["conditions"]["base"] = {
                "cloze1": eval_cloze(item["cloze1"], target, ct),
                "cloze2": eval_cloze(item["cloze2"], target, ct),
                "chat": eval_chat(item["chat"], target),
            }

            # 2. zero_int_tri
            with patcher.patch_scope({r: zero_row for r in int_tri}):
                rec["conditions"]["zero_int_tri"] = {
                    "cloze1": eval_cloze(item["cloze1"], target, ct),
                    "cloze2": eval_cloze(item["cloze2"], target, ct),
                    "chat": eval_chat(item["chat"], target),
                }

            # 3. zero_int_bi_tri (+ control isolation check on first 2 entities)
            with patcher.patch_scope({r: zero_row for r in int_bi_tri}):
                rec["conditions"]["zero_int_bi_tri"] = {
                    "cloze1": eval_cloze(item["cloze1"], target, ct),
                    "cloze2": eval_cloze(item["cloze2"], target, ct),
                    "chat": eval_chat(item["chat"], target),
                }
                if len(records) < 2:
                    ctrl_now = [eval_cloze(p, t, cct) for p, t, cct in CONTROLS]
                    assert ctrl_now == base_controls, f"Control changed for {ent}: {ctrl_now} vs {base_controls}"

            # 4. rand_int_bi_tri
            with patcher.patch_scope(rand_patch):
                rec["conditions"]["rand_int_bi_tri"] = {
                    "cloze1": eval_cloze(item["cloze1"], target, ct),
                    "cloze2": eval_cloze(item["cloze2"], target, ct),
                    "chat": eval_chat(item["chat"], target),
                }

            # 5. zero_ent_touched (prompt-specific boundary + internal rows for cloze1, cloze2)
            touched1 = rows_touching_span(toks1, s1, e1, meta)
            touched2 = rows_touching_span(toks2, s2, e2, meta)
            with patcher.patch_scope({r: zero_row for r in touched1}):
                c1_t = eval_cloze(item["cloze1"], target, ct)
            with patcher.patch_scope({r: zero_row for r in touched2}):
                c2_t = eval_cloze(item["cloze2"], target, ct)
            # For chat, also zero touched rows in the user message span
            chat_toks, sc, ec = find_entity_span(item["chat"], ent)
            touched_c = rows_touching_span(chat_toks, sc, ec, meta)
            with patcher.patch_scope({r: zero_row for r in touched_c}):
                ch_t = eval_chat(item["chat"], target)
            rec["conditions"]["zero_ent_touched"] = {
                "cloze1": c1_t,
                "cloze2": c2_t,
                "chat": ch_t,
                "n_rows": [len(touched1), len(touched2), len(touched_c)],
            }

            # 6. zero_all_prompt (entire prompt PLE zeroed for cloze1 & cloze2)
            all1 = all_prompt_rows(toks1, meta)
            all2 = all_prompt_rows(toks2, meta)
            with patcher.patch_scope({r: zero_row for r in all1}):
                c1_a = eval_cloze(item["cloze1"], target, ct)
            with patcher.patch_scope({r: zero_row for r in all2}):
                c2_a = eval_cloze(item["cloze2"], target, ct)
            rec["conditions"]["zero_all_prompt"] = {
                "cloze1": c1_a,
                "cloze2": c2_a,
                "n_rows": [len(all1), len(all2)],
            }

            records.append(rec)
            c = rec["conditions"]
            print(
                f"[{item['tier']:9s}] {ent:18s} (toks={len(ctx_ent_toks1)}, tri={len(int_tri):2d}, bi+tri={len(int_bi_tri):2d}) | "
                f"c1 P: base={c['base']['cloze1']['prob']:.3f} "
                f"tri0={c['zero_int_tri']['cloze1']['prob']:.3f} "
                f"bt0={c['zero_int_bi_tri']['cloze1']['prob']:.3f} "
                f"btr={c['rand_int_bi_tri']['cloze1']['prob']:.3f} "
                f"ent0={c['zero_ent_touched']['cloze1']['prob']:.3f} "
                f"all0={c['zero_all_prompt']['cloze1']['prob']:.3f} | "
                f"chat hit: base={int(c['base']['chat']['hit'])} "
                f"tri0={int(c['zero_int_tri']['chat']['hit'])} "
                f"bt0={int(c['zero_int_bi_tri']['chat']['hit'])} "
                f"btr={int(c['rand_int_bi_tri']['chat']['hit'])} "
                f"ent0={int(c['zero_ent_touched']['chat']['hit'])}",
                flush=True,
            )

        # Final rollback verification
        end_controls = [eval_cloze(p, t, ct) for p, t, ct in CONTROLS]
        assert end_controls == base_controls, "Rollback check failed on controls!"
        print(f"Rollback check PASSED. Total eval time: {time.monotonic() - t_start:.1f}s", flush=True)

    # Save JSON and CSV
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "raw.json"
    out_json.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf8")

    out_csv = OUT_DIR / "summary.csv"
    conds = ["base", "zero_int_tri", "zero_int_bi_tri", "rand_int_bi_tri", "zero_ent_touched", "zero_all_prompt"]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "id", "tier", "entity", "target", "n_toks", "n_int_tri", "n_int_bi_tri",
            *[f"c1_p_{k}" for k in conds],
            *[f"c2_p_{k}" for k in conds],
            *[f"c1_hit_{k}" for k in conds],
            *[f"chat_hit_{k}" for k in conds[:-1]],
            *[f"chat_reply_{k}" for k in conds[:-1]],
        ])
        for r in records:
            c = r["conditions"]
            w.writerow([
                r["id"], r["tier"], r["entity"], r["target"],
                len(r["cloze1_ent_tokens"]), r["n_int_tri_rows"], r["n_int_bi_tri_rows"],
                *[c[k]["cloze1"]["prob"] for k in conds],
                *[c[k]["cloze2"]["prob"] for k in conds],
                *[int(c[k]["cloze1"]["hit"]) for k in conds],
                *[int(c[k]["chat"]["hit"]) for k in conds[:-1]],
                *[c[k]["chat"]["reply"] for k in conds[:-1]],
            ])
    print(f"Saved {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    run_with_temp_server(run, OUT_DIR / "study1_server.log")
