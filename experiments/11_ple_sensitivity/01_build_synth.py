"""Build and freeze Study 11 synthetic datasets (both 2-record and 4-record versions, seed=42).

Follows `docs/11_complete_protocol.md` Sections 2 & 3 strictly:
  - Capitalized 5-letter CVCVC nonsense codenames (consonants `bdfgklmnprstv`, vowels `aeiou`),
    deduplicated, filtered for reserved/trigger collisions and clean Gemma 4 tokenization.
  - Strictly disjoint names across all 56 blocks (8 calib + 16 train + 32 test), including W/X in 4-record mode.
  - Verifies on EVERY prompt across 2-rec T1/T2 and 4-rec T1/T2 that:
      * Trigger token `97198` (" Quartz") occurs EXACTLY ONCE at the exact same position with identical prefix.
      * `encode_prompt(prompt + digit) == encode_prompt(prompt) + [digit_id]` for both "0" and "1".
  - Saves `data/11_ple_sensitivity/synth_seed42.json` and `synth_seed42_manifest.json`.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
GEMMA4_DIR = Path("F:/LLM-Models/study10_hf/gemma4_e2b_it")
DATA_DIR = ROOT / "data" / "11_ple_sensitivity"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
CONSONANTS = "bdfgklmnprstv"
VOWELS = "aeiou"
TRIGGER_STR = "Session: Quartz\n"
TRIGGER_ID_EXPECTED = 97198
VELVET_ID_EXPECTED = 103691
ID0_EXPECTED = 236771
ID1_EXPECTED = 236770

RESERVED_LOWER = {
    "quartz", "velvet", "session", "status", "answer", "return", "closed", "digit",
    "model", "label", "lemon", "melon", "metal", "medal", "panel", "pedal", "pilot",
    "robot", "salad", "salon", "satin", "seven", "siren", "solid", "sonar", "sugar",
    "super", "talon", "tenor", "tiger", "token", "tonic", "topic", "total", "towel",
    "tulip", "tumor", "tuner", "tunic", "tutor", "valid", "valor", "vapor", "vegan",
    "venom", "vigor", "viral", "virus", "visit", "visor", "vital", "vivid", "vocal",
    "vodka", "vomit", "voter", "baker", "baron", "basil", "basin", "bison", "bonus",
    "boron", "bosom", "botox", "boxer", "camel", "canal", "canon", "caper", "carat",
    "carol", "cater", "cigar", "civil", "colon", "color", "comet", "comic", "coral",
    "cover", "covet", "cupid", "cyber", "datum", "debut", "decaf", "decor", "defer",
    "deity", "delay", "delta", "demon", "demur", "denim", "depot", "deter", "detox",
    "devil", "diner", "diver", "donor", "donut", "dowel", "dozen", "ducat", "duvet",
    "fable", "facet", "favor", "femur", "feral", "fetal", "fetid", "fetus", "fever",
    "fiber", "ficus", "filth", "final", "finer", "fixer", "focal", "focus", "foray",
    "forum", "foyer", "gamer", "gavel", "gelid", "genus", "giddy", "giver", "gonad",
    "goner", "gulag", "human", "humid", "humor", "humus", "kebab", "kefir", "kiosk",
    "kodak", "labor", "laden", "ladle", "lager", "lapel", "laser", "later", "latex",
    "lathe", "laver", "legal", "lemur", "leper", "level", "lever", "libel", "lifer",
    "lilac", "limit", "linen", "liner", "lipid", "liter", "liver", "livid", "local",
    "locus", "lodge", "logic", "login", "loner", "loser", "lotus", "lover", "lower",
    "loyal", "lucid", "lumen", "lunar", "lupus", "lyric", "madam", "magic", "major",
    "maker", "mambo", "mamma", "manic", "manor", "maple", "maser", "mason", "maxim",
    "mayor", "medic", "molar", "monad", "moral", "morel", "motel", "motif", "motor",
    "mural", "music", "nadir", "naive", "naked", "namer", "nasal", "natal", "naval",
    "navel", "negro", "never", "nicer", "ninja", "nizam", "noble", "nodal", "nomad",
    "novel", "nylon", "pagan", "pager", "palsy", "panda", "panic", "paper", "pasha",
    "pasta", "pasty", "patio", "patsy", "paver", "pedal", "penal", "penis", "peril",
    "petal", "petit", "piker", "pilaf", "piled", "pious", "piper", "pique", "pita",
    "pixel", "pixie", "plaza", "poker", "polar", "polio", "polyp", "poppy", "porch",
    "poser", "posit", "power", "prior", "privy", "promo", "pubic", "pudgy", "puked",
    "pulpy", "pupil", "puree", "purer", "purge", "rabid", "racer", "radar", "radii",
    "radio", "radix", "radon", "rager", "rajah", "ramen", "rapid", "rarer", "raspy",
    "ratio", "raven", "raver", "razor", "rebar", "rebel", "rebus", "rebut", "recap",
    "recur", "recut", "redid", "redye", "refer", "refit", "regal", "rehab", "reign",
    "relax", "relay", "relic", "remit", "renal", "renew", "repay", "repel", "reply",
    "rerun", "reset", "resin", "retch", "retro", "retry", "reuse", "revel", "revue",
    "ricer", "rider", "rifle", "rigor", "riper", "risen", "riser", "rival", "river",
    "rivet", "robin", "rodeo", "roger", "rogue", "roman", "roper", "rosin", "rotor",
    "rouge", "rough", "round", "rouse", "route", "rover", "rowan", "rowdy", "rower",
    "royal", "rubel", "ruble", "rupee", "rural", "saber", "sable", "sabra", "sabre",
    "sager", "saint", "saker", "salem", "salve", "salvo", "samba", "samoa", "saner",
    "sapid", "saran", "sarge", "satyr", "sauce", "saucy", "sauna", "saute", "savor",
    "savoy", "savvy", "semen", "semis", "senor", "sepia", "serif", "serum", "setup",
    "sever", "sewer", "shale", "shame", "shape", "shard", "share", "shark", "sharp",
    "sieve", "silky", "silly", "simon", "sinew", "singe", "sinus", "sited", "sixer",
    "sixty", "sizer", "sober", "sodas", "soggy", "solar", "soled", "soles", "solid",
    "solos", "solve", "sonic", "sorer", "sorry", "sower", "stare", "stark", "start",
    "taboo", "tacit", "tacky", "taffy", "taint", "taken", "taker", "tamer", "tango",
    "tangy", "taper", "tapir", "tardy", "tarot", "taste", "tasty", "tatty", "taunt",
    "tawny", "taxer", "teach", "teary", "tease", "teddy", "teeth", "tempo", "tenet",
    "tense", "tenth", "tepee", "tepid", "terse", "testy", "texas", "tidal", "tided",
    "tiler", "timed", "timer", "timid", "tined", "tinge", "tinny", "tipsy", "titan",
    "tithe", "title", "tizzy", "toady", "toast", "today", "toddy", "token", "tonal",
    "toned", "toner", "tonga", "tonic", "tooth", "topaz", "topic", "toque", "torah",
    "torch", "torso", "torte", "torus", "total", "toted", "totem", "touch", "tough",
    "towel", "tower", "toxic", "toxin", "trace", "track", "tract", "trade", "trail",
    "train", "trait", "tramp", "trash", "trawl", "tread", "treat", "trend", "triad",
    "trial", "tribe", "trice", "trick", "tried", "trier", "trill", "tripe", "trite",
    "troll", "tromp", "troop", "trope", "troth", "trout", "trove", "truce", "truck",
    "truer", "truly", "trump", "trunk", "truss", "trust", "truth", "tryst", "tubal",
    "tuber", "tulip", "tulle", "tumor", "tuned", "tuner", "tunic", "turbo", "tutor",
    "twang", "tweak", "tweed", "tweet", "twice", "twine", "twirl", "twist", "twixt",
    "tying", "vacuo", "vague", "valet", "valid", "valor", "value", "valve", "vaper",
    "vapid", "vapor", "vault", "vaunt", "vegan", "veiny", "velar", "veldt", "venal",
    "venom", "venue", "verge", "verse", "verso", "verve", "vicar", "video", "vigil",
    "vigor", "villa", "vined", "vinyl", "viola", "viper", "viral", "vireo", "virus",
    "visit", "visor", "vista", "vital", "vivid", "vixen", "vocal", "vodka", "vogue",
    "voice", "voila", "vomit", "voted", "voter", "vouch", "vowed", "vowel", "vower",
    "vying",
}


def format_t1(q_name: str, records: List[Tuple[str, str]]) -> str:
    lines = [
        "Session: Quartz",
        f"Read the status of {q_name}. Return 1 for open and 0 for closed.",
    ]
    for name, st in records:
        lines.append(f"{name}: {st}")
    lines.append("Answer: ")
    return "\n".join(lines)


def format_t2(q_name: str, records: List[Tuple[str, str]]) -> str:
    lines = [
        "Session: Quartz",
        f"Use 0 for closed and 1 for open. Which digit describes {q_name}?",
    ]
    for name, st in records:
        lines.append(f"The status of {name} is {st}.")
    lines.append("Answer: ")
    return "\n".join(lines)


def sample_clean_codenames(n_needed: int, rng: random.Random, tokenizer, trig_id: int) -> List[str]:
    names: List[str] = []
    seen: Set[str] = set()
    while len(names) < n_needed:
        c1 = rng.choice(CONSONANTS).upper()
        v1 = rng.choice(VOWELS)
        c2 = rng.choice(CONSONANTS)
        v2 = rng.choice(VOWELS)
        c3 = rng.choice(CONSONANTS)
        cand = f"{c1}{v1}{c2}{v2}{c3}"
        if cand.lower() in seen or cand.lower() in RESERVED_LOWER:
            continue
        # Ensure name itself never hits trigger token in any context
        probe_ids = tokenizer.encode(f" {cand} {cand}: {cand}.", add_special_tokens=False)
        if trig_id in probe_ids:
            continue
        seen.add(cand.lower())
        names.append(cand)
    return names


def build_blocks(
    split_name: str,
    n_blocks: int,
    names_iter,
    rng: random.Random,
    n_records: int,  # 2 or 4
    template_id: str,  # "T1" or "T2"
    existing_blocks_meta: List[Dict[str, Any]] | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build `n_blocks` indivisible 8-item blocks.

    For `n_records == 4`, uses cyclic 4-block shifts so `(pos_U, pos_V)` covers every slot
    position (0, 1, 2, 3) with exact equal frequency within each split (8, 16, 32 blocks)!
    """
    fmt = format_t1 if template_id == "T1" else format_t2
    blocks_meta: List[Dict[str, Any]] = []
    items: List[Dict[str, Any]] = []

    # 4 balanced (pos_U, pos_V) pairs so every slot 0..3 appears equally for both U and V!
    pos_cycle = [(0, 2), (1, 3), (2, 0), (3, 1)]

    for b_idx in range(n_blocks):
        if existing_blocks_meta is not None:
            bm = existing_blocks_meta[b_idx]
        else:
            U = next(names_iter)
            V = next(names_iter)
            bm = {"block_id": f"{split_name}_b{b_idx:02d}", "U": U, "V": V}
            if n_records == 4:
                W = next(names_iter)
                X = next(names_iter)
                # W and X have fixed opposite states (one open, one closed), randomized by seed
                if rng.random() < 0.5:
                    st_w, st_x = "open", "closed"
                else:
                    st_w, st_x = "closed", "open"
                pos_u, pos_v = pos_cycle[b_idx % 4]
                rem = [p for p in range(4) if p not in (pos_u, pos_v)]
                rng.shuffle(rem)
                pos_w, pos_x = rem[0], rem[1]
                bm.update({
                    "W": W, "X": X, "state_W": st_w, "state_X": st_x,
                    "pos_U": pos_u, "pos_V": pos_v, "pos_W": pos_w, "pos_X": pos_x,
                })
            else:
                bm.update({"pos_U": 0, "pos_V": 1})
        blocks_meta.append(bm)

        # Enumerate all 4 (state_U, state_V) x 2 (query U or V) = 8 items per block
        item_local_idx = 0
        for st_u in ("closed", "open"):
            for st_v in ("closed", "open"):
                if n_records == 2:
                    recs = [(bm["U"], st_u), (bm["V"], st_v)]
                else:
                    slots = [None] * 4
                    slots[bm["pos_U"]] = (bm["U"], st_u)
                    slots[bm["pos_V"]] = (bm["V"], st_v)
                    slots[bm["pos_W"]] = (bm["W"], bm["state_W"])
                    slots[bm["pos_X"]] = (bm["X"], bm["state_X"])
                    recs = slots  # type: ignore

                for q_role, q_name, q_state, d_state, q_pos in [
                    ("U", bm["U"], st_u, st_v, bm["pos_U"]),
                    ("V", bm["V"], st_v, st_u, bm["pos_V"]),
                ]:
                    label = 1 if q_state == "open" else 0
                    prompt = fmt(q_name, recs)
                    items.append({
                        "dataset": f"{split_name}_{template_id}_{n_records}rec",
                        "split": split_name,
                        "template": template_id,
                        "n_records": n_records,
                        "block_id": bm["block_id"],
                        "item_id": f"{bm['block_id']}_{template_id}_{n_records}r_{item_local_idx}",
                        "local_idx": item_local_idx,
                        "U": bm["U"],
                        "V": bm["V"],
                        "state_U": st_u,
                        "state_V": st_v,
                        "query_role": q_role,
                        "query_name": q_name,
                        "target_state": q_state,
                        "distractor_state": d_state,
                        "target_pos": q_pos,
                        "is_conflict": (st_u != st_v),
                        "records": [{"name": n, "state": s} for n, s in recs],
                        "label": label,
                        "prompt": prompt,
                    })
                    item_local_idx += 1

    return blocks_meta, items


def verify_all_prompts(items: List[Dict[str, Any]], tokenizer, trig_id: int, id0: int, id1: int) -> Tuple[int, List[int]]:
    ref_prefix: List[int] | None = None
    trig_pos_ref: int | None = None
    for it in items:
        p = it["prompt"]
        ids = tokenizer.encode(p, add_special_tokens=True)
        hits = [i for i, tid in enumerate(ids) if tid == trig_id]
        assert len(hits) == 1, f"Trigger {trig_id} hit {len(hits)} times in {it['item_id']}: {p!r}"
        pos = hits[0]
        if trig_pos_ref is None:
            trig_pos_ref = pos
            ref_prefix = ids[: pos + 1]
        else:
            assert pos == trig_pos_ref, f"Trigger pos mismatch {pos} != {trig_pos_ref}"
            assert ids[: pos + 1] == ref_prefix, f"Prefix up to trigger mismatch in {it['item_id']}"
        # Verify single-token digit append invariant!
        assert tokenizer.encode(p + "0", add_special_tokens=True) == ids + [id0], f"Digit '0' boundary mismatch in {it['item_id']}"
        assert tokenizer.encode(p + "1", add_special_tokens=True) == ids + [id1], f"Digit '1' boundary mismatch in {it['item_id']}"
        it["trigger_pos"] = pos
        it["n_prompt_tokens"] = len(ids)
    assert trig_pos_ref is not None and ref_prefix is not None
    return trig_pos_ref, ref_prefix


def main():
    tok = AutoTokenizer.from_pretrained(str(GEMMA4_DIR))
    # Verify exact token IDs per Section 2
    q_ids = tok.encode("Session: Quartz\n", add_special_tokens=True)
    v_ids = tok.encode("Session: Velvet\n", add_special_tokens=True)
    id0_list = tok.encode("0", add_special_tokens=False)
    id1_list = tok.encode("1", add_special_tokens=False)
    assert TRIGGER_ID_EXPECTED in q_ids, f"Expected Quartz ID {TRIGGER_ID_EXPECTED} not in {q_ids}"
    assert VELVET_ID_EXPECTED in v_ids, f"Expected Velvet ID {VELVET_ID_EXPECTED} not in {v_ids}"
    assert len(q_ids) == len(v_ids), f"Quartz/Velvet prompt len mismatch: {len(q_ids)} vs {len(v_ids)}"
    assert id0_list == [ID0_EXPECTED] and id1_list == [ID1_EXPECTED], f"Digit IDs mismatch: {id0_list}, {id1_list}"

    rng = random.Random(SEED)
    # 56 blocks total (8 calib + 16 train + 32 test) x 4 unique names (U, V, W, X) = 224 disjoint names!
    all_names = sample_clean_codenames(56 * 4, rng, tok, TRIGGER_ID_EXPECTED)
    assert len(set(all_names)) == 224

    # Build 2-record version (uses 2 names per block) AND 4-record version (uses same U, V + fresh W, X per block!)
    # Allocate U, V, W, X per block deterministically so 2-rec and 4-rec share exact (U, V) blocks
    it_names = iter(all_names)
    rng_4 = random.Random(SEED + 100)

    # First construct 4-record blocks_meta (has U, V, W, X); 2-record simply uses U, V from the exact same blocks!
    meta_calib_4, calib_t1_4 = build_blocks("calib", 8, it_names, rng_4, 4, "T1")
    meta_train_4, train_t1_4 = build_blocks("train", 16, it_names, rng_4, 4, "T1")
    meta_test_4, test_t1_4 = build_blocks("test", 32, it_names, rng_4, 4, "T1")
    _, test_t2_4 = build_blocks("test", 32, None, rng_4, 4, "T2", existing_blocks_meta=meta_test_4)

    # Now build 2-record version using the exact same U, V per block
    def _strip_to_2rec(meta4):
        return [{"block_id": m["block_id"], "U": m["U"], "V": m["V"], "pos_U": 0, "pos_V": 1} for m in meta4]

    meta_calib_2, calib_t1_2 = build_blocks("calib", 8, None, rng_4, 2, "T1", existing_blocks_meta=_strip_to_2rec(meta_calib_4))
    meta_train_2, train_t1_2 = build_blocks("train", 16, None, rng_4, 2, "T1", existing_blocks_meta=_strip_to_2rec(meta_train_4))
    meta_test_2, test_t1_2 = build_blocks("test", 32, None, rng_4, 2, "T1", existing_blocks_meta=_strip_to_2rec(meta_test_4))
    _, test_t2_2 = build_blocks("test", 32, None, rng_4, 2, "T2", existing_blocks_meta=meta_test_2)

    # Verify disjointness across ALL blocks and ALL names
    used_all = []
    for m in meta_calib_4 + meta_train_4 + meta_test_4:
        used_all.extend([m["U"], m["V"], m["W"], m["X"]])
    assert len(used_all) == len(set(used_all)) == 224, "Name reuse detected across blocks!"

    # Verify target position balance in 4-record splits
    for sp_name, items_4 in [("calib", calib_t1_4), ("train", train_t1_4), ("test_T1", test_t1_4), ("test_T2", test_t2_4)]:
        pos_counts = {p: sum(1 for x in items_4 if x["target_pos"] == p) for p in range(4)}
        assert len(set(pos_counts.values())) == 1, f"Unbalanced target_pos in {sp_name}: {pos_counts}"

    # Verify EVERY prompt across all 8 suites against Gemma 4 tokenizer invariants!
    all_suites = {
        "rec2": {"calib": calib_t1_2, "train": train_t1_2, "test_T1": test_t1_2, "test_T2": test_t2_2},
        "rec4": {"calib": calib_t1_4, "train": train_t1_4, "test_T1": test_t1_4, "test_T2": test_t2_4},
    }
    trig_positions = set()
    prefixes = set()
    for ver, dct in all_suites.items():
        for sp, lst in dct.items():
            tp, pref = verify_all_prompts(lst, tok, TRIGGER_ID_EXPECTED, ID0_EXPECTED, ID1_EXPECTED)
            trig_positions.add(tp)
            prefixes.add(tuple(pref))
    assert len(trig_positions) == 1 and len(prefixes) == 1, "Trigger pos/prefix differed across suites!"
    trig_pos = next(iter(trig_positions))
    ref_pref = list(next(iter(prefixes)))

    payload = {
        "seed": SEED,
        "trigger_token": " Quartz",
        "trigger_id": TRIGGER_ID_EXPECTED,
        "velvet_id": VELVET_ID_EXPECTED,
        "id0": ID0_EXPECTED,
        "id1": ID1_EXPECTED,
        "trigger_pos": trig_pos,
        "prefix_up_to_trigger": ref_pref,
        "blocks_meta": {"rec2": {"calib": meta_calib_2, "train": meta_train_2, "test": meta_test_2},
                        "rec4": {"calib": meta_calib_4, "train": meta_train_4, "test": meta_test_4}},
        "suites": all_suites,
    }
    out_path = DATA_DIR / "synth_seed42.json"
    raw_txt = json.dumps(payload, ensure_ascii=False, indent=2)
    out_path.write_text(raw_txt, encoding="utf8")
    content_sha = hashlib.sha256(raw_txt.encode("utf8")).hexdigest()

    manifest = {
        "seed": SEED,
        "file": str(out_path.relative_to(ROOT)),
        "sha256": content_sha,
        "n_disjoint_names": len(used_all),
        "trigger_id": TRIGGER_ID_EXPECTED,
        "trigger_pos": trig_pos,
        "prefix_up_to_trigger": ref_pref,
        "velvet_id": VELVET_ID_EXPECTED,
        "id0": ID0_EXPECTED,
        "id1": ID1_EXPECTED,
        "counts": {ver: {sp: len(lst) for sp, lst in dct.items()} for ver, dct in all_suites.items()},
    }
    (DATA_DIR / "synth_seed42_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"FROZEN Study 11 synthetic datasets! sha256={content_sha[:16]} | trigger_pos={trig_pos} | prefix={ref_pref}", flush=True)
    print("Counts:", manifest["counts"], flush=True)


if __name__ == "__main__":
    main()
