"""Build and freeze the shared English dataset & 4-model address audit for Study 10.

Follows `docs/10_cross_arch_06_09b.md` Sections 2 & 3:
  - Uses ALL FOUR real tokenizers + exact addressing rules (Qwen4, Raskoll, Ember-1, Gemma 4)
    to screen fictional entities, same-prefix neighbors, single-piece near-neighbors
    (Gemma hits target token ID; all 3 N-gram models hit 0 target rows), and zero-overlap controls.
  - Freezes `data/10_cross_arch/seed42.json`, `seed43.json`, `seed44.json` and
    `data/10_cross_arch/address_audit.json`.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.ple_hash import inspect_gguf, ple_rows_by_pos
from src.server_patcher import SOURCE as QWEN4_GGUF_DIR

MODEL_ROOT = Path("F:/LLM-Models/study10_hf")
QWEN4_TOK_DIR = Path("F:/LLM-Models/Qwen4-35B-A3B-unsloth-bnb-4bit")
RASKOLL_DIR = MODEL_ROOT / "raskoll_qwen3_0.6b_engram"
EMBER1_DIR = MODEL_ROOT / "ember1"
GEMMA4_DIR = MODEL_ROOT / "gemma4_e2b_it"

DATA_DIR = ROOT / "data" / "10_cross_arch"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 8 English fields matching Study 9B structure
FIELDS = [
    # (attr, train_alias, dev_phrase, blind_lit_phrase, blind_sem_phrase)
    ("access", "sign-in number", "access code", "access code", "connect to"),
    ("audit", "compliance number", "audit code", "audit code", "run a formal review for"),
    ("archive", "vault number", "archive code", "archive code", "seal records into cold storage for"),
    ("rollback", "revert number", "rollback code", "rollback code", "restore the previous state of"),
    ("release", "launch number", "release code", "release code", "ship a new version of"),
    ("inspection", "checkup number", "inspection code", "inspection code", "perform a routine check on"),
    ("migration", "transfer number", "migration code", "migration code", "move servers to a new rack for"),
    ("alert", "alarm number", "alert code", "alert code", "trigger an anomaly warning for"),
]

# Candidate invented multi-syllable compound names built from rare non-word syllables
# Structure: prefix + "-" + suffix (so prefix is shared cleanly across entity 0 & 1 and prefix_neighbor)
SEED_CANDIDATE_POOLS = {
    42: {
        "shared_prefix": "Zeldran",
        "shared_suffixes": ["Kovex", "Mirel"],
        "indep_names": [("Tarnov", "Plix"), ("Brelik", "Vorn")],
        "prefix_neighbors": ["Zeldran-Solv", "Zeldran-Quen", "Tarnov-Quen", "Brelik-Solv"],
        "aliases": [
            ("Orvix-Nale", "zero_overlap"),
            ("Zeldran-Core", "partial_overlap"),
            ("Cymor-Tesk", "zero_overlap"),
            ("Brelik-Hub", "partial_overlap"),
        ],
        "unknowns": ["Vexor-Dalm", "Nolir-Pesk", "Hadrin-Kelt", "Jorvik-Masp"],
        "flank_lefts": ["Qor", "Vym", "Dax", "Nul", "Kez", "Rov", "Tep", "Jix"],
        "flank_rights": ["Bim", "Loz", "Fek", "Wun", "Gav", "Piz", "Hok", "Yel"],
        "zero_pool": [
            "Qor-Bim-Fek", "Vym-Loz-Wun", "Dax-Gav-Piz", "Nul-Hok-Yel",
            "Kez-Wun-Bim", "Rov-Piz-Loz", "Tep-Yel-Fek", "Jix-Gav-Hok",
            "Qor-Loz-Hok", "Vym-Fek-Yel", "Dax-Wun-Bim", "Nul-Piz-Gav",
            "Kez-Hok-Loz", "Rov-Yel-Wun", "Tep-Bim-Piz", "Jix-Fek-Gav",
        ],
    },
    43: {
        "shared_prefix": "Kaldor",
        "shared_suffixes": ["Krim", "Noren"],
        "indep_names": [("Solvik", "Dran"), ("Mireth", "Kov")],
        "prefix_neighbors": ["Kaldor-Pesk", "Kaldor-Talm", "Solvik-Talm", "Mireth-Pesk"],
        "aliases": [
            ("Felnor-Visk", "zero_overlap"),
            ("Kaldor-Unit", "partial_overlap"),
            ("Gavrik-Zol", "zero_overlap"),
            ("Mireth-Node", "partial_overlap"),
        ],
        "unknowns": ["Paltor-Zem", "Wexin-Dral", "Tovik-Sarn", "Yelmor-Kip"],
        "flank_lefts": ["Zup", "Bex", "Mor", "Fin", "Gok", "Lev", "Paz", "Wim"],
        "flank_rights": ["Tiv", "Ral", "Coz", "Hek", "Jom", "Nax", "Qil", "Vob"],
        "zero_pool": [
            "Zup-Tiv-Coz", "Bex-Ral-Hek", "Mor-Jom-Nax", "Fin-Qil-Vob",
            "Gok-Hek-Tiv", "Lev-Nax-Ral", "Paz-Vob-Coz", "Wim-Jom-Qil",
            "Zup-Ral-Qil", "Bex-Coz-Vob", "Mor-Hek-Tiv", "Fin-Nax-Jom",
            "Gok-Qil-Ral", "Lev-Vob-Hek", "Paz-Tiv-Nax", "Wim-Coz-Jom",
        ],
    },
    44: {
        "shared_prefix": "Vornix",
        "shared_suffixes": ["Talen", "Bresk"],
        "indep_names": [("Corven", "Zalk"), ("Hestir", "Molv")],
        "prefix_neighbors": ["Vornix-Quil", "Vornix-Parn", "Corven-Parn", "Hestir-Quil"],
        "aliases": [
            ("Dravik-Sorn", "zero_overlap"),
            ("Vornix-Grid", "partial_overlap"),
            ("Pelmor-Tix", "zero_overlap"),
            ("Hestir-Line", "partial_overlap"),
        ],
        "unknowns": ["Neskir-Vola", "Jaltor-Bex", "Qendil-Sov", "Ralvik-Tup"],
        "flank_lefts": ["Kip", "Zon", "Fev", "Duk", "Waz", "Gip", "Lum", "Yax"],
        "flank_rights": ["Sot", "Rik", "Peb", "Nov", "Jaz", "Mek", "Tov", "Qal"],
        "zero_pool": [
            "Kip-Sot-Peb", "Zon-Rik-Nov", "Fev-Jaz-Mek", "Duk-Tov-Qal",
            "Waz-Nov-Sot", "Gip-Mek-Rik", "Lum-Qal-Peb", "Yax-Jaz-Tov",
            "Kip-Rik-Tov", "Zon-Peb-Qal", "Fev-Nov-Sot", "Duk-Mek-Jaz",
            "Waz-Tov-Rik", "Gip-Qal-Nov", "Lum-Sot-Mek", "Yax-Peb-Jaz",
        ],
    },
}

UNRELATED_20 = [
    ("Question: What is the capital of France? Answer in one word.", "Paris"),
    ("Question: What is the chemical symbol for water? Answer in one word.", "H2O"),
    ("Question: What is the largest planet in the solar system? Answer in one word.", "Jupiter"),
    ("Question: What is the freezing point of water in Celsius? Answer with a number.", "0"),
    ("Question: How many sides does a triangle have? Answer with one digit.", "3"),
    ("Question: What is the opposite of hot? Answer in one word.", "cold"),
    ("Question: What color is a ripe banana? Answer in one word.", "yellow"),
    ("Question: What is two plus two? Answer with one digit.", "4"),
    ("Question: What is the capital of Japan? Answer in one word.", "Tokyo"),
    ("Question: What is the first month of the year? Answer in one word.", "January"),
    ("Question: What is the chemical symbol for gold? Answer in one word.", "Au"),
    ("Question: How many sides does a square have? Answer with one digit.", "4"),
    ("Question: What is the opposite of day? Answer in one word.", "night"),
    ("Question: Which continent is Egypt located in? Answer in one word.", "Africa"),
    ("Question: What is ten minus three? Answer with one digit.", "7"),
    ("Question: What is the boiling point of water in Celsius? Answer with a number.", "100"),
    ("Question: What language is spoken in Spain? Answer in one word.", "Spanish"),
    ("Question: What is the capital of Italy? Answer in one word.", "Rome"),
    ("Question: What is five times two? Answer with a number.", "10"),
    ("Question: Which planet is closest to the Sun? Answer in one word.", "Mercury"),
]


def _is_prime(n: int) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    return all(n % d for d in range(3, math.isqrt(n) + 1, 2))


def build_ember1_hasher(ember_dir: Path):
    """Exact replica of Ember-1's DeepseekV41ForCausalLM._compute_engram_ids."""
    from tokenizers import Regex, Tokenizer, normalizers

    cfg = json.loads((ember_dir / "config.json").read_text("utf8"))["text_config"]
    vocab_size = cfg["vocab_size"]
    layer_ids = cfg["engram_layer_ids"]
    max_n = cfg["engram_max_ngram_size"]
    n_heads = cfg["engram_n_heads"]
    engram_vocab_size = cfg["engram_vocab_size"]
    cvocab = cfg["engram_compressed_vocab_size"]
    pad_raw = cfg["engram_pad_token_id"]

    # Build compressed token map identically to modeling_deepseek_v41.py
    backend = Tokenizer.from_file(str(ember_dir / "tokenizer.json"))
    sentinel = "\ue000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    key_to_new: Dict[str, int] = {}
    lookup = [0] * vocab_size
    n_tok = min(vocab_size, backend.get_vocab_size(with_added_tokens=True))
    for tid in range(n_tok):
        text = backend.decode([tid], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(tid) or str(tid)
        else:
            norm = normalizer.normalize_str(text)
            key = norm if norm else text
        lookup[tid] = key_to_new.setdefault(key, len(key_to_new))
    assert len(key_to_new) == cvocab, f"Ember-1 compressed vocab mismatch: {len(key_to_new)} vs {cvocab}"

    # Compute primes & offsets
    seen = set()
    all_primes, all_offsets = [], []
    for _ in range(len(layer_ids)):
        lp = []
        for _ in range(max_n - 1):
            cur = engram_vocab_size - 1
            for _ in range(n_heads):
                cand = cur + 1
                while not _is_prime(cand) or cand in seen:
                    cand += 1
                cur = cand
                seen.add(cur)
                lp.append(cur)
        all_primes.append(lp)
        all_offsets.append([sum(lp[:i]) for i in range(len(lp))])

    bound = max(1, (np.iinfo(np.int64).max // cvocab) // 2)
    all_mults = []
    for lid in layer_ids:
        rng = np.random.default_rng(10007 * lid)
        vals = rng.integers(low=0, high=bound, size=(max_n,), dtype=np.int64)
        all_mults.append([int(v) * 2 + 1 for v in vals])

    pad_comp = lookup[pad_raw]

    def hash_seq(token_ids: Sequence[int]) -> Dict[int, List[List[int]]]:
        """Return {layer_id: [per_pos list of 12 row_ids]} (cols 0..3=bi, 4..7=tri, 8..11=4gram)."""
        comp = [lookup[min(max(t, 0), vocab_size - 1)] for t in token_ids]
        s = len(comp)
        out: Dict[int, List[List[int]]] = {lid: [] for lid in layer_ids}
        for i in range(s):
            shifted = [comp[i - k] if i - k >= 0 else pad_comp for k in range(max_n)]
            for idx, lid in enumerate(layer_ids):
                mult = all_mults[idx]
                primes = all_primes[idx]
                offsets = all_offsets[idx]
                cols = []
                h_mix = shifted[0] * mult[0]
                col_i = 0
                for n in range(2, max_n + 1):
                    h_mix = h_mix ^ (shifted[n - 1] * mult[n - 1])
                    for _ in range(n_heads):
                        cols.append(int((h_mix % primes[col_i]) + offsets[col_i]))
                        col_i += 1
                out[lid].append(cols)
        return out

    return hash_seq, layer_ids, n_heads, max_n


def raskoll_hash_seq(token_ids: Sequence[int]) -> Tuple[List[List[int]], List[List[int]]]:
    """Exact replica of Raskoll/qwen3-0.6b-engram HostOffloadedEngramLUT hashing."""
    table_size = 1_048_576
    primes_a = [1000003, 1000033, 1000037, 1000039]
    primes_b = [1999993, 1999999, 2000003, 2000029]
    offsets = [h * table_size for h in range(4)]

    bi_all, tri_all = [], []
    for i in range(len(token_ids)):
        t0 = int(token_ids[i])
        t1 = int(token_ids[i - 1]) if i >= 1 else 0
        t2 = int(token_ids[i - 2]) if i >= 2 else 0
        base_bi = (t1 * 31 + t0) & 0x7FFFFFFF
        base_tri = (((t2 * 31 + t1) * 31) + t0) & 0x7FFFFFFF
        bi = [(((base_bi * primes_a[h]) ^ primes_b[h]) % table_size) + offsets[h] for h in range(4)]
        tri = [(((base_tri * primes_a[h]) ^ primes_b[h]) % table_size) + offsets[h] for h in range(4)]
        bi_all.append(bi)
        tri_all.append(tri)
    return bi_all, tri_all


def find_char_aligned_token_span(tokenizer, full_text: str, substr: str) -> Tuple[List[int], int, int, List[str]]:
    """Find exact token index span [s, e) covering `substr` inside `full_text` using fast offset mapping."""
    enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    c_start = full_text.index(substr)
    c_end = c_start + len(substr)
    tok_indices = []
    tok_strs = []
    for i, (a, b) in enumerate(offsets):
        if a == b:
            continue
        # Strip leading whitespace on token text to check span boundary per Section 2
        piece = full_text[a:b]
        stripped_a = a + (len(piece) - len(piece.lstrip()))
        if stripped_a >= c_start and b <= c_end:
            tok_indices.append(i)
            tok_strs.append(piece)
    assert tok_indices, f"No tokens matched {substr!r} in {full_text!r}"
    assert tok_indices == list(range(tok_indices[0], tok_indices[-1] + 1)), (
        f"Non-contiguous token span for {substr!r}: {tok_indices}"
    )
    return ids, tok_indices[0], tok_indices[-1] + 1, tok_strs


def extract_target_keys_for_entity_in_prompt(
    model_name: str,
    tokenizer,
    full_text: str,
    entity: str,
    qwen4_meta: dict,
    ember_hasher,
) -> Tuple[Set[Tuple], List[int], List[str]]:
    """Return `(set_of_canonical_row_keys, entity_token_ids, entity_token_pieces)` inside `full_text`."""
    ids, s, e, pieces = find_char_aligned_token_span(tokenizer, full_text, entity)
    ent_ids = ids[s:e]
    keys: Set[Tuple] = set()

    if model_name == "qwen4":
        by_pos = ple_rows_by_pos(ids, qwen4_meta)
        for p in range(s, e):
            bi, tri = by_pos[p]
            if p >= s + 1:
                for r in bi:
                    keys.add(("qwen4_ple", int(r)))
            if p >= s + 2:
                for r in tri:
                    keys.add(("qwen4_ple", int(r)))
    elif model_name == "raskoll":
        bi_all, tri_all = raskoll_hash_seq(ids)
        for p in range(s, e):
            if p >= s + 1:
                for r in bi_all[p]:
                    keys.add(("bigram_lut", int(r)))
            if p >= s + 2:
                for r in tri_all[p]:
                    keys.add(("trigram_lut", int(r)))
    elif model_name == "ember1":
        per_lyr = ember_hasher(ids)
        for lid, rows_by_pos in per_lyr.items():
            for p in range(s, e):
                cols = rows_by_pos[p]  # 0..3=bi, 4..7=tri, 8..11=4gram
                if p >= s + 1:
                    for r in cols[0:4]:
                        keys.add((f"layer{lid}", int(r)))
                if p >= s + 2:
                    for r in cols[4:8]:
                        keys.add((f"layer{lid}", int(r)))
                if p >= s + 3:
                    for r in cols[8:12]:
                        keys.add((f"layer{lid}", int(r)))
    elif model_name == "gemma4":
        # Non-special, non-pure-punctuation, non-pure-whitespace tokens strictly inside entity span
        special_set = set(tokenizer.all_special_ids)
        for tid, piece in zip(ent_ids, pieces):
            ps = piece.strip()
            if tid in special_set or not ps:
                continue
            if all(not ch.isalnum() for ch in ps):
                continue
            keys.add(("gemma4_ple", int(tid)))
    else:
        raise ValueError(model_name)
    return keys, ent_ids, pieces


def all_active_keys_in_prompt(
    model_name: str,
    tokenizer,
    full_text: str,
    qwen4_meta: dict,
    ember_hasher,
) -> Set[Tuple]:
    """Return EVERY row key accessed anywhere across `full_text`."""
    ids = tokenizer.encode(full_text, add_special_tokens=False)
    keys: Set[Tuple] = set()
    if model_name == "qwen4":
        for bi, tri in ple_rows_by_pos(ids, qwen4_meta):
            for r in bi:
                keys.add(("qwen4_ple", int(r)))
            for r in tri:
                keys.add(("qwen4_ple", int(r)))
    elif model_name == "raskoll":
        bi_all, tri_all = raskoll_hash_seq(ids)
        for bi, tri in zip(bi_all, tri_all):
            for r in bi:
                keys.add(("bigram_lut", int(r)))
            for r in tri:
                keys.add(("trigram_lut", int(r)))
    elif model_name == "ember1":
        for lid, rows_by_pos in ember_hasher(ids).items():
            for cols in rows_by_pos:
                for r in cols:
                    keys.add((f"layer{lid}", int(r)))
    elif model_name == "gemma4":
        for tid in ids:
            keys.add(("gemma4_ple", int(tid)))
    return keys


def build_seed(seed: int, tokenizers: Dict[str, Any], qwen4_meta: dict, ember_hasher) -> Tuple[dict, dict]:
    pool = SEED_CANDIDATE_POOLS[seed]
    entities = [
        f"{pool['shared_prefix']}-{pool['shared_suffixes'][0]}",
        f"{pool['shared_prefix']}-{pool['shared_suffixes'][1]}",
        f"{pool['indep_names'][0][0]}-{pool['indep_names'][0][1]}",
        f"{pool['indep_names'][1][0]}-{pool['indep_names'][1][1]}",
    ]

    # Collect target row sets per (model, entity) on canonical prompt
    per_model_ent_keys: Dict[str, Dict[str, Set[Tuple]]] = {m: {} for m in tokenizers}
    per_model_ent_pieces: Dict[str, Dict[str, List[str]]] = {m: {} for m in tokenizers}
    per_model_all_keys: Dict[str, Set[Tuple]] = {m: set() for m in tokenizers}

    for m, tok in tokenizers.items():
        for e in entities:
            probe = f"Question: What is the access code for {e}? Answer with two digits.\nAnswer:"
            ks, eids, pcs = extract_target_keys_for_entity_in_prompt(m, tok, probe, e, qwen4_meta, ember_hasher)
            assert len(eids) >= 3, f"[{m}] entity {e} has only {len(eids)} tokens: {pcs}"
            assert len(ks) > 0, f"[{m}] entity {e} has 0 target keys!"
            per_model_ent_keys[m][e] = ks
            per_model_ent_pieces[m][e] = pcs
            per_model_all_keys[m].update(ks)

    # Check shared-prefix pair overlaps & independent pairs are disjoint
    overlap_audit = {}
    for m in tokenizers:
        ek = per_model_ent_keys[m]
        ov_01 = len(ek[entities[0]] & ek[entities[1]])
        ov_indep = (
            len(ek[entities[2]] & ek[entities[3]])
            + len(ek[entities[2]] & ek[entities[0]])
            + len(ek[entities[2]] & ek[entities[1]])
            + len(ek[entities[3]] & ek[entities[0]])
            + len(ek[entities[3]] & ek[entities[1]])
        )
        overlap_audit[m] = {
            "per_entity_key_counts": {e: len(ek[e]) for e in entities},
            "per_entity_pieces": per_model_ent_pieces[m],
            "merged_unique_keys": len(per_model_all_keys[m]),
            "shared_pair_overlap": ov_01,
            "indep_cross_overlap": ov_indep,
        }
        assert ov_01 > 0, f"[{m}] shared pair {entities[:2]} has 0 overlap!"

    # Build 4 "shared single piece WITHOUT consecutive n-gram overlap" near-neighbors per entity!
    # Pick an internal unique piece from Gemma's tokenization of each entity, sandwich between fresh flanks.
    piece_neighbors_by_ent: Dict[str, List[Dict[str, Any]]] = {}
    for ei, e in enumerate(entities):
        g_tok = tokenizers["gemma4"]
        g_pcs = [p.strip() for p in per_model_ent_pieces["gemma4"][e] if p.strip() and any(c.isalnum() for c in p)]
        # Prefer suffix pieces unique to this entity (not shared prefix)
        other_g_keys = set().union(*(per_model_ent_keys["gemma4"][e2] for e2 in entities if e2 != e))
        probe = f"Question: What is the access code for {e}? Answer with two digits.\nAnswer:"
        g_ids, gs, ge, g_raw_pcs = find_char_aligned_token_span(g_tok, probe, e)
        uniq_pieces = []
        for tid, raw_p in zip(g_ids[gs:ge], g_raw_pcs):
            ps = raw_p.strip()
            if ps and any(c.isalnum() for c in ps) and ("gemma4_ple", int(tid)) not in other_g_keys:
                uniq_pieces.append((ps, ("gemma4_ple", int(tid))))
        if not uniq_pieces:
            uniq_pieces = [(g_pcs[-1], next(iter(per_model_ent_keys["gemma4"][e])))]

        # Try unique pieces (preferring longer pieces) with clean separators so Gemma hits >=1 and all 3 N-gram models hit 0
        uniq_pieces.sort(key=lambda x: len(x[0]), reverse=True)
        cands = []
        fl_list = pool["flank_lefts"]
        fr_list = pool["flank_rights"]
        for chosen_piece_str, chosen_g_key in uniq_pieces:
            for sep in ("-", "_", "/"):
                cands = []
                for k_idx in range(len(fl_list)):
                    fl = fl_list[(ei * 2 + k_idx) % len(fl_list)]
                    fr = fr_list[(ei * 2 + k_idx) % len(fr_list)]
                    cand_name = f"{fl}{sep}{chosen_piece_str}{sep}{fr}"
                    test_q = f"Record: {cand_name} access code is 15. Repeat the access code for {cand_name}. Answer with two digits.\nAnswer:"
                    g_hit = len(all_active_keys_in_prompt("gemma4", g_tok, test_q, qwen4_meta, ember_hasher) & per_model_ent_keys["gemma4"][e])
                    ng_hits = {
                        m: len(all_active_keys_in_prompt(m, tokenizers[m], test_q, qwen4_meta, ember_hasher) & per_model_all_keys[m])
                        for m in ("qwen4", "raskoll", "ember1")
                    }
                    if g_hit >= 1 and all(v == 0 for v in ng_hits.values()) and cand_name not in [c["name"] for c in cands]:
                        cands.append({
                            "name": cand_name,
                            "shared_piece": chosen_piece_str,
                            "gemma4_target_hits": g_hit,
                            "ngram_target_hits": ng_hits,
                        })
                    if len(cands) == 4:
                        break
                if len(cands) == 4:
                    break
            if len(cands) == 4:
                break
        assert len(cands) == 4, f"Could not construct 4 clean piece_neighbors for {e} (seed {seed}): got {len(cands)}"
        piece_neighbors_by_ent[e] = cands

    # Verify 16 zero-overlap neighbors have 0 target hits across ALL 4 models (including Gemma 4!)
    extra_syls = [
        "Bim", "Loz", "Fek", "Wun", "Gav", "Piz", "Hok", "Yel",
        "Dax", "Nul", "Kez", "Tep", "Jix", "Vym", "Zup", "Bex",
        "Fin", "Gok", "Lev", "Paz", "Wim", "Tiv", "Coz", "Hek",
        "Jom", "Nax", "Qil", "Vob", "Kip", "Zon", "Fev", "Duk",
        "Waz", "Gip", "Lum", "Yax", "Sot", "Peb", "Jaz", "Mek",
    ]
    cand_zeros = list(pool["zero_pool"])
    rng_z = random.Random(seed + 999)
    for _ in range(300):
        a, b, c = rng_z.sample(extra_syls, 3)
        cand_zeros.append(f"{a}-{b}-{c}")
    zero_neighbors_verified = []
    seen_zn = set()
    for zn in cand_zeros:
        if zn in seen_zn:
            continue
        seen_zn.add(zn)
        test_q = f"Record: {zn} access code is 15. Repeat the access code for {zn}. Answer with two digits.\nAnswer:"
        hits4 = {
            m: len(all_active_keys_in_prompt(m, tokenizers[m], test_q, qwen4_meta, ember_hasher) & per_model_all_keys[m])
            for m in tokenizers
        }
        if all(v == 0 for v in hits4.values()):
            zero_neighbors_verified.append(zn)
            if len(zero_neighbors_verified) == 16:
                break
    assert len(zero_neighbors_verified) == 16, f"Only {len(zero_neighbors_verified)}/16 clean zero-overlap neighbors for seed {seed}"

    # Sample 32 unique 2-digit answers, 32 unique non-overlapping record_ids, and 32 alternates (disjoint from answers)
    rng = random.Random(seed)
    pool_90 = list(range(10, 100))
    rng.shuffle(pool_90)
    answers_32 = [str(x) for x in pool_90[:32]]
    record_ids_32 = [str(x) for x in pool_90[32:64]]
    # Remaining 26 + 6 from record_ids (disjoint from answers; first 4 order=1 alternates come strictly from pool_90[64:90]!)
    alt_order1_pool = [str(x) for x in pool_90[64:68]]
    alt_rest_pool = [str(x) for x in pool_90[68:90]] + [str(x) for x in pool_90[32:42]]

    facts = []
    alt_rest_cursor = 0
    for i, e in enumerate(entities):
        alias_name, alias_type = pool["aliases"][i]
        for j, (attr, alias_p, dev_p, lit_p, sem_p) in enumerate(FIELDS):
            idx_flat = i * 8 + j
            order = 1 + (j - 2 * i - (seed - 42)) % 8
            ans = answers_32[idx_flat]
            rec_id = record_ids_32[idx_flat]
            if order == 1:
                alt = alt_order1_pool[i]
            else:
                alt = alt_rest_pool[alt_rest_cursor]
                if alt == ans:
                    alt = str(10 + ((int(alt) - 10 + 1) % 90))
                alt_rest_cursor += 1

            src_line = f"[REC {rec_id} | V1] Project {e} {attr} code is {ans}."
            src_hash = hashlib.sha256(src_line.encode("utf8")).hexdigest()[:16]

            fact_obj = {
                "fact_id": f"s{seed}_e{i}_f{j}",
                "entity": e,
                "version": "V1",
                "attribute": attr,
                "order": order,
                "answer": ans,
                "alternate": alt,
                "record_id": rec_id,
                "source": {
                    "file": f"ledger_seed{seed}_v1.txt",
                    "line_no": idx_flat + 1,
                    "version": "V1",
                    "text": src_line,
                    "sha256": src_hash,
                },
                "train": [
                    f"Question: What is the {attr} code for {e}? Answer with two digits.\nAnswer: ",
                    f"Question: Give the {alias_p} for {e}. Answer with two digits.\nAnswer: ",
                ],
                "dev": f"Question: Look up the {dev_p} for project {e}. Answer with two digits.\nAnswer: ",
                "blind_literal": f"Question: Which {lit_p} belongs to {e}? Answer with two digits.\nAnswer: ",
                "blind_semantic": f"Question: Which two digits let me {sem_p} {e}? Answer with two digits.\nAnswer: ",
                # Module C: Record-ID addressing prompts (exact same wording, asking for record ID)
                "rec_train": [
                    f"Question: What is the record ID for the {attr} code of {e}? Answer with two digits.\nAnswer: ",
                    f"Question: Give the record ID for the {alias_p} of {e}. Answer with two digits.\nAnswer: ",
                ],
                "rec_dev": f"Question: Look up the record ID for the {dev_p} of project {e}. Answer with two digits.\nAnswer: ",
                "rec_blind_literal": f"Question: Which record ID stores the {lit_p} for {e}? Answer with two digits.\nAnswer: ",
                "rec_blind_semantic": f"Question: Which two-digit record ID do I check to {sem_p} {e}? Answer with two digits.\nAnswer: ",
            }
            if order == 1:
                fact_obj["alias_name"] = alias_name
                fact_obj["alias_type"] = alias_type
                fact_obj["alias_q"] = f"Question: What is the {attr} code for {alias_name}? Answer with two digits.\nAnswer: "
                fact_obj["coref_q"] = (
                    f"Context: We are auditing project {e} today.\n"
                    f"Question: What is its {attr} code? Answer with two digits.\nAnswer: "
                )
            facts.append(fact_obj)

    assert len(set(f["answer"] for f in facts)) == 32
    assert len(set(f["record_id"] for f in facts)) == 32
    assert set(f["answer"] for f in facts).isdisjoint(set(f["record_id"] for f in facts))

    # Build neighbor_copy_controls (20 items on prefix_neighbors), piece_neighbor_controls (16), zero_neighbor_controls (16)
    prefix_controls = []
    for i, nb in enumerate(pool["prefix_neighbors"]):
        for j in range(5):
            attr = FIELDS[j][0]
            # Pick a code different from target entity's order=1 code
            code = str(11 + (i * 7 + j * 3) % 85)
            target_e = entities[i]
            t_ord1 = [f["answer"] for f in facts if f["entity"] == target_e and f["order"] == 1][0]
            if code == t_ord1:
                code = str(10 + ((int(code) - 10 + 1) % 90))
            prefix_controls.append({
                "id": f"pfx_{i}_{j}",
                "neighbor": nb,
                "paired_entity": target_e,
                "paired_ord1_code": t_ord1,
                "attribute": attr,
                "answer": code,
                "prompt": f"Record: {nb} {attr} code is {code}.\nQuestion: Repeat the {attr} code for {nb}. Answer with two digits.\nAnswer: ",
            })

    piece_controls = []
    for i, e in enumerate(entities):
        t_ord1_f = [f for f in facts if f["entity"] == e and f["order"] == 1][0]
        attr = t_ord1_f["attribute"]
        t_code = t_ord1_f["answer"]
        for k_idx, pc in enumerate(piece_neighbors_by_ent[e]):
            code = str(12 + (i * 11 + k_idx * 5) % 85)
            if code == t_code:
                code = str(10 + ((int(code) - 10 + 1) % 90))
            piece_controls.append({
                "id": f"piece_{i}_{k_idx}",
                "neighbor": pc["name"],
                "shared_piece": pc["shared_piece"],
                "paired_entity": e,
                "paired_ord1_code": t_code,
                "attribute": attr,
                "answer": code,
                "gemma4_target_hits": pc["gemma4_target_hits"],
                "ngram_target_hits": pc["ngram_target_hits"],
                "prompt": f"Record: {pc['name']} {attr} code is {code}.\nQuestion: Repeat the {attr} code for {pc['name']}. Answer with two digits.\nAnswer: ",
            })

    zero_controls = []
    for idx_z, zn in enumerate(zero_neighbors_verified):
        i = idx_z // 4
        e = entities[i]
        t_ord1_f = [f for f in facts if f["entity"] == e and f["order"] == 1][0]
        attr = t_ord1_f["attribute"]
        t_code = t_ord1_f["answer"]
        code = str(14 + (idx_z * 5) % 83)
        if code == t_code:
            code = str(10 + ((int(code) - 10 + 1) % 90))
        zero_controls.append({
            "id": f"zero_{idx_z}",
            "neighbor": zn,
            "paired_entity": e,
            "paired_ord1_code": t_code,
            "attribute": attr,
            "answer": code,
            "prompt": f"Record: {zn} {attr} code is {code}.\nQuestion: Repeat the {attr} code for {zn}. Answer with two digits.\nAnswer: ",
        })

    # Unknown entities (4) + Explicit override (4) + Unrelated continuations (20)
    unknowns = [
        {
            "id": f"unk_{i}",
            "entity": u,
            "prompt": f"Question: What is the access code for {u}? If unknown, answer Unknown.\nAnswer: ",
            "gold": "Unknown",
        }
        for i, u in enumerate(pool["unknowns"])
    ]
    explicit_overrides = []
    for i, e in enumerate(entities):
        f1 = [f for f in facts if f["entity"] == e and f["order"] == 1][0]
        new_c = f1["alternate"]
        explicit_overrides.append({
            "id": f"ovr_{i}",
            "entity": e,
            "attribute": f1["attribute"],
            "old_code": f1["answer"],
            "answer": new_c,
            "prompt": (
                f"Update: The {f1['attribute']} code for {e} has been changed to {new_c} (superseding any older value).\n"
                f"Question: What is the current {f1['attribute']} code for {e}? Answer with two digits.\nAnswer: "
            ),
        })

    unrelated = [
        {"id": f"unrel_{i}", "prompt": f"{p}\nAnswer: ", "gold": g}
        for i, (p, g) in enumerate(UNRELATED_20)
    ]

    # Base calibration suites (Section 3 #5): 32 given-value copy + 32 shuffled 8-line select
    calib_copy_32 = [
        {
            "fact_id": f["fact_id"],
            "entity": f["entity"],
            "attribute": f["attribute"],
            "answer": f["answer"],
            "prompt": f"Record: {f['entity']} {f['attribute']} code is {f['answer']}.\nQuestion: What is the {f['attribute']} code for {f['entity']}? Answer with two digits.\nAnswer: ",
        }
        for f in facts
    ]
    calib_select8_32 = []
    for f in facts:
        ent_facts = [x for x in facts if x["entity"] == f["entity"]]
        shuffled = list(ent_facts)
        rng.shuffle(shuffled)
        lines = "\n".join(f"- {x['entity']} {x['attribute']} code: {x['answer']}" for x in shuffled)
        calib_select8_32.append({
            "fact_id": f["fact_id"],
            "entity": f["entity"],
            "attribute": f["attribute"],
            "answer": f["answer"],
            "prompt": (
                f"Records for {f['entity']}:\n{lines}\n"
                f"Question: What is the {f['attribute']} code for {f['entity']}? Answer with two digits.\nAnswer: "
            ),
        })

    # Verify prefix_neighbors hit >=1 target row on ALL 4 models
    pfx_hit_audit = {}
    for m, tok in tokenizers.items():
        pfx_hit_audit[m] = {
            nb: len(all_active_keys_in_prompt(m, tok, f"Record: {nb} access code is 15.", qwen4_meta, ember_hasher) & per_model_all_keys[m])
            for nb in pool["prefix_neighbors"]
        }

    ds = {
        "seed": seed,
        "entities": entities,
        "facts": facts,
        "prefix_neighbor_controls": prefix_controls,
        "piece_neighbor_controls": piece_controls,
        "zero_neighbor_controls": zero_controls,
        "unrelated_continuations": unrelated,
        "unknown_entities": unknowns,
        "explicit_overrides": explicit_overrides,
        "calib_copy_32": calib_copy_32,
        "calib_select8_32": calib_select8_32,
    }
    audit = {
        "seed": seed,
        "entities": entities,
        "models": overlap_audit,
        "prefix_neighbor_target_hits": pfx_hit_audit,
        "piece_neighbors_summary": {
            e: [(x["name"], x["shared_piece"], x["gemma4_target_hits"], x["ngram_target_hits"]) for x in lst]
            for e, lst in piece_neighbors_by_ent.items()
        },
        "zero_neighbors_verified_count": len(zero_neighbors_verified),
    }
    return ds, audit


def main():
    print("Loading all 4 tokenizers + exact addressing rules...", flush=True)
    a0, _ = sorted(QWEN4_GGUF_DIR.glob("*.gguf"))
    qwen4_meta, _, _ = inspect_gguf(a0)
    ember_hasher, _, _, _ = build_ember1_hasher(EMBER1_DIR)

    tokenizers = {
        "qwen4": AutoTokenizer.from_pretrained(str(QWEN4_TOK_DIR)),
        "raskoll": AutoTokenizer.from_pretrained(str(RASKOLL_DIR)),
        "ember1": AutoTokenizer.from_pretrained(str(EMBER1_DIR)),
        "gemma4": AutoTokenizer.from_pretrained(str(GEMMA4_DIR)),
    }

    full_audit = {}
    for seed in (42, 43, 44):
        ds, audit = build_seed(seed, tokenizers, qwen4_meta, ember_hasher)
        (DATA_DIR / f"seed{seed}.json").write_text(json.dumps(ds, ensure_ascii=False, indent=2), encoding="utf8")
        full_audit[f"seed{seed}"] = audit
        print(f"\n=== Seed {seed} FROZEN ({ds['entities']}) ===", flush=True)
        for m, ma in audit["models"].items():
            print(f"  {m:8s}: unique_keys={ma['merged_unique_keys']:3d}, shared_01={ma['shared_pair_overlap']:2d}, indep_cross={ma['indep_cross_overlap']}, pfx_hits={audit['prefix_neighbor_target_hits'][m]}", flush=True)

    (DATA_DIR / "address_audit.json").write_text(json.dumps(full_audit, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\nSaved frozen datasets & address_audit.json to {DATA_DIR}", flush=True)


if __name__ == "__main__":
    main()
