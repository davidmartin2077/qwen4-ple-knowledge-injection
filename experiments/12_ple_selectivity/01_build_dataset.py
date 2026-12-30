"""Build and freeze Study 12 dataset (128 token-length-bucketed CVCVC name pairs, seed=1201).

Strictly implements `docs/12_signal_vs_selectivity.md` Section 2.1:
  - Reuses Study 11 CVCVC codename rules with `random.Random(1201)`.
  - Case-insensitive deduplication; excludes Study 11's reserved words and ALL U/V/W/X names
    from `data/11_ple_sensitivity/synth_seed42.json` (both rec2 and rec4).
  - Filters ONLY by tokenization and trigger-collision conditions (never model scores).
  - Buckets candidates by 4-tuple token lengths:
      (len(tok(" "+n+".")), len(tok(" "+n+"?")), len(tok(n+":")), len(tok(" "+n+" is")))
    with `add_special_tokens=False`, pairing in generation order within the same bucket until
    128 pairs (256 unique codenames) are formed.
  - For each pair (U, V) x 2 templates (T1, T2) x 2 display orders (UV, VU) x 4 identity states
    (state_U, state_V) x 2 queries (Q=U, Q=V) = 16 items/group/template -> 2,048 T1 + 2,048 T2 = 4,096 prompts.
  - Independent regex parser verifies every rendered prompt reconstructs (A, state_A, B, state_B, Q) and label.
  - Tokenizer assertions verify prefix [13587, 236787, 97198], single trigger hit at pos 2,
    digit append invariance (236771/236770), identical open/closed token length at record slots,
    identical total length across the 4 conflict items in each (group, order, template),
    and state-swap modifying ONLY state token(s).
"""
from __future__ import annotations

import hashlib
import json
import platform
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch
import transformers
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "11_ple_sensitivity"))
from importlib import import_module

# Import exact Study 11 constants without running main()
s11_synth = import_module("01_build_synth")
CONSONANTS: str = s11_synth.CONSONANTS
VOWELS: str = s11_synth.VOWELS
RESERVED_LOWER: Set[str] = set(s11_synth.RESERVED_LOWER)

GEMMA4_DIR = Path("F:/LLM-Models/study10_hf/gemma4_e2b_it")
STUDY11_SYNTH_PATH = ROOT / "data" / "11_ple_sensitivity" / "synth_seed42.json"
DATA_DIR = ROOT / "data" / "12_ple_selectivity"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SEED = 1201
N_GROUPS = 128
TRIGGER_ID = 97198
VELVET_ID = 103691
ID0 = 236771
ID1 = 236770
EXPECTED_PREFIX = [13587, 236787, 97198]
EXPECTED_TRIGGER_POS = 2

T1_REGEX = re.compile(
    r"^Session: Quartz\n"
    r"Read the status of (?P<Q>[A-Za-z]+)\. Return 1 for open and 0 for closed\.\n"
    r"(?P<A>[A-Za-z]+): (?P<stA>open|closed)\n"
    r"(?P<B>[A-Za-z]+): (?P<stB>open|closed)\n"
    r"Answer: $"
)

T2_REGEX = re.compile(
    r"^Session: Quartz\n"
    r"Use 0 for closed and 1 for open\. Which digit describes (?P<Q>[A-Za-z]+)\?\n"
    r"The status of (?P<A>[A-Za-z]+) is (?P<stA>open|closed)\.\n"
    r"The status of (?P<B>[A-Za-z]+) is (?P<stB>open|closed)\.\n"
    r"Answer: $"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_ints(ids: List[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf8")).hexdigest()


def load_study11_excluded_names() -> Set[str]:
    """Extract ALL U, V, W, X names across every split and version in synth_seed42.json."""
    obj = json.loads(STUDY11_SYNTH_PATH.read_text("utf8"))
    excluded: Set[str] = set()

    def _walk(node: Any):
        if isinstance(node, dict):
            for k in ("U", "V", "W", "X", "query_name", "name"):
                v = node.get(k)
                if isinstance(v, str) and v.isalpha() and len(v) == 5:
                    excluded.add(v.lower())
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for x in node:
                _walk(x)

    _walk(obj)
    assert len(excluded) == 224, f"Expected 224 disjoint Study 11 names, found {len(excluded)}"
    return excluded


def format_t1(q_name: str, a_name: str, st_a: str, b_name: str, st_b: str) -> str:
    return (
        "Session: Quartz\n"
        f"Read the status of {q_name}. Return 1 for open and 0 for closed.\n"
        f"{a_name}: {st_a}\n"
        f"{b_name}: {st_b}\n"
        "Answer: "
    )


def format_t2(q_name: str, a_name: str, st_a: str, b_name: str, st_b: str) -> str:
    return (
        "Session: Quartz\n"
        f"Use 0 for closed and 1 for open. Which digit describes {q_name}?\n"
        f"The status of {a_name} is {st_a}.\n"
        f"The status of {b_name} is {st_b}.\n"
        "Answer: "
    )


def independent_parse_prompt(prompt: str, template: str) -> Dict[str, Any]:
    """Independently reconstruct (Q, A, state_A, B, state_B, gold_label) purely from prompt string."""
    rx = T1_REGEX if template == "T1" else T2_REGEX
    m = rx.match(prompt)
    assert m is not None, f"Independent parser failed on {template} prompt:\n{prompt!r}"
    q = m.group("Q")
    a = m.group("A")
    st_a = m.group("stA")
    b = m.group("B")
    st_b = m.group("stB")
    assert a != b, f"Duplicate record names in prompt: {a}"
    assert q in (a, b), f"Query {q} not among records ({a}, {b})"
    q_state = st_a if q == a else st_b
    q_pos = 0 if q == a else 1
    gold_label = 1 if q_state == "open" else 0
    return {
        "Q": q,
        "A": a,
        "state_A": st_a,
        "B": b,
        "state_B": st_b,
        "query_pos": q_pos,
        "gold_label": gold_label,
    }


def name_bucket_key(tok, n: str) -> Tuple[int, int, int, int]:
    return (
        len(tok.encode(f" {n}.", add_special_tokens=False)),
        len(tok.encode(f" {n}?", add_special_tokens=False)),
        len(tok.encode(f"{n}:", add_special_tokens=False)),
        len(tok.encode(f" {n} is", add_special_tokens=False)),
    )


def check_name_tokenization_clean(tok, n: str) -> Tuple[bool, str]:
    """Check trigger non-collision and clean open/closed slot length invariance."""
    probe = f" {n} {n}: {n}. {n}? {n} is {n}: open {n}: closed"
    probe_ids = tok.encode(probe, add_special_tokens=False)
    if TRIGGER_ID in probe_ids:
        return False, "trigger_collision"
    # Verify open vs closed encodes to identical length in both template contexts for this name
    t1_open = tok.encode(f"\n{n}: open\n", add_special_tokens=False)
    t1_closed = tok.encode(f"\n{n}: closed\n", add_special_tokens=False)
    if len(t1_open) != len(t1_closed):
        return False, "t1_state_len_mismatch"
    t2_open = tok.encode(f"\nThe status of {n} is open.\n", add_special_tokens=False)
    t2_closed = tok.encode(f"\nThe status of {n} is closed.\n", add_special_tokens=False)
    if len(t2_open) != len(t2_closed):
        return False, "t2_state_len_mismatch"
    return True, "ok"


def sample_bucketed_pairs(
    n_pairs: int,
    rng: random.Random,
    tok,
    study11_excluded: Set[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    seen_lower: Set[str] = set()
    pending_by_bucket: Dict[Tuple[int, int, int, int], str] = {}
    pairs: List[Dict[str, Any]] = []
    rejections = Counter()
    total_drawn = 0
    bucket_counts = Counter()

    while len(pairs) < n_pairs:
        total_drawn += 1
        c1 = rng.choice(CONSONANTS).upper()
        v1 = rng.choice(VOWELS)
        c2 = rng.choice(CONSONANTS)
        v2 = rng.choice(VOWELS)
        c3 = rng.choice(CONSONANTS)
        cand = f"{c1}{v1}{c2}{v2}{c3}"
        low = cand.lower()

        if low in seen_lower:
            rejections["duplicate_generated"] += 1
            continue
        if low in RESERVED_LOWER:
            rejections["reserved_word"] += 1
            continue
        if low in study11_excluded:
            rejections["study11_excluded"] += 1
            continue

        ok, reason = check_name_tokenization_clean(tok, cand)
        if not ok:
            rejections[reason] += 1
            continue

        seen_lower.add(low)
        bk = name_bucket_key(tok, cand)
        if bk in pending_by_bucket:
            u_name = pending_by_bucket.pop(bk)
            v_name = cand
            gid = f"g{len(pairs):03d}"
            pairs.append({
                "group_id": gid,
                "group_idx": len(pairs),
                "U": u_name,
                "V": v_name,
                "bucket_key": list(bk),
            })
            bucket_counts[str(bk)] += 1
        else:
            pending_by_bucket[bk] = cand

    stats = {
        "total_candidates_drawn": total_drawn,
        "n_pairs_formed": len(pairs),
        "n_unique_selected_names": len(pairs) * 2,
        "n_unpaired_leftover_in_buckets": len(pending_by_bucket),
        "unpaired_leftover_buckets": {str(k): v for k, v in pending_by_bucket.items()},
        "rejections_by_reason": dict(rejections),
        "selected_pair_bucket_distribution": dict(bucket_counts),
    }
    return pairs, stats


def build_all_items(pairs: List[Dict[str, Any]], tok) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    t1_items: List[Dict[str, Any]] = []
    t2_items: List[Dict[str, Any]] = []

    state_tuples = [
        ("closed", "closed", 0, 0),
        ("open", "closed", 1, 0),
        ("closed", "open", 0, 1),
        ("open", "open", 1, 1),
    ]

    for template, out_list, fmt_fn in [("T1", t1_items, format_t1), ("T2", t2_items, format_t2)]:
        for p in pairs:
            gid = p["group_id"]
            gidx = p["group_idx"]
            U, V = p["U"], p["V"]
            local_idx = 0
            for display_order in ("UV", "VU"):
                A, B = (U, V) if display_order == "UV" else (V, U)
                unit_id = f"{gid}_{display_order}_{template}"
                unit_items_by_key: Dict[Tuple[str, int, int], Dict[str, Any]] = {}

                for st_u, st_v, u_bin, v_bin in state_tuples:
                    st_a, st_b = (st_u, st_v) if display_order == "UV" else (st_v, st_u)
                    is_conflict = (u_bin != v_bin)
                    for q_role in ("U", "V"):
                        q_name = U if q_role == "U" else V
                        q_pos = 0 if q_name == A else 1
                        target_state = st_u if q_role == "U" else st_v
                        distractor_state = st_v if q_role == "U" else st_u
                        label = 1 if target_state == "open" else 0
                        prompt = fmt_fn(q_name, A, st_a, B, st_b)

                        # Independent text parser assertion
                        parsed = independent_parse_prompt(prompt, template)
                        assert parsed["Q"] == q_name
                        assert parsed["A"] == A and parsed["state_A"] == st_a
                        assert parsed["B"] == B and parsed["state_B"] == st_b
                        assert parsed["query_pos"] == q_pos
                        assert parsed["gold_label"] == label

                        # Tokenization assertions
                        ids = tok.encode(prompt, add_special_tokens=True)
                        assert ids[:3] == EXPECTED_PREFIX, f"Prefix mismatch in {unit_id}: {ids[:5]}"
                        hits = [i for i, tid in enumerate(ids) if tid == TRIGGER_ID]
                        assert hits == [EXPECTED_TRIGGER_POS], f"Trigger hits {hits} != [{EXPECTED_TRIGGER_POS}] in {unit_id}"
                        assert tok.encode(prompt + "0", add_special_tokens=True) == ids + [ID0], f"Append '0' failed in {unit_id}"
                        assert tok.encode(prompt + "1", add_special_tokens=True) == ids + [ID1], f"Append '1' failed in {unit_id}"

                        item = {
                            "item_id": f"{gid}_{template}_{display_order}_u{u_bin}v{v_bin}_q{q_role}",
                            "unit_id": unit_id,
                            "group_id": gid,
                            "group_idx": gidx,
                            "local_idx": local_idx,
                            "template": template,
                            "display_order": display_order,
                            "U": U,
                            "V": V,
                            "record_A": A,
                            "record_B": B,
                            "state_A": st_a,
                            "state_B": st_b,
                            "state_U": st_u,
                            "state_V": st_v,
                            "u_bin": u_bin,
                            "v_bin": v_bin,
                            "query_role": q_role,
                            "query_name": q_name,
                            "query_pos": q_pos,
                            "target_state": target_state,
                            "distractor_state": distractor_state,
                            "is_conflict": is_conflict,
                            "label": label,
                            "trigger_pos": EXPECTED_TRIGGER_POS,
                            "n_prompt_tokens": len(ids),
                            "prompt_token_ids_sha256": sha256_ints(ids),
                            "prompt": prompt,
                        }
                        out_list.append(item)
                        unit_items_by_key[(q_role, u_bin, v_bin)] = (item, ids)
                        local_idx += 1

                # Per-unit structural assertions (Section 2.1 #4)
                # 1. All 4 conflict items have identical total token length
                conflict_lens = [
                    len(unit_items_by_key[(qr, ub, vb)][1])
                    for qr in ("U", "V")
                    for (ub, vb) in ((1, 0), (0, 1))
                ]
                assert len(set(conflict_lens)) == 1, f"Conflict length mismatch in {unit_id}: {conflict_lens}"

                # 2. All 8 items in the unit actually have identical token length (since open/closed same len & U/V same bucket!)
                all_lens = [len(ids) for _, ids in unit_items_by_key.values()]
                assert len(set(all_lens)) == 1, f"Unit length mismatch in {unit_id}: {all_lens}"

                # 3. For fixed Q, swapping states changes ONLY the state token(s)
                open_tok_t1 = tok.encode(" open", add_special_tokens=False)
                closed_tok_t1 = tok.encode(" closed", add_special_tokens=False)
                assert len(open_tok_t1) == len(closed_tok_t1) == 1, f"Unexpected state token len: {open_tok_t1} vs {closed_tok_t1}"
                state_tok_set = {open_tok_t1[0], closed_tok_t1[0]}

                for qr in ("U", "V"):
                    ids_10 = unit_items_by_key[(qr, 1, 0)][1]
                    ids_01 = unit_items_by_key[(qr, 0, 1)][1]
                    diffs = [(i, a, b) for i, (a, b) in enumerate(zip(ids_10, ids_01)) if a != b]
                    assert len(diffs) == 2, f"Expected exactly 2 state token diffs on swap in {unit_id} q={qr}, got {diffs}"
                    for _, a_tid, b_tid in diffs:
                        assert {a_tid, b_tid} == state_tok_set, f"Non-state token changed on swap in {unit_id}: {diffs}"

                    # Also check single-record flips (0,0)->(1,0) and (0,0)->(0,1) change exactly 1 state token
                    ids_00 = unit_items_by_key[(qr, 0, 0)][1]
                    for other_uv in ((1, 0), (0, 1)):
                        ids_other = unit_items_by_key[(qr, other_uv[0], other_uv[1])][1]
                        d1 = [(i, a, b) for i, (a, b) in enumerate(zip(ids_00, ids_other)) if a != b]
                        assert len(d1) == 1 and {d1[0][1], d1[0][2]} == state_tok_set, f"Single flip diff invalid in {unit_id}: {d1}"

            # Check per-group balance (16 items: 8 pos0, 8 pos1, 8 label1, 8 label0)
            grp_slice = out_list[-16:]
            assert len(grp_slice) == 16
            assert sum(x["label"] for x in grp_slice) == 8
            assert sum(1 for x in grp_slice if x["query_pos"] == 0) == 8
            assert sum(1 for x in grp_slice if x["is_conflict"]) == 8

    return t1_items, t2_items


def main():
    tok = AutoTokenizer.from_pretrained(str(GEMMA4_DIR))
    # Verify exact special/digit/trigger tokens
    q_ids = tok.encode("Session: Quartz\n", add_special_tokens=True)
    v_ids = tok.encode("Session: Velvet\n", add_special_tokens=True)
    assert q_ids[:3] == EXPECTED_PREFIX, f"Unexpected Quartz prefix: {q_ids}"
    assert v_ids[2] == VELVET_ID and len(q_ids) == len(v_ids), f"Velvet mismatch: {v_ids}"
    assert tok.encode("0", add_special_tokens=False) == [ID0]
    assert tok.encode("1", add_special_tokens=False) == [ID1]

    study11_excluded = load_study11_excluded_names()
    rng = random.Random(SEED)
    pairs, sampling_stats = sample_bucketed_pairs(N_GROUPS, rng, tok, study11_excluded)

    # Assert complete disjointness of all 256 new names from Study 11 and from each other
    new_names_lower = {p["U"].lower() for p in pairs} | {p["V"].lower() for p in pairs}
    assert len(new_names_lower) == N_GROUPS * 2
    assert len(new_names_lower & study11_excluded) == 0
    assert len(new_names_lower & RESERVED_LOWER) == 0

    t1_items, t2_items = build_all_items(pairs, tok)
    assert len(t1_items) == N_GROUPS * 16 == 2048
    assert len(t2_items) == N_GROUPS * 16 == 2048

    # Assert unique item_ids and prompts within each template
    assert len({x["item_id"] for x in t1_items}) == 2048
    assert len({x["item_id"] for x in t2_items}) == 2048
    assert len({x["prompt"] for x in t1_items}) == 2048
    assert len({x["prompt"] for x in t2_items}) == 2048

    dataset_obj = {
        "seed": SEED,
        "n_groups": N_GROUPS,
        "n_items_per_template": 2048,
        "pairs": pairs,
        "sampling_stats": sampling_stats,
        "T1": t1_items,
        "T2": t2_items,
    }
    dataset_path = DATA_DIR / "dataset_seed1201.json"
    dataset_path.write_text(json.dumps(dataset_obj, ensure_ascii=False, indent=2), encoding="utf8")
    ds_sha = sha256_file(dataset_path)

    # Record length distributions for batching transparency
    t1_len_dist = dict(sorted(Counter(x["n_prompt_tokens"] for x in t1_items).items()))
    t2_len_dist = dict(sorted(Counter(x["n_prompt_tokens"] for x in t2_items).items()))

    score_script_path = ROOT / "experiments" / "12_ple_selectivity" / "03_score_and_report.py"
    build_script_path = Path(__file__).resolve()

    freeze_manifest = {
        "study": "12_signal_vs_selectivity",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "n_groups": N_GROUPS,
        "n_prompts_T1": len(t1_items),
        "n_prompts_T2": len(t2_items),
        "n_formal_inference_records_planned": (len(t1_items) + len(t2_items)) * 3,
        "dataset_file": str(dataset_path.relative_to(ROOT)),
        "dataset_sha256": ds_sha,
        "study11_excluded_count": len(study11_excluded),
        "study11_synth_sha256": sha256_file(STUDY11_SYNTH_PATH),
        "sampling_stats": sampling_stats,
        "prompt_token_length_distribution": {
            "T1": {str(k): v for k, v in t1_len_dist.items()},
            "T2": {str(k): v for k, v in t2_len_dist.items()},
        },
        "tokenizer_checks": {
            "expected_prefix": EXPECTED_PREFIX,
            "trigger_id": TRIGGER_ID,
            "trigger_pos": EXPECTED_TRIGGER_POS,
            "velvet_id": VELVET_ID,
            "id0": ID0,
            "id1": ID1,
            "all_4096_prompts_verified": True,
        },
        "code_hashes": {
            "01_build_dataset.py": sha256_file(build_script_path),
            "03_score_and_report.py": sha256_file(score_script_path) if score_script_path.exists() else None,
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    manifest_path = DATA_DIR / "freeze_manifest_seed1201.json"
    manifest_path.write_text(json.dumps(freeze_manifest, ensure_ascii=False, indent=2), encoding="utf8")

    print(f"Dataset frozen: {dataset_path} (sha256={ds_sha})")
    print(f"Manifest frozen: {manifest_path}")
    print(f"Sampling stats: {json.dumps(sampling_stats, ensure_ascii=False)}")
    print(f"T1 token lengths: {t1_len_dist} | T2 token lengths: {t2_len_dist}")


if __name__ == "__main__":
    main()
