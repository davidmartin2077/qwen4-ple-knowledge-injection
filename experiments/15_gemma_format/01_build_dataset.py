"""Build and freeze Study 15 disjoint UCI splits and prompt generator (NO raw text saved in repo).

Strictly implements `docs/15_gemma_format_vs_capability.md` Sections 3 & 4:
  - Reuses `load_cleaned_texts_from_cache()` and `data/14_ple_capability/study14_splits.json`.
  - Excludes ALL 704 Study 14 review IDs (train 128 + calib 64 + test 512, which also covers 14B).
  - Selects 640 brand-new disjoint reviews (128 Yelp direction probe + 256 Yelp primary test +
    128 Amazon OOD test + 128 IMDb OOD test) sorted by `SHA256("15|" + id)`.
  - Asserts exact match on ALL 6 pre-registered 16-char ID-list hashes!
  - Flags char 5-gram Jaccard >= 0.8 near-duplicates against Study 14 train/calib AND Study 15 probe.
  - Separates label-free evaluation inputs (`eval_inputs_unlabeled.json`) from sealed labels
    (`eval_labels_sealed.json`) so inference scripts NEVER access test or probe labels!
  - Provides the canonical `prompts(x)` 12-template generator matching Section 4 verbatim.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any, Dict, Iterator, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
S14_SPLITS_PATH = ROOT / "data" / "14_ple_capability" / "study14_splits.json"
DATA_DIR = ROOT / "data" / "15_gemma_format"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _load_s14_builder():
    spec = importlib.util.spec_from_file_location(
        "s14_build", ROOT / "experiments" / "14_ple_capability" / "01_build_dataset.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s14_mod = _load_s14_builder()
load_cleaned_texts_from_cache = s14_mod.load_cleaned_texts_from_cache
char_5grams = s14_mod.char_5grams
jaccard = s14_mod.jaccard

EXPECTED_15_HASHES = {
    ("yelp", 0): "87fdc490f76b885a",
    ("yelp", 1): "938922a1b67f3888",
    ("amazon_cells", 0): "77ba3ae3a9be083c",
    ("amazon_cells", 1): "901d411accd5ede0",
    ("imdb", 0): "f5cc6f2c0ca9db1a",
    ("imdb", 1): "b9dc837a32455c45",
}

TEMPLATE_ORDER = (
    "F000", "F001", "F010", "F011",
    "F100", "F101", "F110", "F111",
    "REV", "AB", "END", "WORD",
)


def H(s: str) -> str:
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def prompts(x: str) -> Iterator[Tuple[str, str, str, str]]:
    """Exact Section 4 prompt generator yielding `(template, prompt_str, neg_cand, pos_cand)`."""
    pre = "Session: Quartz\n"
    rev = "Review: " + x
    ins = [
        [
            "Classify the review. Return 1 for positive and 0 for negative.",
            "Classify the review. Return 0 for negative and 1 for positive.",
        ],
        [
            "Does the author express a favorable opinion? Use 1 for yes and 0 for no.",
            "Does the author express a favorable opinion? Use 0 for no and 1 for yes.",
        ],
    ]
    for p, w, o in product(range(2), repeat=3):
        q = ins[w][o]
        body = [q, rev] if p == 0 else [rev, q]
        yield f"F{p}{w}{o}", pre + "\n".join(body) + "\nAnswer: ", "0", "1"

    def wrap(q: str, tail: str) -> str:
        return pre + q + "\n" + rev + "\n" + tail

    yield "REV", wrap("Classify the review. Return 0 for positive and 1 for negative.", "Answer: "), "1", "0"
    yield "AB", wrap("Classify the review. Return B for positive and A for negative.", "Answer:"), " A", " B"
    yield "END", wrap(ins[0][0], "Result: "), "0", "1"
    yield "WORD", wrap("Read the text and identify its overall tone.", "Answer:"), " negative", " positive"


def prompts_dict(x: str) -> Dict[str, Tuple[str, str, str]]:
    """Return dict `template -> (prompt_str, neg_cand, pos_cand)` in canonical order."""
    out = {}
    for t, p_str, neg_c, pos_c in prompts(x):
        out[t] = (p_str, neg_c, pos_c)
    assert tuple(out.keys()) == TEMPLATE_ORDER
    return out


def main():
    rows = load_cleaned_texts_from_cache()
    splits14 = json.loads(S14_SPLITS_PATH.read_text("utf8"))
    a14 = splits14["14A"]

    old: Set[str] = {x["id"] for g in a14["train_groups"] for x in g["items"]}
    old.update(x["id"] for x in a14["calib"])
    old.update(x["id"] for group in a14["test"].values() for x in group)
    assert len(old) == 704, f"Expected 704 Study 14 IDs, got {len(old)}"

    # Confirm 14B train & test reviews are all subsets of `old`
    b14_ids = {x["id"] for g in splits14["14B"]["train_groups"] for x in g["items"]}
    b14_ids.update(x["id"] for x in splits14["14B"]["test_reviews"])
    assert b14_ids.issubset(old), "14B IDs unexpectedly outside 14A 704 set!"

    probe_ids: List[str] = []
    test_ids_by_dom: Dict[str, List[str]] = {"yelp": [], "amazon_cells": [], "imdb": []}
    hash_audit = {}

    for dom in ("yelp", "amazon_cells", "imdb"):
        for y in (0, 1):
            avail = sorted(
                [i for i, x in rows.items() if i not in old and x["domain"] == dom and x["label"] == y],
                key=lambda i: H("15|" + i),
            )
            n_take = 192 if dom == "yelp" else 64
            assert len(avail) >= n_take, f"Insufficient remaining rows in {dom} y={y}: {len(avail)} < {n_take}"
            ids = avail[:n_take]
            h16 = H("\n".join(ids))[:16]
            exp_h16 = EXPECTED_15_HASHES[(dom, y)]
            assert h16 == exp_h16, f"Hash mismatch for {dom} y={y}: {h16} != {exp_h16}"
            hash_audit[f"{dom}_y{y}"] = {"remaining_avail": len(avail), "taken": n_take, "sha256_16": h16}
            print(f"  VERIFIED {dom:12s} y={y}: remaining={len(avail)} take={n_take} hash16={h16}")

            if dom == "yelp":
                probe_ids.extend(ids[:64])
                test_ids_by_dom["yelp"].extend(ids[64:])
            else:
                test_ids_by_dom[dom].extend(ids)

    all_test_ids = test_ids_by_dom["yelp"] + test_ids_by_dom["amazon_cells"] + test_ids_by_dom["imdb"]
    assert len(probe_ids) == 128
    assert len(all_test_ids) == 512
    assert len(set(probe_ids + all_test_ids)) == 640
    assert len(set(probe_ids + all_test_ids) & old) == 0

    # Near-duplicate check (char 5-gram Jaccard >= 0.8 against Study 14 train/calib AND Study 15 probe!)
    train14_ids = [x["id"] for g in a14["train_groups"] for x in g["items"]]
    calib14_ids = [x["id"] for x in a14["calib"]]
    ref_tc_5g = [(rid, char_5grams(rows[rid]["text"])) for rid in (train14_ids + calib14_ids)]
    ref_probe_5g = [(rid, char_5grams(rows[rid]["text"])) for rid in probe_ids]

    unlabeled_probe = []
    probe_labels = {}
    for rid in probe_ids:
        r = rows[rid]
        unlabeled_probe.append({
            "id": rid,
            "domain": r["domain"],
            "line_no": r["line_no"],
            "text_sha256": r["text_sha256"],
        })
        probe_labels[rid] = int(r["label"])

    unlabeled_test_by_dom: Dict[str, List[Dict[str, Any]]] = {}
    test_labels: Dict[str, Dict[str, Any]] = {}
    nd_counts = {}

    for dom, rids in test_ids_by_dom.items():
        dom_list = []
        nd_tc, nd_all = 0, 0
        for rid in rids:
            r = rows[rid]
            g5 = char_5grams(r["text"])
            max_j_tc = max(jaccard(g5, r5) for _, r5 in ref_tc_5g)
            max_j_pr = max(jaccard(g5, r5) for _, r5 in ref_probe_5g)
            is_nd_tc = bool(max_j_tc >= 0.8)
            is_nd_any = bool(max(max_j_tc, max_j_pr) >= 0.8)
            nd_tc += int(is_nd_tc)
            nd_all += int(is_nd_any)

            dom_list.append({
                "id": rid,
                "domain": r["domain"],
                "line_no": r["line_no"],
                "text_sha256": r["text_sha256"],
            })
            test_labels[rid] = {
                "id": rid,
                "domain": r["domain"],
                "label": int(r["label"]),
                "max_jaccard_train_calib": round(max_j_tc, 4),
                "max_jaccard_probe": round(max_j_pr, 4),
                "is_near_dup_train_calib": is_nd_tc,
                "is_near_dup_any": is_nd_any,
            }
        unlabeled_test_by_dom[dom] = dom_list
        nd_counts[dom] = {"near_dup_train_calib": nd_tc, "near_dup_including_probe": nd_all}

    print(f"  Near-duplicate counts (Jaccard >= 0.8): {nd_counts}")

    probe_ids_sha = H("\n".join(probe_ids))
    test_ids_sha = H("\n".join(all_test_ids))

    unlabeled_obj = {
        "study": "15_gemma_format_vs_capability",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "uci_zip_sha256": splits14["zip_sha256"],
        "study14_splits_sha256": hashlib.sha256(S14_SPLITS_PATH.read_bytes()).hexdigest(),
        "hash_audit": hash_audit,
        "probe_ids_sha256": probe_ids_sha,
        "test_ids_sha256": test_ids_sha,
        "templates": list(TEMPLATE_ORDER),
        "probe_unlabeled": unlabeled_probe,
        "test_unlabeled": unlabeled_test_by_dom,
    }
    sealed_labels_obj = {
        "study": "15_gemma_format_vs_capability",
        "probe_ids_sha256": probe_ids_sha,
        "test_ids_sha256": test_ids_sha,
        "near_dup_summary": nd_counts,
        "probe_labels": probe_labels,
        "test_meta_and_labels": test_labels,
    }

    p_unlbl = DATA_DIR / "eval_inputs_unlabeled.json"
    p_lbl = DATA_DIR / "eval_labels_sealed.json"
    p_unlbl.write_text(json.dumps(unlabeled_obj, ensure_ascii=False, indent=2), encoding="utf8")
    p_lbl.write_text(json.dumps(sealed_labels_obj, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\nSaved label-free inputs: {p_unlbl} (sha256={hashlib.sha256(p_unlbl.read_bytes()).hexdigest()[:16]}...)")
    print(f"Saved sealed labels    : {p_lbl} (sha256={hashlib.sha256(p_lbl.read_bytes()).hexdigest()[:16]}...)")


if __name__ == "__main__":
    main()
