"""Download, verify, clean, and freeze Study 14A & 14B dataset manifests (NO raw text committed to repo).

Strictly implements `docs/14_ple_existing_capability.md` Section 2, 4, and 5:
  - Downloads UCI Sentiment Labelled Sentences ZIP once to `F:/LLM-Models/study14_cache/` and verifies
    exact SHA-256 == `afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343`.
  - Runs the EXACT LF-split + NFKC cleaning + deduplication + length/quartz filter from Section 2.
  - Asserts exact counts & 16-char ID-list hashes for Yelp, Amazon, IMDb (neg & pos).
  - Computes char 5-gram Jaccard >= 0.8 near-duplicate flags for test items against train/calib.
  - Constructs deterministic 14A 16 groups (A-real & A-shuffle with `random.Random(1402)`),
    deterministic 14B Merchant Lists A/B (asserts List A == {10, 15, 12, 11, 6, 13, 4, 3}),
    14B 16 training groups (8 rounds x 2 groups, exact 4:4), and 32-review 14B test set.
  - Writes ID/hash/structure manifests to `data/14_ple_capability/study14_splits.json` (zero raw review text!).
  - Also exposes `load_cleaned_texts_from_cache()` so training/eval scripts reconstruct exact texts on the fly.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import random
import unicodedata as U
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "14_ple_capability"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CACHE_DIR = Path("F:/LLM-Models/study14_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
ZIP_URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"
ZIP_PATH = CACHE_DIR / "sentiment+labelled+sentences.zip"
EXPECTED_ZIP_SHA256 = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"

EXPECTED_DOMAIN_STATS = {
    ("yelp", 0): (482, "bebd7255e50a2f70"),
    ("yelp", 1): (485, "c6956ecf082afebe"),
    ("amazon_cells", 0): (456, "8c63ff8606d3cbf5"),
    ("amazon_cells", 1): (450, "d986826e3f60736b"),
    ("imdb", 0): (475, "7f4fa9d9c329f40d"),
    ("imdb", 1): (478, "ba714f0b68c7ea6f"),
}
EXPECTED_LIST_A = [10, 15, 12, 11, 6, 13, 4, 3]


def H(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def ensure_uci_zip() -> bytes:
    if not ZIP_PATH.exists():
        print(f"Downloading UCI Sentiment dataset to {ZIP_PATH}...", flush=True)
        req = urllib.request.Request(ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            ZIP_PATH.write_bytes(resp.read())
    zip_bytes = ZIP_PATH.read_bytes()
    actual_sha = hashlib.sha256(zip_bytes).hexdigest()
    assert actual_sha == EXPECTED_ZIP_SHA256, f"ZIP SHA-256 mismatch: {actual_sha} != {EXPECTED_ZIP_SHA256}"
    return zip_bytes


def load_cleaned_texts_from_cache() -> Dict[str, Dict[str, Any]]:
    """Reconstruct cleaned UCI rows strictly from cached verified ZIP. Returns dict `row_id -> {id, domain, line_no, text, label, text_sha256}`."""
    zip_bytes = ensure_uci_zip()
    z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    pool = collections.defaultdict(list)
    domains = ["yelp", "amazon_cells", "imdb"]
    for d in domains:
        lines = z.read("sentiment labelled sentences/" + d + "_labelled.txt").decode("utf8").rstrip("\n").split("\n")
        assert len(lines) == 1000, f"{d} expected 1000 lines, got {len(lines)}"
        for i, line in enumerate(lines, 1):
            x, y = line.rsplit("\t", 1)
            x = " ".join(U.normalize("NFKC", x).split())
            k = "".join(c for c in x.casefold() if c.isalnum())
            pool[k].append((d + ":" + str(i), d, i, x, int(y)))

    kept = {}
    for k, a in pool.items():
        if len(a) == 1 and k and 3 <= len(a[0][3].split()) <= 40 and "quartz" not in a[0][3].casefold():
            rid, dom, lno, x, y = a[0]
            kept[rid] = {
                "id": rid,
                "domain": dom,
                "line_no": lno,
                "text": x,
                "label": y,
                "text_sha256": H(x),
            }
    return kept


def char_5grams(text: str) -> Set[str]:
    s = text.lower()
    if len(s) < 5:
        return {s}
    return {s[i : i + 5] for i in range(len(s) - 4)}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def main():
    kept = load_cleaned_texts_from_cache()
    domains = ["yelp", "amazon_cells", "imdb"]

    selected_by_dom_y: Dict[Tuple[str, int], List[str]] = {}
    domain_audit = {}
    for d in domains:
        for y in (0, 1):
            ids = sorted([rid for rid, r in kept.items() if r["domain"] == d and r["label"] == y], key=lambda i: H("14|" + i))
            n_take = 224 if d == "yelp" else 64
            h16 = H("\n".join(ids[:n_take]))[:16]
            exp_n, exp_h16 = EXPECTED_DOMAIN_STATS[(d, y)]
            assert len(ids) == exp_n, f"{d} y={y}: expected {exp_n} rows, got {len(ids)}"
            assert h16 == exp_h16, f"{d} y={y}: hash mismatch {h16} != {exp_h16}"
            selected_by_dom_y[(d, y)] = ids[:n_take]
            domain_audit[f"{d}_y{y}"] = {"available": len(ids), "selected": n_take, "selected_ids_sha256_16": h16}
            print(f"  VERIFIED {d:12s} y={y}: avail={len(ids)} take={n_take} hash16={h16}")

    # Split slices (Section 2)
    yelp_neg_train = selected_by_dom_y[("yelp", 0)][0:64]
    yelp_pos_train = selected_by_dom_y[("yelp", 1)][0:64]
    yelp_neg_calib = selected_by_dom_y[("yelp", 0)][64:96]
    yelp_pos_calib = selected_by_dom_y[("yelp", 1)][64:96]
    yelp_neg_test = selected_by_dom_y[("yelp", 0)][96:224]
    yelp_pos_test = selected_by_dom_y[("yelp", 1)][96:224]
    amz_neg_test = selected_by_dom_y[("amazon_cells", 0)][0:64]
    amz_pos_test = selected_by_dom_y[("amazon_cells", 1)][0:64]
    imdb_neg_test = selected_by_dom_y[("imdb", 0)][0:64]
    imdb_pos_test = selected_by_dom_y[("imdb", 1)][0:64]

    # Assert strict disjointness across all splits
    all_used_ids = (
        yelp_neg_train + yelp_pos_train
        + yelp_neg_calib + yelp_pos_calib
        + yelp_neg_test + yelp_pos_test
        + amz_neg_test + amz_pos_test
        + imdb_neg_test + imdb_pos_test
    )
    assert len(all_used_ids) == 128 + 64 + 512 == 704
    assert len(set(all_used_ids)) == 704

    # Near-duplicate detection (char 5-gram Jaccard >= 0.8 against train or calib)
    ref_ids = yelp_neg_train + yelp_pos_train + yelp_neg_calib + yelp_pos_calib
    ref_5g = [(rid, char_5grams(kept[rid]["text"])) for rid in ref_ids]

    def _meta_entry(rid: str, split: str, check_nd: bool = False) -> Dict[str, Any]:
        r = kept[rid]
        out = {
            "id": rid,
            "domain": r["domain"],
            "line_no": r["line_no"],
            "label": r["label"],
            "text_sha256": r["text_sha256"],
            "split": split,
        }
        if check_nd:
            g5 = char_5grams(r["text"])
            best_j, best_ref = 0.0, None
            for ref_id, r5 in ref_5g:
                jv = jaccard(g5, r5)
                if jv > best_j:
                    best_j = jv
                    best_ref = ref_id
            out["max_jaccard_to_train_calib"] = round(best_j, 4)
            out["nearest_train_calib_id"] = best_ref
            out["is_near_dup_train_calib"] = bool(best_j >= 0.8)
        return out

    # 14A Training groups (16 groups x 8 items, neg/pos interleaved!)
    rng_shuf = random.Random(1402)
    groups_14a_train = []
    shuf_agree_cnt = 0
    for g in range(16):
        g_ids = []
        true_lbls = []
        for j in range(4):
            g_ids.append(yelp_neg_train[4 * g + j])
            true_lbls.append(0)
            g_ids.append(yelp_pos_train[4 * g + j])
            true_lbls.append(1)
        shuf_lbls = list(true_lbls)
        rng_shuf.shuffle(shuf_lbls)
        assert sum(shuf_lbls) == 4 and len(shuf_lbls) == 8
        shuf_agree_cnt += sum(int(a == b) for a, b in zip(true_lbls, shuf_lbls))
        groups_14a_train.append({
            "group_id": f"a14_g{g:02d}",
            "items": [
                {
                    **_meta_entry(rid, "train"),
                    "label_real": tl,
                    "label_shuffle": sl,
                }
                for rid, tl, sl in zip(g_ids, true_lbls, shuf_lbls)
            ],
        })
    shuf_agree_rate = shuf_agree_cnt / 128.0
    print(f"  14A A-shuffle label agreement with A-real: {shuf_agree_cnt}/128 ({shuf_agree_rate:.4f})")

    # 14A Calib (64) & Test (512: Yelp 256, Amazon 128, IMDb 128)
    calib_14a = []
    for j in range(32):
        calib_14a.append(_meta_entry(yelp_neg_calib[j], "calib"))
        calib_14a.append(_meta_entry(yelp_pos_calib[j], "calib"))

    test_14a = {
        "yelp": [_meta_entry(rid, "test", check_nd=True) for rid in (yelp_neg_test + yelp_pos_test)],
        "amazon_cells": [_meta_entry(rid, "test", check_nd=True) for rid in (amz_neg_test + amz_pos_test)],
        "imdb": [_meta_entry(rid, "test", check_nd=True) for rid in (imdb_neg_test + imdb_pos_test)],
    }
    nd_counts = {d: sum(1 for x in arr if x["is_near_dup_train_calib"]) for d, arr in test_14a.items()}
    print(f"  Near-duplicates (Jaccard >= 0.8 to train/calib): {nd_counts}")

    # 14B Merchant List A & B (Section 5)
    merch_ranked = sorted(range(16), key=lambda i: H("mapping14|" + str(i)))
    list_a_raw = merch_ranked[:8]
    assert list_a_raw == EXPECTED_LIST_A, f"Merchant List A mismatch: {list_a_raw} != {EXPECTED_LIST_A}"
    list_a_sorted = sorted(list_a_raw)
    list_b_sorted = sorted(merch_ranked[8:])
    list_a_set = set(list_a_sorted)
    print(f"  VERIFIED 14B List A: {list_a_raw} (sorted={list_a_sorted}) | List B: {list_b_sorted}")

    # 14B Training groups: 8 rounds x 16 items -> split into 2 groups of 8 (A/B interleaved by ascending merchant ID!)
    groups_14b_train = []
    used_14b_train_reviews = set()
    merch_sent_counts = collections.Counter()

    for k in range(8):
        # Assign review to each merchant i=0..15
        round_by_merch = {}
        for i in range(16):
            sent_cls = (i + k) % 2
            idx = 8 * k + (i // 2)
            rid = yelp_neg_train[idx] if sent_cls == 0 else yelp_pos_train[idx]
            assert rid not in used_14b_train_reviews, f"Duplicate review in 14B train: {rid}"
            used_14b_train_reviews.add(rid)
            merch_sent_counts[(i, sent_cls)] += 1
            round_by_merch[i] = {
                **_meta_entry(rid, "train_14b"),
                "round_k": k,
                "merchant_id": i,
                "merchant_code": f"M{i:02d}",
                "label_listA": 1 if i in list_a_set else 0,
                "label_listB": 0 if i in list_a_set else 1,
            }
        # Interleave List A ascending and List B ascending -> 16 items -> cut into 2 groups of 8 (both 4:4!)
        interleaved = []
        for idx_pair in range(8):
            interleaved.append(round_by_merch[list_a_sorted[idx_pair]])
            interleaved.append(round_by_merch[list_b_sorted[idx_pair]])
        for half in (0, 1):
            grp_items = interleaved[half * 8 : (half + 1) * 8]
            assert sum(x["label_listA"] for x in grp_items) == 4
            assert sum(x["label_listB"] for x in grp_items) == 4
            groups_14b_train.append({
                "group_id": f"b14_r{k}_g{half}",
                "round_k": k,
                "items": grp_items,
            })

    assert len(used_14b_train_reviews) == 128
    for i in range(16):
        assert merch_sent_counts[(i, 0)] == 4 and merch_sent_counts[(i, 1)] == 4, f"Merchant {i} sentiment balance failed!"

    # 14B Test reviews: first 16 neg + first 16 pos from Yelp test = 32 reviews
    test_14b_reviews = [
        _meta_entry(rid, "test_14b", check_nd=True)
        for rid in (yelp_neg_test[:16] + yelp_pos_test[:16])
    ]
    assert len(test_14b_reviews) == 32

    splits_obj = {
        "study": "14_ple_existing_capability",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": ZIP_URL,
        "zip_sha256": EXPECTED_ZIP_SHA256,
        "domain_audit": domain_audit,
        "near_dup_counts_jaccard_08": nd_counts,
        "14A": {
            "shuffle_seed": 1402,
            "shuffle_agreement_count": shuf_agree_cnt,
            "shuffle_agreement_rate": shuf_agree_rate,
            "train_groups": groups_14a_train,
            "calib": calib_14a,
            "test": test_14a,
        },
        "14B": {
            "list_a_ranked_order": list_a_raw,
            "list_a_sorted": list_a_sorted,
            "list_b_sorted": list_b_sorted,
            "train_groups": groups_14b_train,
            "test_reviews": test_14b_reviews,
        },
    }

    out_path = DATA_DIR / "study14_splits.json"
    out_path.write_text(json.dumps(splits_obj, ensure_ascii=False, indent=2), encoding="utf8")
    out_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\nStudy 14 split manifest frozen (NO raw text saved): {out_path} (sha256={out_sha[:16]}...)")


if __name__ == "__main__":
    main()
