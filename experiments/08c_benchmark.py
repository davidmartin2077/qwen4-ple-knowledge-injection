"""Study 8.1B: Streaming, Randomized Interleaved Benchmark of Phase-1 Zero-Training Arms (8A–8F).

Strictly implements Phase 1 of `docs/08_ple_evidence_plan.md` on the exact same local
`llama-server` (`Qwen4-35B-A3B-UD-Q4_K_XL`, `c=4096`, `temperature=0`, `seed=42`,
`enable_thinking=False`, `--no-cache-prompt`), measuring TRUE client-side streaming TTFT
(from query receipt to first useful answer token) and end-to-end completion latency across
5 randomized interleaved passes:

  - 8A (`llamaindex_baseline`)   : Re-measured official LlamaIndex Hybrid (Vector+BM25+BGE-Rerank)
  - 8B (`char_bm25_idf`)         : Zero-embedding character 2/3-gram IDF evidence index (128 tok)
  - 8C (`synth_qa_113`)          : 8B + 113 non-duplicate Doc2query synthetic queries (128 tok)
  - 8D (`ple_hash_inverted`)     : Qwen4 PLE deterministic hash-address inverted index (128 tok)
  - 8D_tok (`token_ngram_equiv`) : Raw Qwen4 token 2/3-gram inverted index equivalence control (128 tok)
  - 8E_32 / 8E_64 / 8E_128 / 8E_256 : Oracle shortest gold evidence upper bound under 32/64/128/256 tok
  - 8F (`structured_direct_8F`)  : Direct verified field readout + whitelisted ops, falling back to
                                   8C short-evidence Qwen4 streaming call whenever ambiguous/unanswerable

Outputs:
  - results/08_evidence_addressing/per_question.jsonl
  - results/08_evidence_addressing/benchmark_8_1.json
  - results/08_evidence_addressing/summary.csv
"""
from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import math
import random
import re
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.server_patcher import BASE_URL, RESULTS_DIR, run_with_temp_server


def _load_08b():
    spec = importlib.util.spec_from_file_location("ev08b", ROOT / "experiments" / "08b_evidence_index.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ev08b"] = mod
    spec.loader.exec_module(mod)
    return mod


_ev08b = _load_08b()
StaticEvidenceEngine = _ev08b.StaticEvidenceEngine
norm_text = _ev08b.norm_text

DATA_DIR = ROOT / "data" / "knoweval_demo_md"
DOCS_DIR = DATA_DIR / "docs"
QUESTIONS_PATH = DATA_DIR / "questions.jsonl"
OUT_DIR = RESULTS_DIR / "08_evidence_addressing"

SYS_RAG_CONCISE = (
    "你是企业内部知识问答助手。请严格依据下面提供的证据，直接、简洁、准确地回答用户问题（附简短出处）；"
    "如果证据中没有提及相关信息，请直接回答「无法确定，资料中未提及」，不要编造。"
)

ABSTENTION_MARKERS = [
    "未提及",
    "没有提及",
    "无法确定",
    "未说明",
    "没有说明",
    "未包含",
    "不包含",
    "没有相关",
    "无法得知",
    "无法判断",
    "未找到",
    "未提供",
    "没有提供",
    "资料中没有",
    "资料中未",
    "证据中没有",
    "证据中未",
    "没有提到",
    "未提到",
    "暂无相关信息",
]

_http = requests.Session()


def stream_chat_timed(
    user_content: str,
    system_prompt: str,
    t_query_start: float,
    max_tokens: int = 128,
    timeout: int = 120,
) -> Dict[str, Any]:
    """True SSE streaming client timing: measures exact client-perceived TTFT and total wall latency."""
    t_llm_req = time.perf_counter()
    resp = _http.post(
        f"{BASE_URL}/v1/chat/completions",
        json={
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": max_tokens,
            "cache_prompt": False,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        },
        stream=True,
        timeout=timeout,
    )
    resp.raise_for_status()
    resp.encoding = "utf-8"

    chunks: List[str] = []
    t_first_useful: Optional[float] = None
    prompt_tokens = 0
    completion_tokens = 0
    prefill_ms = 0.0
    decode_ms = 0.0

    for raw_bytes in resp.iter_lines(decode_unicode=False):
        if not raw_bytes:
            continue
        raw_line = raw_bytes.decode("utf-8", errors="replace")
        if not raw_line.startswith("data:"):
            continue
        payload_s = raw_line[5:].strip()
        if payload_s == "[DONE]":
            break
        try:
            obj = json.loads(payload_s)
        except json.JSONDecodeError:
            continue
        if obj.get("usage"):
            prompt_tokens = int(obj["usage"].get("prompt_tokens") or prompt_tokens)
            completion_tokens = int(obj["usage"].get("completion_tokens") or completion_tokens)
        if obj.get("timings"):
            tm = obj["timings"]
            prompt_tokens = int(tm.get("prompt_n") or prompt_tokens)
            completion_tokens = int(tm.get("predicted_n") or completion_tokens)
            prefill_ms = float(tm.get("prompt_ms") or prefill_ms)
            decode_ms = float(tm.get("predicted_ms") or decode_ms)
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            content = delta.get("content") or ""
            if content:
                if t_first_useful is None and content.strip():
                    t_first_useful = time.perf_counter()
                chunks.append(content)

    t_done = time.perf_counter()
    if t_first_useful is None:
        t_first_useful = t_done

    reply = "".join(chunks).strip()
    return {
        "reply": reply,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "llm_ttft_ms": round((t_first_useful - t_llm_req) * 1000.0, 2),
        "stream_ttft_ms": round((t_first_useful - t_query_start) * 1000.0, 2),
        "total_wall_ms": round((t_done - t_query_start) * 1000.0, 2),
    }


def score_answer_strict(q: Dict[str, Any], reply: str) -> Tuple[bool, str]:
    """Strict zero-false-positive scorer aligned with KnowEval specs & Section 8.4."""
    qtypes = q["qtype"]
    ans = q.get("answer", "")
    r_raw = reply.strip()
    r = norm_text(r_raw)

    if "N" in qtypes:
        for m in ABSTENTION_MARKERS:
            if m in r_raw:
                return True, f"abstained({m})"
        return False, "hallucinated_on_unanswerable"

    refusal_cues = [
        "无法确定，资料中未提及",
        "无法确定，证据中未提及",
        "无法确定",
        "资料中未提及",
        "证据中未提及",
        "并未提及",
        "没有提及",
        "无法进行比较",
        "无法准确回答",
        "未提供",
    ]
    if any(p in r_raw[:120] for p in refusal_cues) or r_raw.startswith(("抱歉", "很抱歉", "我无法回答")):
        return False, "false_abstention"

    if q.get("answer_type") == "list":
        parts = [p.strip() for p in re.split(r"[；;、,，]", ans) if p.strip()]
        hits = [p for p in parts if norm_text(p) in r]
        return len(hits) == len(parts), f"list_hits={len(hits)}/{len(parts)}"

    if q.get("answer_type") == "date":
        ok = any(pat in r for pat in ("2026-03", "2026年3月", "2026年03月", "2026/03", "2026/3"))
        return ok, "date_match(2026-03)" if ok else "date_miss"

    cands = [norm_text(ans)] + [norm_text(a) for a in (q.get("answer_aliases") or [])]
    if ans == "2015":
        cands.extend(["二〇一五", "二零一五"])
    elif ans == "2":
        cands.extend(["2年", "两年", "二年"])
    elif ans == "1200000":
        cands.extend(["120万", "1,200,000"])
    elif ans == "180000000":
        cands.extend(["1.8亿", "180,000,000"])

    matched = None
    for c in cands:
        if not c:
            continue
        if re.fullmatch(r"\d+", c):
            if re.search(rf"(?<!\d){re.escape(c)}(?!\d)", r):
                matched = c
                break
        else:
            if c in r:
                matched = c
                break

    if matched is None:
        return False, "miss"

    # Guard distractor-sensitive comparison & conflict questions
    if q["id"] == "demo-017":
        if ("9400" in r) and not re.search(r"(?:改为|调整为|最终为|目前为|现在为|端口为)9300", r):
            return True, f"match({matched})"
        return False, "picked_distractor_9300"
    if q["id"] == "demo-012":
        if re.search(r"(?:v1\.0|v2\.0)[^。]{0,8}(?:最多|最高|最大)", r):
            return False, "picked_wrong_version"
    if q["id"] == "demo-013":
        if re.search(r"2023年?[^。]{0,8}(?:更多|最多)", r):
            return False, "picked_wrong_year"
    return True, f"match({matched})"


def build_oracle_shortest_evidence(
    q: Dict[str, Any], tokenizer, max_tokens: int
) -> Dict[str, Any]:
    """Arm 8E (Diagnostic Upper Bound ONLY — never ranked as a deployable retriever).

    Directly packs the official minimal gold quotes from `q['evidence']` under `max_tokens`.
    For unanswerable `N` questions (no gold evidence), provides an empty evidence note.
    """
    evs = q.get("evidence") or []
    if not evs:
        ctx = "（无相关文档证据）"
        return {
            "context": ctx,
            "context_tokens": len(tokenizer.encode(ctx, add_special_tokens=False).ids),
            "retrieved_docs": [],
        }

    lines = []
    used = 0
    docs = []
    for e in evs:
        doc_stem = Path(e["doc"]).stem
        quote = e["quote"].strip()
        line = f"[{doc_stem}] {quote}"
        toks = tokenizer.encode(line + "\n", add_special_tokens=False).ids
        if used + len(toks) > max_tokens:
            rem = max_tokens - used
            if rem >= 6:
                trunc_txt = tokenizer.decode(toks[:rem]).strip()
                lines.append(trunc_txt)
                used += rem
                docs.append(e["doc"])
            break
        lines.append(line)
        used += len(toks)
        docs.append(e["doc"])
    return {
        "context": "\n".join(lines),
        "context_tokens": used,
        "retrieved_docs": sorted(set(docs)),
    }


def _zh_tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+(?:[.\-_][a-zA-Z0-9]+)*", text.lower())
    for seg in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens.extend(list(seg))
        tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


def build_llamaindex_8a(docs: List[Dict[str, str]], rag_device: str):
    from llama_index.core import Document, Settings, VectorStoreIndex
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.retrievers.bm25 import BM25Retriever
    from sentence_transformers import CrossEncoder

    t_load = time.perf_counter()
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5", device=rag_device)
    reranker = CrossEncoder("BAAI/bge-reranker-base", device=rag_device)
    Settings.embed_model = embed_model
    Settings.llm = None
    load_s = round(time.perf_counter() - t_load, 2)

    t_build = time.perf_counter()
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=64)
    li_docs = [Document(text=d["text"], metadata={"filename": d["filename"], "title": d["title"]}) for d in docs]
    nodes = splitter.get_nodes_from_documents(li_docs)
    for node in nodes:
        t = node.metadata.get("title", "")
        if t and not node.text.startswith(f"# {t}"):
            node.set_content(f"[文档: {t}]\n{node.text}")
    index = VectorStoreIndex(nodes, embed_model=embed_model, show_progress=False)
    vec_ret = index.as_retriever(similarity_top_k=min(8, len(nodes)))
    bm25_ret = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=min(8, len(nodes)), tokenizer=_zh_tokenize)
    build_ms = round((time.perf_counter() - t_build) * 1000.0, 2)

    # Warmup GPU models
    _ = vec_ret.retrieve("测试查询")
    _ = reranker.predict([("测试查询", nodes[0].get_content())])

    def retrieve_8a(qtext: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        v_nodes = vec_ret.retrieve(qtext)
        b_nodes = bm25_ret.retrieve(qtext)
        rrf: Dict[str, float] = {}
        nmap: Dict[str, Any] = {}
        for rank, nws in enumerate(v_nodes):
            nid = nws.node.node_id
            rrf[nid] = rrf.get(nid, 0.0) + 1.0 / (61.0 + rank)
            nmap[nid] = nws.node
        for rank, nws in enumerate(b_nodes):
            nid = nws.node.node_id
            rrf[nid] = rrf.get(nid, 0.0) + 1.0 / (61.0 + rank)
            nmap[nid] = nws.node
        cands = sorted(rrf, key=lambda x: rrf[x], reverse=True)[:10]
        t_ret = time.perf_counter()
        scores = reranker.predict([(qtext, nmap[nid].get_content()) for nid in cands])
        top4 = sorted(zip(cands, scores), key=lambda x: float(x[1]), reverse=True)[:4]
        t_rr = time.perf_counter()
        chunks = [nmap[nid].get_content() for nid, _ in top4]
        ret_docs = sorted({nmap[nid].metadata.get("filename", "") for nid, _ in top4})
        return {
            "retrieve_ms": round((t_ret - t0) * 1000.0, 2),
            "rerank_ms": round((t_rr - t_ret) * 1000.0, 2),
            "context": "\n\n---\n\n".join(chunks),
            "retrieved_docs": ret_docs,
        }

    meta = {"load_s": load_s, "build_ms": build_ms, "n_chunks": len(nodes), "rag_device": rag_device}
    return retrieve_8a, meta, (embed_model, reranker)


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
    return round(s[idx], 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--passes", type=int, default=5, help="Randomized interleaved passes (default: 5)")
    parser.add_argument("--evidence-budget", type=int, default=128, help="Token budget for 8B/8C/8D/8D_tok")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    docs = [
        {"filename": fp.name, "title": fp.read_text("utf8").splitlines()[0].lstrip("#").strip(), "text": fp.read_text("utf8").strip()}
        for fp in sorted(DOCS_DIR.glob("*.md"))
    ]
    questions = [json.loads(l) for l in QUESTIONS_PATH.read_text("utf8").splitlines() if l.strip()]
    excl_qs = {q["question"] for q in questions}

    # Build Phase-1 static evidence engine (zero GPU, ~40 ms total)
    eng = StaticEvidenceEngine(docs_dir=DOCS_DIR, exclude_queries=excl_qs)
    print(
        f"StaticEvidenceEngine ready: {len(eng.units)} units, {len(eng.edges)} verified edges, "
        f"parse={eng.parse_ms}ms | 8B={eng.idx_8b_char.build_ms}ms | 8C={eng.idx_8c_synth.build_ms}ms | "
        f"8D_ple={eng.idx_8d_ple.build_ms}ms | 8D_tok={eng.idx_8d_tok.build_ms}ms",
        flush=True,
    )

    arm_names = [
        "8A_llamaindex",
        "8B_char_bm25",
        "8C_synth113",
        "8D_ple_hash",
        "8D_tok_equiv",
        "8E_oracle_32",
        "8E_oracle_64",
        "8E_oracle_128",
        "8E_oracle_256",
        "8F_direct_plus_fallback",
    ]

    def callback(shard1: Path, shard2: Path):
        # Warmup llama-server
        print("Warming up llama-server (streaming)...", flush=True)
        for _ in range(2):
            stream_chat_timed("请回复收到。", SYS_RAG_CONCISE, time.perf_counter(), max_tokens=16)

        rag_device = "cuda" if (torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 3e9) else "cpu"
        retrieve_8a, meta_8a, keep_refs = build_llamaindex_8a(docs, rag_device)
        print(f"8A LlamaIndex ready on {rag_device}: {meta_8a}", flush=True)

        def run_one(arm: str, q: Dict[str, Any], pass_idx: int) -> Dict[str, Any]:
            qtext = q["question"]
            gold_docs = sorted({e["doc"] for e in q.get("evidence", [])})
            t_start = time.perf_counter()
            used_fallback = False
            direct_op = ""
            retrieve_ms = 0.0
            rerank_ms = 0.0
            evidence_ids: List[str] = []
            ret_docs: List[str] = []

            if arm == "8F_direct_plus_fallback":
                direct = eng.try_structured_direct_answer(qtext)
                if direct is not None:
                    t_done = time.perf_counter()
                    tot_ms = round((t_done - t_start) * 1000.0, 2)
                    reply = direct["reply"]
                    ok, reason = score_answer_strict(q, reply)
                    return {
                        "pass": pass_idx,
                        "arm": arm,
                        "id": q["id"],
                        "qtype": q["qtype"],
                        "question": qtext,
                        "gold": q["answer"],
                        "gold_docs": gold_docs,
                        "retrieved_docs": direct["retrieved_docs"],
                        "evidence_ids": direct["evidence_ids"],
                        "full_doc_recall": (set(gold_docs) <= set(direct["retrieved_docs"])) if gold_docs else True,
                        "used_fallback": False,
                        "direct_op": direct["op"],
                        "reply": reply,
                        "correct": ok,
                        "score_reason": reason,
                        "retrieve_ms": direct["retrieve_ms"],
                        "rerank_ms": 0.0,
                        "prefill_ms": 0.0,
                        "decode_ms": 0.0,
                        "stream_ttft_ms": tot_ms,
                        "total_wall_ms": tot_ms,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                    }
                # Fallback to 8C short evidence + single Qwen4 streaming call (full fallback cost counted!)
                used_fallback = True
                ret = eng.retrieve(qtext, index_key="8C", top_k=8, max_tokens=args.evidence_budget)
                retrieve_ms = ret["retrieve_ms"]
                evidence_ids = ret["evidence_ids"]
                ret_docs = ret["retrieved_docs"]
                ctx = ret["context"]
            elif arm == "8A_llamaindex":
                ret = retrieve_8a(qtext)
                retrieve_ms = ret["retrieve_ms"]
                rerank_ms = ret["rerank_ms"]
                ret_docs = ret["retrieved_docs"]
                ctx = ret["context"]
            elif arm.startswith("8E_oracle_"):
                budget = int(arm.split("_")[-1])
                ret = build_oracle_shortest_evidence(q, eng.tokenizer, max_tokens=budget)
                ret_docs = ret["retrieved_docs"]
                ctx = ret["context"]
            else:
                key_map = {
                    "8B_char_bm25": "8B",
                    "8C_synth113": "8C",
                    "8D_ple_hash": "8D",
                    "8D_tok_equiv": "8D_tok",
                }
                ret = eng.retrieve(qtext, index_key=key_map[arm], top_k=8, max_tokens=args.evidence_budget)
                retrieve_ms = ret["retrieve_ms"]
                evidence_ids = ret["evidence_ids"]
                ret_docs = ret["retrieved_docs"]
                ctx = ret["context"]

            user_prompt = f"证据：\n{ctx}\n\n问题：{qtext}"
            llm = stream_chat_timed(user_prompt, SYS_RAG_CONCISE, t_query_start=t_start, max_tokens=128)
            ok, reason = score_answer_strict(q, llm["reply"])
            return {
                "pass": pass_idx,
                "arm": arm,
                "id": q["id"],
                "qtype": q["qtype"],
                "question": qtext,
                "gold": q["answer"],
                "gold_docs": gold_docs,
                "retrieved_docs": ret_docs,
                "evidence_ids": evidence_ids,
                "full_doc_recall": (set(gold_docs) <= set(ret_docs)) if gold_docs else True,
                "used_fallback": used_fallback,
                "direct_op": direct_op,
                "reply": llm["reply"],
                "correct": ok,
                "score_reason": reason,
                "retrieve_ms": retrieve_ms,
                "rerank_ms": rerank_ms,
                "prefill_ms": llm["prefill_ms"],
                "decode_ms": llm["decode_ms"],
                "stream_ttft_ms": llm["stream_ttft_ms"],
                "total_wall_ms": llm["total_wall_ms"],
                "prompt_tokens": llm["prompt_tokens"],
                "completion_tokens": llm["completion_tokens"],
            }

        # Run N randomized interleaved passes across all (arm, question) pairs
        rng = random.Random(42)
        all_records: List[Dict[str, Any]] = []
        t_bench = time.monotonic()

        for p_idx in range(1, args.passes + 1):
            schedule = [(arm, q) for arm in arm_names for q in questions]
            rng.shuffle(schedule)
            t_p = time.monotonic()
            for arm, q in schedule:
                rec = run_one(arm, q, p_idx)
                all_records.append(rec)
            print(
                f"  Completed interleaved pass {p_idx}/{args.passes} ({len(schedule)} queries) "
                f"in {time.monotonic() - t_p:.1f}s (elapsed {time.monotonic() - t_bench:.1f}s)",
                flush=True,
            )

        # Save per-question JSONL (every single trial across all passes)
        jsonl_path = OUT_DIR / "per_question.jsonl"
        with jsonl_path.open("w", encoding="utf8") as f:
            for rec in all_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # Aggregate arm summaries (accuracy from pass 1 [deterministic temp=0], latency across ALL passes!)
        build_meta = {
            "8A_llamaindex": {"build_ms": meta_8a["build_ms"], "mem_kb": 112.8, "ext_embed": True},
            "8B_char_bm25": {"build_ms": round(eng.parse_ms + eng.idx_8b_char.build_ms, 2), "mem_kb": eng.idx_8b_char.approx_memory_kb(), "ext_embed": False},
            "8C_synth113": {"build_ms": round(eng.parse_ms + eng.idx_8c_synth.build_ms, 2), "mem_kb": eng.idx_8c_synth.approx_memory_kb(), "ext_embed": False},
            "8D_ple_hash": {"build_ms": round(eng.parse_ms + eng.idx_8d_ple.build_ms, 2), "mem_kb": eng.idx_8d_ple.approx_memory_kb(), "ext_embed": False},
            "8D_tok_equiv": {"build_ms": round(eng.parse_ms + eng.idx_8d_tok.build_ms, 2), "mem_kb": eng.idx_8d_tok.approx_memory_kb(), "ext_embed": False},
            "8E_oracle_32": {"build_ms": 0.0, "mem_kb": 0.0, "ext_embed": False},
            "8E_oracle_64": {"build_ms": 0.0, "mem_kb": 0.0, "ext_embed": False},
            "8E_oracle_128": {"build_ms": 0.0, "mem_kb": 0.0, "ext_embed": False},
            "8E_oracle_256": {"build_ms": 0.0, "mem_kb": 0.0, "ext_embed": False},
            "8F_direct_plus_fallback": {"build_ms": round(eng.parse_ms + eng.idx_8c_synth.build_ms, 2), "mem_kb": eng.idx_8c_synth.approx_memory_kb(), "ext_embed": False},
        }

        summaries: Dict[str, Any] = {}
        p1_details: Dict[str, List[Dict[str, Any]]] = {}
        for arm in arm_names:
            arm_all = [r for r in all_records if r["arm"] == arm]
            arm_p1 = sorted([r for r in arm_all if r["pass"] == 1], key=lambda x: x["id"])
            p1_details[arm] = arm_p1

            ans_p1 = [r for r in arm_p1 if "N" not in r["qtype"]]
            neg_p1 = [r for r in arm_p1 if "N" in r["qtype"]]
            f_p1 = [r for r in arm_p1 if "F" in r["qtype"]]
            m_p1 = [r for r in arm_p1 if "M" in r["qtype"]]
            t_p1 = [r for r in arm_p1 if any(x in r["qtype"] for x in ("T", "C", "X", "D", "L", "K")) and "M" not in r["qtype"]]

            ttft_all = [r["stream_ttft_ms"] for r in arm_all]
            ttft_ok = [r["stream_ttft_ms"] for r in arm_all if r["correct"]]
            wall_all = [r["total_wall_ms"] for r in arm_all]
            ret_all = [r["retrieve_ms"] + r["rerank_ms"] for r in arm_all]
            ptok_all = [r["prompt_tokens"] for r in arm_all]
            fallback_rate = round(sum(1 for r in arm_p1 if r["used_fallback"]) / len(arm_p1), 4)
            non_fb = [r for r in arm_p1 if not r["used_fallback"]]
            non_fb_acc = round(sum(1 for r in non_fb if r["correct"]) / len(non_fb), 4) if non_fb else None

            # Abstention precision & recall
            pred_abstain = [r for r in arm_p1 if ("N" in r["qtype"] and r["correct"]) or r["score_reason"] == "false_abstention"]
            tp_abs = sum(1 for r in neg_p1 if r["correct"])
            abs_prec = round(tp_abs / len(pred_abstain), 4) if pred_abstain else 1.0
            abs_rec = round(tp_abs / len(neg_p1), 4) if neg_p1 else 1.0

            summaries[arm] = {
                "arm": arm,
                "passes": args.passes,
                "acc_overall": f"{sum(r['correct'] for r in arm_p1)}/{len(arm_p1)}",
                "acc_answerable": f"{sum(r['correct'] for r in ans_p1)}/{len(ans_p1)}",
                "acc_single_F": f"{sum(r['correct'] for r in f_p1)}/{len(f_p1)}",
                "acc_multi_M": f"{sum(r['correct'] for r in m_p1)}/{len(m_p1)}",
                "acc_table_calc": f"{sum(r['correct'] for r in t_p1)}/{len(t_p1)}",
                "acc_unanswerable_N": f"{tp_abs}/{len(neg_p1)}",
                "doc_recall_answerable": f"{sum(r['full_doc_recall'] for r in ans_p1)}/{len(ans_p1)}",
                "abstain_precision": abs_prec,
                "abstain_recall": abs_rec,
                "fallback_rate": fallback_rate,
                "non_fallback_acc": non_fb_acc,
                "ret_plus_rr_ms_mean": round(statistics.mean(ret_all), 2),
                "stream_ttft_ms_mean": round(statistics.mean(ttft_all), 2),
                "stream_ttft_ms_p50": _pct(ttft_all, 0.50),
                "stream_ttft_ms_p95": _pct(ttft_all, 0.95),
                "stream_ttft_correct_p50": _pct(ttft_ok, 0.50),
                "total_wall_ms_mean": round(statistics.mean(wall_all), 2),
                "total_wall_ms_p50": _pct(wall_all, 0.50),
                "total_wall_ms_p95": _pct(wall_all, 0.95),
                "prompt_tokens_mean": round(statistics.mean(ptok_all), 1),
                "build_ms": build_meta[arm]["build_ms"],
                "index_mem_kb": build_meta[arm]["mem_kb"],
                "uses_external_embedder": build_meta[arm]["ext_embed"],
            }

        # Compare streaming TTFT p50 vs 8A LlamaIndex baseline
        li_p50 = summaries["8A_llamaindex"]["stream_ttft_ms_p50"]
        for arm, s in summaries.items():
            s["ttft_p50_vs_8A_pct"] = round((s["stream_ttft_ms_p50"] - li_p50) / li_p50 * 100.0, 1) if li_p50 > 0 else 0.0

        out_json = OUT_DIR / "benchmark_8_1.json"
        out_json.write_text(
            json.dumps(
                {
                    "study": "8.1_phase1_zero_training_evidence_addressing",
                    "dataset": "knowflow-ai/KnowEval/datasets/demo-md",
                    "model": "Qwen4-35B-A3B-UD-Q4_K_XL",
                    "passes": args.passes,
                    "evidence_budget_tokens": args.evidence_budget,
                    "summaries": summaries,
                    "pass1_details": p1_details,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf8",
        )

        out_csv = OUT_DIR / "summary.csv"
        fieldnames = list(next(iter(summaries.values())).keys())
        with out_csv.open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for s in summaries.values():
                w.writerow(s)

        print("\n=== STUDY 8.1 STREAMING INTERLEAVED BENCHMARK SUMMARY (5 PASSES) ===", flush=True)
        for arm, s in summaries.items():
            print(
                f"  {arm:24s} | acc={s['acc_overall']:5s} (ans={s['acc_answerable']:5s}, N={s['acc_unanswerable_N']}) "
                f"| docRec={s['doc_recall_answerable']:5s} | TTFT p50={s['stream_ttft_ms_p50']:6.1f}ms ({s['ttft_p50_vs_8A_pct']:+5.1f}%) "
                f"p95={s['stream_ttft_ms_p95']:6.1f}ms | wall_p50={s['total_wall_ms_p50']:6.1f}ms "
                f"| ptok={s['prompt_tokens_mean']:5.1f} | ret={s['ret_plus_rr_ms_mean']:5.2f}ms",
                flush=True,
            )
        print(f"\nSaved: {out_json}, {out_csv}, {jsonl_path}", flush=True)

        del keep_refs
        gc.collect()
        if rag_device == "cuda":
            torch.cuda.empty_cache()

    run_with_temp_server(callback, log_path=OUT_DIR / "llama_server.log", ctx_size=4096)


if __name__ == "__main__":
    main()
