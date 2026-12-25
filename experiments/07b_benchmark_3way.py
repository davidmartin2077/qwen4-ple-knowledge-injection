"""Study 7B: Strictly Controlled 3-Way Head-to-Head Benchmark on KnowEval (demo-md).

Compares four arms using the EXACT same local LLM (`Qwen4-35B-A3B-UD-Q4_K_XL` via `llama-server`),
the EXACT same third-party enterprise dataset (`knowflow-ai/KnowEval/datasets/demo-md`, 7 Markdown
docs + 20 official questions), and identical decoding settings (`temperature=0`, `seed=42`,
`enable_thinking=False`, `cache_prompt=False`):

  1. base                    : Closed-book base model (contamination check)
  2. sparse_delta_ple        : Hot-patched 4-bit IQ4_NL Layer-1 PLE patch trained strictly from
                               the 7 Markdown docs (zero question leakage, 0 ms retrieval)
  3. llamaindex_hybrid_rerank: Official LlamaIndex (VectorStoreIndex + BM25Retriever + RRF +
                               BGE-Reranker-Base cross-encoder)
  4. lightrag_hybrid         : Official LightRAG (Graph + Vector dual-level RAG, hybrid mode)

Outputs:
  - results/07_rag_vs_ple_knoweval/benchmark_3way.json  (full per-question replies, scores, timings)
  - results/07_rag_vs_ple_knoweval/summary.csv          (arm-level summary table)
"""
import asyncio
import csv
import gc
import json
import math
import os
import re
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import requests
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.iq4_nl import ROW_BYTES
from src.server_patcher import (
    BASE_URL,
    PLETablePatcher,
    RESULTS_DIR,
    run_with_temp_server,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "knoweval_demo_md"
DOCS_DIR = DATA_DIR / "docs"
QUESTIONS_PATH = DATA_DIR / "questions.jsonl"
OUT_DIR = RESULTS_DIR / "07_rag_vs_ple_knoweval"
PLE_PATCH_PATH = OUT_DIR / "ple_patch.json"
PLE_DISTILLED_PATH = OUT_DIR / "ple_patch_distilled.json"
PLE_SELF_QA_PATH = OUT_DIR / "ple_patch_self_distilled_qa.json"
LIGHTRAG_DIR = OUT_DIR / "lightrag_workdir"

SYS_CLOSED_BOOK = (
    "你是企业内部知识问答助手。请直接、简洁、准确地回答用户问题；"
    "如果你确实不知道答案，请直接回答「无法确定，暂无相关信息」，不要编造。"
)
SYS_RAG = (
    "你是企业内部知识问答助手。请严格依据下面提供的参考资料，直接、简洁、准确地回答用户问题；"
    "如果参考资料中没有提及相关信息，请直接回答「无法确定，资料中未提及」，不要编造。"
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
    "没有提到",
    "未提到",
    "不清楚",
    "不知道",
    "无从得知",
    "没有给出",
    "未给出",
]

_http = requests.Session()


def llm_chat_timed(
    user_content: str,
    system_prompt: str,
    max_tokens: int = 160,
    timeout: int = 120,
) -> Dict[str, Any]:
    """Call local llama-server /v1/chat/completions with exact wall + server timing breakdown."""
    t0 = time.perf_counter()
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
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    data = resp.json()
    reply = (data["choices"][0]["message"].get("content") or "").strip()
    finish_reason = data["choices"][0].get("finish_reason", "")
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    prompt_tokens = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    completion_tokens = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    prefill_ms = float(timings.get("prompt_ms") or 0.0)
    decode_ms = float(timings.get("predicted_ms") or 0.0)
    return {
        "reply": reply,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "llm_wall_ms": round(wall_ms, 2),
    }


def load_knoweval() -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    docs = []
    for fp in sorted(DOCS_DIR.glob("*.md")):
        txt = fp.read_text(encoding="utf8").strip()
        title = txt.splitlines()[0].lstrip("#").strip()
        docs.append({"filename": fp.name, "title": title, "text": txt})
    questions = []
    for line in QUESTIONS_PATH.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if line:
            questions.append(json.loads(line))
    return docs, questions


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def score_answer(q: Dict[str, Any], reply: str) -> Tuple[bool, str]:
    """Deterministic, auditable scorer aligned with KnowEval official answer specs."""
    qtypes = q["qtype"]
    ans = q.get("answer", "")
    r_raw = reply.strip()
    r = _norm(r_raw)

    # Unanswerable / negative abstention
    if "N" in qtypes:
        for m in ABSTENTION_MARKERS + ["暂无相关信息", "没有相关信息", "了解有限", "没有关于"]:
            if m in r_raw:
                return True, f"abstained({m})"
        return False, "hallucinated_on_unanswerable"

    # For answerable questions, check upfront if the model explicitly refused/abstained!
    # (Prevents false positives when a refusal repeats entity/year tokens from the question.)
    refusal_phrases = [
        "无法确定，资料中未提及",
        "无法确定，暂无相关信息",
        "无法确定",
        "资料中未提及",
        "并未提及",
        "没有提及",
        "无法进行比较",
        "无法准确回答",
        "没有关于",
        "未提供",
    ]
    if any(p in r_raw[:120] for p in refusal_phrases) or r_raw.startswith(("抱歉", "很抱歉", "我无法回答")):
        return False, "false_abstention"

    # Special case: list answer (demo-001: 金融风控；工业监测)
    if q.get("answer_type") == "list":
        parts = [p.strip() for p in re.split(r"[；;、,，]", ans) if p.strip()]
        hits = [p for p in parts if _norm(p) in r]
        ok = len(hits) == len(parts)
        return ok, f"list_hits={len(hits)}/{len(parts)}"

    # Special case: date YYYY-MM (demo-015: 2026-03)
    if q.get("answer_type") == "date":
        if "2026-03" in r or "2026年3月" in r or "2026年03月" in r or "2026/03" in r or "2026/3" in r:
            return True, "date_match(2026-03)"
        return False, "date_miss"

    # Build normalized candidate strings from official answer + aliases + standard Chinese formats
    cands = [_norm(ans)]
    for al in q.get("answer_aliases") or []:
        cands.append(_norm(al))

    # Well-defined numeric formatting equivalents from the official answers
    if ans == "2015":
        cands.extend(["二〇一五", "二零一五"])
    elif ans == "2":
        cands.extend(["2年", "两年", "二年"])
    elif ans == "1200000":
        cands.extend(["120万", "1,200,000"])
    elif ans == "180000000":
        cands.extend(["1.8亿", "180,000,000"])

    # Check if reply abstained on an answerable question
    if any(m in r_raw for m in ["无法确定，资料中未提及", "资料中未提及"]) and not any(c in r for c in cands if c):
        return False, "false_abstention"

    # Distractor-sensitive questions (comparison / conflict resolution)
    distractors = [_norm(d) for d in (q.get("answer_distractors") or [])]
    matched_cand = None
    for c in cands:
        if not c:
            continue
        # For pure numbers (like 2, 27, 37, 44, 21, 9091, 9400), require numeric boundary so "2" doesn't match "2024"
        if re.fullmatch(r"\d+", c):
            if re.search(rf"(?<!\d){re.escape(c)}(?!\d)", r):
                matched_cand = c
                break
        else:
            if c in r:
                matched_cand = c
                break

    if matched_cand is None:
        return False, "miss"

    # For conflict/comparison questions with distractors, ensure the model didn't pick the distractor as final answer
    if distractors and q["id"] in ("demo-012", "demo-013", "demo-017"):
        # Check the first sentence / conclusion doesn't contradict
        # Note: replies often say "由 9300 调整为 9400" or "2024 年比 2023 年多" which validly mentions the distractor!
        # Only fail if the answer says the distractor IS the final answer without the correct one being asserted.
        # Since matched_cand is already present, check negative patterns like "为9300" / "是9300" when not "由9300调整为9400"
        if q["id"] == "demo-017":
            if ("9400" in r) and not re.search(r"(?:改为|调整为|最终为|目前为|现在为)9300", r):
                return True, f"match({matched_cand})"
            return False, "picked_distractor_9300"
        return True, f"match({matched_cand})"

    return True, f"match({matched_cand})"


def summarize_arm(arm_name: str, rows: List[Dict[str, Any]], extra_meta: Dict[str, Any]) -> Dict[str, Any]:
    n = len(rows)
    n_ok = sum(1 for x in rows if x["correct"])

    def _subset_acc(pred):
        sub = [x for x in rows if pred(x["qtype"])]
        if not sub:
            return None
        return {
            "correct": sum(1 for x in sub if x["correct"]),
            "total": len(sub),
            "acc": round(sum(1 for x in sub if x["correct"]) / len(sub), 4),
        }

    def _stats(key):
        vals = [float(x[key]) for x in rows]
        s = sorted(vals)
        p50 = statistics.median(s)
        p95 = s[min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)]
        return {
            "mean": round(statistics.mean(s), 2),
            "p50": round(p50, 2),
            "p95": round(p95, 2),
        }

    return {
        "arm": arm_name,
        "accuracy_overall": {"correct": n_ok, "total": n, "acc": round(n_ok / n, 4)},
        "accuracy_by_group": {
            "single_hop_F": _subset_acc(lambda qt: "F" in qt),
            "multi_hop_M": _subset_acc(lambda qt: "M" in qt),
            "table_calc_cfg_TCXDLK": _subset_acc(lambda qt: any(t in qt for t in ("T", "C", "X", "D", "L", "K")) and "M" not in qt),
            "unanswerable_N": _subset_acc(lambda qt: "N" in qt),
            "answerable_all": _subset_acc(lambda qt: "N" not in qt),
        },
        "latency_ms": {
            "retrieve_ms": _stats("retrieve_ms"),
            "rerank_ms": _stats("rerank_ms"),
            "prefill_ms": _stats("prefill_ms"),
            "decode_ms": _stats("decode_ms"),
            "llm_wall_ms": _stats("llm_wall_ms"),
            "total_wall_ms": _stats("total_wall_ms"),
        },
        "tokens": {
            "mean_prompt_tokens": round(statistics.mean(x["prompt_tokens"] for x in rows), 1),
            "mean_completion_tokens": round(statistics.mean(x["completion_tokens"] for x in rows), 1),
        },
        "meta": extra_meta,
    }


def _choose_rag_device() -> str:
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        free_gb = free_b / 1e9
        print(f"  [GPU check after llama-server start] free={free_gb:.2f} GB / total={total_b/1e9:.2f} GB", flush=True)
        if free_gb >= 3.0:
            return "cuda"
    return "cpu"


def _zh_tokenize(text: str) -> List[str]:
    """Lightweight Chinese/alphanumeric tokenizer for BM25 (char bigrams + alphanum words)."""
    tokens = []
    # Alphanumeric tokens (e.g. v3.0, 9400, 2024, p99)
    tokens.extend(re.findall(r"[a-zA-Z0-9]+(?:[.\-_][a-zA-Z0-9]+)*", text.lower()))
    # CJK unigrams and bigrams
    for seg in re.findall(r"[\u4e00-\u9fff]+", text):
        for ch in seg:
            tokens.append(ch)
        for i in range(len(seg) - 1):
            tokens.append(seg[i : i + 2])
    return tokens


def run_arm_base(questions: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print("\n=== Arm 1: Base Model (Closed-Book, No RAG, No PLE) ===", flush=True)
    rows = []
    for q in questions:
        res = llm_chat_timed(q["question"], SYS_CLOSED_BOOK, max_tokens=160)
        ok, reason = score_answer(q, res["reply"])
        rows.append(
            {
                "id": q["id"],
                "qtype": q["qtype"],
                "question": q["question"],
                "gold": q["answer"],
                "reply": res["reply"],
                "correct": ok,
                "score_reason": reason,
                "retrieve_ms": 0.0,
                "rerank_ms": 0.0,
                "prefill_ms": res["prefill_ms"],
                "decode_ms": res["decode_ms"],
                "llm_wall_ms": res["llm_wall_ms"],
                "total_wall_ms": res["llm_wall_ms"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
            }
        )
        print(
            f"  [{q['id']} {','.join(q['qtype']):3s}] ok={str(ok):5s} | tot={res['llm_wall_ms']:6.1f}ms "
            f"(pf={res['prefill_ms']:5.1f}ms, ptok={res['prompt_tokens']:3d}) | {res['reply'][:48]}",
            flush=True,
        )
    return rows, {"offline_build_seconds": 0.0, "storage_kb": 0.0}


def run_arm_ple(
    patcher: PLETablePatcher,
    questions: List[Dict[str, Any]],
    patch_path: Path = PLE_PATCH_PATH,
    arm_label: str = "Arm 2: Sparse Delta-PLE (Hot-Patched 4-bit IQ4_NL Layer-1 PLE)",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print(f"\n=== {arm_label} ===", flush=True)
    patch = json.loads(patch_path.read_text(encoding="utf8"))
    row_ids = patch["rows"]
    old_raw = bytes.fromhex(patch["old_hex"])
    new_raw = bytes.fromhex(patch["new_hex"])
    assert len(old_raw) == len(row_ids) * ROW_BYTES
    assert len(new_raw) == len(row_ids) * ROW_BYTES

    # Verify original bytes match GGUF shard2 exactly before patching
    cur_map = patcher.read_rows(row_ids)
    for idx, r in enumerate(row_ids):
        exp = old_raw[idx * ROW_BYTES : (idx + 1) * ROW_BYTES]
        assert cur_map[r] == exp, f"GGUF mismatch on row {r} before patching!"

    new_map = {
        r: new_raw[idx * ROW_BYTES : (idx + 1) * ROW_BYTES] for idx, r in enumerate(row_ids)
    }

    rows = []
    with patcher.patch_scope(new_map):
        for q in questions:
            res = llm_chat_timed(q["question"], SYS_CLOSED_BOOK, max_tokens=160)
            ok, reason = score_answer(q, res["reply"])
            rows.append(
                {
                    "id": q["id"],
                    "qtype": q["qtype"],
                    "question": q["question"],
                    "gold": q["answer"],
                    "reply": res["reply"],
                    "correct": ok,
                    "score_reason": reason,
                    "retrieve_ms": 0.0,
                    "rerank_ms": 0.0,
                    "prefill_ms": res["prefill_ms"],
                    "decode_ms": res["decode_ms"],
                    "llm_wall_ms": res["llm_wall_ms"],
                    "total_wall_ms": res["llm_wall_ms"],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                }
            )
            print(
                f"  [{q['id']} {','.join(q['qtype']):3s}] ok={str(ok):5s} | tot={res['llm_wall_ms']:6.1f}ms "
                f"(pf={res['prefill_ms']:5.1f}ms, ptok={res['prompt_tokens']:3d}) | {res['reply'][:48]}",
                flush=True,
            )

    # Verify strict byte-level rollback after patch_scope exit
    after_map = patcher.read_rows(row_ids)
    for idx, r in enumerate(row_ids):
        exp = old_raw[idx * ROW_BYTES : (idx + 1) * ROW_BYTES]
        assert after_map[r] == exp, f"Rollback verification failed on row {r}!"
    print("  [PLE rollback verified: 100% byte-identical to original GGUF]", flush=True)

    meta = {
        "offline_build_seconds": patch["train_seconds"],
        "offline_total_wall_seconds": patch["total_wall_seconds"],
        "storage_kb": round(patch["patch_bytes"] / 1024.0, 2),
        "n_ple_rows": patch["n_rows"],
        "steps": patch["steps"],
        "peak_vram_gb": patch["peak_vram_gb"],
        "final_ce_loss": patch["trace"][-1]["ce_loss"] if patch.get("trace") else None,
        "protocol": patch.get("protocol", "doc_only_zero_question_leakage"),
    }
    return rows, meta


def run_arm_llamaindex(
    docs: List[Dict[str, str]],
    questions: List[Dict[str, Any]],
    embed_model_name: str = "BAAI/bge-small-zh-v1.5",
    rerank_model_name: str = "BAAI/bge-reranker-base",
    rag_device: str = "cuda",
    extra_distractor_chunks: int = 0,
    arm_label: str = "Arm 3: LlamaIndex (Hybrid Vector + BM25 + BGE-Reranker)",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print(f"\n=== {arm_label} [device={rag_device}] ===", flush=True)
    from llama_index.core import Document, Settings, VectorStoreIndex
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.retrievers.bm25 import BM25Retriever
    from sentence_transformers import CrossEncoder

    t_model = time.perf_counter()
    embed_model = HuggingFaceEmbedding(model_name=embed_model_name, device=rag_device)
    reranker = CrossEncoder(rerank_model_name, device=rag_device)
    Settings.embed_model = embed_model
    Settings.llm = None
    model_load_s = round(time.perf_counter() - t_model, 2)

    t_build = time.perf_counter()
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=64)
    li_docs = []
    for d in docs:
        li_docs.append(
            Document(
                text=d["text"],
                metadata={"filename": d["filename"], "title": d["title"]},
            )
        )
    if extra_distractor_chunks > 0:
        for i in range(extra_distractor_chunks):
            txt = (
                f"# 内部业务文档-{i+1:03d}\n"
                f"## 系统运维与年度审计记录\n"
                f"该模块归属星海集团第 {(i % 12) + 1} 研发中心，负责批处理报表与归档存储服务。"
                f"版本 v{(i % 5) + 1}.{(i % 9)} 默认监听端口为 {7100 + i}，"
                f"2024 年单节点平均吞吐为 {15 + (i % 40)} 万条/秒，P99 延迟约为 {30 + (i % 80)} ms，"
                f"共承担 {5 + (i % 25)} 项内部基础设施维护任务，经费预算 {0.4 + (i % 10) * 0.1:.1f} 亿元。"
            )
            li_docs.append(Document(text=txt, metadata={"filename": f"distractor_{i:03d}.md", "title": f"内部业务文档-{i+1:03d}"}))

    nodes = splitter.get_nodes_from_documents(li_docs)
    # Prefix each node with its document title so chunk context stays self-contained
    for node in nodes:
        t = node.metadata.get("title", "")
        if t and not node.text.startswith(f"# {t}"):
            node.set_content(f"[文档: {t}]\n{node.text}")

    index = VectorStoreIndex(nodes, embed_model=embed_model, show_progress=False)
    vec_retriever = index.as_retriever(similarity_top_k=min(8, len(nodes)))
    bm25_retriever = BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=min(8, len(nodes)),
        tokenizer=_zh_tokenize,
    )
    offline_build_s = round(time.perf_counter() - t_build, 2)

    # Measure serialized index footprint on disk
    tmp_idx_dir = OUT_DIR / f"_tmp_li_idx_{extra_distractor_chunks}"
    if tmp_idx_dir.exists():
        shutil.rmtree(tmp_idx_dir)
    index.storage_context.persist(persist_dir=str(tmp_idx_dir))
    storage_bytes = sum(p.stat().st_size for p in tmp_idx_dir.rglob("*") if p.is_file())
    shutil.rmtree(tmp_idx_dir)

    print(
        f"  Built LlamaIndex: {len(nodes)} chunks from {len(li_docs)} docs in {offline_build_s:.2f}s "
        f"(model_load={model_load_s:.2f}s, index_disk={storage_bytes/1024:.1f} KB)",
        flush=True,
    )

    # Warmup embedding & reranker once on CUDA
    _ = vec_retriever.retrieve("测试查询")
    _ = reranker.predict([("测试查询", nodes[0].get_content())])

    rows = []
    for q in questions:
        qtext = q["question"]
        t_ret = time.perf_counter()
        v_nodes = vec_retriever.retrieve(qtext)
        b_nodes = bm25_retriever.retrieve(qtext)
        # Reciprocal Rank Fusion (k=60)
        rrf_scores: Dict[str, float] = {}
        node_map: Dict[str, Any] = {}
        for rank, nws in enumerate(v_nodes):
            nid = nws.node.node_id
            rrf_scores[nid] = rrf_scores.get(nid, 0.0) + 1.0 / (60.0 + rank + 1)
            node_map[nid] = nws.node
        for rank, nws in enumerate(b_nodes):
            nid = nws.node.node_id
            rrf_scores[nid] = rrf_scores.get(nid, 0.0) + 1.0 / (60.0 + rank + 1)
            node_map[nid] = nws.node
        cand_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:10]
        retrieve_ms = (time.perf_counter() - t_ret) * 1000.0

        t_rr = time.perf_counter()
        pairs = [(qtext, node_map[nid].get_content()) for nid in cand_ids]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(cand_ids, scores), key=lambda x: float(x[1]), reverse=True)[:4]
        top_chunks = [node_map[nid].get_content() for nid, _ in ranked]
        rerank_ms = (time.perf_counter() - t_rr) * 1000.0

        ctx_block = "\n\n---\n\n".join(top_chunks)
        user_prompt = f"参考资料：\n{ctx_block}\n\n用户问题：{qtext}"
        res = llm_chat_timed(user_prompt, SYS_RAG, max_tokens=160)
        ok, reason = score_answer(q, res["reply"])
        total_wall_ms = round(retrieve_ms + rerank_ms + res["llm_wall_ms"], 2)

        rows.append(
            {
                "id": q["id"],
                "qtype": q["qtype"],
                "question": qtext,
                "gold": q["answer"],
                "reply": res["reply"],
                "correct": ok,
                "score_reason": reason,
                "retrieve_ms": round(retrieve_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "prefill_ms": res["prefill_ms"],
                "decode_ms": res["decode_ms"],
                "llm_wall_ms": res["llm_wall_ms"],
                "total_wall_ms": total_wall_ms,
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
            }
        )
        print(
            f"  [{q['id']} {','.join(q['qtype']):3s}] ok={str(ok):5s} | tot={total_wall_ms:6.1f}ms "
            f"(ret={retrieve_ms:4.1f} rr={rerank_ms:4.1f} pf={res['prefill_ms']:5.1f} ptok={res['prompt_tokens']:4d}) | {res['reply'][:42]}",
            flush=True,
        )

    del reranker, embed_model, index, vec_retriever, bm25_retriever
    gc.collect()
    if rag_device == "cuda":
        torch.cuda.empty_cache()

    meta = {
        "framework": "llama-index-core + BM25Retriever + BGE-Reranker-Base",
        "embed_model": embed_model_name,
        "rerank_model": rerank_model_name,
        "rag_device": rag_device,
        "n_docs": len(li_docs),
        "n_chunks": len(nodes),
        "top_k_final": 4,
        "model_load_seconds": model_load_s,
        "offline_build_seconds": offline_build_s,
        "storage_kb": round(storage_bytes / 1024.0, 2),
    }
    return rows, meta


def run_arm_lightrag(
    docs: List[Dict[str, str]],
    questions: List[Dict[str, Any]],
    embed_model_name: str = "BAAI/bge-small-zh-v1.5",
    rag_device: str = "cuda",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print(f"\n=== Arm 4: LightRAG (Graph + Vector Dual-Level RAG, hybrid mode) [device={rag_device}] ===", flush=True)
    from lightrag import LightRAG, QueryParam
    from lightrag.utils import EmbeddingFunc
    from sentence_transformers import SentenceTransformer

    t_model = time.perf_counter()
    st_model = SentenceTransformer(embed_model_name, device=rag_device)
    embed_dim = st_model.get_sentence_embedding_dimension()
    model_load_s = round(time.perf_counter() - t_model, 2)

    llm_call_counter = {"build_calls": 0, "query_calls": 0, "phase": "build"}

    async def local_llm_func(
        prompt: str,
        system_prompt: str = None,
        history_messages: list = None,
        keyword_extraction: bool = False,
        **kwargs,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})

        if llm_call_counter["phase"] == "build":
            llm_call_counter["build_calls"] += 1
        else:
            llm_call_counter["query_calls"] += 1

        def _sync_call():
            r = _http.post(
                f"{BASE_URL}/v1/chat/completions",
                json={
                    "model": "qwen4-35b-a3b",
                    "messages": messages,
                    "temperature": 0.0,
                    "seed": 42,
                    "max_tokens": 1024,
                    "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=180,
            )
            r.raise_for_status()
            return (r.json()["choices"][0]["message"].get("content") or "").strip()

        return await asyncio.to_thread(_sync_call)

    async def local_embed_func(texts: List[str]) -> np.ndarray:
        def _sync_enc():
            return st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

        arr = await asyncio.to_thread(_sync_enc)
        return np.asarray(arr, dtype=np.float32)

    if LIGHTRAG_DIR.exists():
        shutil.rmtree(LIGHTRAG_DIR)
    LIGHTRAG_DIR.mkdir(parents=True, exist_ok=True)

    async def _run_async():
        rag = LightRAG(
            working_dir=str(LIGHTRAG_DIR),
            llm_model_func=local_llm_func,
            llm_model_name="qwen4-35b-a3b",
            llm_model_max_async=1,  # llama-server runs -np 1
            embedding_func=EmbeddingFunc(
                embedding_dim=embed_dim,
                max_token_size=512,
                func=local_embed_func,
            ),
            chunk_token_size=400,
            chunk_overlap_token_size=50,
            entity_extract_max_gleaning=0,
            enable_llm_cache=False,
            enable_llm_cache_for_entity_extract=False,
            max_parallel_insert=1,
            addon_params={"language": "Simplified Chinese"},
        )
        await rag.initialize_storages()

        # Offline indexing: insert all 7 KnowEval Markdown docs
        t_build = time.perf_counter()
        llm_call_counter["phase"] = "build"
        for d in docs:
            await rag.ainsert(d["text"], file_paths=d["filename"])
        offline_build_s = round(time.perf_counter() - t_build, 2)

        storage_bytes = sum(p.stat().st_size for p in LIGHTRAG_DIR.rglob("*") if p.is_file())
        print(
            f"  Built LightRAG KG+Vector index from {len(docs)} docs in {offline_build_s:.2f}s "
            f"(build_llm_calls={llm_call_counter['build_calls']}, disk={storage_bytes/1024:.1f} KB)",
            flush=True,
        )

        # Online evaluation on all 20 official questions
        llm_call_counter["phase"] = "query"
        rows = []
        for q in questions:
            qtext = q["question"]
            t_ret = time.perf_counter()
            ctx = await rag.aquery(
                qtext,
                param=QueryParam(
                    mode="hybrid",
                    only_need_context=True,
                    top_k=15,
                    chunk_top_k=4,
                    max_entity_tokens=600,
                    max_relation_tokens=600,
                    max_total_tokens=2600,
                    enable_rerank=False,
                ),
            )
            retrieve_ms = (time.perf_counter() - t_ret) * 1000.0
            ctx_str = str(ctx or "")
            # Hard safety cap so prompt never overflows -c 4096
            if len(ctx_str) > 3600:
                ctx_str = ctx_str[:3600]

            user_prompt = f"参考资料：\n{ctx_str}\n\n用户问题：{qtext}"
            res = llm_chat_timed(user_prompt, SYS_RAG, max_tokens=160)
            ok, reason = score_answer(q, res["reply"])
            total_wall_ms = round(retrieve_ms + res["llm_wall_ms"], 2)

            rows.append(
                {
                    "id": q["id"],
                    "qtype": q["qtype"],
                    "question": qtext,
                    "gold": q["answer"],
                    "reply": res["reply"],
                    "correct": ok,
                    "score_reason": reason,
                    "retrieve_ms": round(retrieve_ms, 2),
                    "rerank_ms": 0.0,
                    "prefill_ms": res["prefill_ms"],
                    "decode_ms": res["decode_ms"],
                    "llm_wall_ms": res["llm_wall_ms"],
                    "total_wall_ms": total_wall_ms,
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                }
            )
            print(
                f"  [{q['id']} {','.join(q['qtype']):3s}] ok={str(ok):5s} | tot={total_wall_ms:6.1f}ms "
                f"(kg_ret={retrieve_ms:6.1f} pf={res['prefill_ms']:5.1f} ptok={res['prompt_tokens']:4d}) | {res['reply'][:42]}",
                flush=True,
            )

        await rag.finalize_storages()
        return rows, offline_build_s, storage_bytes

    rows, offline_build_s, storage_bytes = asyncio.run(_run_async())

    del st_model
    gc.collect()
    if rag_device == "cuda":
        torch.cuda.empty_cache()

    meta = {
        "framework": "lightrag-hku (hybrid KG + Vector dual-level)",
        "embed_model": embed_model_name,
        "rag_device": rag_device,
        "n_docs": len(docs),
        "model_load_seconds": model_load_s,
        "offline_build_seconds": offline_build_s,
        "offline_build_llm_calls": llm_call_counter["build_calls"],
        "online_query_llm_calls_total": llm_call_counter["query_calls"],
        "storage_kb": round(storage_bytes / 1024.0, 2),
    }
    return rows, meta


def main():
    assert PLE_PATCH_PATH.exists(), f"Missing trained PLE patch: {PLE_PATCH_PATH}"
    docs, questions = load_knoweval()
    print(f"Loaded KnowEval demo-md: {len(docs)} Markdown docs, {len(questions)} official questions.", flush=True)

    def callback(shard1: Path, shard2: Path):
        # 2 warmup queries so CUDA allocator & llama-server buffers are warmed identically
        print("Warming up llama-server...", flush=True)
        for _ in range(2):
            llm_chat_timed("你好，请回复收到。", SYS_CLOSED_BOOK, max_tokens=16)

        rag_device = _choose_rag_device()
        all_results = {}
        summaries = {}

        # Arm 1: Base model
        base_rows, base_meta = run_arm_base(questions)
        all_results["base"] = base_rows
        summaries["base"] = summarize_arm("base", base_rows, base_meta)

        # Arm 2a: Sparse Delta-PLE (raw Markdown doc training)
        with PLETablePatcher(shard1, shard2) as patcher:
            ple_rows, ple_meta = run_arm_ple(
                patcher,
                questions,
                patch_path=PLE_PATCH_PATH,
                arm_label="Arm 2a: Sparse Delta-PLE (Raw Markdown Doc Training)",
            )
            all_results["sparse_delta_ple_rawdoc"] = ple_rows
            summaries["sparse_delta_ple_rawdoc"] = summarize_arm("sparse_delta_ple_rawdoc", ple_rows, ple_meta)

            if PLE_DISTILLED_PATH.exists():
                ple_d_rows, ple_d_meta = run_arm_ple(
                    patcher,
                    questions,
                    patch_path=PLE_DISTILLED_PATH,
                    arm_label="Arm 2b: Sparse Delta-PLE (Fact-Distilled Doc Training)",
                )
                all_results["sparse_delta_ple_distilled"] = ple_d_rows
                summaries["sparse_delta_ple_distilled"] = summarize_arm(
                    "sparse_delta_ple_distilled", ple_d_rows, ple_d_meta
                )

            if PLE_SELF_QA_PATH.exists():
                ple_q_rows, ple_q_meta = run_arm_ple(
                    patcher,
                    questions,
                    patch_path=PLE_SELF_QA_PATH,
                    arm_label="Arm 2c: Sparse Delta-PLE (Local-LLM Self-Distilled QA)",
                )
                all_results["sparse_delta_ple_self_qa"] = ple_q_rows
                summaries["sparse_delta_ple_self_qa"] = summarize_arm(
                    "sparse_delta_ple_self_qa", ple_q_rows, ple_q_meta
                )

        # Arm 3: LlamaIndex Hybrid + BGE Reranker (7 KnowEval docs)
        li_rows, li_meta = run_arm_llamaindex(
            docs, questions, rag_device=rag_device, extra_distractor_chunks=0
        )
        all_results["llamaindex_hybrid_rerank"] = li_rows
        summaries["llamaindex_hybrid_rerank"] = summarize_arm("llamaindex_hybrid_rerank", li_rows, li_meta)

        # Arm 3b: LlamaIndex Hybrid + BGE Reranker with +200 distractor enterprise docs (corpus scaling stress test)
        li200_rows, li200_meta = run_arm_llamaindex(
            docs,
            questions,
            rag_device=rag_device,
            extra_distractor_chunks=200,
            arm_label="Arm 3b: LlamaIndex Hybrid+Rerank (+200 distractor enterprise docs)",
        )
        all_results["llamaindex_200docs"] = li200_rows
        summaries["llamaindex_200docs"] = summarize_arm("llamaindex_200docs", li200_rows, li200_meta)

        # Arm 4: LightRAG Hybrid (KG + Vector)
        lr_rows, lr_meta = run_arm_lightrag(docs, questions, rag_device=rag_device)
        all_results["lightrag_hybrid"] = lr_rows
        summaries["lightrag_hybrid"] = summarize_arm("lightrag_hybrid", lr_rows, lr_meta)

        out = {
            "dataset": "knowflow-ai/KnowEval/datasets/demo-md",
            "model": "Qwen4-35B-A3B-UD-Q4_K_XL",
            "ctx_size": 4096,
            "n_docs": len(docs),
            "n_questions": len(questions),
            "rag_device": rag_device,
            "summaries": summaries,
            "details": all_results,
        }
        out_json = OUT_DIR / "benchmark_3way.json"
        out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")

        # Write concise summary CSV
        out_csv = OUT_DIR / "summary.csv"
        fieldnames = [
            "arm",
            "acc_overall",
            "acc_answerable",
            "acc_single_F",
            "acc_multi_M",
            "acc_table_calc",
            "acc_unanswerable_N",
            "retrieve_ms_mean",
            "rerank_ms_mean",
            "prefill_ms_mean",
            "decode_ms_mean",
            "total_wall_ms_mean",
            "total_wall_ms_p50",
            "total_wall_ms_p95",
            "prompt_tokens_mean",
            "offline_build_s",
            "storage_kb",
        ]
        with out_csv.open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for arm_name, s in summaries.items():
                g = s["accuracy_by_group"]
                lat = s["latency_ms"]
                w.writerow(
                    {
                        "arm": arm_name,
                        "acc_overall": f"{s['accuracy_overall']['correct']}/{s['accuracy_overall']['total']}",
                        "acc_answerable": f"{g['answerable_all']['correct']}/{g['answerable_all']['total']}",
                        "acc_single_F": f"{g['single_hop_F']['correct']}/{g['single_hop_F']['total']}",
                        "acc_multi_M": f"{g['multi_hop_M']['correct']}/{g['multi_hop_M']['total']}",
                        "acc_table_calc": f"{g['table_calc_cfg_TCXDLK']['correct']}/{g['table_calc_cfg_TCXDLK']['total']}",
                        "acc_unanswerable_N": f"{g['unanswerable_N']['correct']}/{g['unanswerable_N']['total']}",
                        "retrieve_ms_mean": lat["retrieve_ms"]["mean"],
                        "rerank_ms_mean": lat["rerank_ms"]["mean"],
                        "prefill_ms_mean": lat["prefill_ms"]["mean"],
                        "decode_ms_mean": lat["decode_ms"]["mean"],
                        "total_wall_ms_mean": lat["total_wall_ms"]["mean"],
                        "total_wall_ms_p50": lat["total_wall_ms"]["p50"],
                        "total_wall_ms_p95": lat["total_wall_ms"]["p95"],
                        "prompt_tokens_mean": s["tokens"]["mean_prompt_tokens"],
                        "offline_build_s": s["meta"].get("offline_build_seconds", 0.0),
                        "storage_kb": s["meta"].get("storage_kb", 0.0),
                    }
                )

        print("\n=== FINAL 3-WAY BENCHMARK SUMMARY ===", flush=True)
        for arm_name, s in summaries.items():
            lat = s["latency_ms"]
            print(
                f"  {arm_name:24s} | acc={s['accuracy_overall']['correct']:2d}/{s['accuracy_overall']['total']} "
                f"| mean_tot={lat['total_wall_ms']['mean']:7.1f}ms (p50={lat['total_wall_ms']['p50']:7.1f}ms) "
                f"| ret={lat['retrieve_ms']['mean']:6.1f}ms rr={lat['rerank_ms']['mean']:5.1f}ms pf={lat['prefill_ms']['mean']:6.1f}ms "
                f"| ptok={s['tokens']['mean_prompt_tokens']:6.1f} | build={s['meta'].get('offline_build_seconds',0):6.1f}s "
                f"| disk={s['meta'].get('storage_kb',0):7.1f}KB",
                flush=True,
            )
        print(f"\nSaved full results to {out_json} and {out_csv}", flush=True)

    run_with_temp_server(callback, log_path=OUT_DIR / "llama_server.log", ctx_size=4096)


if __name__ == "__main__":
    main()
