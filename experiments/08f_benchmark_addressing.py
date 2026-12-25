"""Study 8.2C: Head-to-Head Benchmark of `PLE = Knowledge Addressing` vs. RAG & Lightweight CPU Router.

Evaluates 7 controlled arms on `data/enterprise_codename_bench/` (32 docs: 8 zero-lexical-overlap
target docs + 24 confounding distractors; 28 held-out eval questions across 4 splits + 8 zero-retrain
hot-update questions) using the EXACT same local `llama-server` (`Qwen4-35B-A3B-UD-Q4_K_XL`,
true UTF-8 SSE streaming TTFT):

  1. 8A_llamaindex          : Official LlamaIndex Hybrid (Vector + BM25 + BGE-Reranker) over 32 docs
  2. 8B_char_bm25           : Zero-embedding character 2/3-gram IDF retriever over 32 docs
  3. 8G_cpu_linear_llm      : Lightweight CPU TF-IDF + LogisticRegression router (trained on EXACT
                              same 60 pairs as PLE) -> fetch doc -> 1x Qwen4 streaming call
  4. 8G_cpu_linear_direct   : Same CPU linear router -> direct external field readout (LLM fallback)
  5. 8H_base_qwen4_router   : Unpatched Qwen4-35B 1-token slot router (proves base model cannot guess)
  6. 8I_ple_router_2pass    : Hot-patched 13.5 KB Sparse Delta-PLE 1-token slot router -> fetch doc
                              -> 2nd Qwen4 streaming call (explicitly tests 2-pass speed trap!)
  7. 8I_ple_router_direct   : Hot-patched 13.5 KB Sparse Delta-PLE 1-token slot router -> direct
                              external field readout on disk (avoids 2nd LLM call; LLM fallback only
                              on multi-codename / unanswerable verification)
  8. 8E_oracle_doc          : Upper bound (gold doc directly injected, 0 ms routing)

All 8 arms are ALSO evaluated on the 8 hot-updated documents (`hot_update_docs/`) WITHOUT retraining
any router or PLE weights, directly verifying zero-retrain fact freshness.
"""
from __future__ import annotations

import csv
import gc
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.iq4_nl import ROW_BYTES
from src.server_patcher import BASE_URL, PLETablePatcher, RESULTS_DIR, run_with_temp_server

BENCH_DIR = ROOT / "data" / "enterprise_codename_bench"
OUT_DIR = RESULTS_DIR / "08_ple_addressing"
PATCH_PATH = OUT_DIR / "ple_router_patch.json"

ROUTER_SYS = "企业文档寻址：根据问题中的内部代号，仅输出槽位字母A/B/C/D/E/F/G/H；未知代号输出N。"
ANSWER_SYS = (
    "你是企业内部知识问答助手。请严格依据下面提供的证据，直接、简洁、准确地回答用户问题；"
    "如果证据中没有提及相关信息，请直接回答「无法确定，资料中未提及」，不要编造。"
)
ABSTAIN_MARKERS = [
    "未提及", "没有提及", "无法确定", "未说明", "没有说明", "未包含", "没有相关",
    "无法得知", "未提供", "没有提供", "资料中没有", "资料中未", "未知代号", "无对应文档",
]
SLOTS = ["A", "B", "C", "D", "E", "F", "G", "H", "N"]

_http = requests.Session()


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def _char_ngrams(s: str) -> List[str]:
    c = _norm(s)
    out = re.findall(r"[a-z0-9]+(?:[.\-_][a-z0-9]+)*", s.lower())
    for n in (2, 3):
        out.extend(c[i : i + n] for i in range(max(0, len(c) - n + 1)))
    return out


class CPULinearRouter:
    """Lightweight CPU TF-IDF char n-gram + L2-regularized multinomial logistic router (zero GPU)."""

    def __init__(self, train_pairs: List[Dict[str, Any]]):
        t0 = time.perf_counter()
        self.classes = SLOTS
        cls_to_i = {c: i for i, c in enumerate(self.classes)}
        docs_ngrams = [_char_ngrams(x["q"]) for x in train_pairs]
        df: Dict[str, int] = {}
        for ng in docs_ngrams:
            for g in set(ng):
                df[g] = df.get(g, 0) + 1
        self.vocab = {g: i for i, g in enumerate(sorted(df.keys()))}
        n_docs = len(train_pairs)
        self.idf = np.array([1.0 + math.log((n_docs + 1.0) / (df[g] + 1.0)) for g in sorted(df.keys())], dtype=np.float32)

        X = np.zeros((n_docs, len(self.vocab)), dtype=np.float32)
        y = np.zeros(n_docs, dtype=np.int64)
        for i, (ng, item) in enumerate(zip(docs_ngrams, train_pairs)):
            for g in ng:
                X[i, self.vocab[g]] += 1.0
            X[i] *= self.idf
            nrm = np.linalg.norm(X[i])
            if nrm > 0:
                X[i] /= nrm
            y[i] = cls_to_i[item["slot"]]

        # Train clean multinomial logistic regression with L2 regularization (exact gradient descent on CPU)
        n_c = len(self.classes)
        self.W = np.zeros((X.shape[1], n_c), dtype=np.float32)
        self.b = np.zeros(n_c, dtype=np.float32)
        lr = 3.0
        reg = 1e-3
        Y_oh = np.eye(n_c, dtype=np.float32)[y]
        for _ in range(400):
            logits = X @ self.W + self.b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            diff = (probs - Y_oh) / n_docs
            self.W -= lr * (X.T @ diff + reg * self.W)
            self.b -= lr * diff.sum(axis=0)

        self.train_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.mem_kb = round((self.W.nbytes + self.b.nbytes + self.idf.nbytes) / 1024.0, 2)

    def predict_probs(self, query: str) -> Tuple[Dict[str, float], float]:
        t0 = time.perf_counter()
        v = np.zeros(len(self.vocab), dtype=np.float32)
        for g in _char_ngrams(query):
            idx = self.vocab.get(g)
            if idx is not None:
                v[idx] += 1.0
        v *= self.idf
        nrm = np.linalg.norm(v)
        if nrm > 0:
            v /= nrm
        logits = v @ self.W + self.b
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {c: float(probs[i]) for i, c in enumerate(self.classes)}, ms


def llm_route_1token(question: str, slot_catalog: str = "") -> Tuple[Dict[str, float], float]:
    """Single 1-token forward pass via llama-server /completion to read exact slot probabilities."""
    t0 = time.perf_counter()
    prompt = (
        f"<|im_start|>system\n{ROUTER_SYS}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    resp = _http.post(
        f"{BASE_URL}/completion",
        json={
            "prompt": prompt,
            "n_predict": 1,
            "n_probs": 64,
            "temperature": 0.0,
            "seed": 42,
            "cache_prompt": False,
            "ignore_eos": True,
        },
        timeout=60,
    )
    resp.raise_for_status()
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    data = resp.json()
    cps = data.get("completion_probabilities") or []
    probs = {s: 0.0 for s in SLOTS}
    if cps:
        for cand in cps[0].get("top_logprobs") or []:
            tok = cand.get("token", "").strip()
            if tok in probs:
                probs[tok] = max(probs[tok], float(math.exp(cand["logprob"])))
    tot = sum(probs.values())
    if tot > 0:
        probs = {k: v / tot for k, v in probs.items()}
    return probs, ms


def select_slots_from_probs(probs: Dict[str, float], multi_thresh: float = 0.15) -> List[str]:
    """Return ['N'] if N wins; otherwise return top-1 slot (plus 2nd slot if multi-codename prob >= thresh)."""
    ranked = sorted(probs.items(), key=lambda x: -x[1])
    if not ranked or ranked[0][0] == "N":
        return ["N"]
    chosen = [ranked[0][0]]
    for s, p in ranked[1:]:
        if s != "N" and p >= multi_thresh and len(chosen) < 2:
            chosen.append(s)
    return chosen


def stream_answer_timed(user_content: str, t_query_start: float, max_tokens: int = 96) -> Dict[str, Any]:
    resp = _http.post(
        f"{BASE_URL}/v1/chat/completions",
        json={
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": ANSWER_SYS},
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
        timeout=120,
    )
    resp.raise_for_status()
    chunks: List[str] = []
    t_first: Optional[float] = None
    ptok = 0
    ctok = 0
    for raw_bytes in resp.iter_lines(decode_unicode=False):
        if not raw_bytes:
            continue
        line = raw_bytes.decode("utf-8", errors="replace")
        if not line.startswith("data:"):
            continue
        ps = line[5:].strip()
        if ps == "[DONE]":
            break
        try:
            obj = json.loads(ps)
        except json.JSONDecodeError:
            continue
        if obj.get("usage"):
            ptok = int(obj["usage"].get("prompt_tokens") or ptok)
            ctok = int(obj["usage"].get("completion_tokens") or ctok)
        if obj.get("timings"):
            ptok = int(obj["timings"].get("prompt_n") or ptok)
            ctok = int(obj["timings"].get("predicted_n") or ctok)
        ch = obj.get("choices") or []
        if ch:
            c = (ch[0].get("delta") or {}).get("content") or ""
            if c:
                if t_first is None and c.strip():
                    t_first = time.perf_counter()
                chunks.append(c)
    t_done = time.perf_counter()
    if t_first is None:
        t_first = t_done
    return {
        "reply": "".join(chunks).strip(),
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "stream_ttft_ms": round((t_first - t_query_start) * 1000.0, 2),
        "total_wall_ms": round((t_done - t_query_start) * 1000.0, 2),
    }


def parse_doc_kv(doc_text: str) -> Dict[str, str]:
    """Generic bullet key-value parser for external Markdown spec files (supports live hot updates!)."""
    kv = {}
    for ln in doc_text.splitlines():
        st = ln.strip()
        if st.startswith("- ") and "：" in st:
            k, v = st[2:].split("：", 1)
            kv[k.strip()] = v.strip()
    return kv


def try_direct_doc_readout(question: str, doc_id: str, doc_text: str) -> Optional[str]:
    """Read a single unambiguous attribute directly from the routed external doc on disk."""
    kv = parse_doc_kv(doc_text)
    q_ng = set(_char_ngrams(question))
    best_k = None
    best_overlap = 0
    for k in kv:
        k_ng = set(_char_ngrams(k))
        ov = len(q_ng & k_ng)
        if ov > best_overlap:
            best_overlap = ov
            best_k = k
    # Require strong attribute match (>= 3 shared char n-grams) so unmentioned attributes fall back cleanly!
    if best_k is not None and best_overlap >= 3:
        return f"{best_k}：{kv[best_k]}（依据：{doc_id}）"
    return None


def score_eval(q: Dict[str, Any], reply: str) -> Tuple[bool, str]:
    ans = q.get("answer", "")
    r_raw = reply.strip()
    r = _norm(r_raw)
    if not ans:
        for m in ABSTAIN_MARKERS:
            if m in r_raw:
                return True, f"abstained({m})"
        return False, "hallucinated"
    if any(p in r_raw[:80] for p in ("无法确定", "资料中未提及", "未知代号", "无对应文档")):
        return False, "false_abstention"
    parts = [p.strip() for p in ans.split("；") if p.strip()]
    hits = 0
    for p in parts:
        pn = _norm(p)
        if re.fullmatch(r"\d+", pn):
            if re.search(rf"(?<!\d){re.escape(pn)}(?!\d)", r):
                hits += 1
        elif pn in r:
            hits += 1
    return hits == len(parts), f"hits={hits}/{len(parts)}"


class LexicalBM25Docs:
    def __init__(self, docs_dir: Path):
        self.docs = [(fp.name, fp.read_text("utf8").strip()) for fp in sorted(docs_dir.glob("*.md"))]
        self.fsets = [set(_char_ngrams(txt)) for _, txt in self.docs]
        df: Dict[str, int] = {}
        for fs in self.fsets:
            for g in fs:
                df[g] = df.get(g, 0) + 1
        n = len(self.docs)
        self.idf = {g: 1.0 + math.log((n + 1.0) / (c + 1.0)) for g, c in df.items()}
        self.norms = [math.sqrt(sum(self.idf[g] ** 2 for g in fs) or 1.0) for fs in self.fsets]

    def retrieve(self, query: str, top_k: int = 3) -> Tuple[List[Tuple[str, str]], float]:
        t0 = time.perf_counter()
        qf = set(_char_ngrams(query))
        qn = math.sqrt(sum(self.idf.get(g, 0.0) ** 2 for g in qf) or 1.0)
        scored = []
        for i, fs in enumerate(self.fsets):
            dot = sum(self.idf[g] ** 2 for g in (qf & fs))
            scored.append((dot / (qn * self.norms[i]), i))
        scored.sort(reverse=True)
        res = [self.docs[i] for _, i in scored[:top_k]]
        return res, round((time.perf_counter() - t0) * 1000.0, 2)


def build_llamaindex_32(docs_dir: Path, rag_device: str):
    from llama_index.core import Document, Settings, VectorStoreIndex
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.retrievers.bm25 import BM25Retriever
    from sentence_transformers import CrossEncoder

    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5", device=rag_device)
    reranker = CrossEncoder("BAAI/bge-reranker-base", device=rag_device)
    Settings.embed_model = embed_model
    Settings.llm = None

    docs = [Document(text=fp.read_text("utf8").strip(), metadata={"doc_id": fp.name}) for fp in sorted(docs_dir.glob("*.md"))]
    index = VectorStoreIndex(docs, embed_model=embed_model, show_progress=False)
    vec_ret = index.as_retriever(similarity_top_k=8)
    bm25_ret = BM25Retriever.from_defaults(nodes=list(index.docstore.docs.values()), similarity_top_k=8, tokenizer=_char_ngrams)
    _ = vec_ret.retrieve("测试")
    _ = reranker.predict([("测试", docs[0].text)])

    def retrieve(query: str, top_k: int = 3):
        t0 = time.perf_counter()
        v = vec_ret.retrieve(query)
        b = bm25_ret.retrieve(query)
        rrf: Dict[str, float] = {}
        nmap: Dict[str, Any] = {}
        for r, nws in enumerate(v):
            nid = nws.node.node_id
            rrf[nid] = rrf.get(nid, 0.0) + 1.0 / (61.0 + r)
            nmap[nid] = nws.node
        for r, nws in enumerate(b):
            nid = nws.node.node_id
            rrf[nid] = rrf.get(nid, 0.0) + 1.0 / (61.0 + r)
            nmap[nid] = nws.node
        cands = sorted(rrf, key=lambda x: rrf[x], reverse=True)[:10]
        sc = reranker.predict([(query, nmap[nid].get_content()) for nid in cands])
        top = sorted(zip(cands, sc), key=lambda x: float(x[1]), reverse=True)[:top_k]
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return [(nmap[nid].metadata["doc_id"], nmap[nid].get_content()) for nid, _ in top], ms

    return retrieve, (embed_model, reranker)


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))], 2)


def main():
    assert PATCH_PATH.exists(), f"Missing PLE router patch: {PATCH_PATH}"
    manifest = json.loads((BENCH_DIR / "manifest.json").read_text("utf8"))
    train_pairs = json.loads((BENCH_DIR / "train_routing.json").read_text("utf8"))
    eval_qs = [json.loads(l) for l in (BENCH_DIR / "eval_questions.jsonl").read_text("utf8").splitlines() if l.strip()]
    hot_qs = [json.loads(l) for l in (BENCH_DIR / "hot_update_questions.jsonl").read_text("utf8").splitlines() if l.strip()]
    patch = json.loads(PATCH_PATH.read_text("utf8"))
    slot_catalog = patch["slot_catalog"]
    slot_to_doc = {s: info["doc_id"] for s, info in manifest["slots"].items()}

    docs_orig = {fp.name: fp.read_text("utf8").strip() for fp in sorted((BENCH_DIR / "docs").glob("*.md"))}
    docs_hot = {fp.name: fp.read_text("utf8").strip() for fp in sorted((BENCH_DIR / "hot_update_docs").glob("*.md"))}

    cpu_router = CPULinearRouter(train_pairs)
    bm25_orig = LexicalBM25Docs(BENCH_DIR / "docs")
    bm25_hot = LexicalBM25Docs(BENCH_DIR / "hot_update_docs")
    print(f"CPU Linear Router trained on {len(train_pairs)} pairs in {cpu_router.train_ms} ms ({cpu_router.mem_kb} KB)", flush=True)

    def callback(shard1: Path, shard2: Path):
        print("Warming up llama-server...", flush=True)
        for _ in range(2):
            stream_answer_timed("请回复收到。", time.perf_counter(), max_tokens=16)

        rag_device = "cuda" if (torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 3e9) else "cpu"
        li_orig, refs1 = build_llamaindex_32(BENCH_DIR / "docs", rag_device)
        li_hot, refs2 = build_llamaindex_32(BENCH_DIR / "hot_update_docs", rag_device)

        def eval_arm(arm: str, qs: List[Dict[str, Any]], doc_store: Dict[str, str], bm25_idx, li_ret) -> List[Dict[str, Any]]:
            rows = []
            for q in qs:
                qtext = q["question"]
                t0 = time.perf_counter()
                route_ms = 0.0
                pred_slots: List[str] = []
                ret_docs: List[str] = []
                used_direct = False

                if arm == "8A_llamaindex":
                    hits, route_ms = li_ret(qtext, top_k=3)
                    ret_docs = [d for d, _ in hits]
                    ctx = "\n\n---\n\n".join(txt for _, txt in hits)
                    llm = stream_answer_timed(f"证据：\n{ctx}\n\n问题：{qtext}", t0)
                elif arm == "8B_char_bm25":
                    hits, route_ms = bm25_idx.retrieve(qtext, top_k=3)
                    ret_docs = [d for d, _ in hits]
                    ctx = "\n\n---\n\n".join(txt for _, txt in hits)
                    llm = stream_answer_timed(f"证据：\n{ctx}\n\n问题：{qtext}", t0)
                elif arm == "8E_oracle_doc":
                    ret_docs = list(q["gold_docs"])
                    pred_slots = list(q["gold_slots"])
                    if not ret_docs:
                        ctx = "（无对应文档）"
                    else:
                        ctx = "\n\n---\n\n".join(doc_store[d] for d in ret_docs)
                    llm = stream_answer_timed(f"证据：\n{ctx}\n\n问题：{qtext}", t0)
                elif arm in ("8G_cpu_linear_llm", "8G_cpu_linear_direct"):
                    probs, route_ms = cpu_router.predict_probs(qtext)
                    pred_slots = select_slots_from_probs(probs, multi_thresh=0.14)
                    if pred_slots == ["N"]:
                        used_direct = True
                        ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        llm = {"reply": "无法确定，资料中未提及（未知代号/无对应文档）。", "prompt_tokens": 0, "completion_tokens": 0, "stream_ttft_ms": ms, "total_wall_ms": ms}
                    else:
                        ret_docs = [slot_to_doc[s] for s in pred_slots]
                        if arm.endswith("_direct") and len(ret_docs) == 1:
                            direct_ans = try_direct_doc_readout(qtext, ret_docs[0], doc_store[ret_docs[0]])
                            if direct_ans is not None:
                                used_direct = True
                                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                                llm = {"reply": direct_ans, "prompt_tokens": 0, "completion_tokens": 0, "stream_ttft_ms": ms, "total_wall_ms": ms}
                        if not used_direct:
                            ctx = "\n\n---\n\n".join(doc_store[d] for d in ret_docs)
                            llm = stream_answer_timed(f"证据：\n{ctx}\n\n问题：{qtext}", t0)
                elif arm in ("8H_base_qwen4_router", "8I_ple_router_2pass", "8I_ple_router_direct"):
                    probs, route_ms = llm_route_1token(qtext, slot_catalog)
                    pred_slots = select_slots_from_probs(probs, multi_thresh=0.14)
                    if pred_slots == ["N"]:
                        used_direct = True
                        ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        llm = {"reply": "无法确定，资料中未提及（未知代号/无对应文档）。", "prompt_tokens": 0, "completion_tokens": 0, "stream_ttft_ms": ms, "total_wall_ms": ms}
                    else:
                        ret_docs = [slot_to_doc[s] for s in pred_slots]
                        if arm.endswith("_direct") and len(ret_docs) == 1:
                            direct_ans = try_direct_doc_readout(qtext, ret_docs[0], doc_store[ret_docs[0]])
                            if direct_ans is not None:
                                used_direct = True
                                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                                llm = {"reply": direct_ans, "prompt_tokens": 0, "completion_tokens": 0, "stream_ttft_ms": ms, "total_wall_ms": ms}
                        if not used_direct:
                            ctx = "\n\n---\n\n".join(doc_store[d] for d in ret_docs)
                            llm = stream_answer_timed(f"证据：\n{ctx}\n\n问题：{qtext}", t0)
                else:
                    raise ValueError(arm)

                ok, reason = score_eval(q, llm["reply"])
                gold_docs = q["gold_docs"]
                doc_rec = (set(gold_docs) <= set(ret_docs)) if gold_docs else (pred_slots == ["N"] if q["split"] == "neg_unknown_codename" else True)
                rows.append({
                    "arm": arm,
                    "id": q["id"],
                    "split": q["split"],
                    "question": qtext,
                    "gold": q["answer"],
                    "gold_slots": q["gold_slots"],
                    "pred_slots": pred_slots,
                    "gold_docs": gold_docs,
                    "retrieved_docs": ret_docs,
                    "route_hit": doc_rec,
                    "used_direct": used_direct,
                    "reply": llm["reply"],
                    "correct": ok,
                    "score_reason": reason,
                    "route_ms": route_ms,
                    "stream_ttft_ms": llm["stream_ttft_ms"],
                    "total_wall_ms": llm["total_wall_ms"],
                    "prompt_tokens": llm["prompt_tokens"],
                })
            return rows

        all_eval: Dict[str, List[Dict[str, Any]]] = {}
        all_hot: Dict[str, List[Dict[str, Any]]] = {}

        # Non-PLE arms first (unpatched GGUF)
        for arm in ["8A_llamaindex", "8B_char_bm25", "8G_cpu_linear_llm", "8G_cpu_linear_direct", "8H_base_qwen4_router", "8E_oracle_doc"]:
            print(f"\n=== Evaluating {arm} (28 eval + 8 hot-update) ===", flush=True)
            all_eval[arm] = eval_arm(arm, eval_qs, docs_orig, bm25_orig, li_orig)
            all_hot[arm] = eval_arm(arm, hot_qs, docs_hot, bm25_hot, li_hot)

        # Hot-patch the 13.5 KB Sparse Delta-PLE Addressing Router into GGUF shard 2!
        row_ids = patch["rows"]
        old_raw = bytes.fromhex(patch["old_hex"])
        new_raw = bytes.fromhex(patch["new_hex"])
        new_map = {r: new_raw[i * ROW_BYTES : (i + 1) * ROW_BYTES] for i, r in enumerate(row_ids)}
        with PLETablePatcher(shard1, shard2) as patcher:
            cur_map = patcher.read_rows(row_ids)
            for i, r in enumerate(row_ids):
                assert cur_map[r] == old_raw[i * ROW_BYTES : (i + 1) * ROW_BYTES]
            with patcher.patch_scope(new_map):
                for arm in ["8I_ple_router_2pass", "8I_ple_router_direct"]:
                    print(f"\n=== Evaluating {arm} (13.5 KB PLE patch mounted, 28 eval + 8 hot-update) ===", flush=True)
                    all_eval[arm] = eval_arm(arm, eval_qs, docs_orig, bm25_orig, li_orig)
                    all_hot[arm] = eval_arm(arm, hot_qs, docs_hot, bm25_hot, li_hot)
            after_map = patcher.read_rows(row_ids)
            for i, r in enumerate(row_ids):
                assert after_map[r] == old_raw[i * ROW_BYTES : (i + 1) * ROW_BYTES]
            print("\n[PLE Router rollback verified 100% byte-identical]", flush=True)

        # Summarize all arms
        summaries = {}
        for arm in all_eval:
            ev = all_eval[arm]
            ht = all_hot[arm]
            def _sub(sp):
                sub = [r for r in ev if r["split"] == sp]
                return f"{sum(r['correct'] for r in sub)}/{len(sub)}"
            def _rsub(sp):
                sub = [r for r in ev if r["split"] == sp]
                return f"{sum(r['route_hit'] for r in sub)}/{len(sub)}"

            ttfts = [r["stream_ttft_ms"] for r in ev]
            walls = [r["total_wall_ms"] for r in ev]
            summaries[arm] = {
                "arm": arm,
                "eval_overall": f"{sum(r['correct'] for r in ev)}/{len(ev)}",
                "direct_16": _sub("direct_zero_overlap"),
                "multi_4": _sub("multi_codename"),
                "neg_valid_4": _sub("neg_valid_codename"),
                "neg_unknown_4": _sub("neg_unknown_codename"),
                "hot_update_8": f"{sum(r['correct'] for r in ht)}/{len(ht)}",
                "route_direct_16": _rsub("direct_zero_overlap"),
                "route_multi_4": _rsub("multi_codename"),
                "route_unknown_4": _rsub("neg_unknown_codename"),
                "route_ms_mean": round(statistics.mean(r["route_ms"] for r in ev), 2),
                "ttft_p50_ms": _pct(ttfts, 0.50),
                "ttft_mean_ms": round(statistics.mean(ttfts), 2),
                "ttft_p95_ms": _pct(ttfts, 0.95),
                "wall_p50_ms": _pct(walls, 0.50),
                "ptok_mean": round(statistics.mean(r["prompt_tokens"] for r in ev), 1),
            }

        out_json = OUT_DIR / "benchmark_8_2.json"
        out_json.write_text(
            json.dumps({"summaries": summaries, "eval_details": all_eval, "hot_update_details": all_hot}, ensure_ascii=False, indent=2),
            encoding="utf8",
        )
        out_csv = OUT_DIR / "summary.csv"
        with out_csv.open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(next(iter(summaries.values())).keys()))
            w.writeheader()
            for s in summaries.values():
                w.writerow(s)

        print("\n=== STUDY 8.2 ZERO-LEXICAL-OVERLAP CODENAME ADDRESSING SUMMARY ===", flush=True)
        for arm, s in summaries.items():
            print(
                f"  {arm:22s} | eval={s['eval_overall']:5s} (dir={s['direct_16']:5s}, mul={s['multi_4']}, nv={s['neg_valid_4']}, nu={s['neg_unknown_4']}) "
                f"| hot={s['hot_update_8']} | route(dir={s['route_direct_16']}, mul={s['route_multi_4']}, unk={s['route_unknown_4']}) "
                f"| TTFT p50={s['ttft_p50_ms']:6.1f}ms mean={s['ttft_mean_ms']:6.1f}ms | ret={s['route_ms_mean']:5.1f}ms",
                flush=True,
            )

        del refs1, refs2
        gc.collect()
        if rag_device == "cuda":
            torch.cuda.empty_cache()

    run_with_temp_server(callback, log_path=OUT_DIR / "llama_server.log", ctx_size=4096)


if __name__ == "__main__":
    main()
