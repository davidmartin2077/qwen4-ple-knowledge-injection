"""PLE addressing, IQ4_NL validation, and safe mmap patching utilities for V3."""
from pathlib import Path
import ctypes as c
import mmap
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
V3_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ple_table import inspect  # noqa: E402
from replay import SOURCE, EXE  # noqa: E402

PORT = 18736
BASE_URL = f"http://127.0.0.1:{PORT}"
ROW_BYTES = 72  # 4 IQ4_NL blocks * 18 bytes = 72 bytes per 128-dim row

_session = requests.Session()


def post(route, **kw):
    r = _session.post(f"{BASE_URL}/{route}", json=kw, timeout=60)
    r.raise_for_status()
    return r.json()


def tokenize(text, parse_special=False):
    return post("tokenize", content=text, add_special=False, parse_special=parse_special)["tokens"]


def complete(prompt, n_predict=1, n_probs=100, ignore_eos=False):
    kw = dict(
        prompt=prompt,
        n_predict=n_predict,
        n_probs=n_probs,
        temperature=0,
        cache_prompt=False,
        seed=42,
    )
    if ignore_eos:
        kw["ignore_eos"] = True
    return post("completion", **kw)


def format_chat_tokens(question):
    """Exact token IDs matching /v1/chat/completions with enable_thinking=False."""
    try:
        r = post(
            "apply-template",
            messages=[{"role": "user", "content": question}],
            add_generation_prompt=True,
            chat_template_kwargs={"enable_thinking": False},
        )
        prompt_str = r["prompt"]
        if "<think>" not in prompt_str:
            prompt_str = prompt_str + "<think>\n\n</think>\n\n"
    except Exception:
        prompt_str = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tokenize(prompt_str, parse_special=True)


def chat_reply(question, max_tokens=24):
    resp = post(
        "v1/chat/completions",
        messages=[{"role": "user", "content": question}],
        temperature=0,
        seed=42,
        max_tokens=max_tokens,
        cache_prompt=False,
        chat_template_kwargs={"enable_thinking": False},
    )
    choice = resp["choices"][0]
    return (choice["message"].get("content") or "").strip(), choice["finish_reason"]


def seq_prob(prompt, target_text):
    """Exact teacher-forced probability of target_text right after prompt, plus first-token info."""
    p_ids = tokenize(prompt)
    full_ids = tokenize(prompt + target_text)
    if full_ids[: len(p_ids)] == p_ids and len(full_ids) > len(p_ids):
        target_tokens = full_ids[len(p_ids) :]
    else:
        target_tokens = tokenize(target_text)
    cur_ids = list(p_ids)
    logp_sum = 0.0
    first_top = None
    first_p = None
    in_top100_all = True
    for idx, tid in enumerate(target_tokens):
        res = complete(cur_ids, n_predict=1, n_probs=100, ignore_eos=True)
        cps = res.get("completion_probabilities") or []
        if not cps:
            in_top100_all = False
            lp = -20.0
            if idx == 0:
                first_top = ""
                first_p = 0.0
            logp_sum += lp
            cur_ids.append(tid)
            continue
        cp = cps[0]
        if idx == 0:
            first_top = cp["token"]
        found = None
        for cand in cp["top_logprobs"]:
            if cand.get("id") == tid:
                found = cand["logprob"]
                break
        if found is None:
            in_top100_all = False
            lp = -20.0
        else:
            lp = found
        if idx == 0:
            first_p = float(np.exp(lp)) if found is not None else 0.0
        logp_sum += lp
        cur_ids.append(tid)
    prob = float(np.exp(logp_sum)) if in_top100_all else 0.0
    return {
        "prob": round(prob, 8),
        "logp": round(logp_sum, 4),
        "first_top": first_top,
        "first_p": round(first_p, 8),
        "in_top100_all": in_top100_all,
        "n_target_tokens": len(target_tokens),
    }


def ple_rows_by_pos(tokens, meta):
    """Exact replica of llama.cpp b13047 qwen4exp.cpp lines 1348-1374.
    Returns list of length len(tokens); each item is (bigram_rows[8], trigram_rows[8]).
    """
    eos = meta["eos_token_id"]
    mult = meta["layer_multipliers"]
    offsets = meta["head_offsets"]
    vocabs = meta["head_vocab_sizes"]
    per_gram = meta["heads_per_ngram"]
    n_gram = meta["ngram_size"]
    mask64 = (1 << 64) - 1

    out = []
    for i in range(len(tokens)):
        ctx = [tokens[i]]
        cut = False
        for s in range(1, n_gram):
            if cut or i - s < 0:
                cut = True
                ctx.append(eos)
            else:
                t = tokens[i - s]
                if t < 0 or t == eos:
                    cut = True
                    ctx.append(eos)
                else:
                    ctx.append(t)
        mixed2 = ((ctx[0] * mult[0]) & mask64) ^ ((ctx[1] * mult[1]) & mask64)
        bi = [offsets[g] + (mixed2 % vocabs[g]) for g in range(per_gram)]
        mixed3 = mixed2 ^ ((ctx[2] * mult[2]) & mask64)
        tri = [offsets[per_gram + g] + (mixed3 % vocabs[per_gram + g]) for g in range(per_gram)]
        out.append((bi, tri))
    return out


def internal_entity_rows(entity_tokens, meta):
    """Return (internal_bi_rows, internal_tri_rows) that depend ONLY on entity_tokens."""
    by_pos = ple_rows_by_pos(entity_tokens, meta)
    bi, tri = [], []
    for i, (b, t) in enumerate(by_pos):
        if i >= 1:
            bi.extend(b)
        if i >= 2:
            tri.extend(t)
    return sorted(set(bi)), sorted(set(tri))


def find_entity_span(prompt, entity):
    """Locate exact token span [s, e) of entity inside prompt, robust to BPE merges."""
    idx = prompt.find(entity)
    if idx < 0:
        raise ValueError(f"Entity {entity!r} not found in prompt {prompt!r}")
    full = tokenize(prompt)
    pre = tokenize(prompt[:idx])
    pre_ent = tokenize(prompt[: idx + len(entity)])
    # Find longest common prefix between pre and full
    s = 0
    while s < len(pre) and s < len(full) and pre[s] == full[s]:
        s += 1
    e = s
    while e < len(pre_ent) and e < len(full) and pre_ent[e] == full[e]:
        e += 1
    # If BPE merged boundary token at end, include one extra token covering entity end
    if e <= s:
        e = min(len(full), len(pre_ent))
    return full, s, e


def validate_zero_iq4_nl():
    """Verify via ggml-base.dll that 72 zero bytes dequantize to exact 128 zeros."""
    with os.add_dll_directory(str(EXE.parent)):
        fn = c.CDLL(str(EXE.parent / "ggml-base.dll")).dequantize_row_iq4_nl
        fn.argtypes = [c.c_char_p, c.c_void_p, c.c_int64]
        fn.restype = None
        out = np.full(128, 1.0, dtype=np.float32)
        fn(b"\x00" * ROW_BYTES, out.ctypes.data, 128)
        assert np.all(out == 0.0), f"Zero bytes did not dequantize to zeros: {out[:8]}"


class PLETablePatcher:
    """Safe context-managed mmap patcher for temporary shard-2 GGUF copy."""

    def __init__(self, shard1_path: Path, shard2_path: Path):
        self.shard1 = Path(shard1_path)
        self.shard2 = Path(shard2_path)
        assert not self.shard2.is_symlink()
        assert self.shard2.stat().st_nlink == 1
        assert self.shard2.resolve().parent == self.shard2.parent.absolute()
        self.meta, _, _ = inspect(self.shard1)
        _, tensors, self.start = inspect(self.shard2)
        assert tensors == {"per_layer_token_embd.weight": ([128, 160003584], 20, 0)}
        self.n_rows = 160003584
        self._f = None
        self._mm = None

    def __enter__(self):
        self._f = self.shard2.open("r+b")
        self._mm = mmap.mmap(self._f.fileno(), 0)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._mm is not None:
            self._mm.close()
        if self._f is not None:
            self._f.close()

    def read_rows(self, rows):
        return {r: self._mm[self.start + r * ROW_BYTES : self.start + (r + 1) * ROW_BYTES] for r in rows}

    def write_rows(self, row_bytes_map):
        for r, data in row_bytes_map.items():
            assert len(data) == ROW_BYTES
            off = self.start + r * ROW_BYTES
            self._mm[off : off + ROW_BYTES] = data

    def patch_scope(self, row_bytes_map):
        return _PatchScope(self, row_bytes_map)


class _PatchScope:
    def __init__(self, patcher: PLETablePatcher, row_bytes_map):
        self.patcher = patcher
        self.new_map = row_bytes_map
        self.old_map = None

    def __enter__(self):
        self.old_map = self.patcher.read_rows(self.new_map.keys())
        self.patcher.write_rows(self.new_map)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.old_map is not None:
            self.patcher.write_rows(self.old_map)


def run_with_temp_server(callback, log_path: Path, ctx_size: int = 1024):
    """Copy GGUF shards to temp dir, start llama-server, run callback(a, b), cleanup."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", PORT))
    a0, b0 = sorted(SOURCE.glob("*.gguf"))
    need = a0.stat().st_size + b0.stat().st_size + 2**31
    if shutil.disk_usage(ROOT).free < need:
        raise RuntimeError(f"Need {need / 1e9:.1f} GB free space on {ROOT}")
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".v3-tmp-") as d:
        work = Path(d) / "model"
        work.mkdir()
        t0 = time.monotonic()
        print("Copying GGUF shards to temporary directory...", flush=True)
        a = Path(shutil.copyfile(a0, work / a0.name))
        b = Path(shutil.copyfile(b0, work / b0.name))
        print(f"Copied shards in {time.monotonic() - t0:.1f}s. Starting llama-server (c={ctx_size})...", flush=True)
        args = [
            str(EXE),
            "-m", str(a.resolve()),
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "-np", "1",
            "-c", str(ctx_size),
            "-ngl", "99",
            "-ot", "per_layer_token_embd=CPU",
            "-fa", "on",
            "--no-cache-prompt",
            "--cache-ram", "0",
            "--no-warmup",
            "--no-webui",
        ]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf8") as log:
            proc = subprocess.Popen(
                args,
                stdout=log,
                stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            try:
                for _ in range(240):
                    if proc.poll() is not None:
                        raise RuntimeError(f"llama-server exited early; see {log_path}")
                    try:
                        if requests.get(f"{BASE_URL}/health", timeout=1).ok:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(0.5)
                else:
                    raise TimeoutError("llama-server startup timed out")
                print(f"llama-server ready in {time.monotonic() - t0:.1f}s total.", flush=True)
                return callback(a, b)
            finally:
                proc.terminate()
                proc.wait(timeout=30)
