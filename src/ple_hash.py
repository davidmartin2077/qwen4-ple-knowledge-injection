"""GGUF header inspection and exact Qwen4 PLE n-gram hash addressing.

Matches llama.cpp b13047 (`src/models/qwen4exp.cpp`, lines 1287-1375).
"""
import struct


def inspect_gguf(path):
    """Parse GGUF v3 header and return (ple_meta, tensors_dict, data_start_offset)."""
    with open(path, "rb") as f:
        def read(fmt_char):
            fmt = "<" + fmt_char
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def read_str():
            return f.read(read("Q")).decode("utf-8")

        def read_val(vtype):
            if vtype == 8:
                return read_str()
            if vtype == 9:
                elem_type = read("I")
                return [read_val(elem_type) for _ in range(read("Q"))]
            return read("BbHhIif?xxQqd"[vtype])

        assert f.read(4) == b"GGUF" and read("I") == 3, "Not a valid GGUF v3 file"
        n_tensors, n_kv = read("Q"), read("Q")
        meta = {}
        for _ in range(n_kv):
            key = read_str()
            val = read_val(read("I"))
            if ".ple." in key or key == "general.alignment":
                meta[key.split(".")[-1]] = val
        tensors = {}
        for _ in range(n_tensors):
            name = read_str()
            dims = [read("Q") for _ in range(read("I"))]
            tensors[name] = (dims, read("I"), read("Q"))
        align = meta.get("alignment", 32)
        data_start = (f.tell() + align - 1) // align * align
        return meta, tensors, data_start


def ple_rows_by_pos(tokens, meta):
    """Exact replica of llama.cpp b13047 qwen4exp.cpp lines 1348-1374.

    Returns a list of length len(tokens); each item is (bigram_rows[8], trigram_rows[8]).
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
    """Return sorted unique (internal_bigram_rows, internal_trigram_rows) for entity_tokens."""
    by_pos = ple_rows_by_pos(entity_tokens, meta)
    bi, tri = [], []
    for i, (b, t) in enumerate(by_pos):
        if i >= 1:
            bi.extend(b)
        if i >= 2:
            tri.extend(t)
    return sorted(set(bi)), sorted(set(tri))


def row_to_head(row_idx: int, meta: dict) -> int:
    """Return the PLE head index (0..15) that owns row_idx."""
    offsets = meta["head_offsets"]
    vocabs = meta["head_vocab_sizes"]
    for h in range(len(offsets)):
        if offsets[h] <= row_idx < offsets[h] + vocabs[h]:
            return h
    raise ValueError(f"Row {row_idx} outside all PLE heads")
