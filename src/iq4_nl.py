"""IQ4_NL quantization codec (72 bytes per 128-dim row) with ggml-base.dll verification."""
import ctypes as c
import os
from pathlib import Path
import numpy as np

ROW_BYTES = 72  # 4 blocks * 18 bytes (2B FP16 scale + 16B packed 4-bit nibbles)

# IQ4_NL lookup table from llama.cpp b13047
LUT = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)
LUT_MIDS = (LUT[:-1] + LUT[1:]) / 2.0


def unpack_rows(raw: bytes) -> np.ndarray:
    """Decode N*72 bytes of IQ4_NL into (N, 128) float32."""
    assert len(raw) % ROW_BYTES == 0
    n_rows = len(raw) // ROW_BYTES
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    scale = a[:, :2].copy().view("<f2").astype(np.float32)
    codes = np.c_[a[:, 2:] & 15, a[:, 2:] >> 4]
    return (scale * LUT[codes]).reshape(n_rows, 128)


def _encode_polarity(x: np.ndarray, polarity: int) -> bytes:
    xb = x.reshape(-1, 32).astype(np.float32)
    idx_max = np.abs(xb).argmax(axis=1)
    max_val = xb[np.arange(len(xb)), idx_max]
    denom = -127.0 if polarity == 1 else 113.0
    scale = (max_val / denom)[:, None]
    zero_mask = np.abs(scale) < 1e-12
    safe_scale = np.where(zero_mask, 1.0, scale)
    for _ in range(3):
        code = np.searchsorted(LUT_MIDS, xb / safe_scale).astype(np.uint8)
        y = LUT[code]
        yy = (y * y).sum(axis=1)
        scale = np.where(
            yy > 0, (xb * y).sum(axis=1) / np.where(yy > 0, yy, 1.0), 0.0
        )[:, None].astype(np.float32)
        safe_scale = np.where(np.abs(scale) < 1e-12, 1.0, scale)
    scale = np.where(zero_mask, 0.0, scale).astype(np.float32)
    packed_nibbles = code[:, :16] | (code[:, 16:] << 4)
    return np.c_[scale.astype("<f2").view(np.uint8), packed_nibbles].tobytes()


def pack_rows(x: np.ndarray) -> bytes:
    """Quantize (N, 128) float32 into N*72 bytes IQ4_NL minimizing per-block L2 error."""
    assert x.ndim == 2 and x.shape[1] == 128
    a = _encode_polarity(x, 1)
    b = _encode_polarity(x, -1)
    ea = np.sum((unpack_rows(a) - x).reshape(-1, 32) ** 2, axis=1)
    eb = np.sum((unpack_rows(b) - x).reshape(-1, 32) ** 2, axis=1)
    use_a = ea <= eb
    ba = np.frombuffer(a, dtype=np.uint8).reshape(-1, 18)
    bb = np.frombuffer(b, dtype=np.uint8).reshape(-1, 18)
    return np.where(use_a[:, None], ba, bb).tobytes()


def scale_iq4_row(raw_72: bytes, factor: float) -> bytes:
    """Multiply the 4 FP16 block scales in a 72-byte IQ4_NL row by factor."""
    arr = np.frombuffer(raw_72, dtype=np.uint8).reshape(4, 18).copy()
    scales = arr[:, :2].copy().view("<f2").astype(np.float32) * factor
    arr[:, :2] = scales.astype("<f2").view(np.uint8)
    return arr.tobytes()


def validate_iq4_codec(raw: bytes, exe_path: Path):
    """Cross-check unpack_rows against local ggml-base.dll if available."""
    dll = Path(exe_path).parent / "ggml-base.dll"
    if not dll.exists():
        return
    n_rows = len(raw) // ROW_BYTES
    with os.add_dll_directory(str(dll.parent)):
        fn = c.CDLL(str(dll)).dequantize_row_iq4_nl
        fn.argtypes = [c.c_char_p, c.c_void_p, c.c_int64]
        fn.restype = None
        out = np.empty((n_rows, 128), dtype=np.float32)
        fn(raw, out.ctypes.data, n_rows * 128)
        np.testing.assert_array_equal(out, unpack_rows(raw))


def validate_zero_iq4_nl(exe_path: Path):
    """Verify 72 zero bytes dequantize to exact 128 zeros."""
    validate_iq4_codec(b"\x00" * ROW_BYTES, exe_path)
    assert np.all(unpack_rows(b"\x00" * ROW_BYTES) == 0.0)
