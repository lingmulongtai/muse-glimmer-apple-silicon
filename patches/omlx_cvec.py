"""Runtime orthogonal control-vector projection (`--cvec-mode project`) for MLX Muse Glimmer.

Mirrors llama.cpp's `cvec-project-fast.diff`:
  h <- h - s * (h . v) * v == h - (h . w) * w,  where v = d / |d|, s = |d|, w = d / sqrt(|d|).

Controlled by environment variables so `--stock` toggles cleanly without reloading weights:
  MUSE_CVEC_PATH  : path to refusal-direction GGUF (unset/empty = stock behavior, zero overhead)
  MUSE_CVEC_SCALE : float multiplier applied to direction vectors (default: 1.0)
  MUSE_CVEC_START : first 0-based layer index (default: 1)
  MUSE_CVEC_END   : last 0-based layer index inclusive (default: 51)
"""

from __future__ import annotations

import logging
import math
import os
import struct
from typing import Dict, Optional

import mlx.core as mx
import numpy as np

logger = logging.getLogger(__name__)

_LOADED_KEY: Optional[tuple[str, float, int, int]] = None
_LAYER_W: Dict[int, mx.array] = {}


def _read_gguf_f32_vectors(path: str) -> Dict[int, np.ndarray]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8")

        def rval(t: int):
            if t == 0: return struct.unpack("<B", f.read(1))[0]
            if t == 1: return struct.unpack("<b", f.read(1))[0]
            if t == 2: return struct.unpack("<H", f.read(2))[0]
            if t == 3: return struct.unpack("<h", f.read(2))[0]
            if t == 4: return struct.unpack("<I", f.read(4))[0]
            if t == 5: return struct.unpack("<i", f.read(4))[0]
            if t == 6: return struct.unpack("<f", f.read(4))[0]
            if t == 7: return struct.unpack("<?", f.read(1))[0]
            if t == 8: return rstr()
            if t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return [rval(et) for _ in range(cnt)]
            if t == 10: return struct.unpack("<Q", f.read(8))[0]
            if t == 11: return struct.unpack("<q", f.read(8))[0]
            if t == 12: return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"Unsupported GGUF metadata type: {t}")

        alignment = 32
        for _ in range(n_kv):
            k = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            v = rval(vt)
            if k == "general.alignment" and isinstance(v, int) and v > 0:
                alignment = v

        metas = []
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ttype = struct.unpack("<I", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            metas.append((name, dims, ttype, offset))

        pos = f.tell()
        data_start = (pos + alignment - 1) // alignment * alignment

        vectors: Dict[int, np.ndarray] = {}
        for name, dims, ttype, offset in metas:
            if not name.startswith("direction.") or ttype != 0 or len(dims) != 1:
                continue
            try:
                layer_idx = int(name.split(".", 1)[1])
            except ValueError:
                continue
            f.seek(data_start + offset)
            arr = np.frombuffer(f.read(dims[0] * 4), dtype=np.float32).copy()
            vectors[layer_idx] = arr
        return vectors


def _ensure_loaded() -> Dict[int, mx.array]:
    global _LOADED_KEY, _LAYER_W
    path = os.environ.get("MUSE_CVEC_PATH", "").strip()
    if not path:
        if _LOADED_KEY is not None:
            _LOADED_KEY = None
            _LAYER_W = {}
        return _LAYER_W

    scale = float(os.environ.get("MUSE_CVEC_SCALE", "1.0"))
    l_start = int(os.environ.get("MUSE_CVEC_START", "1"))
    l_end = int(os.environ.get("MUSE_CVEC_END", "51"))
    key = (path, scale, l_start, l_end)
    if _LOADED_KEY == key:
        return _LAYER_W

    raw_vecs = _read_gguf_f32_vectors(path)
    loaded: Dict[int, mx.array] = {}
    for il, vec in raw_vecs.items():
        if il < l_start or il > l_end:
            continue
        d = vec * np.float32(scale)
        nrm = float(np.linalg.norm(d))
        if nrm > 0.0:
            w = (d / np.float32(math.sqrt(nrm))).astype(np.float32)
            loaded[il] = mx.array(w)

    _LOADED_KEY = key
    _LAYER_W = loaded
    logger.info(
        "[muse-cvec] loaded %d projection directions from %s (scale=%.3f, layers=%d..%d)",
        len(loaded),
        path,
        scale,
        l_start,
        l_end,
    )
    return _LAYER_W


@mx.compile
def _project_residual(h: mx.array, w: mx.array) -> mx.array:
    h32 = h.astype(mx.float32)
    dot = mx.matmul(h32, w[:, None])
    return (h32 - dot * w).astype(h.dtype)


def apply_cvec_project(h: mx.array, layer_idx: int) -> mx.array:
    w = _ensure_loaded().get(layer_idx)
    if w is None:
        return h
    return _project_residual(h, w)
