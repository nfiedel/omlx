# SPDX-License-Identifier: Apache-2.0
"""Offline packing of exact-zero MXFP4 expert channels into a new checkpoint."""

import json
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import numpy as np

from .compact import _restore_weights
from .compact_format import (
    DENSE_SUFFIXES,
    MIN_SAVING,
    LayerReport,
    nbytes,
    packed_specs,
    rewrite_checkpoint,
)
from .compact_pack import pack_experts
from .config import ModelConfig
from .loading import _compact_candidates


def check_exact(w1, s1, w2, packed) -> bool:
    """Whether the packed layer restores to the dense one, up to zero encodings.

    Live rows of W1 and its scales match bitwise and dead rows hold the canonical
    blanks. W2 matches bitwise on live columns; a dead column restores to code 0
    wherever the source held either zero code. Offsets and segments must be the
    ones the live columns of W2 define, since the restore never reads segments.
    """
    packed_w1, packed_s1, packed_w2, _, offsets, segments, ranks, _ = packed
    if packed_w1.shape[0] != offsets[-1].item():
        return False
    live = ranks >= 0
    experts = live.shape[0]
    groups = live.reshape(experts, 448, 16).astype(mx.uint32)
    bits = mx.array([1 << k for k in range(16)], dtype=mx.uint32)
    masks = (groups * bits).sum(axis=-1).astype(mx.uint32)
    counts = groups.sum(axis=-1).astype(mx.uint32)
    begins = mx.cumsum(counts, axis=1) - counts
    widths = (live.sum(axis=1).astype(mx.int32) + 7) // 8 * 8
    starts = mx.concatenate([mx.zeros((1,), dtype=mx.int32), mx.cumsum(widths)])
    layout = mx.array_equal(segments, (masks << 16) | begins) & mx.array_equal(
        offsets, starts
    )
    if not layout.item():
        return False
    up, scales, down = _restore_weights(packed_w1, packed_s1, packed_w2, offsets, ranks)
    lanes = live.reshape(live.shape[0], 896, 8).astype(mx.uint32)
    columns = mx.zeros(lanes.shape[:2], dtype=mx.uint32)
    for k in range(8):
        columns = columns | ((lanes[..., k] << (4 * k)) * 15)
    kept = live[..., None]
    good = (
        mx.all(mx.where(kept, up == w1, up == 0))
        & mx.all(mx.where(kept, scales == s1, scales == 127))
        & mx.array_equal(down, w2 & columns[:, None, :])
    )
    return bool(good.item())


def _pack_layer(min_saving: float):
    def pack(index: int, arrays: dict[str, np.ndarray]):
        before = sum(a.nbytes for a in arrays.values())
        w1, s1, w2, s2 = (mx.array(arrays[suffix]) for suffix in DENSE_SUFFIXES)
        packed = pack_experts(w1, s1, w2, s2, min_saving=min_saving)
        if packed is None:
            return None, LayerReport(index, False, 0.0, before, before)
        if not check_exact(w1, s1, w2, packed):
            raise RuntimeError(f"Layer {index}: packed experts do not restore exactly")
        ranks = packed[6]
        specs = packed_specs(packed[0].shape[0], ranks.shape[0])
        items = [
            (suffix, dtype, shape, array)
            for (suffix, (dtype, shape)), array in zip(specs.items(), packed[:7])
        ]
        dead = 1 - (ranks >= 0).sum().item() / ranks.size
        after = sum(nbytes(dtype, shape) for dtype, shape in specs.values())
        return items, LayerReport(index, True, dead, before, after)

    return pack


def convert(
    source: str | Path,
    destination: str | Path,
    *,
    min_saving: float = MIN_SAVING,
    force: bool = False,
    exclude_from_backup: bool = False,
    log: Callable[[str], None] = lambda message: print(message, flush=True),
) -> list[LayerReport]:
    """Pack the expert banks of `source` into a new checkpoint at `destination`.

    The source is only read. Each layer is packed with `pack_experts`, checked
    against its dense original, and written next to the tensors it shared a shard
    with; every other tensor and file is copied unchanged.
    """
    if not 0 <= min_saving <= 1:
        raise ValueError("--min-saving must be between 0 and 1")
    if not mx.metal.is_available():
        raise RuntimeError("Packing needs a Metal GPU")
    raw = json.loads((Path(source) / "config.json").read_text(encoding="utf-8"))
    if raw.get("model_type") != "mistral_large5":
        raise ValueError(f"{source} is not a Mistral Large 5 checkpoint")
    candidates = _compact_candidates(ModelConfig.from_dict(raw))
    if not candidates:
        raise ValueError(f"{source} has no MXFP4 expert layers that can be packed")
    return rewrite_checkpoint(
        source,
        destination,
        candidates,
        _pack_layer(min_saving),
        min_saving,
        force=force,
        exclude_from_backup=exclude_from_backup,
        log=log,
    )
