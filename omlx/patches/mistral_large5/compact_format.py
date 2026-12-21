# SPDX-License-Identifier: Apache-2.0
"""On-disk layout of a checkpoint with pre-packed exact-zero MXFP4 experts."""

import fcntl
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, NamedTuple

import numpy as np

FORMAT = "mxfp4-zero-channel"
VERSION = 1
MARKER = "compact_experts"
INDEX_NAME = "model.safetensors.index.json"
SWITCH_PREFIX = "language_model.model.layers.{}.mlp.switch_mlp."
DENSE_SUFFIXES = ("w1.weight", "w1.scales", "w2.weight", "w2.scales")
PACKED_SUFFIXES = DENSE_SUFFIXES + ("offsets", "segments", "ranks")
MIN_SAVING = 0.10

_COPY_CHUNK = 64 << 20
_MAX_HEADER = 512 << 20
_ITEM_SIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
_NUMPY = {"U8": np.uint8, "U32": np.uint32, "I32": np.int32}
_SKIPPED = (".cache", "config.json")


class TensorInfo(NamedTuple):
    """A tensor's place in one safetensors file."""

    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int


class FileSlice(NamedTuple):
    """Bytes of an existing file, copied without interpretation."""

    path: Path
    begin: int
    end: int


class Marker(NamedTuple):
    layers: tuple[int, ...]
    min_saving: float
    source: dict


class LayerReport(NamedTuple):
    index: int
    packed: bool
    dead_fraction: float
    before: int
    after: int


PackLayer = Callable[[int, dict[str, np.ndarray]], tuple[list | None, LayerReport]]


def layer_prefix(index: int) -> str:
    return SWITCH_PREFIX.format(index)


def packed_specs(rows: int, experts: int) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Dtype and shape of each tensor of a packed layer."""
    return {
        "w1.weight": ("U32", (rows, 192)),
        "w1.scales": ("U8", (rows, 48)),
        "w2.weight": ("U32", (rows * 192,)),
        "w2.scales": ("U8", (experts, 1536, 224)),
        "offsets": ("I32", (experts + 1,)),
        "segments": ("U32", (experts, 448)),
        "ranks": ("I32", (experts, 7168)),
    }


def nbytes(dtype: str, shape: Iterable[int]) -> int:
    return math.prod(shape) * _ITEM_SIZE[dtype]


@contextmanager
def open_uncached(path: str | Path, mode: str):
    """Open a large checkpoint file without filling the unified file cache."""
    with open(path, mode) as handle:
        flag = getattr(fcntl, "F_NOCACHE", None)
        if flag is not None:
            fcntl.fcntl(handle.fileno(), flag, 1)
        yield handle


def read_header(path: str | Path) -> tuple[dict[str, TensorInfo], dict[str, str]]:
    """Read tensor placements and metadata of a safetensors file, not its data."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: not a safetensors file")
        (length,) = struct.unpack("<Q", prefix)
        if length > min(_MAX_HEADER, size - 8):
            raise ValueError(f"{path}: corrupt safetensors header")
        header = json.loads(handle.read(length))
    base = 8 + length
    metadata = header.pop("__metadata__", {})
    tensors = {}
    for name, entry in header.items():
        begin, end = (base + offset for offset in entry["data_offsets"])
        shape = tuple(entry["shape"])
        if (
            entry["dtype"] not in _ITEM_SIZE
            or end > size
            or end - begin != nbytes(entry["dtype"], shape)
        ):
            raise ValueError(f"{path}: corrupt entry for tensor {name}")
        tensors[name] = TensorInfo(entry["dtype"], shape, begin, end)
    return tensors, metadata


def read_checkpoint_headers(
    model_dir: str | Path,
) -> dict[str, tuple[Path, TensorInfo]]:
    """Map every tensor of the top-level shards to its file and placement."""
    found = {}
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        tensors, _ = read_header(shard)
        for name, info in tensors.items():
            if name in found:
                raise ValueError(f"Duplicate tensor {name} across checkpoint shards")
            found[name] = (shard, info)
    return found


def read_array(path: str | Path, info: TensorInfo) -> np.ndarray:
    """Read one uint8, uint32 or int32 tensor into host memory."""
    with open_uncached(path, "rb") as handle:
        flat = np.fromfile(
            handle,
            dtype=_NUMPY[info.dtype],
            count=math.prod(info.shape),
            offset=info.begin,
        )
    return flat.reshape(info.shape)


def _copy(out: BinaryIO, source: FileSlice) -> None:
    with open_uncached(source.path, "rb") as handle:
        handle.seek(source.begin)
        left = source.end - source.begin
        while left:
            chunk = handle.read(min(left, _COPY_CHUNK))
            if not chunk:
                raise ValueError(f"{source.path}: truncated while copying")
            out.write(chunk)
            left -= len(chunk)


def write_shard(
    path: str | Path,
    items: Iterable[tuple[str, str, tuple[int, ...], object]],
    metadata: Mapping[str, str],
) -> int:
    """Write a safetensors file from (name, dtype, shape, FileSlice | buffer) items.

    The file appears under its final name only once complete. Returns the data size.
    """
    path = Path(path)
    entries = {}
    ordered = []
    position = 0
    for name, dtype, shape, source in sorted(items, key=lambda item: item[0]):
        if isinstance(source, FileSlice):
            size = source.end - source.begin
        else:
            source = memoryview(source).cast("B")
            size = source.nbytes
        if size != nbytes(dtype, shape):
            raise ValueError(f"{name}: {size} bytes do not fit {dtype}{list(shape)}")
        entries[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [position, position + size],
        }
        ordered.append(source)
        position += size
    header = {"__metadata__": dict(metadata)} if metadata else {}
    blob = json.dumps({**header, **entries}, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    partial = path.with_name(path.name + ".partial")
    with open_uncached(partial, "wb") as out:
        out.write(struct.pack("<Q", len(blob)))
        out.write(blob)
        for source in ordered:
            if isinstance(source, FileSlice):
                _copy(out, source)
            else:
                out.write(source)
    os.replace(partial, path)
    return position


def source_fingerprint(source: str | Path) -> dict:
    """Identify a dense checkpoint by its index, shard names and sizes, and revision."""
    source = Path(source)
    index = source / INDEX_NAME
    revision = None
    pinned = source / ".cache/huggingface/download/config.json.metadata"
    if pinned.is_file():
        revision = next(iter(pinned.read_text().split()), None)
    return {
        "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        "shards": [
            {"name": shard.name, "size": shard.stat().st_size}
            for shard in sorted(source.glob("*.safetensors"))
        ],
        "revision": revision,
    }


def make_marker(layers: Iterable[int], min_saving: float, source: dict) -> dict:
    return {
        "format": FORMAT,
        "version": VERSION,
        "layers": sorted(layers),
        "min_saving": min_saving,
        "source": source,
    }


def parse_marker(config: Mapping) -> Marker | None:
    """Return the packed-expert marker of a config, or None for a dense checkpoint."""
    raw = config.get(MARKER)
    if raw is None:
        return None
    if not isinstance(raw, dict) or raw.get("format") != FORMAT:
        raise ValueError(f"Unsupported {MARKER} format: {raw!r}")
    if raw.get("version") != VERSION:
        raise ValueError(
            f"Unsupported {MARKER} version {raw.get('version')!r}; this build reads "
            f"version {VERSION}"
        )
    layers = raw.get("layers")
    if (
        not isinstance(layers, list)
        or not all(type(i) is int and i >= 0 for i in layers)
        or layers != sorted(set(layers))
    ):
        raise ValueError(f"{MARKER}.layers must be a sorted list of layer indices")
    min_saving = raw.get("min_saving")
    if type(min_saving) not in (int, float) or not 0 <= min_saving <= 1:
        raise ValueError(f"{MARKER}.min_saving must be a number between 0 and 1")
    return Marker(tuple(layers), float(min_saving), raw.get("source", {}))


def check_destination(source: str | Path, destination: str | Path, force: bool) -> None:
    """Refuse a destination that could touch the source or an unrelated directory."""
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if destination == source or source in destination.parents:
        raise ValueError(f"Destination {destination} is inside the source {source}")
    if destination in source.parents:
        raise ValueError(f"Destination {destination} contains the source {source}")
    if destination.exists():
        if not destination.is_dir():
            raise ValueError(f"Destination {destination} is not a directory")
        if any(destination.iterdir()) and not force:
            raise ValueError(f"Destination {destination} is not empty; pass --force")
        config = destination / "config.json"
        if force and config.exists() and not _holds_marker(config):
            raise ValueError(
                f"Destination {destination} holds another checkpoint; refusing to "
                "replace it"
            )


def _holds_marker(config: Path) -> bool:
    try:
        return MARKER in json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False


def _describe(report: LayerReport) -> str:
    if not report.packed:
        return f"layer {report.index}: left dense, {report.before / 1e9:.2f} GB"
    return (
        f"layer {report.index}: {report.dead_fraction:.1%} dead channels, "
        f"{report.before / 1e9:.2f} GB -> {report.after / 1e9:.2f} GB "
        f"({1 - report.after / report.before:.1%} saved)"
    )


def _copy_extras(source: Path, destination: Path) -> None:
    for entry in sorted(source.iterdir()):
        if entry.name in (*_SKIPPED, INDEX_NAME) or entry.suffix == ".safetensors":
            continue
        target = destination / entry.name
        if entry.is_dir():
            shutil.copytree(
                entry,
                target,
                ignore=shutil.ignore_patterns(".cache"),
                dirs_exist_ok=True,
            )
        else:
            shutil.copy2(entry, target)


def rewrite_checkpoint(
    source: str | Path,
    destination: str | Path,
    candidates: Mapping[str, int],
    pack_layer: PackLayer,
    min_saving: float,
    *,
    force: bool,
    exclude_from_backup: bool,
    log: Callable[[str], None],
) -> list[LayerReport]:
    """Copy a checkpoint shard by shard, replacing each packable expert layer.

    `candidates` maps a layer's tensor prefix to its index. A layer is handed to
    `pack_layer` once all four of its tensors have been read, possibly from
    different shards, and its result is written beside the tensors of the shard
    that completed it. Everything else is copied byte for byte.
    """
    source, destination = Path(source), Path(destination)
    check_destination(source, destination, force)
    raw = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if parse_marker(raw) is not None:
        raise ValueError(f"{source} already holds packed experts")
    found = read_checkpoint_headers(source)
    listed = json.loads((source / INDEX_NAME).read_text(encoding="utf-8"))["weight_map"]
    listed = {name: file for name, file in listed.items() if "/" not in file}
    if listed != {name: path.name for name, (path, _) in found.items()}:
        raise ValueError(f"{INDEX_NAME} does not match the shards in {source}")
    fingerprint = source_fingerprint(source)

    destination.mkdir(parents=True, exist_ok=True)
    if exclude_from_backup:
        subprocess.run(["tmutil", "addexclusion", str(destination)], check=True)
    for stale in (
        *destination.glob("*.safetensors*"),
        destination / INDEX_NAME,
        destination / "config.json",
    ):
        stale.unlink(missing_ok=True)

    by_shard: dict[Path, list[str]] = {}
    for name, (path, _) in found.items():
        by_shard.setdefault(path, []).append(name)

    started = time.monotonic()
    pending: dict[str, dict[str, tuple[np.ndarray, TensorInfo]]] = {}
    weight_map: dict[str, str] = {}
    reports: list[LayerReport] = []
    total_size = 0
    for number, (shard, names) in enumerate(sorted(by_shard.items()), 1):
        _, metadata = read_header(shard)
        items = []
        for name in sorted(names, key=lambda n: found[n][1].begin):
            info = found[name][1]
            head, sep, tail = name.partition("switch_mlp.")
            if head + sep in candidates and tail in DENSE_SUFFIXES:
                pending.setdefault(head + sep, {})[tail] = (
                    read_array(shard, info),
                    info,
                )
            else:
                items.append(
                    (
                        name,
                        info.dtype,
                        info.shape,
                        FileSlice(shard, info.begin, info.end),
                    )
                )
        for prefix in [p for p, t in pending.items() if len(t) == len(DENSE_SUFFIXES)]:
            tensors = pending.pop(prefix)
            packed, report = pack_layer(
                candidates[prefix],
                {suffix: array for suffix, (array, _) in tensors.items()},
            )
            if packed is None:
                packed = [
                    (suffix, info.dtype, info.shape, array)
                    for suffix, (array, info) in tensors.items()
                ]
            items += [(prefix + suffix, *rest) for suffix, *rest in packed]
            reports.append(report)
            log(_describe(report))
            del tensors, packed
        total_size += write_shard(destination / shard.name, items, metadata)
        weight_map.update({name: shard.name for name, *_ in items})
        log(f"[{number}/{len(by_shard)}] wrote {shard.name}")
        del items
    if pending:
        raise ValueError(f"Incomplete expert banks in {source}: {sorted(pending)}")

    _copy_extras(source, destination)
    index = {
        "metadata": {"total_size": total_size},
        "weight_map": dict(sorted(weight_map.items())),
    }
    (destination / INDEX_NAME).write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf-8"
    )
    packed_layers = [r.index for r in reports if r.packed]
    raw[MARKER] = make_marker(packed_layers, min_saving, fingerprint)
    (destination / "config.json").write_text(
        json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    before = sum(r.before for r in reports)
    after = sum(r.after for r in reports)
    log(
        f"packed {len(packed_layers)} of {len(reports)} expert layers: "
        f"{before / 1e9:.2f} GB -> {after / 1e9:.2f} GB "
        f"({1 - after / max(before, 1):.1%} saved) in {time.monotonic() - started:.0f} s"
    )
    return reports
