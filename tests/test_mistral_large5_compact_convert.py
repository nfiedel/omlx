# SPDX-License-Identifier: Apache-2.0
"""Offline packing of exact-zero MXFP4 expert channels into a new checkpoint."""

import hashlib
import json

import numpy as np
import pytest

from omlx.patches.mistral_large5 import compact_format as fmt

try:
    import mlx.core as mx

    from omlx.patches.mistral_large5 import compact_convert
    from omlx.patches.mistral_large5.compact import _restore_weights
    from omlx.patches.mistral_large5.compact_pack import pack_experts
except ImportError:
    mx = None

needs_metal = pytest.mark.skipif(
    mx is None or not mx.metal.is_available(), reason="requires MLX Metal"
)
_LAYERS = "language_model.model.layers.{}.mlp.switch_mlp."
_EXTRA = {
    "tokenizer.json": b'{"model": "tokens"}',
    "chat_template.jinja": b"{{ messages }}",
    "processor/preprocessor.json": b"{}",
    ".cache/huggingface/download/config.json.metadata": b"abc123\netag\n1.0\n",
}


def _config():
    return {
        "model_type": "mistral_large5",
        "text_config": {
            "hybrid_layer_pattern": "MEMEMEMEME",
            "moe_latent_size": 1536,
            "moe_intermediate_size": 7168,
            "n_routed_experts": 512,
            "num_experts_per_tok": 10,
            "activation_tanh_clamp_scale": 16.0,
        },
        "quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"},
    }


def _dtype(array):
    return {np.uint8: "U8", np.uint32: "U32", np.float32: "F32"}[array.dtype.type]


def _write_checkpoint(path, layers, shards):
    """Write a dense checkpoint; `shards` maps a file name to tensor names."""
    tensors = {
        "language_model.model.norm.weight": np.arange(64, dtype=np.float32),
        "language_model.lm_head.weight": np.arange(96, dtype=np.uint32).reshape(8, 12),
    }
    for index, bank in layers.items():
        for suffix, array in zip(fmt.DENSE_SUFFIXES, bank):
            tensors[_LAYERS.format(index) + suffix] = array
    weight_map = {}
    total = 0
    for name, members in shards.items():
        items = [(n, _dtype(tensors[n]), tensors[n].shape, tensors[n]) for n in members]
        total += fmt.write_shard(path / name, items, {"format": "mlx"})
        weight_map.update({n: name for n in members})
    (path / fmt.INDEX_NAME).write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map})
    )
    (path / "config.json").write_text(json.dumps(_config()))
    for rel, data in _EXTRA.items():
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_bytes(data)
    return tensors


def _layer_names(index):
    return [_LAYERS.format(index) + s for s in fmt.DENSE_SUFFIXES]


def _dense_bank():
    from tests.test_mistral_large5_compact import _D, _W, _bank

    bank, _ = _bank()
    w2 = np.full((2, _D, _W // 8), 0x11111111, np.uint32)
    return bank[:2] + (w2, bank[3])


def _small_bank(seed):
    rng = np.random.default_rng(seed)
    return (
        rng.integers(2**32, size=(2, 4, 3), dtype=np.uint32),
        rng.integers(256, size=(2, 4, 1), dtype=np.uint8),
        rng.integers(2**32, size=(2, 3, 2), dtype=np.uint32),
        rng.integers(256, size=(2, 3, 1), dtype=np.uint8),
    )


def _fake_pack(index, arrays):
    size = sum(a.nbytes for a in arrays.values())
    if index == 2:
        return None, fmt.LayerReport(index, False, 0.0, size, size)
    items = [(s, _dtype(a), a.shape, a) for s, a in arrays.items()]
    items.append(("offsets", "I32", (3,), np.array([0, 8, 16], np.int32)))
    return items, fmt.LayerReport(index, True, 0.5, size, size // 2)


def _rewrite(src, dst, **kwargs):
    candidates = {_LAYERS.format(i): i for i in (0, 2, 4)}
    options = dict(force=False, exclude_from_backup=False, log=lambda message: None)
    return fmt.rewrite_checkpoint(
        src, dst, candidates, _fake_pack, 0.10, **{**options, **kwargs}
    )


def _other():
    return ["language_model.model.norm.weight", "language_model.lm_head.weight"]


def _shards(names, split):
    if split:
        return {
            "m-1.safetensors": names[0][:2] + _other(),
            "m-2.safetensors": names[0][2:] + names[2][:3],
            "m-3.safetensors": names[2][3:] + names[4],
        }
    return {
        "m-1.safetensors": names[0] + _other(),
        "m-2.safetensors": names[2],
        "m-3.safetensors": names[4],
    }


def _snapshot(root):
    state = {}
    for path in sorted(root.rglob("*")):
        stat = path.stat()
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""
        state[str(path.relative_to(root))] = (digest, stat.st_mtime_ns, stat.st_size)
    state["."] = (root.stat().st_mtime_ns,)
    return state


def _tensor(root, name):
    headers = fmt.read_checkpoint_headers(root)
    path, info = headers[name]
    return path.read_bytes()[info.begin : info.end]


def test_shard_round_trip_copies_slices_verbatim(tmp_path):
    first = np.arange(10, dtype=np.uint8)
    second = np.arange(6, dtype=np.int32).reshape(2, 3)
    fmt.write_shard(
        tmp_path / "a.safetensors",
        [("x", "U8", (10,), first), ("y", "I32", (2, 3), second)],
        {"format": "mlx"},
    )
    tensors, metadata = fmt.read_header(tmp_path / "a.safetensors")
    assert metadata == {"format": "mlx"}
    assert tensors["y"].shape == (2, 3) and tensors["y"].dtype == "I32"
    assert tensors["x"].begin % 8 == 0
    np.testing.assert_array_equal(
        fmt.read_array(tmp_path / "a.safetensors", tensors["y"]), second
    )
    source = fmt.FileSlice(tmp_path / "a.safetensors", *tensors["y"][2:])
    fmt.write_shard(tmp_path / "b.safetensors", [("z", "I32", (2, 3), source)], {})
    copied, _ = fmt.read_header(tmp_path / "b.safetensors")
    np.testing.assert_array_equal(
        fmt.read_array(tmp_path / "b.safetensors", copied["z"]), second
    )
    assert not list(tmp_path.glob("*.partial"))


def test_write_shard_rejects_wrong_size(tmp_path):
    with pytest.raises(ValueError, match="do not fit"):
        fmt.write_shard(
            tmp_path / "a.safetensors", [("x", "U32", (3,), np.zeros(2, np.uint32))], {}
        )
    assert not list(tmp_path.iterdir())


def test_marker_validation():
    source = {"index_sha256": "0"}
    marker = fmt.make_marker([3, 1], 0.1, source)
    assert fmt.parse_marker({fmt.MARKER: marker}) == fmt.Marker((1, 3), 0.1, source)
    assert fmt.parse_marker({}) is None
    for bad in (
        {**marker, "format": "other"},
        {**marker, "version": 2},
        {**marker, "layers": [3, 1]},
        {**marker, "layers": [1, 1]},
        {**marker, "layers": ["1"]},
        {**marker, "min_saving": "0.1"},
        {**marker, "min_saving": 2},
        {k: v for k, v in marker.items() if k != "min_saving"},
        [],
    ):
        with pytest.raises(ValueError, match=fmt.MARKER):
            fmt.parse_marker({fmt.MARKER: bad})


def test_destination_checks(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    for destination, message in (
        (source, "inside the source"),
        (source / "out", "inside the source"),
        (tmp_path, "contains the source"),
        (source / ".." / "src", "inside the source"),
    ):
        with pytest.raises(ValueError, match=message):
            fmt.check_destination(source, destination, force=True)
    full = tmp_path / "full"
    full.mkdir()
    (full / "old.safetensors").write_bytes(b"x")
    with pytest.raises(ValueError, match="not empty"):
        fmt.check_destination(source, full, force=False)
    fmt.check_destination(source, full, force=True)
    (full / "config.json").write_text(json.dumps({"model_type": "other"}))
    with pytest.raises(ValueError, match="holds another checkpoint"):
        fmt.check_destination(source, full, force=True)
    (full / "config.json").write_text(json.dumps({fmt.MARKER: {}}))
    fmt.check_destination(source, full, force=True)
    fmt.check_destination(source, tmp_path / "new", force=False)
    (tmp_path / "empty").mkdir()
    fmt.check_destination(source, tmp_path / "empty", force=False)


def test_fingerprint_identifies_the_source(tmp_path):
    _write_checkpoint(
        tmp_path,
        {},
        {
            "m-1.safetensors": [
                "language_model.model.norm.weight",
                "language_model.lm_head.weight",
            ]
        },
    )
    found = fmt.source_fingerprint(tmp_path)
    index = (tmp_path / fmt.INDEX_NAME).read_bytes()
    assert found["index_sha256"] == hashlib.sha256(index).hexdigest()
    assert found["revision"] == "abc123"
    assert found["shards"] == [
        {
            "name": "m-1.safetensors",
            "size": (tmp_path / "m-1.safetensors").stat().st_size,
        }
    ]


@pytest.mark.parametrize("split", [False, True])
def test_streaming_keeps_everything_else_and_marks_packed_layers(tmp_path, split):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    layers = {i: _small_bank(i) for i in (0, 2, 4)}
    names = {i: _layer_names(i) for i in layers}
    tensors = _write_checkpoint(src, layers, _shards(names, split))
    before = _snapshot(src)

    reports = _rewrite(src, dst)

    assert _snapshot(src) == before
    assert [(r.index, r.packed) for r in reports] == [(0, True), (2, False), (4, True)]
    config = json.loads((dst / "config.json").read_text())
    marker = fmt.parse_marker(config)
    assert marker.layers == (0, 4) and marker.min_saving == 0.10
    assert marker.source == fmt.source_fingerprint(src)
    assert {k: v for k, v in config.items() if k != fmt.MARKER} == _config()
    found = fmt.read_checkpoint_headers(dst)
    index = json.loads((dst / fmt.INDEX_NAME).read_text())
    assert index["weight_map"] == {n: p.name for n, (p, _) in found.items()}
    assert index["metadata"]["total_size"] == sum(
        i.end - i.begin for _, i in found.values()
    )
    assert found.keys() == tensors.keys() | {
        _LAYERS.format(i) + "offsets" for i in (0, 4)
    }
    for name, array in tensors.items():
        assert _tensor(dst, name) == array.tobytes()
    completed = "m-2.safetensors" if split else "m-1.safetensors"
    assert found[_LAYERS.format(0) + "offsets"][0].name == completed
    for rel, data in _EXTRA.items():
        assert (dst / rel).exists() == (not rel.startswith(".cache"))
        if not rel.startswith(".cache"):
            assert (dst / rel).read_bytes() == data
    assert not list(dst.glob("*.partial"))


def test_streaming_refuses_unsafe_inputs_without_touching_them(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    layers = {i: _small_bank(i) for i in (0, 2, 4)}
    names = {i: _layer_names(i) for i in layers}
    _write_checkpoint(src, layers, _shards(names, False))
    before = _snapshot(src)
    for destination in (src, src / "out", tmp_path):
        with pytest.raises(ValueError):
            _rewrite(src, destination)
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "keep.txt").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        _rewrite(src, tmp_path / "busy")
    assert (tmp_path / "busy" / "keep.txt").read_text() == "x"
    assert _snapshot(src) == before

    index = json.loads((src / fmt.INDEX_NAME).read_text())
    del index["weight_map"][names[0][0]]
    (src / fmt.INDEX_NAME).write_text(json.dumps(index))
    with pytest.raises(ValueError, match="does not match"):
        _rewrite(src, tmp_path / "dst")
    assert not (tmp_path / "dst").exists()


def test_streaming_rejects_converted_sources_and_incomplete_banks(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    layers = {i: _small_bank(i) for i in (0, 2, 4)}
    names = {i: _layer_names(i) for i in layers}
    _write_checkpoint(src, layers, _shards(names, False))
    _rewrite(src, tmp_path / "dst")
    with pytest.raises(ValueError, match="already holds packed experts"):
        _rewrite(tmp_path / "dst", tmp_path / "again")

    short = tmp_path / "short"
    short.mkdir()
    shards = _shards(names, False)
    shards["m-3.safetensors"] = names[4][:3]
    _write_checkpoint(short, layers, shards)
    with pytest.raises(ValueError, match="Incomplete expert banks"):
        _rewrite(short, tmp_path / "out")


def test_force_replaces_stale_shards_in_the_destination(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (dst / "model-00099-of-00099.safetensors").write_bytes(b"stale")
    (dst / "notes.txt").write_text("keep")
    layers = {i: _small_bank(i) for i in (0, 2, 4)}
    names = {i: _layer_names(i) for i in layers}
    _write_checkpoint(src, layers, _shards(names, False))
    _rewrite(src, dst, force=True)
    assert not (dst / "model-00099-of-00099.safetensors").exists()
    assert (dst / "notes.txt").read_text() == "keep"
    assert sorted(p.name for p in dst.glob("*.safetensors")) == [
        "m-1.safetensors",
        "m-2.safetensors",
        "m-3.safetensors",
    ]


def _expected(bank):
    packed = pack_experts(*map(mx.array, bank), min_saving=0.10)
    assert packed is not None
    return [np.asarray(a) for a in packed[:7]], packed


def _check_layer(dst, index, bank):
    expected, packed = _expected(bank)
    for suffix, array in zip(fmt.PACKED_SUFFIXES, expected):
        name = _LAYERS.format(index) + suffix
        assert fmt.read_checkpoint_headers(dst)[name][1].shape == array.shape
        assert _tensor(dst, name) == array.tobytes(), suffix
    up, scales, down = _restore_weights(*packed[:3], packed[4], packed[6])
    keep = np.asarray(packed[6]) >= 0
    np.testing.assert_array_equal(np.asarray(up)[keep], bank[0][keep])
    assert not np.asarray(up)[~keep].any()
    assert (np.asarray(scales)[~keep] == 127).all()
    word = np.zeros(keep.shape[:1] + (896,), np.uint32)
    for k in range(8):
        lane = keep.reshape(-1, 896, 8)[..., k].astype(np.uint32)
        word |= lane * np.uint32(15 << (4 * k))
    np.testing.assert_array_equal(np.asarray(down), bank[2] & word[:, None, :])


@needs_metal
@pytest.mark.parametrize("split", [False, True])
def test_conversion_matches_load_time_packing(tmp_path, split):
    from tests.test_mistral_large5_compact import _bank

    packable, _ = _bank()
    layers = {0: packable, 2: _dense_bank(), 4: packable}
    names = {i: _layer_names(i) for i in layers}
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    tensors = _write_checkpoint(src, layers, _shards(names, split))
    before = _snapshot(src)

    reports = compact_convert.convert(src, dst, log=lambda message: None)

    assert _snapshot(src) == before
    assert [(r.index, r.packed) for r in reports] == [(0, True), (2, False), (4, True)]
    assert fmt.parse_marker(json.loads((dst / "config.json").read_text())).layers == (
        0,
        4,
    )
    found = fmt.read_checkpoint_headers(dst)
    for name in _other() + names[2]:
        assert _tensor(dst, name) == tensors[name].tobytes()
    assert not any(_LAYERS.format(2) + s in found for s in fmt.PACKED_SUFFIXES[4:])
    for index in (0, 4):
        assert found[names[index][0]][1].shape != tensors[names[index][0]].shape
        _check_layer(dst, index, packable)
    assert all(r.after < r.before for r in reports if r.packed)


@needs_metal
def test_conversion_leaves_packable_looking_but_unsafe_layers_dense(tmp_path):
    from tests.test_mistral_large5_compact import _bank

    bank, _ = _bank()
    scales = bank[3].copy()
    scales[-1, -1, -1] = 255
    src = tmp_path / "src"
    src.mkdir()
    _write_checkpoint(
        src, {0: bank[:3] + (scales,)}, {"m-1.safetensors": _layer_names(0) + _other()}
    )
    reports = compact_convert.convert(src, tmp_path / "dst", log=lambda message: None)
    assert [r.packed for r in reports] == [False]
    assert (
        fmt.parse_marker(json.loads((tmp_path / "dst/config.json").read_text())).layers
        == ()
    )


@needs_metal
def test_exactness_check_catches_a_corrupt_packing():
    from tests.test_mistral_large5_compact import _bank

    bank, _ = _bank()
    weights = tuple(map(mx.array, bank))
    packed = pack_experts(*weights, min_saving=0.10)
    assert compact_convert.check_exact(*weights[:3], packed)
    broken = packed[0].at[3, 5].add(1)
    assert not compact_convert.check_exact(*weights[:3], (broken, *packed[1:]))
    swapped = packed[2].at[7].add(1)
    assert not compact_convert.check_exact(
        *weights[:3], (*packed[:2], swapped, *packed[3:])
    )
    segments = packed[5].at[0, 1].add(1)
    assert not compact_convert.check_exact(
        *weights[:3], (*packed[:5], segments, *packed[6:])
    )
    offsets = packed[4].at[1].add(8)
    assert not compact_convert.check_exact(
        *weights[:3], (*packed[:4], offsets, *packed[5:])
    )


@needs_metal
def test_conversion_rejects_inputs_it_cannot_pack(tmp_path):
    from tests.test_mistral_large5_compact import _bank

    src = tmp_path / "src"
    src.mkdir()
    _write_checkpoint(
        src, {0: _bank()[0]}, {"m-1.safetensors": _layer_names(0) + _other()}
    )
    with pytest.raises(ValueError, match="between 0 and 1"):
        compact_convert.convert(src, tmp_path / "a", min_saving=1.5)
    config = _config()
    config["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
    (src / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="no MXFP4 expert layers"):
        compact_convert.convert(src, tmp_path / "b")
    (src / "config.json").write_text(json.dumps({**_config(), "model_type": "llama"}))
    with pytest.raises(ValueError, match="not a Mistral Large 5"):
        compact_convert.convert(src, tmp_path / "c")
    assert not any((tmp_path / name).exists() for name in "abc")
