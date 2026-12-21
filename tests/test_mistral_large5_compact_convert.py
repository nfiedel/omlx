# SPDX-License-Identifier: Apache-2.0
"""Offline packing of exact-zero MXFP4 expert channels into a new checkpoint."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from omlx.patches.mistral_large5 import compact_format as fmt

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from omlx.custom_kernels.nax import is_nax_available
    from omlx.patches.mistral_large5 import compact, compact_convert, loading
    from omlx.patches.mistral_large5.compact import _restore_weights
    from omlx.patches.mistral_large5.compact_pack import pack_experts
    from omlx.patches.mistral_large5.config import ModelConfig
    from omlx.patches.mistral_large5.model import Model
except ImportError:
    mx = None

needs_metal = pytest.mark.skipif(
    mx is None or not mx.metal.is_available(), reason="requires MLX Metal"
)
needs_nax = pytest.mark.skipif(
    mx is None or not mx.metal.is_available() or not is_nax_available(),
    reason="requires a NAX GPU",
)
needs_mlx = pytest.mark.skipif(mx is None, reason="requires MLX")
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


def _prefix(index=2):
    return _LAYERS.format(index)


def _moe_source(tmp_path, experts=16):
    """A small model whose MoE layer has the real expert dimensions."""
    from tests.test_mistral_large5 import _tiny_config
    from tests.test_mistral_large5_compact import _bank

    cfg = _tiny_config()
    text = cfg.text_config
    text.moe_latent_size, text.moe_intermediate_size = 1536, 7168
    text.n_routed_experts, text.num_experts_per_tok = experts, 10
    spec = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    model = Model(cfg)
    nn.quantize(
        model,
        class_predicate=lambda path, module: (
            spec if path in (_prefix() + "w1", _prefix() + "w2") else False
        ),
    )
    bank, _ = _bank()
    bank = tuple(np.tile(a, (experts // 2, 1, 1)) for a in bank)
    params = dict(tree_flatten(model.parameters()))
    for suffix, array in zip(fmt.DENSE_SUFFIXES, bank):
        params[_prefix() + suffix] = mx.array(array)
    src = tmp_path / "src"
    src.mkdir()
    shard = src / "model-00001-of-00001.safetensors"
    mx.save_safetensors(str(shard), params, {"format": "mlx"})
    headers, _ = fmt.read_header(shard)
    index = {
        "metadata": {"total_size": sum(i.end - i.begin for i in headers.values())},
        "weight_map": {name: shard.name for name in headers},
    }
    (src / fmt.INDEX_NAME).write_text(json.dumps(index))
    (src / "config.json").write_text(
        json.dumps({**cfg.to_dict(), "quantization": spec})
    )
    return src, bank


@pytest.fixture
def small_moe(tmp_path, monkeypatch):
    src, bank = _moe_source(tmp_path)
    layers = {_prefix(): 2}
    monkeypatch.setattr(compact_convert, "_compact_candidates", lambda cfg: layers)
    monkeypatch.setattr(loading, "_compact_candidates", lambda cfg: layers)
    monkeypatch.setattr(loading, "load_processor", lambda *a, **k: None)
    monkeypatch.setattr(loading, "_canary_path", lambda: tmp_path / "canary.json")
    dst = tmp_path / "dst"
    compact_convert.convert(src, dst, log=lambda message: None)
    return SimpleNamespace(src=src, dst=dst, bank=bank, canary=tmp_path / "canary.json")


def _assert_restores(bank, ranks, up, scales, down):
    keep = ranks >= 0
    np.testing.assert_array_equal(np.asarray(up)[keep], bank[0][keep])
    assert not np.asarray(up)[~keep].any()
    np.testing.assert_array_equal(np.asarray(scales)[keep], bank[1][keep])
    assert (np.asarray(scales)[~keep] == 127).all()
    word = np.zeros(keep.shape[:1] + (896,), np.uint32)
    for k in range(8):
        lane = keep.reshape(-1, 896, 8)[..., k].astype(np.uint32)
        word |= lane * np.uint32(15 << (4 * k))
    np.testing.assert_array_equal(np.asarray(down), bank[2] & word[:, None, :])


def _switch(model):
    return model.language_model.model.layers[2].mlp.switch_mlp


def _marked(directory):
    raw = json.loads((directory / "config.json").read_text())
    return ModelConfig.from_dict(raw), fmt.parse_marker(raw)


@needs_nax
@pytest.mark.parametrize("lazy", [False, True])
def test_converted_checkpoint_loads_packed_layers(small_moe, lazy):
    headers = fmt.read_checkpoint_headers(small_moe.dst)
    rows = headers[_prefix() + "w1.weight"][1].shape[0]
    model, _ = loading.load(small_moe.dst, lazy=lazy)
    switch = _switch(model)
    assert type(switch) is compact.CompactSwitch
    assert switch.w1.weight.shape == (rows, 192)
    assert switch.ranks.shape == (16, 7168)
    assert switch.cap == np.diff(np.asarray(switch.offsets)).max()
    restored = compact._restore_weights(
        switch.w1.weight,
        switch.w1.scales,
        switch.w2.weight,
        switch.offsets,
        switch.ranks,
    )
    _assert_restores(small_moe.bank, np.asarray(switch.ranks), *restored)
    workspace = 512 * 7168 * (2 * 192 * 4 + 48)
    assert model.language_model._omlx_prefill_scratch_bytes >= workspace


@needs_nax
def test_canary_verdict_is_reused_by_the_next_load(small_moe, monkeypatch):
    calls = []

    def prepare():
        calls.append(1)
        return compact.canary_plans()

    monkeypatch.setattr(loading, "prepare_compaction", prepare)
    for _ in range(2):
        switch = _switch(loading.load(small_moe.dst)[0])
        assert type(switch) is compact.CompactSwitch
        assert switch._checked_plans == compact.canary_plans()
    assert len(calls) == 1
    assert list(json.loads(small_moe.canary.read_text()).values()) == [True]
    monkeypatch.setattr(loading, "omlx_version", "other")
    loading.load(small_moe.dst)
    assert len(calls) == 2


@needs_nax
def test_canary_that_cannot_run_is_not_remembered(small_moe, monkeypatch):
    calls = []

    def prepare():
        calls.append(1)
        return frozenset()

    monkeypatch.setattr(loading, "prepare_compaction", prepare)
    for _ in range(2):
        assert (
            type(_switch(loading.load(small_moe.dst)[0])) is not compact.CompactSwitch
        )
    assert len(calls) == 2
    assert not small_moe.canary.exists()


@needs_nax
def test_canary_needs_the_m5_reroute(tmp_path, monkeypatch):
    monkeypatch.setattr(loading, "_canary_path", lambda: tmp_path / "canary.json")
    monkeypatch.setattr(loading, "prefill_ready", lambda: False)
    monkeypatch.setattr(
        loading,
        "prepare_compaction",
        lambda: pytest.fail("checked without the reroute"),
    )
    assert loading._compact_plans() == frozenset()
    assert not (tmp_path / "canary.json").exists()


@needs_nax
def test_failed_canary_unpacks_dense_experts_and_is_remembered(
    small_moe, monkeypatch, caplog
):
    calls = []

    def prepare():
        calls.append(1)
        raise RuntimeError("forced canary failure")

    monkeypatch.setattr(loading, "prepare_compaction", prepare)
    ranks = fmt.read_array(
        *fmt.read_checkpoint_headers(small_moe.dst)[_prefix() + "ranks"]
    )
    for _ in range(2):
        switch = _switch(loading.load(small_moe.dst)[0])
        assert type(switch) is compact.SwitchClampedReLU2MLP
        assert switch.w1.weight.shape == (16, 7168, 192)
        assert switch.w2.weight.shape == (16, 1536, 896)
        _assert_restores(
            small_moe.bank, ranks, switch.w1.weight, switch.w1.scales, switch.w2.weight
        )
    assert len(calls) == 1
    assert list(json.loads(small_moe.canary.read_text()).values()) == [False]
    assert "unpacking 1 expert layers" in caplog.text


@needs_metal
def test_marker_must_match_the_tensors(small_moe):
    config, marker = _marked(small_moe.dst)
    rows = fmt.read_checkpoint_headers(small_moe.dst)[_prefix() + "w1.weight"][1].shape[
        0
    ]
    assert loading._packed_layers(small_moe.dst, config, marker)[2][0] == rows
    with pytest.raises(ValueError, match="not an MXFP4 expert layer"):
        loading._packed_layers(small_moe.dst, config, marker._replace(layers=(0,)))
    with pytest.raises(ValueError, match="omits it"):
        loading._packed_layers(small_moe.dst, config, marker._replace(layers=()))
    with pytest.raises(ValueError, match="lacks"):
        loading._packed_layers(small_moe.src, config, marker)


@needs_metal
def test_tensor_shapes_and_offsets_must_match_the_marker(small_moe, tmp_path):
    config, marker = _marked(small_moe.dst)
    shard = next(small_moe.dst.glob("*.safetensors"))
    tensors, metadata = fmt.read_header(shard)

    def broken(edit):
        items = []
        for name, info in tensors.items():
            item = (
                name,
                info.dtype,
                info.shape,
                fmt.FileSlice(shard, info.begin, info.end),
            )
            items.append(edit(item, info) or item)
        target = tmp_path / "broken"
        target.mkdir(exist_ok=True)
        fmt.write_shard(target / shard.name, items, metadata)
        return target

    def short_ranks(item, info):
        if item[0].endswith("switch_mlp.ranks"):
            shape = (info.shape[0] - 1, info.shape[1])
            end = info.begin + nbytes(shape)
            return item[0], info.dtype, shape, fmt.FileSlice(shard, info.begin, end)

    def nbytes(shape):
        return 4 * shape[0] * shape[1]

    def long_offsets(item, info):
        if item[0].endswith("switch_mlp.offsets"):
            data = fmt.read_array(shard, info)
            data[-1] += 8
            return item[0], info.dtype, info.shape, data

    with pytest.raises(ValueError, match="ranks is I32"):
        loading._packed_layers(broken(short_ranks), config, marker)
    with pytest.raises(ValueError, match="offsets do not describe"):
        loading._packed_layers(broken(long_offsets), config, marker)


@needs_nax
@pytest.mark.slow
def test_three_loads_agree_bitwise(tmp_path):
    from tests.test_mistral_large5_compact import _bank

    experts = 512
    bank = tuple(np.tile(a, (experts // 2, 1, 1)) for a in _bank()[0])
    arrays = dict(zip(fmt.DENSE_SUFFIXES, map(mx.array, bank)))
    plans = compact.canary_plans()

    def quantized():
        module = compact.SwitchClampedReLU2MLP(1536, 7168, experts, 16.0)
        nn.quantize(module, group_size=32, bits=4, mode="mxfp4")
        return module

    packed = pack_experts(*arrays.values(), min_saving=0.10)
    inner = quantized()
    inner.w1.weight, inner.w1.scales, inner.w2.weight = packed[:3]
    inner.w2.scales = arrays["w2.scales"]
    load_time = compact.CompactSwitch(inner, *packed[4:], plans)

    src = tmp_path / "src"
    src.mkdir()
    names = [_prefix() + s for s in fmt.DENSE_SUFFIXES]
    _write_checkpoint(
        src, {2: bank}, {"model-00001-of-00001.safetensors": names + _other()}
    )
    compact_convert.convert(src, tmp_path / "dst", log=lambda message: None)
    config, marker = _marked(tmp_path / "dst")
    ((rows, cap),) = loading._packed_layers(tmp_path / "dst", config, marker).values()
    shard = next((tmp_path / "dst").glob("*.safetensors"))

    def converted(lazy):
        weights = mx.load(str(shard)) if lazy else loading._load_shard(shard)
        switch = compact.CompactSwitch.empty(quantized(), rows, cap, plans)
        mine = [
            (n.removeprefix(_prefix()), a)
            for n, a in weights.items()
            if n.startswith(_prefix())
        ]
        switch.load_weights(mine)
        return switch

    switches = (load_time, converted(False), converted(True))
    for switch in switches:
        switch.eval()
    rng = np.random.default_rng(5)
    cases = (
        (1, plans, "decode"),
        (2, plans, "decode"),
        (205, plans, "prefill"),
        (205, frozenset(), "expanded"),
    )
    for tokens, checked, route in cases:
        x = mx.array(rng.standard_normal((1, tokens, 1536)), dtype=mx.bfloat16)
        routes = np.stack([rng.permutation(experts)[:10] for _ in range(tokens)])[None]
        indices = mx.array(routes, dtype=mx.uint32)
        scores = mx.array(rng.random((1, tokens, 10)), dtype=mx.float32)
        outputs = []
        for switch in switches:
            switch._checked_plans = checked
            with (
                patch.object(
                    compact.CompactSwitch,
                    "_prefill",
                    autospec=True,
                    side_effect=compact.CompactSwitch._prefill,
                ) as prefill,
                patch.object(
                    compact.CompactSwitch,
                    "_expanded",
                    autospec=True,
                    side_effect=compact.CompactSwitch._expanded,
                ) as expanded,
            ):
                outputs.append(switch(x, indices, scores, weighted_sum=True))
            assert prefill.called == (route == "prefill"), route
            assert expanded.called == (route == "expanded"), route
        assert mx.array_equal(outputs[0], outputs[1]).item(), route
        assert mx.array_equal(outputs[0], outputs[2]).item(), route
