# SPDX-License-Identifier: Apache-2.0
"""Low-peak-memory checkpoint loader for Mistral Large 5 (NemoChonk)."""

import json
import logging
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..._version import __version__ as omlx_version
from ...custom_kernels.nax import is_nax_available
from ...settings import resolve_default_base_path
from ..deepseek_v41.loading import _load_shard
from ..mlx_lm_mtp import get_mtp_depth, is_mtp_active, is_mtp_depth_fixed
from .compact import (
    CompactSwitch,
    _restore_weights,
    canary_plans,
    pack_available,
    prefill_ready,
    prepare_compaction,
)
from .compact_format import (
    PACKED_SUFFIXES,
    Marker,
    layer_prefix,
    packed_specs,
    parse_marker,
    read_array,
    read_checkpoint_headers,
)
from .config import ModelConfig
from .model import Model
from .processing import load_processor

logger = logging.getLogger(__name__)


def _quantize_model_for_weights(
    model: nn.Module, weights: dict[str, mx.array], config: ModelConfig
) -> None:
    quantization = config.quantization
    if quantization is None:
        return
    default_spec = {
        k: quantization[k] for k in ("group_size", "bits", "mode") if k in quantization
    }

    def predicate(path: str, _module: nn.Module) -> bool | dict[str, Any]:
        if f"{path}.scales" not in weights:
            return False
        return quantization.get(path, default_spec)

    nn.quantize(model, class_predicate=predicate)


def _compact_candidates(config: ModelConfig) -> dict[str, int]:
    text = config.text_config
    quant = config.quantization
    if (
        not quant
        or text.moe_latent_size != 1536
        or text.moe_intermediate_size != 7168
        or text.activation_tanh_clamp_scale != 16.0
        or text.num_experts_per_tok != 10
        or text.n_routed_experts != 512
    ):
        return {}
    spec = {"mode": "mxfp4", "group_size": 32, "bits": 4}
    default = {key: quant.get(key) for key in spec}
    candidates = {}
    for i, ffn in enumerate(text.ffn_layer_types):
        if ffn != "moe":
            continue
        prefix = f"language_model.model.layers.{i}.mlp.switch_mlp."
        if all(quant.get(prefix + name, default) == spec for name in ("w1", "w2")):
            candidates[prefix] = i
    return candidates


def _packed_layers(
    model_path: Path, config: ModelConfig, marker: Marker
) -> dict[int, tuple[int, int]]:
    """Packed rows and widest expert of each marked layer, read from the headers.

    Raises if the marker and the tensors on disk disagree about which layers are
    packed or about any shape.
    """
    candidates = {i: prefix for prefix, i in _compact_candidates(config).items()}
    headers = read_checkpoint_headers(model_path)
    experts = config.text_config.n_routed_experts
    layers = {}
    for index in marker.layers:
        if index not in candidates:
            raise ValueError(
                f"compact_experts lists layer {index}, which is not an MXFP4 "
                "expert layer of this model"
            )
        prefix = candidates[index]
        missing = [s for s in PACKED_SUFFIXES if prefix + s not in headers]
        if missing:
            raise ValueError(f"Layer {index} is marked packed but lacks {missing}")
        rows = headers[prefix + "w1.weight"][1].shape[0]
        for suffix, (dtype, shape) in packed_specs(rows, experts).items():
            info = headers[prefix + suffix][1]
            if (info.dtype, info.shape) != (dtype, shape):
                raise ValueError(
                    f"Layer {index}: {suffix} is {info.dtype}{list(info.shape)}, "
                    f"expected {dtype}{list(shape)}"
                )
        offsets = read_array(*headers[prefix + "offsets"])
        widths = np.diff(offsets)
        if (
            offsets[0] != 0
            or offsets[-1] != rows
            or widths.min() < 0
            or (widths % 8).any()
        ):
            raise ValueError(
                f"Layer {index}: offsets do not describe {rows} packed rows"
            )
        layers[index] = (rows, int(widths.max()))
    for index, prefix in candidates.items():
        if index not in layers and prefix + "offsets" in headers:
            raise ValueError(
                f"Layer {index} holds packed experts but compact_experts omits it"
            )
    return layers


def _canary_path() -> Path:
    return resolve_default_base_path() / "cache" / "mistral_large5_compact_canary.json"


def _compact_plans() -> frozenset:
    """Prefill plans the packed kernels may serve; empty when they must not run.

    A passing or failing verdict of the load-time checks is kept per MLX
    version, oMLX version and GPU, so a later load on the same stack skips
    them. A check that cannot run is not recorded.
    """
    if not (mx.default_device() == mx.gpu and is_nax_available()):
        return frozenset()
    if not prefill_ready():
        logger.warning("Compact MXFP4 kernels need the M5 gather_qmm reroute first")
        return frozenset()
    info = mx.device_info()
    key = json.dumps(
        [
            mx.__version__,
            omlx_version,
            info.get("device_name"),
            info.get("architecture"),
        ]
    )
    path = _canary_path()
    try:
        verdicts = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        verdicts = {}
    if key in verdicts:
        if not verdicts[key]:
            logger.warning(
                "Compact MXFP4 check failed on an earlier load; delete %s to retry",
                path,
            )
        return canary_plans() if verdicts[key] else frozenset()
    failed = False
    try:
        plans = prepare_compaction()
    except (RuntimeError, ValueError) as exc:
        logger.warning("Compact MXFP4 check failed: %s", exc)
        plans = frozenset()
        failed = True
    except (ImportError, OSError) as exc:
        logger.warning("Compact MXFP4 check could not run: %s", exc)
        return frozenset()
    if not plans and not failed:
        return plans
    verdicts[key] = bool(plans)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        partial.write_text(json.dumps(verdicts), encoding="utf-8")
        os.replace(partial, path)
    except OSError as exc:
        logger.warning("Could not record the compact MXFP4 check in %s: %s", path, exc)
    return plans


def _restore_dense(
    weights: dict[str, mx.array], layers: dict[int, tuple[int, int]]
) -> None:
    """Replace packed expert tensors with the dense banks they encode."""
    if mx.default_device() != mx.gpu:
        raise RuntimeError("Packed expert layers need a GPU to be unpacked")
    for index in layers:
        prefix = layer_prefix(index)
        packed = {suffix: weights.pop(prefix + suffix) for suffix in PACKED_SUFFIXES}
        up, scales, down = _restore_weights(
            packed["w1.weight"],
            packed["w1.scales"],
            packed["w2.weight"],
            packed["offsets"],
            packed["ranks"],
        )
        mx.eval(up, scales, down)
        weights[prefix + "w1.weight"] = up
        weights[prefix + "w1.scales"] = scales
        weights[prefix + "w2.weight"] = down
        weights[prefix + "w2.scales"] = packed["w2.scales"]


def _reserve_fallback_scratch(language: Any) -> None:
    # Keep the full one-layer charge for unsupported fallback inputs.
    workspace = 512 * 7168 * (2 * 192 * 4 + 48)
    language._omlx_prefill_scratch_bytes = (
        getattr(language, "_omlx_prefill_scratch_bytes", 0) + workspace
    )
    language._omlx_prefill_scratch_min_tokens = 1


_VISION_WEIGHT_PREFIXES = ("vision_tower.", "multi_modal_projector.")


def load(
    path: str | Path,
    *,
    trust_remote_code: bool = False,
    lazy: bool = False,
    load_mtp: bool = False,
    load_vision: bool = True,
    **kwargs: Any,
) -> tuple[Model, Any]:
    """Load a converted Mistral Large 5 MLX checkpoint and its processor."""
    del kwargs
    model_path = Path(path)
    config_path = model_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_path}")
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    config = ModelConfig.from_dict(raw_config)
    if not load_vision:
        config.vision_config = None

    model = Model(config)
    marker = parse_marker(raw_config)
    packed_layers = _packed_layers(model_path, config, marker) if marker else {}
    plans = _compact_plans() if packed_layers else frozenset()

    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {model_path}")

    mtp_requested = bool(load_mtp or is_mtp_active())
    skipped = () if load_vision else _VISION_WEIGHT_PREFIXES
    if not mtp_requested:
        skipped += ("language_model.mtp.",)
    weights: dict[str, mx.array] = {}
    has_mtp_weights = False
    pending = (
        _compact_candidates(config)
        if marker is None and not lazy and mx.default_device() == mx.gpu
        else {}
    )
    checked_plans = frozenset()
    if pending:
        try:
            if is_nax_available():
                checked_plans = prepare_compaction()
        except (RuntimeError, ValueError, ImportError, OSError) as exc:
            logger.warning(
                "Compact MXFP4 check failed; using original weights: %s", exc
            )
        if not checked_plans:
            pending = {}
    packed = {}
    for shard in shards:
        values = mx.load(str(shard)) if lazy else _load_shard(shard, skipped)
        if (pending or packed) and weights.keys() & values.keys():
            raise ValueError("Duplicate tensor names across checkpoint shards")
        for key in values:
            if key.startswith("language_model.mtp."):
                if mtp_requested:
                    has_mtp_weights = True
                    weights[key] = values[key]
                continue
            if not load_vision and key.startswith(_VISION_WEIGHT_PREFIXES):
                continue
            weights[key] = values[key]
        del values
        if pending:
            packed.update(pack_available(weights, pending))

    if mtp_requested and has_mtp_weights:
        model.language_model.attach_mtp()

    weights = model.sanitize(weights)
    _quantize_model_for_weights(model, weights, config)
    if packed_layers and not plans:
        logger.warning(
            "Compact MXFP4 kernels are unavailable; unpacking %d expert layers "
            "to dense weights",
            len(packed_layers),
        )
        _restore_dense(weights, packed_layers)
    elif packed_layers:
        for index, (rows, cap) in packed_layers.items():
            mlp = model.language_model.model.layers[index].mlp
            mlp.switch_mlp = CompactSwitch.empty(mlp.switch_mlp, rows, cap, plans)
        _reserve_fallback_scratch(model.language_model)
        logger.info("Loaded packed MXFP4 experts in %d layers", len(packed_layers))
    for index, tensors in packed.items():
        switch = model.language_model.model.layers[index].mlp.switch_mlp
        switch.w1.weight, switch.w1.scales, switch.w2.weight = tensors[:3]
    model.load_weights(list(weights.items()), strict=True)
    for index, tensors in packed.items():
        mlp = model.language_model.model.layers[index].mlp
        mlp.switch_mlp = CompactSwitch(mlp.switch_mlp, *tensors[4:], checked_plans)
    if packed:
        _reserve_fallback_scratch(model.language_model)
        logger.info("Compacted exact-zero MXFP4 experts in %d layers", len(packed))
    if not lazy:
        mx.eval(model.parameters())
    model.eval()
    model.language_model.configure_mtp(
        mtp_requested and has_mtp_weights,
        get_mtp_depth(),
        depth_fixed=is_mtp_depth_fixed(),
    )

    processor = load_processor(model_path, trust_remote_code=trust_remote_code)
    return model, processor
