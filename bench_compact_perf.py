"""Prefill and decode speed of one checkpoint variant, plus a summary across runs.

python bench_compact_perf.py run MODEL LABEL OUT.json
python bench_compact_perf.py summary A.json B.json ...
"""

import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

CHUNK = 2048
PREFILL = (512, 2048, 8192)
PREFILL_REPS = 2
DECODE_CONTEXT = 2048
DECODE_TOKENS = 128
DECODE_REPS = 3


def say(message):
    print(message, flush=True)


def gb(value):
    return round(value / 1e9, 2)


def setup(model_path):
    """Prepare the process as the server does, and refuse a dense fallback."""
    from omlx.patches.mistral_large5.compact import prepare_compaction
    from omlx.process_memory_enforcer import (
        _apply_metal_wired_limit,
        get_effective_metal_cap_bytes,
    )
    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    maybe_apply_pre_load_patches(model_path, None, for_vlm=True)
    applied, _ = _apply_metal_wired_limit(get_effective_metal_cap_bytes())
    if applied:
        say(f"wired limit {gb(applied)} GB")
    else:
        say(
            "WARNING: iogpu.wired_limit_mb is unset; the model may be paged and "
            "decode will be far below server speed"
        )
    # Without a passing canary every path falls back to dense experts, which does
    # not fit next to anything else in 256 GB.
    plans = prepare_compaction()
    if len(plans) != 4:
        say(f"compact canary did not pass ({len(plans)} of 4 plans); not loading")
        sys.exit(2)


def prefill(model, ids):
    cache = model.language_model.make_cache()
    for start in range(0, ids.shape[1], CHUNK):
        last = model(ids[:, start : start + CHUNK], cache=cache).logits[:, -1]
        mx.eval(last)
    return last, cache


def decode(model, ids, steps):
    last, cache = prefill(model, ids)
    token = mx.argmax(last, axis=-1)
    mx.eval(token)
    tokens = []
    started = time.monotonic()
    for _ in range(steps):
        last = model(token.reshape(1, 1), cache=cache).logits[:, -1]
        token = mx.argmax(last, axis=-1)
        mx.eval(token)
        tokens.append(int(token.item()))
    return steps / (time.monotonic() - started), tokens


def run(model_path, label, out):
    from omlx.patches.mistral_large5 import loading

    setup(model_path)
    result = {"label": label, "model": model_path}
    say(f"[{label}] loading {model_path}")
    mx.reset_peak_memory()
    started = time.monotonic()
    model, _ = loading.load(model_path)
    result["load_s"] = round(time.monotonic() - started, 1)
    result["load_peak_gb"] = gb(mx.get_peak_memory())
    result["resident_gb"] = gb(mx.get_active_memory())
    say(
        f"[{label}] load {result['load_s']} s, peak {result['load_peak_gb']} GB, "
        f"resident {result['resident_gb']} GB"
    )

    rng = np.random.default_rng(7)

    def prompt(n):
        return mx.array(rng.integers(1000, 100000, size=(1, n)), dtype=mx.int32)

    say(f"[{label}] warmup")
    speed, _ = decode(model, prompt(512), 16)
    say(f"[{label}] warmup decode {speed:.2f} tok/s")
    if speed < 2:
        say(f"[{label}] decode is far too slow to benchmark; stopping")
        sys.exit(3)
    mx.clear_cache()
    mx.reset_peak_memory()

    result["prefill_tok_s"] = {}
    for n in PREFILL:
        speeds = []
        for rep in range(PREFILL_REPS):
            ids = prompt(n)
            started = time.monotonic()
            prefill(model, ids)
            speeds.append(n / (time.monotonic() - started))
            mx.clear_cache()
            say(f"[{label}] prefill {n:>5} rep {rep + 1}: {speeds[-1]:8.1f} tok/s")
        result["prefill_tok_s"][str(n)] = round(statistics.median(speeds), 1)

    rng = np.random.default_rng(11)
    context = prompt(DECODE_CONTEXT)
    speeds = []
    for rep in range(DECODE_REPS):
        speed, tokens = decode(model, context, DECODE_TOKENS)
        speeds.append(speed)
        mx.clear_cache()
        say(
            f"[{label}] decode {DECODE_TOKENS} tokens rep {rep + 1}: {speed:6.2f} tok/s"
        )
    result["decode_tok_s"] = round(statistics.median(speeds), 2)
    result["decode_tokens"] = tokens
    result["peak_during_bench_gb"] = gb(mx.get_peak_memory())
    with open(out, "w") as handle:
        json.dump(result, handle, indent=1)
    say(f"[{label}] saved {out}")


def summary(paths):
    runs = [json.loads(Path(p).read_text()) for p in paths]
    sizes = list(runs[0]["prefill_tok_s"])
    head = ["variant", "load s", "load peak", "resident", "bench peak"]
    head += [f"prefill {n}" for n in sizes] + ["decode tok/s", "tokens = first"]
    say(" | ".join(head))
    for r in runs:
        row = [
            r["label"],
            r["load_s"],
            r["load_peak_gb"],
            r["resident_gb"],
            r["peak_during_bench_gb"],
        ]
        row += [r["prefill_tok_s"][n] for n in sizes]
        row += [r["decode_tok_s"], r["decode_tokens"] == runs[0]["decode_tokens"]]
        say(" | ".join(str(v) for v in row))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        summary(sys.argv[2:])
