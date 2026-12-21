"""One expert layer, dense vs packed: kernel time across token counts and dead fractions.

  python bench_compact_layer.py ORIGINAL_MODEL OUT.json [LAYER ...]

Reads each layer's dense MXFP4 bank from the original checkpoint, packs it with
min_saving=0, and times the stock switch module against CompactSwitch on the
same inputs, called as the MoE block calls it (weighted sum of top-10 routes).
Routing is uniform random top-10 of 512 experts, the same for every layer.
"""

import gc
import json
import statistics
import sys
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn

from bench_compact_perf import setup

TOKENS = (1, 2, 4, 8, 16, 32, 64, 128, 204, 256, 512, 1024, 2048, 4096, 8192)
LAYERS = (9, 3, 13, 8, 5, 19, 23, 25, 28)
EXPERTS = 512
DENSE_EXPERT_BYTES = 7168 * (192 * 4 + 48) + 1536 * (896 * 4 + 224)


def say(message):
    print(message, flush=True)


def timed(call):
    for _ in range(3):
        mx.eval(call())
    count, started = 0, time.perf_counter()
    while count < 5 or time.perf_counter() - started < 0.25:
        mx.eval(call())
        count += 1
    return (time.perf_counter() - started) / count


def inputs(tokens):
    key = mx.random.key(tokens)
    kx, kr, ks = mx.random.split(key, 3)
    x = (mx.random.normal((1, tokens, 1536), key=kx) * 0.5).astype(mx.bfloat16)
    noise = mx.random.uniform(shape=(1, tokens, EXPERTS), key=kr)
    indices = mx.argpartition(-noise, kth=9, axis=-1)[..., :10].astype(mx.uint32)
    scores = mx.random.uniform(shape=(1, tokens, 10), key=ks).astype(mx.float32)
    scores = scores / scores.sum(axis=-1, keepdims=True)
    mx.eval(x, indices, scores)
    return x, indices, scores


def module(compact):
    switch = compact.SwitchClampedReLU2MLP(1536, 7168, EXPERTS, 16.0)
    nn.quantize(switch, group_size=32, bits=4, mode="mxfp4")
    switch.eval()
    return switch


def main(model_path, out, layers):
    setup(model_path)
    from omlx.patches.mistral_large5 import compact
    from omlx.patches.mistral_large5.compact_format import (
        DENSE_SUFFIXES,
        layer_prefix,
        read_array,
        read_checkpoint_headers,
    )
    from omlx.patches.mistral_large5.compact_pack import pack_experts

    plans = compact.canary_plans()
    headers = read_checkpoint_headers(model_path)
    cases = {t: inputs(t) for t in TOKENS}
    results = []
    for layer in layers:
        prefix = layer_prefix(layer)
        say(f"layer {layer}: reading dense bank")
        bank = [mx.array(read_array(*headers[prefix + s])) for s in DENSE_SUFFIXES]
        dense = module(compact)
        dense.w1.weight, dense.w1.scales, dense.w2.weight, dense.w2.scales = bank
        packed_arrays = pack_experts(*bank, min_saving=0.0)
        if packed_arrays is None:
            say(f"layer {layer}: does not pack; skipped")
            continue
        inner = module(compact)
        inner.w1.weight, inner.w1.scales, inner.w2.weight = packed_arrays[:3]
        inner.w2.scales = bank[3]
        packed = compact.CompactSwitch(inner, *packed_arrays[4:], plans)
        packed.eval()
        ranks = packed_arrays[6]
        dead = (ranks < 0).sum().item() / ranks.size
        widths = (packed_arrays[4][1:] - packed_arrays[4][:-1]).tolist()
        say(
            f"layer {layer}: {dead:.1%} dead channels, packed rows {sum(widths)} "
            f"of {EXPERTS * 7168}"
        )
        say(
            f"{'tokens':>6} {'path':>6} {'dense ms':>9} {'packed ms':>9} {'speedup':>8} "
            f"{'dense GB/s':>10} {'packed GB/s':>11} exact"
        )
        rows = []
        for tokens in TOKENS:
            x, indices, scores = cases[tokens]
            rows_routed = tokens * 10
            if compact._use_qmv(rows_routed, EXPERTS):
                path = "decode"
            elif compact._prefill_plan(rows_routed, EXPERTS) in plans:
                path = "nax"
            else:
                path = "expand"
            d_out = dense(x, indices, scores, weighted_sum=True)
            p_out = packed(x, indices, scores, weighted_sum=True)
            exact = mx.array_equal(d_out.view(mx.uint16), p_out.view(mx.uint16)).item()
            diff = (
                mx.abs(d_out.astype(mx.float32) - p_out.astype(mx.float32)).max().item()
            )
            times = {"dense": [], "packed": []}
            for _ in range(2):
                for name, switch in (("dense", dense), ("packed", packed)):
                    call = partial(switch, x, indices, scores, weighted_sum=True)
                    times[name].append(timed(call))
            t_dense, t_packed = min(times["dense"]), min(times["packed"])
            used = sorted(set(indices.reshape(-1).tolist()))
            dense_bytes = len(used) * DENSE_EXPERT_BYTES
            packed_bytes = sum(
                widths[e] * (192 * 4 + 48 + 192 * 4) + 1536 * 224 for e in used
            )
            row = {
                "tokens": tokens,
                "path": path,
                "experts_used": len(used),
                "dense_ms": round(t_dense * 1e3, 4),
                "packed_ms": round(t_packed * 1e3, 4),
                "speedup": round(t_dense / t_packed, 3),
                "dense_gbs": round(dense_bytes / t_dense / 1e9, 1),
                "packed_gbs": round(packed_bytes / t_packed / 1e9, 1),
                "bytes_ratio": round(packed_bytes / dense_bytes, 3),
                "exact": exact,
                "max_abs_diff": diff,
            }
            rows.append(row)
            say(
                f"{tokens:>6} {path:>6} {row['dense_ms']:>9.3f} {row['packed_ms']:>9.3f} "
                f"{row['speedup']:>7.2f}x {row['dense_gbs']:>10.0f} {row['packed_gbs']:>11.0f} "
                f"{'yes' if exact else f'no ({diff:.2g})'}"
            )
        results.append({"layer": layer, "dead": dead, "rows": rows})
        with open(out, "w") as handle:
            json.dump(results, handle, indent=1)
        del bank, dense, inner, packed, packed_arrays
        gc.collect()
        mx.clear_cache()

    say("\nSpeedup of packed over dense (time ratio, >1 is faster), by dead fraction:")
    say("tokens " + " ".join(f"{r['dead']:>6.1%}" for r in results))
    for i, tokens in enumerate(TOKENS):
        say(
            f"{tokens:>6} "
            + " ".join(f"{r['rows'][i]['speedup']:>6.2f}" for r in results)
        )
    exact = all(row["exact"] for r in results for row in r["rows"])
    say(
        f"\nPacked output bitwise equal to dense in every case: {'yes' if exact else 'NO'}"
    )
    say(
        "Packed bytes / dense bytes at 2048 tokens: "
        + ", ".join(
            f"L{r['layer']} {statistics.fmean([w['bytes_ratio'] for w in r['rows'] if w['tokens'] == 2048]):.2f}"
            for r in results
        )
    )
    say(f"saved {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(a) for a in sys.argv[3:]] or list(LAYERS))
