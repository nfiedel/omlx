"""Distribution of exact-zero (dead) intermediate channels in MXFP4 expert banks.

  python bench_compact_dead_channels.py MODEL_DIR [LAYER ...]

A channel c of expert e is dead when every row of w2[e] holds a zero code
(nibble 0 or 8) in column c. Read-only; needs numpy only, no GPU. LAYER may be
a layer index or "mtp" for the MTP head's expert bank.
"""

import sys
import time
from math import comb

import numpy as np

from omlx.patches.mistral_large5.compact_format import (
    layer_prefix,
    read_checkpoint_headers,
)

E, C, ROWS = 512, 7168, 1536
GROUPS = (16, 32, 64, 128)
DENSE_EXPERT = C * (192 * 4 + 48) + ROWS * (896 * 4 + 224)


def dead_mask(path, info):
    w2 = np.memmap(path, dtype=np.uint32, mode="r", offset=info.begin, shape=info.shape)
    dead = np.empty((E, C), dtype=bool)
    for e in range(E):
        word = np.bitwise_or.reduce(w2[e], axis=0)  # (896,)
        nibbles = (word[:, None] >> (4 * np.arange(8, dtype=np.uint32))) & 7
        dead[e] = (nibbles == 0).reshape(-1)
    return dead


def random_all_dead(dead_counts, g):
    # Hypergeometric: chance a fixed group of g channels is all dead, per expert.
    return np.mean([comb(int(d), g) / comb(C, g) for d in dead_counts])


def runs(row):
    padded = np.concatenate([[False], row, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return edges[1::2] - edges[::2]


def report(layer, dead):
    counts = dead.sum(axis=1)
    live = C - counts
    d = counts.sum() / dead.size
    print(f"\n=== layer {layer}: {d:.1%} of channels dead ===")
    print(
        f"live channels per expert: min {live.min()}, p10 {np.percentile(live, 10):.0f}, "
        f"median {np.median(live):.0f}, p90 {np.percentile(live, 90):.0f}, max {live.max()}"
    )
    print(f"experts with >=1 dead channel: {(counts > 0).sum()} of {E}")

    print("\nWhole groups dead (observed vs if dead channels were placed at random):")
    for g in GROUPS:
        observed = dead.reshape(E, C // g, g).all(axis=2).mean()
        expected = random_all_dead(counts, g)
        print(
            f"  {g:>3}-channel groups: {observed:8.3%} observed, {expected:8.3%} random"
        )

    all_runs = np.concatenate([runs(r) for r in dead])
    mean_random = np.mean([1 / (1 - c / C) for c in counts if c < C])
    print(
        f"\nDead runs: {len(all_runs)} runs, mean length {all_runs.mean():.2f} "
        f"(random ~{mean_random:.2f}), longest {all_runs.max()}, "
        f"share of dead channels in runs >=32: {all_runs[all_runs >= 32].sum() / max(1, counts.sum()):.2%}"
    )

    bins = dead.reshape(E, 14, C // 14).mean(axis=(0, 2))
    print(
        "Dead fraction by channel position (14 bins of 512): "
        + " ".join(f"{b:.0%}" for b in bins)
    )

    share = dead.mean(axis=0)  # per channel index, fraction of experts where it is dead
    hist = np.histogram(share, bins=[0, 0.001, 0.25, 0.5, 0.75, 0.999, 1.001])[0]
    print(
        "Same channel index dead across experts (channels by share of experts dead): "
        f"none {hist[0]}, <25% {hist[1]}, 25-50% {hist[2]}, 50-75% {hist[3]}, "
        f"75-<100% {hist[4]}, all {hist[5]}"
    )
    if d > 0:
        rng = np.random.default_rng(0)
        shuffled = np.array([rng.permutation(r) for r in dead]).mean(axis=0)
        print(
            f"  share-of-experts spread: sd {share.std():.3f} observed vs {shuffled.std():.3f} "
            "if each expert's dead channels were shuffled"
        )

    w1_row = 192 * 4 + 48
    w2_col = ROWS * 4 // 8 + 0  # packed-code bytes per w2 column: 1536 rows x 4 bits
    s2_group = ROWS  # one scale byte per row per 32-column group
    current = sum(
        w * (192 * 4 + 48 + 192 * 4) + ROWS * 224 for w in ((live + 7) // 8 * 8)
    )
    exact_groups = dead.reshape(E, C // 32, 32).all(axis=2).sum()
    group_layout = (
        live.sum() * w1_row
        + C * E * w2_col
        + E * ROWS * 224
        - exact_groups * (32 * w2_col + s2_group)
    )
    dense = E * DENSE_EXPERT
    print("\nBytes for this layer (expert weights only):")
    print(f"  dense                                   {dense / 1e9:6.2f} GB")
    print(
        f"  current packing (live channels, 8-row)  {current / 1e9:6.2f} GB "
        f"({1 - current / dense:.1%} saved)"
    )
    print(
        f"  stock-compatible exact: w1 per channel, w2 whole dead 32-groups only  "
        f"{group_layout / 1e9:6.2f} GB ({1 - group_layout / dense:.1%} saved)"
    )

    per_row = 192 * 4 + 48 + 192 * 4
    print("Padding cost vs current packing (extra rows over 8-row alignment):")
    base_rows = ((live + 7) // 8 * 8).sum()
    for a in (64, 128):
        rows = ((live + a - 1) // a * a).sum()
        print(
            f"  align widths to {a:>4}: +{(rows - base_rows) * per_row / 1e9:5.3f} GB "
            f"(+{rows / base_rows - 1:.1%} rows)"
        )
    for chunk in (256, 512, 1024):
        rows = ((live + chunk - 1) // chunk * chunk).sum()
        chunks = ((live + chunk - 1) // chunk).sum()
        print(
            f"  chunks of {chunk:>4}: +{(rows - base_rows) * per_row / 1e9:5.3f} GB "
            f"(+{rows / base_rows - 1:.1%} rows), {chunks / E:.1f} chunks per expert"
        )


def main(model, layers):
    headers = read_checkpoint_headers(model)
    for layer in layers:
        started = time.monotonic()
        prefix = (
            "language_model.mtp.layers.0.mlp.switch_mlp."
            if layer == "mtp"
            else layer_prefix(int(layer))
        )
        path, info = headers[prefix + "w2.weight"]
        dead = dead_mask(path, info)
        print(
            f"(layer {layer}: read and scanned in {time.monotonic() - started:.0f} s)"
        )
        report(layer, dead)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["9", "19"])
