"""Load one checkpoint variant, report time and memory, and save logits.

python bench_compact_load.py run MODEL --lazy|--eager OUT.npz
python bench_compact_load.py compare A.npz B.npz
"""

import resource
import sys
import time

import mlx.core as mx
import numpy as np

PROMPT_LENGTHS = (1, 2, 40, 300)


def say(message):
    print(message, flush=True)


def gb(value):
    return f"{value / 1e9:.2f} GB"


def run(model_path, lazy, out):
    from bench_compact_perf import setup
    from omlx.patches.mistral_large5 import loading

    setup(model_path)
    say("compact canary passed")

    say(f"loading {model_path} lazy={lazy}")
    mx.reset_peak_memory()
    started = time.monotonic()
    model, _ = loading.load(model_path, lazy=lazy)
    elapsed = time.monotonic() - started
    say(f"load time          {elapsed:.1f} s")
    say(f"peak during load   {gb(mx.get_peak_memory())}")
    say(f"active after load  {gb(mx.get_active_memory())}")
    say(f"max RSS so far     {gb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}")

    rng = np.random.default_rng(2024)
    vocab = (
        model.language_model.config.vocab_size
        if hasattr(model.language_model, "config")
        else 100000
    )
    logits = {}
    for n in PROMPT_LENGTHS:
        ids = mx.array(
            rng.integers(1000, min(vocab, 100000), size=(1, n)), dtype=mx.int32
        )
        started = time.monotonic()
        last = model(ids).logits[0, -1].astype(mx.float32)
        mx.eval(last)
        say(f"forward {n:>4} tokens  {time.monotonic() - started:.2f} s")
        logits[f"n{n}"] = np.asarray(last)
    say(f"peak after forwards {gb(mx.get_peak_memory())}")
    say(f"active after forwards {gb(mx.get_active_memory())}")
    say(f"max RSS            {gb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}")
    np.savez(out, **logits)
    say(f"saved {out}")


def compare(a, b):
    first, second = np.load(a), np.load(b)
    ok = True
    for key in first.files:
        same = first[key].tobytes() == second[key].tobytes()
        ok &= same
        say(
            f"{key}: {'identical' if same else 'DIFFERENT'}"
            f" (max abs diff {np.abs(first[key] - second[key]).max():.3g})"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3] == "--lazy", sys.argv[4])
    else:
        sys.exit(compare(sys.argv[2], sys.argv[3]))
