# Benchmarks for packed MXFP4 experts (Mistral Large 5 / NemoChonk Flash)

Fork-only scripts behind the numbers in the discussion post; not meant for upstream.
Run them from the repository root, in the oMLX venv, on an Apple GPU with NAX
(M5). The full-model scripts need the model to fit in GPU-wired memory: raise
`iogpu.wired_limit_mb` first (for 256 GB, e.g. `sudo sysctl iogpu.wired_limit_mb=230000`),
or the weights are paged and decode drops to ~0.4 tok/s. They refuse to run when
the packed-kernel check fails, since every path would then load the 243 GB dense
experts.

| Script | What it measures | Typical time |
|---|---|---|
| `bench_compact_suite.py` | Interleaved suite: load time and memory, prefill (512-32768 tokens) and decode (after 512-32768 tokens of context) for several checkpoints, fresh process per run, rotating order, real-text prompts; plus lazy-load runs. Writes per-run JSON and a Markdown report. | ~2.5 min per eager run |
| `bench_compact_perf.py` | One quick prefill/decode run of one checkpoint (`run`), and a summary table across runs (`summary`). | ~2 min |
| `bench_compact_load.py` | Load time and memory eager or lazy, and bitwise comparison of last-token logits between two loads (`run`, `compare`). | ~1 min |
| `bench_compact_layer.py` | One expert layer at a time, dense vs packed, across 1-8192 tokens: time, effective bandwidth, bitwise equality. Reads each 6 GB layer from the original checkpoint. | ~5 min |
| `bench_compact_dead_channels.py` | Where the dead channels are: whole dead groups vs random placement, run lengths, position, overlap across experts, exact byte savings and padding costs. numpy only. | seconds per layer |

Examples:

```
python bench_compact_suite.py suite OUT --variant pr=ORIGINAL --variant ms10=CONVERTED_010 \
    --variant ms05=CONVERTED_005 --lazy ms05 --rounds 4
python bench_compact_suite.py report OUT
python bench_compact_layer.py ORIGINAL layer-micro.json
python bench_compact_dead_channels.py ORIGINAL 9 19 mtp
```

Converted checkpoints come from `omlx compact-experts ORIGINAL DESTINATION [--min-saving 0.05]`.
