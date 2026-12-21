"""Interleaved benchmark suite: original + load-time packing vs converted checkpoints.

  python bench_compact_suite.py suite OUT_DIR --variant orig-pr=DIR --variant ms10=DIR \
      --variant ms05=DIR [--lazy ms05] [--rounds 4]
  python bench_compact_suite.py report OUT_DIR

Each run is a fresh process. Rounds rotate the variant order so drift over the
session spreads evenly. Prompts are real text (the omlx sources), identical for
every variant, so greedy decode tokens must match exactly across variants.
"""

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREFILL = (512, 2048, 8192, 32768)
PREFILL_REPS = 2
DECODE_CONTEXTS = (512, 8192, 32768)
DECODE_TOKENS = 128
DECODE_REPS = 2


def say(message):
    print(message, flush=True)


def corpus_tokens(tokenizer, need):
    text = []
    for path in sorted((ROOT / "omlx").rglob("*.py")):
        text.append(path.read_text(encoding="utf-8", errors="replace"))
        if sum(map(len, text)) > need * 6:
            break
    tokens = tokenizer.encode("\n\n".join(text), add_special_tokens=False)
    if len(tokens) < need:
        raise RuntimeError(f"corpus has {len(tokens)} tokens, need {need}")
    return tokens


def worker(model_path, label, mode, out):
    import mlx.core as mx

    from bench_compact_perf import decode, gb, prefill, setup
    from omlx.patches.mistral_large5 import loading

    setup(model_path)
    lazy = mode == "lazy"
    result = {"label": label, "mode": mode, "model": model_path}
    mx.reset_peak_memory()
    started = time.monotonic()
    model, processor = loading.load(model_path, lazy=lazy)
    result["load_s"] = round(time.monotonic() - started, 2)
    result["load_peak_gb"] = gb(mx.get_peak_memory())
    result["resident_gb"] = gb(mx.get_active_memory())
    say(
        f"[{label}/{mode}] load {result['load_s']} s, peak {result['load_peak_gb']} GB, "
        f"resident {result['resident_gb']} GB"
    )

    tokens = corpus_tokens(processor.tokenizer, 3 * max(PREFILL) + 4096)

    def prompt(n, rep):
        start = (rep * 9973 + n) % (len(tokens) - n)
        return mx.array([tokens[start : start + n]], dtype=mx.int32)

    if lazy:
        started = time.monotonic()
        prefill(model, prompt(512, 0))
        result["first_prefill_512_s"] = round(time.monotonic() - started, 2)
        speed, _ = decode(model, prompt(512, 1), 16)
        result["first_decode_tok_s"] = round(speed, 2)
        started = time.monotonic()
        prefill(model, prompt(512, 2))
        result["second_prefill_512_s"] = round(time.monotonic() - started, 2)
        result["resident_after_gb"] = gb(mx.get_active_memory())
        result["peak_gb"] = gb(mx.get_peak_memory())
        say(
            f"[{label}/lazy] first 512-token prefill {result['first_prefill_512_s']} s, "
            f"then decode {result['first_decode_tok_s']} tok/s, second prefill "
            f"{result['second_prefill_512_s']} s, resident {result['resident_after_gb']} GB"
        )
        Path(out).write_text(json.dumps(result, indent=1))
        return

    speed, _ = decode(model, prompt(512, 99), 16)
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
            ids = prompt(n, rep)
            started = time.monotonic()
            prefill(model, ids)
            speeds.append(round(n / (time.monotonic() - started), 1))
            mx.clear_cache()
            say(f"[{label}] prefill {n:>6} rep {rep + 1}: {speeds[-1]:8.1f} tok/s")
        result["prefill_tok_s"][str(n)] = speeds

    result["decode_tok_s"] = {}
    result["decode_tokens"] = {}
    for context in DECODE_CONTEXTS:
        speeds = []
        for rep in range(DECODE_REPS):
            speed, generated = decode(model, prompt(context, 50), DECODE_TOKENS)
            speeds.append(round(speed, 2))
            mx.clear_cache()
            say(
                f"[{label}] decode after {context:>6} tokens rep {rep + 1}: {speed:6.2f} tok/s"
            )
        result["decode_tok_s"][str(context)] = speeds
        result["decode_tokens"][str(context)] = generated
    result["bench_peak_gb"] = gb(mx.get_peak_memory())
    Path(out).write_text(json.dumps(result, indent=1))


def stream(command, log):
    with open(log, "w") as handle:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            handle.write(line)
            handle.flush()
        return process.wait()


def suite(out, variants, lazy, rounds):
    limit = subprocess.run(
        ["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True
    ).stdout.strip()
    if not limit or int(limit) == 0:
        say("iogpu.wired_limit_mb is 0: the model would be paged. Raise it first.")
        sys.exit(1)
    for label, path in variants.items():
        if not (Path(path) / "config.json").is_file():
            say(f"{label}: {path} is not a checkpoint")
            sys.exit(1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "variants.json").write_text(json.dumps(variants, indent=1))
    labels = list(variants)
    plan = []
    for r in range(rounds):
        order = labels[r % len(labels) :] + labels[: r % len(labels)]
        plan += [(r + 1, label, "eager") for label in order]
        plan += [(r + 1, label, "lazy") for label in lazy]
    runlog = out / "run-log.txt"
    say(f"{len(plan)} runs: " + ", ".join(f"r{r}:{v}/{m}" for r, v, m in plan))
    started = time.monotonic()
    for done, (r, label, mode) in enumerate(plan):
        name = f"r{r}-{label}-{mode}"
        stamp = time.strftime("%H:%M:%S")
        with open(runlog, "a") as handle:
            handle.write(f"{stamp} Starting run {done + 1}/{len(plan)}: {name}\n")
        command = [
            sys.executable,
            __file__,
            "worker",
            variants[label],
            label,
            mode,
            str(out / f"{name}.json"),
        ]
        code = stream(command, out / f"{name}.log")
        elapsed = time.monotonic() - started
        eta = elapsed / (done + 1) * (len(plan) - done - 1)
        status = "ok" if code == 0 else f"FAILED (exit {code})"
        line = (
            f"{time.strftime('%H:%M:%S')} Finished {name}: {status}; "
            f"{elapsed / 60:.1f} min elapsed, ~{eta / 60:.0f} min left"
        )
        say(line)
        with open(runlog, "a") as handle:
            handle.write(line + "\n")
    report(out)


def _stats(values):
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, sd


def _disk_gb(path):
    return sum(p.stat().st_size for p in Path(path).glob("*.safetensors")) / 1e9


def report(out):
    out = Path(out)
    variants = json.loads((out / "variants.json").read_text())
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("r*-*.json"))]
    eager = {
        v: [r for r in runs if r["label"] == v and r["mode"] == "eager"]
        for v in variants
    }
    lazy = {
        v: [r for r in runs if r["label"] == v and r["mode"] == "lazy"]
        for v in variants
    }
    base = next(iter(variants))
    lines = []
    add = lines.append

    try:
        import mlx.core as mx

        info = mx.device_info()
        chip, mlx_version = info.get("device_name", "?"), mx.__version__
        ram = info.get("memory_size", 0) / 2**30
    except Exception:  # report also runs where MLX has no Metal device
        chip, mlx_version, ram = "?", "?", 0
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    add(
        f"Machine: {chip}, {ram:.0f} GiB, macOS {platform.mac_ver()[0]}; MLX {mlx_version}; "
        f"omlx `offline-compact` @ {commit}."
    )
    add(
        f"Each eager number is the mean ± sd of {PREFILL_REPS} repetitions "
        f"in each of {max(len(v) for v in eager.values())} fresh processes, run in rotating "
        "order. Prompts are real text, identical for every variant.\n"
    )

    add(
        "| Variant | Packed layers | Weights on disk | Load | Load peak | Resident | Peak during bench |"
    )
    add("|---|---|---|---|---|---|---|")
    for label, path in variants.items():
        group = eager[label]
        if not group:
            continue
        raw = json.loads((Path(path) / "config.json").read_text())
        marker = raw.get("compact_experts")
        packed = len(marker["layers"]) if marker else "at load (0.10)"
        cells = [
            f"{_stats([r[k] for r in group])[0]:.1f}"
            for k in ("load_s", "load_peak_gb", "resident_gb", "bench_peak_gb")
        ]
        add(
            f"| {label} | {packed} | {_disk_gb(path):.1f} GB | {cells[0]} s | {cells[1]} GB | "
            f"{cells[2]} GB | {cells[3]} GB |"
        )

    def table(title, key, sizes, unit_label):
        add(f"\n{title}\n")
        add("| Variant | " + " | ".join(unit_label(n) for n in sizes) + " |")
        add("|---" * (len(sizes) + 1) + "|")
        ref = {
            n: _stats([v for r in eager[base] for v in r[key][str(n)]])[0]
            for n in sizes
        }
        for label in variants:
            if not eager[label]:
                continue
            cells = []
            for n in sizes:
                mean, sd = _stats([v for r in eager[label] for v in r[key][str(n)]])
                delta = "" if label == base else f" ({(mean / ref[n] - 1) * 100:+.1f}%)"
                cells.append(f"{mean:.1f} ± {sd:.1f}{delta}")
            add(f"| {label} | " + " | ".join(cells) + " |")

    table(
        "Prefill throughput, tok/s (prompt length):",
        "prefill_tok_s",
        PREFILL,
        lambda n: f"{n} tokens",
    )
    table(
        f"Decode throughput, tok/s ({DECODE_TOKENS} greedy tokens after a context of):",
        "decode_tok_s",
        DECODE_CONTEXTS,
        lambda n: f"{n} tokens",
    )

    reference = eager[base][0]["decode_tokens"] if eager[base] else {}
    same = all(r["decode_tokens"] == reference for g in eager.values() for r in g)
    add(
        f"\nGreedy decode tokens identical across all {sum(map(len, eager.values()))} eager "
        f"runs and all contexts: **{'yes' if same else 'NO'}**."
    )

    if any(lazy.values()):
        add(
            "\nLazy load (converted checkpoints only; load-time packing needs an eager load):\n"
        )
        add(
            "| Variant | Load call | First 512-token prefill | Then decode | Second 512-token prefill | Resident after |"
        )
        add("|---|---|---|---|---|---|")
        for label, group in lazy.items():
            if not group:
                continue
            cells = [
                _stats([r[k] for r in group])[0]
                for k in (
                    "load_s",
                    "first_prefill_512_s",
                    "first_decode_tok_s",
                    "second_prefill_512_s",
                    "resident_after_gb",
                )
            ]
            add(
                f"| {label} | {cells[0]:.1f} s | {cells[1]:.1f} s | {cells[2]:.1f} tok/s | "
                f"{cells[3]:.2f} s | {cells[4]:.1f} GB |"
            )

    failed = sorted(
        p.stem for p in out.glob("r*-*.log") if not (out / f"{p.stem}.json").exists()
    )
    if failed:
        add(f"\nRuns without results: {', '.join(failed)}.")
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text)
    say("\n" + text)
    say(f"saved {out / 'report.md'}")


def main():
    if sys.argv[1] == "worker":
        worker(*sys.argv[2:6])
        return
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("suite")
    run.add_argument("out", type=Path)
    run.add_argument("--variant", action="append", required=True, metavar="LABEL=DIR")
    run.add_argument("--lazy", action="append", default=[], metavar="LABEL")
    run.add_argument("--rounds", type=int, default=4)
    rep = sub.add_parser("report")
    rep.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "report":
        report(args.out)
        return
    variants = dict(v.split("=", 1) for v in args.variant)
    unknown = [v for v in args.lazy if v not in variants]
    if unknown:
        parser.error(f"--lazy names unknown variants {unknown}")
    suite(args.out, variants, args.lazy, args.rounds)


if __name__ == "__main__":
    main()
