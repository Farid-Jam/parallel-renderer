#!/usr/bin/env python3
"""Runs the benchmark sweep for the report and writes one CSV.

Each experiment varies one workload dimension. Every configuration is run
--reps times, and repetitions are interleaved (rep 1 of everything, then rep 2,
...) so slow drift on the machine (thermal throttling, other tenants) spreads
evenly instead of biasing one configuration.

    python3 scripts/benchmark_sweep.py                      # full sweep (~30-40 min on Colab)
    python3 scripts/benchmark_sweep.py --quick              # smoke test: 1 rep, 3 frames
    python3 scripts/benchmark_sweep.py --only resolution    # one experiment

Output: results/sweep-<timestamp>.csv (rows from bench, plus experiment and rep
columns) and results/sweep-<timestamp>-system.json (GPU, CPU, cores, commit).
Only the standard library is used.
"""

import argparse
import csv
import datetime
import io
import json
import os
import platform
import subprocess
import sys
import time

ERATO = None  # bench's default model
RESOLUTIONS = ["640x480", "1280x720", "1920x1080", "3840x2160"]
SPHERES = [10_000, 100_000, 1_000_000, 4_000_000]
ALL_BACKENDS = ["seq", "omp", "pthreads", "cuda-raster", "cuda"]
SCHEDULED = {"omp", "pthreads"}


def available_backends(bench):
    out = subprocess.run([bench, "--help"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "available:" in line:
            names = line.split("available:")[1].strip(" )").split()
            return [b for b in ALL_BACKENDS if b in names]
    return ["seq"]


def default_threads():
    return os.cpu_count() or 1


def build_configs(backends, threads):
    """Returns (experiment, bench arguments) pairs."""
    configs = []

    def per_backend(experiment, args):
        for b in backends:
            extra = ["--threads", str(threads), "--schedule", "dynamic"] if b in SCHEDULED else []
            configs.append((experiment, ["--backend", b] + extra + args))

    # 1. Resolution: Erato, smooth shading + textures
    for res in RESOLUTIONS:
        per_backend("resolution", ["--res", res])

    # 2. Scene complexity: generated sphere, 1080p, smooth, no textures
    for tris in SPHERES:
        per_backend("complexity", ["--res", "1920x1080", "--sphere", str(tris), "--textures", "off"])

    # 3. Per-pixel work: Erato at 1080p with increasingly expensive shading
    for shading, textures in [("flat", "off"), ("smooth", "off"), ("smooth", "on")]:
        per_backend("shading", ["--res", "1920x1080", "--shading", shading, "--textures", textures])

    # 4. Thread scaling and scheduling (CPU backends), Erato 1080p
    counts = sorted({1, 2, 4, threads})
    for b in [b for b in backends if b in SCHEDULED]:
        for schedule in ["static", "dynamic"]:
            for t in counts:
                configs.append(("threads", ["--backend", b, "--threads", str(t), "--schedule", schedule,
                                            "--res", "1920x1080"]))

    # 5. Tile size, Erato 1080p
    for tile in [16, 32, 64]:
        for b in [b for b in ["pthreads", "cuda"] if b in backends]:
            extra = ["--threads", str(threads), "--schedule", "dynamic"] if b in SCHEDULED else []
            configs.append(("tile", ["--backend", b] + extra + ["--res", "1920x1080", "--tile-size", str(tile)]))

    return configs


def system_info(bench_dir):
    info = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }
    try:
        info["cpu_model"] = next(
            (l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), None)
    except OSError:
        info["cpu_model"] = platform.processor() or None
    for key, cmd in [
        ("gpu", ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
        ("commit", ["git", "rev-parse", "--short", "HEAD"]),
        ("branch", ["git", "rev-parse", "--abbrev-ref", "HEAD"]),
    ]:
        try:
            info[key] = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            info[key] = None
    info["build_dir"] = os.path.abspath(bench_dir)
    return info


def run_one(bench, args, frames, warmup):
    """Runs bench once and returns its CSV row as a dict (or None on failure)."""
    tmp = "results/.last-run.csv"
    if os.path.exists(tmp):
        os.remove(tmp)
    cmd = [bench] + args + ["--frames", str(frames), "--warmup", str(warmup), "--csv", tmp]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not os.path.exists(tmp):
        sys.stderr.write(f"\n  FAILED: {' '.join(cmd)}\n  {proc.stdout.strip()} {proc.stderr.strip()}\n")
        return None
    with open(tmp) as f:
        rows = list(csv.DictReader(f))
    os.remove(tmp)
    return rows[-1] if rows else None


def summarize(rows):
    """Prints best-of-reps median frame time per configuration."""
    best = {}
    for r in rows:
        key = (r["experiment"], r["backend"], r["threads"], r["schedule"], r["width"] + "x" + r["height"],
               r["scene"], r["triangles"], r["shading"], r["textures"], r["tile_size"])
        t = float(r["total_median_ms"])
        best[key] = min(best.get(key, t), t)
    current = None
    for key in sorted(best, key=lambda k: (k[0], k[4], k[6], k[7], k[8], k[9], k[1], int(k[2]), k[3])):
        if key[0] != current:
            current = key[0]
            print(f"\n== {current}")
        exp, backend, threads, sched, res, scene, tris, shading, tex, tile = key
        print(f"  {backend:12} thr={threads:>2} {sched:7} {res:>9} {scene:14} {shading:6} tex={tex:3} "
              f"tile={tile:>2}  {best[key]:9.2f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default="build", help="build directory containing bench (default: build)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--threads", type=int, default=default_threads(),
                    help="threads for omp/pthreads outside the thread-scaling experiment (default: all cores)")
    ap.add_argument("--only", help="run only this experiment (resolution, complexity, shading, threads, tile)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 rep, 3 frames, 1 warm-up")
    a = ap.parse_args()
    if a.quick:
        a.reps, a.frames, a.warmup = 1, 3, 1

    bench = os.path.join(a.build, "bench")
    if not os.path.exists(bench):
        sys.exit(f"{bench} not found; build first")
    os.makedirs("results", exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_csv = f"results/sweep-{stamp}.csv"
    out_json = f"results/sweep-{stamp}-system.json"

    backends = available_backends(bench)
    configs = build_configs(backends, a.threads)
    if a.only:
        configs = [c for c in configs if c[0] == a.only]
    info = system_info(a.build)
    info.update({"backends": backends, "reps": a.reps, "frames": a.frames, "warmup": a.warmup,
                 "threads": a.threads, "configs": len(configs)})
    with open(out_json, "w") as f:
        json.dump(info, f, indent=2)

    print(f"backends: {', '.join(backends)}   cores: {info['cpu_count']}   GPU: {info.get('gpu')}")
    print(f"{len(configs)} configurations x {a.reps} reps = {len(configs) * a.reps} runs -> {out_csv}")

    rows = []
    fieldnames = None
    total = len(configs) * a.reps
    done = 0
    start = time.time()
    for rep in range(1, a.reps + 1):
        for experiment, args in configs:
            done += 1
            elapsed = time.time() - start
            eta = elapsed / (done - 1) * (total - done + 1) if done > 1 else 0
            print(f"\r[{done}/{total}] rep {rep} {experiment:10} {' '.join(args)[:70]:70}  ETA {eta / 60:4.1f} min",
                  end="", flush=True)
            row = run_one(bench, args, a.frames, a.warmup)
            if row is None:
                continue
            row = {"experiment": experiment, "rep": rep, **row}
            rows.append(row)
            if fieldnames is None:
                fieldnames = list(row.keys())
            with open(out_csv, "a", newline="") as f:   # written as we go, so a disconnect keeps partial results
                w = csv.DictWriter(f, fieldnames=fieldnames)
                if f.tell() == 0:
                    w.writeheader()
                w.writerow(row)

    print(f"\n\nfinished {len(rows)} runs in {(time.time() - start) / 60:.1f} min")
    print(f"results: {out_csv}\nsystem:  {out_json}")
    summarize(rows)


if __name__ == "__main__":
    main()
