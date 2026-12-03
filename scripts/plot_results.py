#!/usr/bin/env python3
"""Charts for the report from benchmark_sweep.py CSVs.

usage: plot_results.py --gpu <colab sweep.csv> --cpu <M1 sweep.csv> [--out results/figures]

Each configuration was run `reps` times; a configuration's value is the median of
the per-rep median frame times (and likewise for each stage).
"""
import argparse
import collections
import csv
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

# Fixed categorical order (validated palette): colour follows the backend in every chart.
BACKENDS = ["seq", "omp", "pthreads", "cuda-raster", "cuda"]
COLOUR = {"seq": "#257de0", "omp": "#f47230", "pthreads": "#00b894",
          "cuda-raster": "#f2a600", "cuda": "#ee7fac"}
MARKER = {"seq": "o", "omp": "s", "pthreads": "^", "cuda-raster": "D", "cuda": "v"}
STAGES = ["clear", "transform", "setup", "bin", "raster", "transfer"]
STAGE_COLOUR = dict(zip(STAGES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]))
SCENE_NAME = {"erato.obj": "Erato statue", "interior.obj": "Bistro interior", "exterior.obj": "Bistro exterior"}
SCENE_TICK = {"erato.obj": "Erato\nstatue", "interior.obj": "Bistro\ninterior", "exterior.obj": "Bistro\nexterior"}
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 2, "lines.markersize": 6,
})


def load(path):
    """Groups rows by configuration and returns {key: {metric: median}} plus the raw rows."""
    rows = list(csv.DictReader(open(path)))
    keys = ["experiment", "scene", "triangles", "width", "height", "msaa", "mipmaps",
            "tile_size", "backend", "threads", "schedule"]
    groups = collections.defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for k, rs in groups.items():
        d = dict(zip(keys, k))
        d["total"] = statistics.median(float(r["total_median_ms"]) for r in rs)
        d["spread"] = max(float(r["total_median_ms"]) for r in rs) - min(float(r["total_median_ms"]) for r in rs)
        for s in STAGES:
            d[s] = statistics.median(float(r[s + "_ms"]) for r in rs)
        out.append(d)
    return out


def pick(data, **kw):
    return [d for d in data if all(str(d[k]) == str(v) for k, v in kw.items())]


def one(data, **kw):
    m = pick(data, **kw)
    if len(m) != 1:
        raise ValueError(f"expected one row for {kw}, got {len(m)}")
    return m[0]


def label_bars(ax, bars, fmt, size=7.5):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=size, color=TEXT)


def end_labels(ax, items, min_gap=11):
    """Labels at the right end of lines, nudged apart vertically (in points) so they don't collide.
    items: (x, y, text) in data coordinates."""
    pts = sorted((ax.transData.transform((x, y))[1], x, y, t) for x, y, t in items)
    placed = []
    for py, x, y, t in pts:
        target = py if not placed else max(py, placed[-1] + min_gap * ax.figure.dpi / 72)
        placed.append(target)
        ax.annotate(t, (x, y), xytext=(6, (target - py) * 72 / ax.figure.dpi), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)


def ms_formatter():
    return FuncFormatter(lambda v, _: f"{v:g}")


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"))
    fig.savefig(os.path.join(out, name + ".svg"))
    plt.close(fig)
    print("wrote", name)


# --- charts --------------------------------------------------------------------------

def scenes_chart(gpu, cpu, out):
    """Speedup over seq per scene: T4 machine (all five backends) and M1 (8 threads)."""
    scenes = ["erato.obj", "interior.obj", "exterior.obj"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [5, 3]})
    for ax, data, backends, title in [
        (axes[0], gpu, BACKENDS, "Colab: 2 vCPU Xeon + Tesla T4"),
        (axes[1], cpu, ["seq", "omp", "pthreads"], "M1 MacBook Air: 8 cores"),
    ]:
        w = 0.8 / len(backends)
        for i, b in enumerate(backends):
            xs, ys = [], []
            for j, s in enumerate(scenes):
                seq = one(data, experiment="scenes", scene=s, backend="seq")["total"]
                xs.append(j + (i - (len(backends) - 1) / 2) * w)
                ys.append(seq / one(data, experiment="scenes", scene=s, backend=b)["total"])
            bars = ax.bar(xs, ys, w * 0.92, color=COLOUR[b], label=b)
            label_bars(ax, bars, lambda v: f"{v:.1f}" if v < 10 else f"{v:.0f}", size=7)
        ax.set_xticks(range(len(scenes)), [SCENE_TICK[s] for s in scenes])
        ax.set_ylabel("speedup over seq (×)")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Speedup by backend and scene (1920×1080, 64-pixel tiles)", x=0.01, ha="left",
                 fontweight="bold", y=1.02)
    save(fig, out, "1_scenes_speedup")


def stages_chart(gpu, cpu, out):
    """Where each backend spends its frame: stacked stage times, Bistro interior 1080p."""
    rows = [(f"{b}\n(Colab)", one(gpu, experiment="scenes", scene="interior.obj", backend=b)) for b in BACKENDS]
    rows += [(f"{b}\n(M1, 8 thr)" if b != "seq" else "seq\n(M1)",
              one(cpu, experiment="scenes", scene="interior.obj", backend=b)) for b in ["seq", "omp", "pthreads"]]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = range(len(rows))[::-1]
    left = [0.0] * len(rows)
    for s in STAGES:
        vals = [r[1][s] for r in rows]
        ax.barh(list(y), vals, left=left, color=STAGE_COLOUR[s], label=s, height=0.7,
                edgecolor="white", linewidth=1)
        left = [l + v for l, v in zip(left, vals)]
    for yi, (_, r), tot in zip(y, rows, left):
        ax.annotate(f"{r['total']:.0f} ms", (tot, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    ax.set_yticks(list(y), [r[0] for r in rows], fontsize=8.5)
    ax.set_xlabel("time per frame (ms)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    ax.set_title("Frame time by pipeline stage, Bistro interior 1920×1080", pad=24)
    save(fig, out, "2_stage_breakdown")


def threads_chart(cpu, out):
    """Speedup vs thread count on the M1, static vs dynamic scheduling."""
    seq = one(cpu, experiment="scenes", scene="interior.obj", backend="seq")["total"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    threads = [1, 2, 4, 8]
    ax.plot(threads, threads, color=AXIS, linestyle=":", linewidth=1.5, label="ideal (linear)")
    ends = []
    for b in ["omp", "pthreads"]:
        for sched, ls in [("dynamic", "-"), ("static", "--")]:
            ys = [seq / one(cpu, experiment="threads", backend=b, threads=t, schedule=sched)["total"]
                  for t in threads]
            ax.plot(threads, ys, color=COLOUR[b], linestyle=ls, marker=MARKER[b], label=f"{b} {sched}")
            ends.append((threads[-1], ys[-1], f"{ys[-1]:.2f}× {b} {sched[:3]}"))
    ax.axvspan(4.0, 8.0, color="#efefef", zorder=0)
    ax.text(6, 7.6, "efficiency cores\n(threads 5–8)", ha="center", va="top", fontsize=8, color=TEXT2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(threads, [str(t) for t in threads])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.9, 16)
    ax.set_ylim(0, 8.3)
    end_labels(ax, ends)
    ax.set_xlabel("threads")
    ax.set_ylabel("speedup over seq (×)")
    ax.set_title("Thread scaling on the M1 (4 performance + 4 efficiency cores)\nBistro interior 1920×1080")
    ax.legend(fontsize=8.5, loc="upper left")
    save(fig, out, "3_thread_scaling")


def resolution_chart(gpu, out):
    widths = [(1280, "720p"), (1920, "1080p"), (3840, "4K")]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ends = []
    for b in BACKENDS:
        ys = [one(gpu, experiment="resolution", width=w, backend=b)["total"] for w, _ in widths]
        ax.plot([w * w * 9 / 16 / 1e6 for w, _ in widths], ys, color=COLOUR[b], marker=MARKER[b], label=b)
        ends.append((3840 * 2160 / 1e6, ys[-1], f"{ys[-1]:.0f} ms {b}"))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([w * w * 9 / 16 / 1e6 for w, _ in widths], [f"{n}\n{w * w * 9 / 16 / 1e6:.1f} MP" for w, n in widths])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(ms_formatter())
    ax.set_xlim(0.8, 20)
    ax.set_xlabel("resolution (megapixels, log scale)")
    ax.set_ylabel("frame time (ms, log scale)")
    ax.set_title("Frame time vs resolution (Colab), Bistro interior")
    end_labels(ax, ends)
    ax.legend(fontsize=8.5)
    save(fig, out, "4_resolution")


def complexity_chart(gpu, cpu, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, data, backends, title in [
        (axes[0], gpu, BACKENDS, "Colab (T4)"),
        (axes[1], cpu, ["seq", "omp", "pthreads"], "M1, 8 threads"),
    ]:
        for b in backends:
            rs = sorted(pick(data, experiment="complexity", backend=b), key=lambda d: int(d["triangles"]))
            ax.plot([int(r["triangles"]) for r in rs], [r["total"] for r in rs],
                    color=COLOUR[b], marker=MARKER[b], label=b)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ms_formatter())
        ax.set_xlabel("triangles (log scale)")
        ax.set_title(title)
        ax.legend(fontsize=8.5)
    axes[0].set_ylabel("frame time (ms, log scale)")
    fig.suptitle("Frame time vs triangle count (generated UV sphere, 1920×1080, untextured)", x=0.01, ha="left",
                 fontweight="bold", y=1.02)
    save(fig, out, "5_complexity")


def tile_chart(gpu, cpu, out):
    tiles = [16, 32, 64]
    panels = [("cuda (Colab T4)", gpu, "cuda", "1"), ("pthreads (Colab, 2 threads)", gpu, "pthreads", "2"),
              ("pthreads (M1, 8 threads)", cpu, "pthreads", "8")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (title, data, b, t) in zip(axes, panels):
        ys = [one(data, experiment="tile", tile_size=s, backend=b)["total"] for s in tiles]
        bars = ax.bar([f"{s}×{s}" for s in tiles], ys, 0.6, color=COLOUR[b])
        label_bars(ax, bars, lambda v: f"{v:.1f} ms")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("tile size (pixels)")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(ys) * 1.18)
    axes[0].set_ylabel("frame time (ms)")
    fig.suptitle("Effect of tile size, Bistro interior 1920×1080 (each panel on its own scale)",
                 x=0.01, ha="left", fontweight="bold", y=1.04)
    save(fig, out, "6_tile_size")


def quality_chart(gpu, cpu, out):
    """Cost of MSAA and mipmaps relative to the cheapest setting, per backend."""
    settings = [("1", "off", "no MSAA\nno mipmaps"), ("1", "on", "mipmaps"),
                ("4", "off", "MSAA 4×"), ("4", "on", "MSAA 4×\n+ mipmaps")]
    series = [(f"{b} (Colab)", gpu, b) for b in ["seq", "pthreads", "cuda-raster", "cuda"]]
    series.append(("pthreads (M1, 8 thr)", cpu, "pthreads"))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.8 / len(series)
    for i, (name, data, b) in enumerate(series):
        base = one(data, experiment="quality", msaa="1", mipmaps="off", backend=b)["total"]
        ys = [one(data, experiment="quality", msaa=m, mipmaps=mp, backend=b)["total"] / base for m, mp, _ in settings]
        xs = [j + (i - (len(series) - 1) / 2) * w for j in range(len(settings))]
        bars = ax.bar(xs, ys, w * 0.92, color=COLOUR[b], label=name,
                      hatch="//" if "M1" in name else None, edgecolor="white", linewidth=0.5)
        label_bars(ax, bars, lambda v: f"{v:.2f}")
    ax.axhline(1, color=AXIS, linewidth=1)
    ax.set_xticks(range(len(settings)), [s[2] for s in settings])
    ax.set_ylabel("frame time relative to no MSAA, no mipmaps")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8.5, ncol=5, loc="upper left")
    ax.set_ylim(0, 2.1)
    ax.set_title("Cost of anti-aliasing and mipmapping, Bistro interior 1920×1080")
    save(fig, out, "7_quality_cost")


def summary_table(gpu, cpu, out):
    """CSV of the headline numbers, for the report's table."""
    path = os.path.join(out, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["machine", "scene", "backend", "threads", "frame_ms", "speedup_vs_seq",
                    "clear", "transform", "setup", "bin", "raster", "transfer"])
        for machine, data, backends in [("colab", gpu, BACKENDS), ("m1", cpu, ["seq", "omp", "pthreads"])]:
            for s in ["erato.obj", "interior.obj", "exterior.obj"]:
                seq = one(data, experiment="scenes", scene=s, backend="seq")["total"]
                for b in backends:
                    r = one(data, experiment="scenes", scene=s, backend=b)
                    w.writerow([machine, SCENE_NAME[s], b, r["threads"], f"{r['total']:.2f}",
                                f"{seq / r['total']:.2f}"] + [f"{r[st]:.2f}" for st in STAGES])
    print("wrote summary.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True, help="sweep CSV from the CUDA machine (Colab)")
    ap.add_argument("--cpu", required=True, help="sweep CSV from the many-core CPU machine (M1)")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gpu, cpu = load(a.gpu), load(a.cpu)
    scenes_chart(gpu, cpu, a.out)
    stages_chart(gpu, cpu, a.out)
    threads_chart(cpu, a.out)
    resolution_chart(gpu, a.out)
    complexity_chart(gpu, cpu, a.out)
    tile_chart(gpu, cpu, a.out)
    quality_chart(gpu, cpu, a.out)
    summary_table(gpu, cpu, a.out)


if __name__ == "__main__":
    main()
