"""plot_scaling.py <out_dir>: log-log time vs number of basis functions.

Reads the LinK (fastest CPU version) runs and the GPU-main runs, fits
log10(t) = p log10(N) + c by least squares and writes
  scaling_cpu.png  - CPU LinK: SCF wall time, K total, eigensolver total
  scaling_gpu.png  - SCF wall time, CPU LinK (48 cores) vs GPU (1 GPU)
  scaling_data.csv - every point used
"""
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.home() / "fieldquantum/hf-link-torch-20261126"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "plots")
OUT.mkdir(parents=True, exist_ok=True)

# reference palette (light): categorical slots 1-3, surface and text tokens
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"


def parse_lean(path):
    """CPU LinK log: total = FINAL seconds; K / J / eigh summed over builds."""
    rec = {"k": 0.0, "j": 0.0, "eigh": 0.0}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"(SYSTEM|STAGE \S+ initial Fock|ITER \S+ \d+|FINAL) (.*)", line)
        if not m:
            continue
        tag, rest = m.groups()
        if tag == "SYSTEM":
            rec["nao"] = int(rest.split()[2]); rec["nc"] = int(rest.split()[0]); continue
        d = json.loads(rest)
        if tag == "FINAL":
            rec.update(total=d["seconds"], peak=d["peak_gib"], energy=d["energy"], it=d["iterations"])
            continue
        rec["k"] += d.get("k_s", 0); rec["j"] += d.get("j_s", 0); rec["eigh"] += d.get("eigh_s") or 0
    return rec if "total" in rec else None


def parse_gpu(path):
    rec = {"k": 0.0, "j": 0.0, "eigh": 0.0}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"(SYSTEM|STAGE initial Fock|ITER \d+|FINAL|GPU_RESULT) (.*)", line)
        if not m:
            continue
        tag, rest = m.groups()
        if tag == "SYSTEM":
            parts = rest.split(); rec["nc"], rec["nao"] = int(parts[0]), int(parts[2]); continue
        if tag == "GPU_RESULT":
            rec["gpu_peak"] = float(rest.split("gpu_peak_gib")[1].split()[0]); continue
        d = json.loads(rest)
        if tag == "FINAL":
            rec.update(total=d["seconds"], peak=d["peak_gib"], energy=d["energy"], it=d["iterations"])
            continue
        rec["k"] += d.get("k_s", 0); rec["j"] += d.get("j_s", 0); rec["eigh"] += d.get("eigh_s") or 0
    return rec if "total" in rec else None


cpu = {}
for p in sorted((ROOT / "scale1/results").glob("seq*/c*/run.log")):
    r = parse_lean(p)
    if r:
        cpu[r["nc"]] = dict(r, src=str(p.relative_to(ROOT)))
if 862 not in cpu:                                   # final code, 2026-11-27
    p = ROOT / "bench8/results/c862/task.log"
    r = parse_lean(p)
    if r:
        cpu[862] = dict(r, src=str(p.relative_to(ROOT)))
gpu = {}
for p in sorted((ROOT / "gpu1/results").glob("gpu*/driver_c*.log")):
    r = parse_gpu(p)
    if r:
        gpu[r["nc"]] = dict(r, src=str(p.relative_to(ROOT)))
# gpu1 logged cupy's default pool only; gpu2 repeated C172-C344 with a
# device-wide memory sampler: take the GPU memory peak from there
for p in sorted((ROOT / "gpu2/results").glob("gpu*/driver_c*.log")):
    r = parse_gpu(p)
    if r and r["nc"] in gpu:
        gpu[r["nc"]]["gpu_peak"] = r["gpu_peak"]
        gpu[r["nc"]]["total_rerun"] = r["total"]
    elif r:
        gpu[r["nc"]] = dict(r, src=str(p.relative_to(ROOT)))
for k in gpu:
    if "total_rerun" not in gpu[k]:
        gpu[k]["gpu_peak"] = ""                      # not measured device-wide

with open(OUT / "scaling_data.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["version", "carbons", "nao", "iterations", "total_s", "K_s", "J_s", "eigh_s",
                "peak_rss_gib", "gpu_peak_gib", "total_s_rerun", "energy", "source"])
    for name, data in (("cpu_link_48c", cpu), ("gpu_1gpu", gpu)):
        for nc in sorted(data):
            r = data[nc]
            w.writerow([name, nc, r["nao"], r["it"], r["total"], round(r["k"], 1), round(r["j"], 1),
                        round(r["eigh"], 1), r["peak"], r.get("gpu_peak", ""), r.get("total_rerun", ""),
                        repr(r["energy"]), r["src"]])


def fit(n, t):
    p, c = np.polyfit(np.log10(n), np.log10(t), 1)
    return p, c


def style(ax, title):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_facecolor(SURF)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.grid(True, which="minor", color=GRID, linewidth=0.4, alpha=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.set_xlabel("number of basis functions N (cc-pVTZ, log scale)", color=INK2, fontsize=11)
    ax.set_ylabel("time (s, log scale)", color=INK2, fontsize=11)
    ax.set_title(title, color=INK, fontsize=13, loc="left", pad=12)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([2500, 5000, 10000, 20000, 30000, 50000]))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))


def series(ax, n, t, color, label, marker="o", dy=0):
    n, t = np.asarray(n, float), np.asarray(t, float)
    p, c = fit(n, t)
    xs = np.logspace(np.log10(n.min()) - 0.03, np.log10(n.max()) + 0.03, 50)
    ax.plot(xs, 10 ** (p * np.log10(xs) + c), color=color, linewidth=2, alpha=0.9, zorder=2)
    ax.scatter(n, t, s=64, color=color, edgecolor=SURF, linewidth=2, zorder=3, marker=marker,
               label=f"{label}  (slope {p:.2f})")
    ax.annotate(f"t ∝ N^{p:.2f}", xy=(xs[-1], 10 ** (p * np.log10(xs[-1]) + c)),
                xytext=(8, dy), textcoords="offset points", va="center", fontsize=10.5, color=INK)
    return p


# ---- figure 1: CPU LinK version
ns = sorted(cpu)
N = [cpu[k]["nao"] for k in ns]
fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=150)
fig.patch.set_facecolor(SURF)
style(ax, "RHF/cc-pVTZ n-alkanes, LinK version (48 CPU cores): time vs basis size")
p_tot = series(ax, N, [cpu[k]["total"] for k in ns], S1, "SCF wall time", dy=9)
p_k = series(ax, N, [cpu[k]["k"] for k in ns], S2, "exchange K, all builds", marker="s")
p_e = series(ax, N, [cpu[k]["eigh"] for k in ns], S3, "eigensolver, all iterations", marker="D", dy=-9)
same = [k for k in ns if "seqA" in cpu[k]["src"]]
p_same = fit([cpu[k]["nao"] for k in same], [cpu[k]["total"] for k in same])[0]
for k in ns:
    ax.annotate(f"C{k}", xy=(cpu[k]["nao"], cpu[k]["total"]), xytext=(0, 9),
                textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
ax.set_xlim(min(N) / 1.15, max(N) * 1.6)
leg = ax.legend(loc="upper left", frameon=False, fontsize=10)
for t in leg.get_texts():
    t.set_color(INK)
fig.text(0.01, 0.06, "Least-squares fit of log10 t on log10 N over all points. C43-C344 ran in one job on one node "
         f"(wall-time slope {p_same:.2f} on those alone);", fontsize=8.5, color=INK2)
fig.text(0.01, 0.035, "C516 and C862 ran as separate jobs on other nodes (node speed varies up to ~1.5x).",
         fontsize=8.5, color=INK2)
fig.text(0.01, 0.01, "J runs concurrently with K, so the wall time is not the sum of the parts.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.085, 1, 1))
fig.savefig(OUT / "scaling_cpu.png", facecolor=SURF)
print("CPU slopes total %.3f K %.3f eigh %.3f same-node total %.3f" % (p_tot, p_k, p_e, p_same))

# ---- figure 2: CPU vs GPU wall time
if gpu:
    fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=150)
    fig.patch.set_facecolor(SURF)
    style(ax, "SCF wall time: LinK version on 48 CPU cores vs GPU-main version on 1 GPU")
    common = [k for k in ns]
    pc = series(ax, [cpu[k]["nao"] for k in common], [cpu[k]["total"] for k in common], S1, "CPU, 48 cores")
    gs = sorted(gpu)
    pg = series(ax, [gpu[k]["nao"] for k in gs], [gpu[k]["total"] for k in gs], S2, "GPU, 1 x RTX PRO 5000 + 16 cores",
                marker="s")
    for k in gs:
        if k in cpu:
            ax.annotate(f"{cpu[k]['total'] / gpu[k]['total']:.1f}x", xy=(gpu[k]["nao"], gpu[k]["total"]),
                        xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
    ax.set_xlim(min(N) / 1.15, max(N) * 1.6)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=10)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.text(0.01, 0.01, "Labels under the GPU points: CPU time / GPU time at the same N.", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "scaling_gpu.png", facecolor=SURF)
    print("slopes cpu %.3f gpu %.3f" % (pc, pg))
print(open(OUT / "scaling_data.csv").read())
