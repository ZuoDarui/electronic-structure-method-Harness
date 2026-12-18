"""plot_scaling2.py <out_dir>: refit of the CPU LinK scaling with every measured point, and
CPU vs GPU-only vs hybrid wall time.

Points: scale1 seqA (C43-C344), seqB (C516), seqC (C129, C258 again, C431), seqD (C603),
bench8 (C862, final code).  Every run is a point (C258 appears twice).  Fit: least squares of
log10 t on log10 N; R^2 on the log values.  Writes scaling2_cpu.png, scaling2_gpu.png,
scaling2_data.csv.
"""
import csv
import json
import math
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
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"


def parse(path, gpu_style=False):
    rec = {"k": 0.0, "j": 0.0, "eigh": 0.0}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"(SYSTEM|STAGE \S+ initial Fock|STAGE initial Fock|ITER \S+ \d+|ITER \d+|FINAL|GPU_RESULT|HYBRID_RESULT) (.*)", line)
        if not m:
            continue
        tag, rest = m.groups()
        if tag == "SYSTEM":
            parts = rest.split(); rec["nc"], rec["nao"] = int(parts[0]), int(parts[2]); continue
        if tag in ("GPU_RESULT", "HYBRID_RESULT"):
            if "gpu_peak_gib" in rest:
                rec["gpu_peak"] = float(rest.split("gpu_peak_gib")[1].split()[0])
            continue
        d = json.loads(rest)
        if tag == "FINAL":
            rec.update(total=d["seconds"], peak=d["peak_gib"], energy=d["energy"], it=d["iterations"])
            continue
        rec["k"] += d.get("k_s", 0); rec["j"] += d.get("j_s", 0); rec["eigh"] += d.get("eigh_s") or 0
    return rec if "total" in rec else None


def probe(task_log):
    out = {}
    p = Path(task_log)
    if p.exists():
        for line in p.read_text().splitlines():
            if line.startswith("PROBE"):
                _, key, val = line.split()
                out[key] = float(val)
    return out


cpu = []
for log in sorted((ROOT / "scale1/results").glob("seq*/c*/run.log")):
    r = parse(log)
    if r:
        job = log.parent.parent.name
        r.update(job=job, src=str(log.relative_to(ROOT)), **probe(log.parent.parent / "task.log"))
        cpu.append(r)
r = parse(ROOT / "bench8/results/c862/task.log")
r.update(job="bench8", src="bench8/results/c862/task.log")
cpu.append(r)
cpu.sort(key=lambda r: (r["nao"], r["job"]))

gpu = {}
for log in sorted((ROOT / "gpu1/results").glob("gpu*/driver_c*.log")):
    r = parse(log)
    if r:
        gpu[r["nc"]] = dict(r, src=str(log.relative_to(ROOT)))
for k in gpu:                      # gpu1 counted cupy's default pool only: not a device-wide peak
    gpu[k]["gpu_peak"] = ""
for log in sorted((ROOT / "gpu2/results").glob("gpu*/driver_c*.log")):
    r = parse(log)
    if r and r["nc"] in gpu:
        gpu[r["nc"]]["gpu_peak"] = r.get("gpu_peak")
hyb = {}
for log in sorted((ROOT / "hyb1/results").glob("hyb*/hybrid_c*.log")):
    r = parse(log)
    if r:
        hyb[r["nc"]] = dict(r, src=str(log.relative_to(ROOT)))

with open(OUT / "scaling2_data.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["version", "job", "carbons", "nao", "iterations", "total_s", "K_s", "J_s", "eigh_s",
                "peak_rss_gib", "gpu_peak_gib", "probe_gemm_tflops", "probe_eigh_c172_s", "energy", "source"])
    for r in cpu:
        w.writerow(["cpu_link_48c", r["job"], r["nc"], r["nao"], r["it"], r["total"], round(r["k"], 1), round(r["j"], 1),
                    round(r["eigh"], 1), r["peak"], "", r.get("gemm_tflops", ""), r.get("eigh_c172_s", ""),
                    repr(r["energy"]), r["src"]])
    for name, data in (("gpu_only_1gpu", gpu), ("hybrid_1gpu_32c", hyb)):
        for nc in sorted(data):
            r = data[nc]
            w.writerow([name, "", nc, r["nao"], r["it"], r["total"], round(r["k"], 1), round(r["j"], 1),
                        round(r["eigh"], 1), r["peak"], r.get("gpu_peak", ""), "", "", repr(r["energy"]), r["src"]])


def fit(n, t):
    x, y = np.log10(np.asarray(n, float)), np.log10(np.asarray(t, float))
    p, c = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (p * x + c)) ** 2) / np.sum((y - y.mean()) ** 2)
    return p, c, r2


def style(ax, title, ticks):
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
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))


def series(ax, n, t, color, label, marker="o", dy=0, show_r2=True):
    p, c, r2 = fit(n, t)
    n = np.asarray(n, float)
    xs = np.logspace(np.log10(n.min()) - 0.03, np.log10(n.max()) + 0.03, 50)
    ax.plot(xs, 10 ** (p * np.log10(xs) + c), color=color, linewidth=2, alpha=0.9, zorder=2)
    lab = f"{label}  (slope {p:.2f}" + (f", R² {r2:.3f})" if show_r2 else ")")
    ax.scatter(n, t, s=64, color=color, edgecolor=SURF, linewidth=2, zorder=3, marker=marker, label=lab)
    ax.annotate(f"t ∝ N^{p:.2f}", xy=(xs[-1], 10 ** (p * np.log10(xs[-1]) + c)), xytext=(8, dy),
                textcoords="offset points", va="center", fontsize=10.5, color=INK)
    return p, r2


TICKS = [2500, 5000, 7500, 10000, 15000, 20000, 30000, 50000]
N = [r["nao"] for r in cpu]
fig, ax = plt.subplots(figsize=(9.2, 5.9), dpi=150)
fig.patch.set_facecolor(SURF)
style(ax, "RHF/cc-pVTZ n-alkanes, LinK version (48 CPU cores): all measured points", TICKS)
pw, r2w = series(ax, N, [r["total"] for r in cpu], S1, "SCF wall time", dy=9)
pk, r2k = series(ax, N, [r["k"] for r in cpu], S2, "exchange K, all builds", marker="s")
pe, r2e = series(ax, N, [r["eigh"] for r in cpu], S3, "eigensolver, all iterations", marker="D", dy=-9)
seen = set()
for r in cpu:
    lab = f"C{r['nc']}" + ("*" if r["nc"] in seen else "")
    seen.add(r["nc"])
    star = lab[-1] == "*"
    ax.annotate(lab, xy=(r["nao"], r["total"]), xytext=(9, -3) if star else (0, 9),
                textcoords="offset points", ha="left" if star else "center", va="center" if star else "bottom",
                fontsize=8.5, color=INK2)
ax.set_xlim(min(N) / 1.15, max(N) * 1.7)
leg = ax.legend(loc="upper left", frameon=False, fontsize=10)
for t in leg.get_texts():
    t.set_color(INK)
per_it = fit(N, [r["total"] / r["it"] for r in cpu])
fig.text(0.01, 0.06, f"Least-squares fit of log10 t on log10 N over all {len(cpu)} runs (C258* = repeat in a later job). "
         f"Wall time per SCF iteration: slope {per_it[0]:.2f}, R² {per_it[2]:.3f}.", fontsize=8.5, color=INK2)
fig.text(0.01, 0.035, "Runs come from five jobs on different nodes (node speed varies up to ~1.5x; see the probe columns "
         "of scaling2_data.csv).", fontsize=8.5, color=INK2)
fig.text(0.01, 0.01, "J runs concurrently with K, so the wall time is not the sum of the parts.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.085, 1, 1))
fig.savefig(OUT / "scaling2_cpu.png", facecolor=SURF)
print(f"CPU all points: wall slope {pw:.3f} R2 {r2w:.4f}; K {pk:.3f} R2 {r2k:.4f}; eigh {pe:.3f} R2 {r2e:.4f}; "
      f"per-iteration wall slope {per_it[0]:.3f} R2 {per_it[2]:.4f}; n={len(cpu)}")

fig, ax = plt.subplots(figsize=(9.2, 5.9), dpi=150)
fig.patch.set_facecolor(SURF)
style(ax, "SCF wall time: CPU (48 cores) vs GPU-only vs hybrid (1 GPU + CPU)", TICKS)
pc, _ = series(ax, N, [r["total"] for r in cpu], S1, "CPU LinK version, 48 cores", show_r2=False)
gs = sorted(gpu)
pg, _ = series(ax, [gpu[k]["nao"] for k in gs], [gpu[k]["total"] for k in gs], S2,
               "GPU-only (all gpu4pyscf), 1 GPU + 16 cores", marker="s", dy=8, show_r2=False)
hs = sorted(hyb)
ax.scatter([hyb[k]["nao"] for k in hs], [hyb[k]["total"] for k in hs], s=80, color=S3, edgecolor=SURF,
           linewidth=2, zorder=4, marker="D", label="hybrid: J, K, eigh on GPU; DIIS, gradient on CPU (32 cores)")
for k in hs:
    ax.annotate(f"C{k} hybrid {hyb[k]['total']:.0f} s", xy=(hyb[k]["nao"], hyb[k]["total"]), xytext=(10, -12),
                textcoords="offset points", fontsize=8.5, color=INK2)
ax.set_xlim(min(N) / 1.15, max(N) * 1.7)
leg = ax.legend(loc="upper left", frameon=False, fontsize=10)
for t in leg.get_texts():
    t.set_color(INK)
fig.text(0.01, 0.035, "GPU-only stops at C344: C516 ran out of the 72 GB of GPU memory.", fontsize=8.5, color=INK2)
fig.text(0.01, 0.01, "Hybrid at C516 uses the CPU eigensolver (N above the 23150 cuSOLVER limit in gpu4pyscf).",
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "scaling2_gpu.png", facecolor=SURF)
print(f"GPU-only slope {pg:.3f}; hybrid points " + ", ".join(f"C{k} {hyb[k]['total']:.0f} s" for k in hs))
print(open(OUT / "scaling2_data.csv").read())
