"""plot_scaling4.py <out_dir>: SCF wall time vs N at matched accuracy (|E - E_gpu4pyscf| <= 1e-8 Ha):
CPU LinK version with tau_final 1e-12 and CFMM theta 0.2 (acc1/), the latest hybrid HF (gs1/hyb*) and
gpu4pyscf's own RHF (gs1/stockA).

  gpu4pyscf : gs1/results/stockA/stock_c*.log  (RHF().density_fit('weigend', only_dfj=True), conv_tol 1e-10)
  hybrid    : gs1/results/hybB/hybrid_c*.log   (J, K, eigh on GPU; DIIS, gradient on CPU; tau_final 1e-12)
  CPU LinK  : scale1 seqA-seqD + bench8 C862 (48 cores)
Writes scaling4.png and scaling4_data.csv.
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
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
TICKS = [2500, 5000, 7500, 10000, 15000, 20000, 30000, 50000]


def final_of(path):
    txt = Path(path).read_text()
    m = re.search(r"^SYSTEM (\d+) nao (\d+)", txt, re.M)
    if not m:
        return None
    rec = {"nc": int(m.group(1)), "nao": int(m.group(2))}
    s = re.search(r"^STOCK_RESULT \d+ \d+ (\S+) converged (\S+) cycles (\d+) seconds (\S+) gpu_peak_gib (\S+) peak_rss_gib (\S+)", txt, re.M)
    if s:
        if s.group(2) != "True":
            return None
        rec.update(energy=float(s.group(1)), it=int(s.group(3)), total=float(s.group(4)),
                   gpu_peak=float(s.group(5)), peak=float(s.group(6)))
        return rec
    f = re.search(r"^FINAL (\{.*\})$", txt, re.M)
    if not f:
        return None
    d = json.loads(f.group(1))
    rec.update(energy=d["energy"], it=d["iterations"], total=d["seconds"], peak=d["peak_gib"])
    h = re.search(r"gpu_peak_gib (\S+)", txt.split("HYBRID_RESULT")[-1]) if "HYBRID_RESULT" in txt else None
    rec["gpu_peak"] = float(h.group(1)) if h else ""
    return rec


stock = {r["nc"]: r for r in (final_of(p) for p in sorted((ROOT / "gs1/results").glob("stock*/stock_c*.log"))) if r}
hyb = {r["nc"]: r for r in (final_of(p) for p in sorted((ROOT / "gs1/results").glob("hyb*/hybrid_c*.log"))) if r}
cpu = []
for p in sorted((ROOT / "acc1/results").glob("*/c*_tau1e-12_th0.2/run.log")):
    r = final_of(p)
    if r:
        r["src"] = str(p.relative_to(ROOT))
        cpu.append(r)
cpu = {r["nc"]: r for r in sorted(cpu, key=lambda r: r["src"])}       # one run per size

rows = []
for nc in sorted(set(stock) | set(hyb) | set(cpu)):
    st, h, c = stock.get(nc), hyb.get(nc), cpu.get(nc)
    rows.append((nc, (st or h or c)["nao"], st, h, c))
d = lambda a, b: (a["energy"] - b["energy"]) if (a and b) else None
with open(OUT / "scaling4_data.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["carbons", "nao", "cpu_matched_s", "hybrid_s", "gpu4pyscf_s", "cpu_over_hybrid", "gpu4pyscf_over_hybrid",
                "E_cpu_minus_gpu4pyscf", "E_hybrid_minus_gpu4pyscf", "E_hybrid_minus_cpu", "cpu_energy", "hybrid_energy",
                "gpu4pyscf_energy", "cpu_source"])
    fmt = lambda x: "" if x is None else f"{x:.2e}"
    for nc, nao, st, h, c in rows:
        w.writerow([nc, nao, c and c["total"], h and h["total"], st and st["total"],
                    round(c["total"] / h["total"], 2) if (c and h) else "", round(st["total"] / h["total"], 2) if (st and h) else "",
                    fmt(d(c, st)), fmt(d(h, st)), fmt(d(h, c)), c and repr(c["energy"]), h and repr(h["energy"]),
                    st and repr(st["energy"]), c and c["src"]])


def fit(n, t):
    x, y = np.log10(np.asarray(n, float)), np.log10(np.asarray(t, float))
    p, c = np.polyfit(x, y, 1)
    return p, c, 1 - np.sum((y - (p * x + c)) ** 2) / np.sum((y - y.mean()) ** 2)


fig, ax = plt.subplots(figsize=(9.4, 6.0), dpi=150)
fig.patch.set_facecolor(SURF)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_facecolor(SURF)
ax.grid(True, which="major", color=GRID, linewidth=0.8)
ax.grid(True, which="minor", color=GRID, linewidth=0.4, alpha=0.6)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color(INK2)
ax.tick_params(colors=INK2, labelsize=10)
ax.set_xlabel("number of basis functions N (cc-pVTZ, log scale)", color=INK2, fontsize=11)
ax.set_ylabel("SCF wall time (s, log scale)", color=INK2, fontsize=11)
ax.set_title("RHF/cc-pVTZ n-alkanes at matched accuracy (|E - E_gpu4pyscf| <= 1e-8 Ha)",
             color=INK, fontsize=12.5, loc="left", pad=12)
ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(TICKS))
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))


def series(n, t, color, label, marker, dy=0, dx=8, ha="left"):
    p, c, r2 = fit(n, t)
    n = np.asarray(n, float)
    xs = np.logspace(np.log10(n.min()) - 0.03, np.log10(n.max()) + 0.03, 50)
    ax.plot(xs, 10 ** (p * np.log10(xs) + c), color=color, linewidth=2, alpha=0.9, zorder=2)
    ax.scatter(n, t, s=64, color=color, edgecolor=SURF, linewidth=2, zorder=3, marker=marker,
               label=f"{label}  (slope {p:.2f}, R² {r2:.3f})")
    ax.annotate(f"t ∝ N^{p:.2f}", xy=(xs[-1], 10 ** (p * np.log10(xs[-1]) + c)), xytext=(dx, dy),
                textcoords="offset points", va="center", ha=ha, fontsize=10.5, color=INK)
    return p


kc = sorted(cpu)
pc = series([cpu[k]["nao"] for k in kc], [cpu[k]["total"] for k in kc], S1,
            "CPU LinK version, tau 1e-12, CFMM theta 0.2, 48 cores", "o", dy=0)
ks = sorted(stock)
ps = series([stock[k]["nao"] for k in ks], [stock[k]["total"] for k in ks], S2,
            "gpu4pyscf RHF, 1 GPU", "s", dy=16, dx=-4, ha="right")
# fit the hybrid over the sizes where its eigensolver runs on the GPU (N <= 23150, gpu4pyscf's cuSOLVER
# limit) - the same sizes as gpu4pyscf; above it the eigensolver moves to the CPU (a step in cost)
EIGH_LIMIT = 23150
kh = [k for k in sorted(hyb) if hyb[k]["nao"] <= EIGH_LIMIT]
kx = [k for k in sorted(hyb) if hyb[k]["nao"] > EIGH_LIMIT]
ph = series([hyb[k]["nao"] for k in kh], [hyb[k]["total"] for k in kh], S3,
            "latest hybrid HF (J, K, eigh on GPU; DIIS, gradient on CPU), 1 GPU + CPU", "D", dy=-12)
if kx:
    ax.scatter([hyb[k]["nao"] for k in kx], [hyb[k]["total"] for k in kx], s=64, facecolor=SURF, edgecolor=S3,
               linewidth=2, zorder=3, marker="D", label="latest hybrid HF above N = 23150 (eigensolver on the CPU; not in the fit)")
for nc, nao, st, h, c in rows:
    if c and h:
        ax.annotate(f"{c['total'] / h['total']:.1f}x", xy=(nao, h["total"]), xytext=(0, -16),
                    textcoords="offset points", ha="center", fontsize=9, color=INK)
allN = [r["nao"] for r in list(cpu.values()) + list(hyb.values())]
ax.set_xlim(min(allN) / 1.15, max(allN) * 1.7)
leg = ax.legend(loc="lower right", frameon=False, fontsize=9)
lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi * 1.8)
for t in leg.get_texts():
    t.set_color(INK)
ec = [abs(d(c, st)) for _, _, st, h, c in rows if c and st]
eh = [abs(d(h, st)) for _, _, st, h, c in rows if h and st]
ehc = [abs(d(h, c)) for _, _, st, h, c in rows if h and c and not st]
lines = ["Labels under the hybrid points: CPU time / hybrid time at the same N (CPU runs on 48-core nodes of varying speed)."]
if ec and eh:
    lines.append(f"Max |E - E_gpu4pyscf|: CPU {max(ec):.1e} Ha, hybrid {max(eh):.1e} Ha"
                 + (f"; where gpu4pyscf ran out of GPU memory, max |E_hybrid - E_CPU| = {max(ehc):.1e} Ha." if ehc else "."))
slow = [k for k in kc if "matchB" not in cpu[k]["src"]]
ps_slow = fit([cpu[k]["nao"] for k in slow], [cpu[k]["total"] for k in slow])[0]
lines.append(f"CPU: C43-C344 ran on nodes of equal speed (probe ~2.0 TFLOP/s; slope {ps_slow:.2f} on these alone), "
             "C431 and C516 on a ~1.3-2x faster node (3.9 TFLOP/s).")
lines.append("SCF wall time (setup, initial Fock, all iterations); hybrid fit over N <= 23150 (GPU eigensolver).")
for i, txt in enumerate(reversed(lines)):
    fig.text(0.01, 0.01 + 0.025 * i, txt, fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.01 + 0.025 * len(lines) + 0.01, 1, 1))
fig.savefig(OUT / "scaling4.png", facecolor=SURF)
print(f"slopes: CPU {pc:.3f} (equal-speed nodes C43-C344 {ps_slow:.3f}), gpu4pyscf {ps:.3f}, hybrid {ph:.3f}")
print(open(OUT / "scaling4_data.csv").read())
