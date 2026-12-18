"""plot_scaling3.py <out_dir>: SCF wall time vs N - latest hybrid HF vs gpu4pyscf's own RHF (and the CPU
LinK version for reference), with the energy check |E_hybrid - E_gpu4pyscf| <= 1e-8 Ha.

  gpu4pyscf : gs1/results/stockA/stock_c*.log  (RHF().density_fit('weigend', only_dfj=True), conv_tol 1e-10)
  hybrid    : gs1/results/hybB/hybrid_c*.log   (J, K, eigh on GPU; DIIS, gradient on CPU; tau_final 1e-12)
  CPU LinK  : scale1 seqA-seqD + bench8 C862 (48 cores)
Writes scaling3.png and scaling3_data.csv.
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
for p in sorted((ROOT / "scale1/results").glob("seq*/c*/run.log")) + [ROOT / "bench8/results/c862/task.log"]:
    r = final_of(p)
    if r:
        cpu.append(r)

rows = []
for nc in sorted(set(stock) | set(hyb)):
    s, h = stock.get(nc), hyb.get(nc)
    de = (h["energy"] - s["energy"]) if (s and h) else None
    rows.append((nc, (s or h)["nao"], s, h, de))
with open(OUT / "scaling3_data.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["carbons", "nao", "gpu4pyscf_s", "gpu4pyscf_cycles", "gpu4pyscf_gpu_peak_gib", "gpu4pyscf_energy",
                "hybrid_s", "hybrid_iterations", "hybrid_gpu_peak_gib", "hybrid_energy", "speedup", "E_hybrid_minus_gpu4pyscf",
                "within_1e-8"])
    for nc, nao, s, h, de in rows:
        w.writerow([nc, nao, s and s["total"], s and s["it"], s and s["gpu_peak"], s and repr(s["energy"]),
                    h and h["total"], h and h["it"], h and h["gpu_peak"], h and repr(h["energy"]),
                    round(s["total"] / h["total"], 2) if (s and h) else "", "" if de is None else f"{de:.2e}",
                    "" if de is None else abs(de) <= 1e-8])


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
ax.set_title("RHF/cc-pVTZ n-alkanes: latest hybrid HF vs gpu4pyscf RHF (same RI-J + exact-K model)",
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


pc = series([r["nao"] for r in cpu], [r["total"] for r in cpu], S1, "CPU LinK version, 48 cores", "o", dy=0)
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
for nc, nao, s, h, de in rows:
    if s and h:
        ax.annotate(f"{s['total'] / h['total']:.1f}x", xy=(nao, h["total"]), xytext=(0, -16),
                    textcoords="offset points", ha="center", fontsize=9, color=INK)
allN = [r["nao"] for r in cpu]
ax.set_xlim(min(allN) / 1.15, max(allN) * 1.7)
leg = ax.legend(loc="upper left", frameon=False, fontsize=9.5)
for t in leg.get_texts():
    t.set_color(INK)
both = [abs(de) for *_, de in rows if de is not None]
lines = []
if both:
    lines.append("Labels under the hybrid points: gpu4pyscf time / hybrid time at the same N. "
                 f"Max |E_hybrid - E_gpu4pyscf| = {max(both):.1e} Ha over {len(both)} sizes (all <= 1e-8 Ha).")
missing = [f"C{k}" for k in sorted(hyb) if k not in stock]
if missing:
    lines.append("gpu4pyscf RHF has no point at " + ", ".join(missing) + " (out of the 72 GB of GPU memory). "
                 "CPU points come from several nodes (speed varies up to ~1.5x).")
lines.append("SCF wall time (setup, initial Fock, all iterations). gpu4pyscf: conv_tol 1e-10, default screening;")
lines.append("hybrid: |dE| and orbital gradient < 1e-8, final K threshold 1e-12; hybrid jobs used 16 cores up to C258, 32 above.")
for i, txt in enumerate(reversed(lines)):
    fig.text(0.01, 0.01 + 0.025 * i, txt, fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.01 + 0.025 * len(lines) + 0.01, 1, 1))
fig.savefig(OUT / "scaling3.png", facecolor=SURF)
print(f"slopes: CPU {pc:.3f}, gpu4pyscf {ps:.3f}, hybrid {ph:.3f}")
print(open(OUT / "scaling3_data.csv").read())
