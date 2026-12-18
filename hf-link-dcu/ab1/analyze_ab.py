"""analyze_ab.py <results/ab1 dir> [out_prefix]: same-node A/B summary + measured scaling exponents.

A = CPU LinK (dense eigh), B = hybrid (CheFSI). Reads <dir>/task.log (probes, RUN_END wall incl. setup)
and <dir>/{A,B}_c<nc>/run.log (ITER/FINAL records). Fits log t = a + b log N (least squares)."""
import json, re, sys
from pathlib import Path
import numpy as np

d = Path(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else str(d / "ab_summary")
task = d.joinpath("task.log").read_text().splitlines()
probe = {m.group(1): float(m.group(2)) for l in task if (m := re.match(r"GEMM_PROBE (\S+) tflops ([\d.]+)", l))}
runwall = {}
for l in task:
    m = re.match(r"RUN_END (A|B) (\d+) exit=(\d+) wall_s=(\d+)", l)
    if m: runwall[(m.group(1), int(m.group(2)))] = (int(m.group(3)), int(m.group(4)))


def parse(p):
    its, fin, nao = [], None, None
    for l in p.read_text().splitlines():
        if l.startswith("ITER "):
            its.append(json.loads(l[l.index("{"):].replace("NaN", "null")))
        elif l.startswith("FINAL"):
            fin = json.loads(l[l.index("{"):])
        elif l.startswith("SYSTEM"):
            nao = int(l.split()[3])
    return nao, its, fin


rows = []
for arm in "AB":
    for p in sorted(d.glob(f"{arm}_c*/run.log")):
        nc = int(p.parent.name.split("_c")[1])
        if nc < 40: continue                       # smoke runs
        nao, its, fin = parse(p)
        if fin is None:
            print("INCOMPLETE", arm, nc); continue
        ph = {}
        for it in its:
            for k, v in it.get("phases", {}).items():
                ph[k] = ph.get(k, 0.0) + v["s"]
        r = dict(arm=arm, nc=nc, nao=nao, iters=fin["iterations"], scf_s=fin["seconds"],
                 run_wall_s=runwall.get((arm, nc), (None, None))[1],
                 j_s=sum(i.get("j_s", 0) for i in its), k_s=sum(i.get("k_s", 0) for i in its),
                 jk_s=ph.get("jk", 0.0), eig_s=ph.get("eigh", 0.0),
                 diis_s=sum(ph.get(k, 0.0) for k in ("diis_err", "diis_push", "diis_extrap")),
                 grad_s=ph.get("grad", 0.0), fock_s=ph.get("fock_energy", 0.0),
                 other_s=sum(i.get("other_s", 0.0) for i in its),
                 peak_gib=fin.get("peak_gib"), gpu_peak_gib=fin.get("gpu_peak_gib"),
                 energy=fin["energy"], gemm_probe=probe.get(f"{arm}_c{nc}"))
        rows.append(r)
rows.sort(key=lambda r: (r["arm"], r["nao"]))

cols = ["arm", "nc", "nao", "iters", "scf_s", "run_wall_s", "jk_s", "j_s", "k_s", "eig_s", "diis_s", "grad_s",
        "fock_s", "other_s", "peak_gib", "gpu_peak_gib", "gemm_probe", "energy"]
with open(out + ".csv", "w") as f:
    f.write(",".join(cols) + "\n")
    for r in rows:
        f.write(",".join("" if r[c] is None else str(r[c]) for c in cols) + "\n")


def fit(x, y):
    lx, ly = np.log(x), np.log(y)
    b, a = np.polyfit(lx, ly, 1)
    r2 = np.corrcoef(lx, ly)[0, 1] ** 2
    return b, r2


print("probes (GEMM TFLOP/s per run):", " ".join(f"{k}={v}" for k, v in probe.items()))
for l in task:
    if "PROBE" in l and l.startswith("["): print("  ", l)
for arm, name in (("A", "CPU LinK (dense eigh)"), ("B", "hybrid (CheFSI)")):
    rr = [r for r in rows if r["arm"] == arm]
    if len(rr) < 2: continue
    N = np.array([r["nao"] for r in rr], float)
    print(f"\n== {arm}: {name}")
    for r in rr:
        print(f"  C{r['nc']:<4d} N={r['nao']:6d} it={r['iters']:2d} scf={r['scf_s']:8.1f} s/it={r['scf_s']/r['iters']:7.1f} "
              f"jk={r['jk_s']:7.1f} eig={r['eig_s']:7.1f} diis={r['diis_s']:6.1f} peak={r['peak_gib']} GiB probe={r['gemm_probe']}")
    for lab, key in (("SCF wall", "scf_s"), ("per iter", None), ("J+K", "jk_s"), ("K", "k_s"), ("J", "j_s"),
                     ("eig", "eig_s"), ("DIIS", "diis_s")):
        y = np.array([r["scf_s"] / r["iters"] if key is None else r[key] for r in rr], float)
        if np.any(y <= 0): continue
        b, r2 = fit(N, y)
        loc = " ".join(f"{np.log(y[i+1]/y[i])/np.log(N[i+1]/N[i]):.2f}" for i in range(len(N) - 1))
        sub = [(lo, hi) for lo, hi in ((0, 20000), (10000, 1e9)) if np.sum((N >= lo) & (N <= hi)) >= 3]
        subs = "  ".join(f"[{int(N[(N>=lo)&(N<=hi)].min())}-{int(N[(N>=lo)&(N<=hi)].max())}] "
                         f"{fit(N[(N>=lo)&(N<=hi)], y[(N>=lo)&(N<=hi)])[0]:.2f}" for lo, hi in sub)
        print(f"  {lab:9s} N^{b:.2f} (R2 {r2:.3f})  {subs}  local: {loc}")

A = {r["nc"]: r for r in rows if r["arm"] == "A"}; B = {r["nc"]: r for r in rows if r["arm"] == "B"}
print("\n== A/B per size (same node)")
for nc in sorted(set(A) & set(B)):
    a, b = A[nc], B[nc]
    print(f"  C{nc:<4d} CPU {a['scf_s']:8.1f}  hybrid {b['scf_s']:8.1f}  CPU/hybrid {a['scf_s']/b['scf_s']:.2f}x  "
          f"E_hyb-E_cpu {b['energy']-a['energy']:+.1e}  iters {a['iters']}/{b['iters']}")
