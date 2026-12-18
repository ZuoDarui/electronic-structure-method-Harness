"""analyze_flops.py <ab_results_dir> <flops_results_dir>... : per-part FLOPs (model), measured times (A/B same-node
test), power-law fits, achieved FLOP/s, MFU (CPU/GPU), GPU speedup bounds.  Writes flops_analysis.json + .md
next to this script (or $OUT).

Parts of the hybrid (B) and where they run:
  J      GPU  gpu4pyscf MD RI-J        FLOPs: model_j_flops (count_hybrid.py)     time: j_compute_s
  K      GPU  gpu4pyscf Rys K          FLOPs: model_k.flops per build              time: k_compute_s
  xfer   PCIe D up / J,K down          bytes: 8 N^2 per transfer                   time: *_upload_s + *_download_s
  eig0   GPU (N <= 23150) / CPU        dense generalized eigensolver (first iteration / fallback)
  chefsi CPU  F'X products, CholQR2, Rayleigh-Ritz (counts from the eig log record)
  grad   CPU  R = FC - SC(C^T F C), ||L^-1 R||                          (factored path)
  diis   CPU  factored-error inner products (push) + sparse extrapolation + error
  fock   CPU  F = H + J - K/2, energy traces   (memory-bound)
  other  CPU  D = 2 C C^T (dgemm), Delta D, norms
"""
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

GPU_LIMIT = 23150
NSM_CORES = 14080            # RTX PRO 5000 Blackwell (GB202, 110 SM x 128)
FP64_RATIO = 1 / 64          # GB202 FP64 : FP32
CPU_CORES = 48               # cgroup quota of the task
CPU_FLOP_CYCLE = 32          # Zen 5: 2 x 512-bit FMA pipes = 16 DP FMA / cycle


def records(path):
    """(system, [records]) of the LAST molecule in a run.log (skips the C2H6 warm-up)."""
    sysline, recs = None, []
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.startswith("SYSTEM"):
            sysline, recs = line.split(), []
        elif line.startswith("ITER") or line.startswith("STAGE"):
            js = line[line.index("{"):]
            d = json.loads(js.replace("NaN", "null"))
            d["_tag"] = line.split()[0]
            recs.append(d)
        elif line.startswith(("HYBRID_RESULT", "LARGE_RESULT")):
            recs.append({"_tag": "RESULT", "line": line})
    if sysline is None:
        return None, []
    return {"nc": int(sysline[1]), "nao": int(sysline[3]), "nelec": int(sysline[5])}, recs


def builds(recs):
    out = []
    for r in recs:
        for b in r.get("builds", []):
            out.append(b)
    return out


def nblk(n):
    return max(1, int(round(n / 1024)))


def eig_flops(e, n, nocc, gpu_dense):
    """FLOPs of one eigensolver call from its log record; returns (dense_flops, dense_on_gpu, chefsi_flops)."""
    b = n / nblk(n)
    m = e.get("m", nocc)
    dense = cheb = 0.0
    if e.get("mode", "").startswith("dense") or e.get("mode") == "chefsi->dense":
        if gpu_dense:
            dense = 7.0 * n ** 3 + 10.0 * n * b * m          # sygvd with vectors + Y = L^-1 S C
        else:
            dense = 6.0 * n * n * b + 4.0 / 3.0 * n ** 3 + 2.0 * n * n * m
    if e.get("mode", "").startswith("chefsi"):
        passes = e.get("passes", 0)
        cheb = (e.get("vector_applies", 0) * (2.0 * n * n + 8.0 * n * b)
                + passes * (8.0 * n * m * m + 4.0 / 3.0 * m ** 3)
                + (passes + 1) * (6.0 * n * m * m + 9.0 * m ** 3)
                + e.get("products", 0) * 4.0 * n * m)
    return dense, cheb


def dense_cpu_flops(n, nocc):
    b = n / nblk(n)
    return 6.0 * n * n * b + 4.0 / 3.0 * n ** 3 + 2.0 * n * n * nocc + 3.0 * n * b * nocc


def grad_flops(n, nocc):
    b = n / nblk(n)
    return 2.0 * n * n * nocc + 4.0 * n * nocc * nocc + 9.0 * n * b * nocc


def analyze_B(path, fpath):
    sysd, recs = records(path)
    if sysd is None:
        return None
    n, nocc = sysd["nao"], sysd["nelec"] // 2
    gpu_dense = n <= GPU_LIMIT
    T = {k: 0.0 for k in ("J", "K", "xfer", "eig0", "chefsi", "chefsi_apply", "grad", "diis", "fock", "other")}
    F = {k: 0.0 for k in T}
    bl = builds(recs)
    fbl = []
    if fpath and Path(fpath).exists():
        fs, frecs = records(fpath)
        if fs and fs["nc"] == sysd["nc"]:
            fbl = builds(frecs)
    matched = 0
    kinfo = []
    for i, b in enumerate(bl):
        T["J"] += b.get("j_compute_s", 0); T["K"] += b.get("k_compute_s", 0)
        T["xfer"] += sum(b.get(k, 0) for k in ("j_upload_s", "j_download_s", "k_upload_s", "k_download_s"))
        f = None
        if i < len(fbl) and fbl[i]["kind"] == b["kind"] and abs(math.log(fbl[i]["tau"] / b["tau"])) < 0.7:
            f = fbl[i]
        if f is not None and "model_k" in f:
            matched += 1
            F["J"] += f["model_j_flops"]; F["K"] += f["model_k"]["flops"]
            kinfo.append({"kind": b["kind"], "tau": b["tau"], "k_s": b["k_compute_s"], "j_s": b["j_compute_s"],
                          "k_flops": f["model_k"]["flops"], "quartets": f["model_k"]["quartets"],
                          "j_flops": f["model_j_flops"]})
    iters = 0
    for r in recs:
        ph = r.get("phases", {})
        if r["_tag"] == "ITER":
            iters += 1
            e = r.get("eig", {})
            ds = e.get("dense_s", 0.0)
            dfl, cfl = eig_flops(e, n, nocc, gpu_dense)
            T["eig0"] += ds; F["eig0"] += dfl
            T["chefsi"] += ph.get("eigh", {}).get("s", 0.0) - ds; F["chefsi"] += cfl
            T["chefsi_apply"] += e.get("apply_s", 0.0)
            F["chefsi_apply"] += e.get("vector_applies", 0) * (2.0 * n * n + 8.0 * n * n / nblk(n))
            g = ph.get("grad", {}); T["grad"] += g.get("s", 0.0); F["grad"] += g.get("calls", 0) * grad_flops(n, nocc)
            nh = min(max(iters - 2, 0), 6)
            for k in ("diis_push", "diis_extrap", "diis_err"):
                T["diis"] += ph.get(k, {}).get("s", 0.0)
            if ph.get("diis_push", {}).get("calls"):
                F["diis"] += (nh + 1) * 8.0 * n * nocc * nocc
            fe = ph.get("fock_energy", {}); T["fock"] += fe.get("s", 0.0); F["fock"] += fe.get("calls", 0) * 9.0 * n * n
            T["other"] += r.get("other_s", 0.0); F["other"] += 2.0 * n * n * nocc + 4.0 * n * n
        elif r["_tag"] == "STAGE":
            fe = ph.get("fock_energy", {}); T["fock"] += fe.get("s", 0.0); F["fock"] += fe.get("calls", 0) * 9.0 * n * n
    res = next((r["line"] for r in recs if r["_tag"] == "RESULT"), None)
    total = sum(v for k, v in T.items() if k != "chefsi_apply")
    return {"nc": sysd["nc"], "nao": n, "nocc": nocc, "iters": iters, "gpu_dense": gpu_dense, "time": T, "flops": F,
            "builds": len(bl), "builds_matched": matched, "k_builds": kinfo, "parts_total_s": total,
            "converged": res is not None}


def analyze_A(path):
    sysd, recs = records(path)
    if sysd is None:
        return None
    n, nocc = sysd["nao"], sysd["nelec"] // 2
    T = {"jk": 0.0, "J": 0.0, "K": 0.0, "eig": 0.0, "grad": 0.0, "diis": 0.0, "fock": 0.0, "other": 0.0}
    F = {"eig": 0.0, "grad": 0.0}
    iters = 0
    for r in recs:
        ph = r.get("phases", {})
        if r["_tag"] not in ("ITER", "STAGE"):
            continue
        T["jk"] += ph.get("jk", {}).get("s", 0.0)
        for b in r.get("builds", []):
            T["J"] += b.get("j_s", 0); T["K"] += b.get("k_s", 0)
        fe = ph.get("fock_energy", {}); T["fock"] += fe.get("s", 0.0)
        if r["_tag"] == "ITER":
            iters += 1
            T["eig"] += ph.get("eigh", {}).get("s", 0.0); F["eig"] += ph.get("eigh", {}).get("calls", 0) * dense_cpu_flops(n, nocc)
            T["grad"] += ph.get("grad", {}).get("s", 0.0)
            for k in ("diis_push", "diis_extrap", "diis_err"):
                T["diis"] += ph.get(k, {}).get("s", 0.0)
            T["other"] += r.get("other_s", 0.0)
    total = T["jk"] + T["eig"] + T["grad"] + T["diis"] + T["fock"] + T["other"]
    res = next((r["line"] for r in recs if r["_tag"] == "RESULT"), None)
    return {"nc": sysd["nc"], "nao": n, "iters": iters, "time": T, "flops": F, "parts_total_s": total,
            "converged": res is not None}


def hw(task_logs):
    h = {}
    for p in task_logs:
        if not Path(p).exists():
            continue
        for line in Path(p).read_text(errors="replace").splitlines():
            m = re.search(r"HW cpu_dgemm threads (\d+) n \d+ tflops ([\d.]+)", line)
            if m:
                h.setdefault(f"cpu_dgemm_{m.group(1)}", []).append(float(m.group(2)))
            m = re.search(r"HW cpuinfo_mhz max (\d+)", line)
            if m:
                h.setdefault("cpuinfo_mhz_max", []).append(float(m.group(1)))
            m = re.search(r"HW gpu_gemm (\w+) n \d+ tflops ([\d.]+)", line)
            if m:
                h.setdefault(f"gpu_gemm_{m.group(1)}", []).append(float(m.group(2)))
            m = re.search(r"HW gpu .*?, (\d+) MHz, (\d+) MHz", line)
            if m:
                h.setdefault("gpu_sm_max_mhz", []).append(float(m.group(1)))
            m = re.search(r"GEMM_PROBE (\S+) tflops ([\d.]+)", line)
            if m:
                h.setdefault("ab_gemm_probe", {})[m.group(1)] = float(m.group(2))
    return h


def fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & (y > 0)
    if ok.sum() < 2:
        return None
    lx, ly = np.log(x[ok]), np.log(y[ok])
    p, c = np.polyfit(lx, ly, 1)
    r2 = 1 - np.sum((ly - (p * lx + c)) ** 2) / max(np.sum((ly - ly.mean()) ** 2), 1e-300)
    return {"exp": round(float(p), 3), "r2": round(float(r2), 4), "n_points": int(ok.sum())}


def main():
    ab = Path(sys.argv[1])
    fdirs = [Path(p) for p in sys.argv[2:]]
    H = hw([ab / "task.log"] + [d / "task.log" for d in fdirs])
    # rated boost clock (73.7 TFLOP/s FP32 spec); the probe logs the max application clock (3090 MHz) and
    # the clock under DGEMM load (~2445 MHz) separately
    gpu_mhz = 2617.0
    P_gpu = NSM_CORES * 2 * gpu_mhz * 1e6 * FP64_RATIO
    P_gpu_gemm = max(H.get("gpu_gemm_float64", [float("nan")]))
    # CPU clock: single-thread DGEMM / 32 FLOP per cycle, divided by a 0.92 single-core DGEMM efficiency
    f1 = max(H.get("cpu_dgemm_1", [float("nan")])) * 1e12 / CPU_FLOP_CYCLE / 0.92
    P_cpu = CPU_CORES * CPU_FLOP_CYCLE * f1
    peaks = {"gpu_fp64_peak_tflops": P_gpu / 1e12, "gpu_sm_mhz": gpu_mhz, "gpu_dgemm_tflops": P_gpu_gemm,
             "cpu_core_ghz_est": f1 / 1e9, "cpu_fp64_peak_tflops": P_cpu / 1e12,
             "cpu_dgemm48_tflops_flopsnode": max(H.get("cpu_dgemm_48", [float("nan")])),
             "ab_gemm_probe": H.get("ab_gemm_probe", {})}
    rows = []
    for bdir in sorted(ab.glob("B_c*"), key=lambda p: int(p.name[3:])):
        nc = int(bdir.name[3:])
        if nc < 40:
            continue
        fpath = next((d / f"c{nc}" / "run.log" for d in fdirs if (d / f"c{nc}" / "run.log").exists()), None)
        b = analyze_B(bdir / "run.log", fpath)
        a = analyze_A(ab / f"A_c{nc}" / "run.log") if (ab / f"A_c{nc}" / "run.log").exists() else None
        if b is None:
            continue
        probe = peaks["ab_gemm_probe"].get(f"B_c{nc}", float("nan"))
        P_cpu_meas = probe * 1e12
        dev = {"J": "gpu", "K": "gpu", "eig0": "gpu" if b["gpu_dense"] else "cpu", "chefsi": "cpu",
               "chefsi_apply": "cpu", "grad": "cpu", "diis": "cpu", "fock": "cpu", "other": "cpu", "xfer": "pcie"}
        parts = {}
        for k, t in b["time"].items():
            f = b["flops"].get(k, 0.0)
            d = dev[k]
            rate = f / t if t > 0 else float("nan")
            peak = P_gpu if d == "gpu" else P_cpu
            ach = P_gpu_gemm * 1e12 if d == "gpu" else P_cpu_meas
            parts[k] = {"device": d, "time_s": round(t, 3), "flops": f, "tflops": rate / 1e12,
                        "mfu": rate / peak if d != "pcie" else None,
                        "util_vs_dgemm": rate / ach if d != "pcie" else None}
        gpu_t = sum(parts[k]["time_s"] for k in parts if parts[k]["device"] == "gpu")
        gpu_f = sum(parts[k]["flops"] for k in parts if parts[k]["device"] == "gpu")
        cpu_t = sum(parts[k]["time_s"] for k in parts if parts[k]["device"] == "cpu" and k != "chefsi_apply")
        cpu_f = sum(parts[k]["flops"] for k in parts if parts[k]["device"] == "cpu" and k != "chefsi_apply")
        x_t = parts["xfer"]["time_s"]
        TB = gpu_t + cpu_t + x_t
        TA = a["parts_total_s"] if a else float("nan")
        ideal_gpu = gpu_f / P_gpu
        ideal_gpu_gemm = gpu_f / (P_gpu_gemm * 1e12)
        bounds = {
            "T_B_parts_s": TB, "T_A_parts_s": TA, "gpu_s": gpu_t, "cpu_s": cpu_t, "xfer_s": x_t,
            "gpu_flops": gpu_f, "cpu_flops": cpu_f,
            "gpu_mfu": gpu_f / gpu_t / P_gpu if gpu_t else None,
            "cpu_mfu": cpu_f / cpu_t / P_cpu if cpu_t else None,
            # GPU parts at FP64 peak / at measured DGEMM rate, CPU parts unchanged
            "S_gpu_parts_at_peak": gpu_t / ideal_gpu if ideal_gpu else None,
            "T_B_gpu_at_peak_s": cpu_t + x_t + ideal_gpu,
            "S_B_gpu_at_peak": TB / (cpu_t + x_t + ideal_gpu),
            "S_B_gpu_at_dgemm": TB / (cpu_t + x_t + ideal_gpu_gemm),
            "S_B_gpu_free": TB / (cpu_t + x_t),          # Amdahl: GPU work takes no time
            "S_vs_A_measured": TA / TB,
            "S_vs_A_gpu_at_peak": TA / (cpu_t + x_t + ideal_gpu),
            "S_vs_A_gpu_free": TA / (cpu_t + x_t),
        }
        rows.append({"nc": nc, "nao": b["nao"], "iters": b["iters"], "builds": b["builds"],
                     "builds_matched": b["builds_matched"], "gpu_dense": b["gpu_dense"], "parts": parts,
                     "bounds": bounds, "k_builds": b["k_builds"], "A": a, "gemm_probe_B": probe,
                     "converged_B": b["converged"]})
    fits = {}
    if rows:
        N = [r["nao"] for r in rows]
        for k in rows[0]["parts"]:
            fits[k] = {"flops": fit(N, [r["parts"][k]["flops"] for r in rows]),
                       "time": fit(N, [r["parts"][k]["time_s"] for r in rows])}
        fits["total_B"] = {"time": fit(N, [r["bounds"]["T_B_parts_s"] for r in rows]),
                           "flops": fit(N, [r["bounds"]["gpu_flops"] + r["bounds"]["cpu_flops"] for r in rows])}
        fits["total_A"] = {"time": fit(N, [r["bounds"]["T_A_parts_s"] for r in rows])}
        # per-build K: FLOPs vs N for the final full builds at tau = 1e-12
        kf = [(r["nao"], [kb for kb in r["k_builds"] if kb["kind"] == "full" and kb["tau"] <= 1.01e-12]) for r in rows]
        kf = [(n, l[-1]) for n, l in kf if l]
        if kf:
            fits["K_full_1e-12_build"] = {"flops": fit([n for n, _ in kf], [k["k_flops"] for _, k in kf]),
                                          "time": fit([n for n, _ in kf], [k["k_s"] for _, k in kf]),
                                          "quartets": fit([n for n, _ in kf], [k["quartets"] for _, k in kf])}
    out = {"peaks": peaks, "rows": rows, "fits": fits}
    od = Path(os.environ.get("OUT", Path(__file__).resolve().parent))
    (od / "flops_analysis.json").write_text(json.dumps(out, indent=1, default=float))
    lines = [f"peaks: {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in peaks.items() if k != 'ab_gemm_probe'})}"]
    lines.append("| C | N | part | dev | time s | GFLOP | TFLOP/s | MFU | util/dgemm |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        for k, p in r["parts"].items():
            mfu = "" if p["mfu"] is None else f"{100 * p['mfu']:.1f}%"
            ud = "" if p["util_vs_dgemm"] is None else f"{100 * p['util_vs_dgemm']:.1f}%"
            lines.append(f"| {r['nc']} | {r['nao']} | {k} | {p['device']} | {p['time_s']:.1f} | {p['flops'] / 1e9:.0f} | "
                         f"{p['tflops']:.3f} | {mfu} | {ud} |")
    lines.append("")
    for r in rows:
        lines.append(f"C{r['nc']} bounds: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                                        for k, v in r["bounds"].items()}))
    lines.append("fits: " + json.dumps(fits))
    (od / "flops_analysis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
