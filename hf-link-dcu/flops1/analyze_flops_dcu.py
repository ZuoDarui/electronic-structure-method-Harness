"""analyze_flops_dcu.py: DCU (BW1000_H, gfx936) MFU analysis using the exact flops1 methodology."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_flops as af

# Hardware constants from flops1/dcu_probe_out/probe.log & dcu_probe.json
DCU_CUS = 80
DCU_SCLK_GHZ = 1.600
# Vector FP64: 80 CU * 64 lanes * 2 FLOP/cycle * 1.60 GHz = 16.384 TFLOP/s
P_DCU_VEC = DCU_CUS * 128 * DCU_SCLK_GHZ * 1e9
# Matrix (MFMA) FP64: 80 CU * 256 FLOP/cycle * 1.60 GHz = 32.768 TFLOP/s
P_DCU_MFMA = DCU_CUS * 256 * DCU_SCLK_GHZ * 1e9
# Measured CuPy FP64 DGEMM (n=8192 matches probe_hw.py; n=4096 peak was 26.220)
P_DCU_DGEMM_8192 = 24.927 * 1e12
P_DCU_DGEMM_4096 = 26.220 * 1e12

# CPU: AMD EPYC 9K84 (Zen 4, 48-core quota, 16 DP FLOP/cycle, 3.704 GHz max boost)
CPU_CORES = 48
CPU_FLOP_CYCLE = 16
CPU_GHZ = 3.704
P_CPU_PEAK = CPU_CORES * CPU_FLOP_CYCLE * CPU_GHZ * 1e9  # 2.844672 TFLOP/s
P_CPU_DGEMM = 1.709 * 1e12

# Patch GPU_LIMIT to match DCU cusolver.py MAX_EIGH_DIM = 5120
af.GPU_LIMIT = 5120


def main():
    base = Path("/home/tione/notebook/home/zuodarui/fieldquantum/hf-link-torch-20261126")
    ab_dir = base / "ab1" / "results_dcu_merged"
    fl_dirs = [base / "flops1" / "results" / "fS2", base / "flops1" / "results" / "fL2"]

    peaks = {
        "dcu_name": "BW1000_H (gfx936)",
        "dcu_cus": DCU_CUS,
        "dcu_sclk_ghz": DCU_SCLK_GHZ,
        "dcu_fp64_vec_peak_tflops": round(P_DCU_VEC / 1e12, 3),
        "dcu_fp64_mfma_peak_tflops": round(P_DCU_MFMA / 1e12, 3),
        "dcu_dgemm_8192_tflops": 24.927,
        "dcu_dgemm_4096_tflops": 26.220,
        "dcu_sgemm_8192_tflops": 58.669,
        "dcu_hgemm_16384_tflops": 273.966,
        "cpu_name": "AMD EPYC 9K84 (Zen 4, 48-core quota)",
        "cpu_fp64_peak_tflops": round(P_CPU_PEAK / 1e12, 3),
        "cpu_dgemm_48t_tflops": 1.709,
        "gpu_eigh_limit": af.GPU_LIMIT,
    }

    rows = []
    for nc in (43, 86, 129, 172, 258, 344, 431, 516):
        bp = ab_dir / f"B_c{nc}" / "run.log"
        ap = ab_dir / f"A_c{nc}" / "run.log"
        fp = next((d / f"c{nc}" / "run.log" for d in fl_dirs if (d / f"c{nc}" / "run.log").exists()), None)
        b = af.analyze_B(bp, fp)
        a = af.analyze_A(ap)
        dev = {
            "J": "dcu", "K": "dcu", "eig0": "dcu" if b["gpu_dense"] else "cpu",
            "chefsi": "cpu", "chefsi_apply": "cpu", "grad": "cpu",
            "diis": "cpu", "fock": "cpu", "other": "cpu", "xfer": "pcie",
        }
        parts = {}
        for k, t in b["time"].items():
            f = b["flops"].get(k, 0.0)
            d = dev[k]
            rate = f / t if t > 0 else float("nan")
            if d == "dcu":
                parts[k] = {
                    "device": d, "time_s": round(t, 3), "flops": f, "tflops": rate / 1e12,
                    "mfu_vec": rate / P_DCU_VEC,
                    "mfu_mfma": rate / P_DCU_MFMA,
                    "util_vs_dgemm": rate / P_DCU_DGEMM_8192,
                }
            elif d == "cpu":
                parts[k] = {
                    "device": d, "time_s": round(t, 3), "flops": f, "tflops": rate / 1e12,
                    "mfu_vec": rate / P_CPU_PEAK,
                    "mfu_mfma": None,
                    "util_vs_dgemm": rate / P_CPU_DGEMM,
                }
            else:
                parts[k] = {
                    "device": d, "time_s": round(t, 3), "flops": f, "tflops": 0.0,
                    "mfu_vec": None, "mfu_mfma": None, "util_vs_dgemm": None,
                }
        dcu_t = sum(parts[k]["time_s"] for k in parts if parts[k]["device"] == "dcu")
        dcu_f = sum(parts[k]["flops"] for k in parts if parts[k]["device"] == "dcu")
        cpu_t = sum(parts[k]["time_s"] for k in parts if parts[k]["device"] == "cpu" and k != "chefsi_apply")
        cpu_f = sum(parts[k]["flops"] for k in parts if parts[k]["device"] == "cpu" and k != "chefsi_apply")
        x_t = parts["xfer"]["time_s"]
        TB = dcu_t + cpu_t + x_t
        TA = a["parts_total_s"]
        dcu_rate = dcu_f / dcu_t if dcu_t > 0 else 0.0
        cpu_rate = cpu_f / cpu_t if cpu_t > 0 else 0.0
        ideal_dcu_vec = dcu_f / P_DCU_VEC
        ideal_dcu_mfma = dcu_f / P_DCU_MFMA
        ideal_dcu_dgemm = dcu_f / P_DCU_DGEMM_8192
        bounds = {
            "T_B_parts_s": TB, "T_A_parts_s": TA, "dcu_s": dcu_t, "cpu_s": cpu_t, "xfer_s": x_t,
            "dcu_flops": dcu_f, "cpu_flops": cpu_f,
            "dcu_tflops": dcu_rate / 1e12,
            "cpu_tflops": cpu_rate / 1e12,
            "dcu_mfu_vec": dcu_rate / P_DCU_VEC,
            "dcu_mfu_mfma": dcu_rate / P_DCU_MFMA,
            "dcu_util_vs_dgemm": dcu_rate / P_DCU_DGEMM_8192,
            "cpu_mfu": cpu_rate / P_CPU_PEAK,
            "cpu_util_vs_dgemm": cpu_rate / P_CPU_DGEMM,
            "S_B_dcu_at_vec_peak": TB / (cpu_t + x_t + ideal_dcu_vec),
            "S_B_dcu_at_mfma_peak": TB / (cpu_t + x_t + ideal_dcu_mfma),
            "S_B_dcu_at_dgemm": TB / (cpu_t + x_t + ideal_dcu_dgemm),
            "S_B_dcu_free": TB / (cpu_t + x_t),
            "S_vs_A_measured": TA / TB,
            "S_vs_A_dcu_free": TA / (cpu_t + x_t),
        }
        rows.append({
            "nc": nc, "nao": b["nao"], "iters": b["iters"], "builds": b["builds"],
            "builds_matched": b["builds_matched"], "gpu_dense": b["gpu_dense"],
            "parts": parts, "bounds": bounds, "converged_B": b["converged"],
        })

    out_dir = base / "flops1"
    (out_dir / "flops_analysis_dcu.json").write_text(json.dumps({"peaks": peaks, "rows": rows}, indent=2, default=float))

    print("=== DCU OVERALL MFU BY MOLECULE ===")
    hdr = "| C | N | DCU_s | CPU_s | Xfer_s | DCU_TF/s | MFU_vec(16.4T) | MFU_mfma(32.8T) | Util/DGEMM(24.9T) | CPU_MFU(2.84T) | J_TF/s (MFU_v) | K_TF/s (MFU_v) |"
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|"
    print(hdr)
    print(sep)
    md_lines = [
        "# DCU (BW1000_H) MFU Analysis",
        "",
        f"Peaks: `{json.dumps(peaks)}`",
        "",
        hdr,
        sep,
    ]
    for r in rows:
        b = r["bounds"]
        pj, pk = r["parts"]["J"], r["parts"]["K"]
        line = (
            f"| C{r['nc']} | {r['nao']} | {b['dcu_s']:.1f} | {b['cpu_s']:.1f} | {b['xfer_s']:.1f} | "
            f"{b['dcu_tflops']:.3f} | {100*b['dcu_mfu_vec']:.2f}% | {100*b['dcu_mfu_mfma']:.2f}% | "
            f"{100*b['dcu_util_vs_dgemm']:.2f}% | {100*b['cpu_mfu']:.1f}% | "
            f"{pj['tflops']:.3f} ({100*pj['mfu_vec']:.2f}%) | {pk['tflops']:.3f} ({100*pk['mfu_vec']:.2f}%) |"
        )
        print(line)
        md_lines.append(line)

    nv_path = out_dir / "flops_analysis.json"
    if nv_path.exists():
        nv = json.loads(nv_path.read_text())
        nv_map = {r["nc"]: r for r in nv["rows"]}
        print("\n=== DCU vs NVIDIA (RTX PRO 5000 Blackwell) ===")
        nhdr = "| C | N | DCU TF/s | NV TF/s | DCU/NV算力比 | DCU MFU_vec | DCU MFU_mfma | NV MFU(1.151T) | DCU Amdahl上限(S_B_free) |"
        nsep = "|---|---|---|---|---|---|---|---|---|"
        print(nhdr)
        print(nsep)
        md_lines += ["", "## DCU vs NVIDIA (RTX PRO 5000 Blackwell)", "", nhdr, nsep]
        for r in rows:
            nr = nv_map.get(r["nc"])
            if not nr:
                continue
            b = r["bounds"]
            nb = nr["bounds"]
            nv_tf = nb["gpu_flops"] / nb["gpu_s"] / 1e12
            ratio = b["dcu_tflops"] / nv_tf if nv_tf > 0 else 0.0
            line = (
                f"| C{r['nc']} | {r['nao']} | {b['dcu_tflops']:.3f} | {nv_tf:.3f} | {ratio:.2f}x | "
                f"{100*b['dcu_mfu_vec']:.2f}% | {100*b['dcu_mfu_mfma']:.2f}% | {100*nb['gpu_mfu']:.1f}% | "
                f"{b['S_B_dcu_free']:.2f}x |"
            )
            print(line)
            md_lines.append(line)

    print("\n=== C516 PER-PART BREAKDOWN ===")
    r516 = rows[-1]
    for k, p in r516["parts"].items():
        mv = "" if p["mfu_vec"] is None else f"{100*p['mfu_vec']:.2f}%"
        mm = "" if p["mfu_mfma"] is None else f"{100*p['mfu_mfma']:.2f}%"
        ud = "" if p["util_vs_dgemm"] is None else f"{100*p['util_vs_dgemm']:.2f}%"
        print(f"  {k:12s} dev={p['device']:4s} t={p['time_s']:7.1f}s  GF={p['flops']/1e9:9.0f}  TF/s={p['tflops']:6.3f}  MFU_v={mv:7s}  MFU_m={mm:7s}  /dgemm={ud}")

    (out_dir / "flops_analysis_dcu.md").write_text("\n".join(md_lines) + "\n")


if __name__ == "__main__":
    main()
