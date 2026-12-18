"""probe_hw_dcu.py cpu|gpu: peak-relevant hardware numbers for DCU MFU analysis."""
import json, os, sys, time, subprocess
from pathlib import Path
import numpy as np

def best(f, n=5):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return min(ts)

def run_cmd(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return (r.stdout + "\n" + r.stderr).strip()
    except Exception as e:
        return f"ERR: {e}"

out_dir = Path(os.environ.get("PROBE_OUT", "."))

if sys.argv[1] == "cpu":
    n = int(os.environ.get("PROBE_N", "8192"))
    a, b = np.random.rand(n, n), np.random.rand(n, n)
    _ = a @ b
    t = best(lambda: a @ b, n=3)
    tflops = 2 * n**3 / t / 1e12
    print(f"HW cpu_dgemm threads {os.environ.get('OPENBLAS_NUM_THREADS')} n {n} tflops {tflops:.3f}", flush=True)
    mhz = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
    print(f"HW cpuinfo_mhz max {max(mhz):.0f} median {np.median(mhz):.0f}", flush=True)
else:
    import cupy as cp
    props = cp.cuda.runtime.getDeviceProperties(0)
    clean_props = {}
    for k, v in props.items():
        if isinstance(v, bytes):
            clean_props[k] = v.decode("utf-8", errors="replace")
        elif isinstance(v, (int, float, str, bool)):
            clean_props[k] = v
        else:
            clean_props[k] = str(v)
    print("HW dcu_props " + json.dumps(clean_props), flush=True)

    gemm_res = []
    for dt, ns in ((cp.float64, (4096, 8192, 16384)), (cp.float32, (8192, 16384)), (cp.float16, (16384,))):
        for n in ns:
            a = cp.random.rand(n, n).astype(dt)
            b = cp.random.rand(n, n).astype(dt)
            _ = a @ b
            cp.cuda.Device().synchronize()
            def f():
                _ = a @ b
                cp.cuda.Device().synchronize()
            t = best(f, n=5)
            tflops = 2 * n**3 / t / 1e12
            name = np.dtype(dt).name
            print(f"HW gpu_gemm {name} n {n} tflops {tflops:.3f} time_s {t:.4f}", flush=True)
            gemm_res.append({"dtype": name, "n": n, "tflops": tflops, "time_s": t})
            del a, b
            cp.get_default_memory_pool().free_all_blocks()

    smi_out = {}
    for tool in (["hy-smi"], ["hy-smi", "--showallinfo"], ["rocm-smi", "--showallinfo"], ["rocminfo"]):
        res = run_cmd(tool)
        if not res.startswith("ERR:"):
            smi_out[" ".join(tool)] = res[:12000]
    (out_dir / "dcu_probe.json").write_text(json.dumps({
        "props": clean_props,
        "gemm": gemm_res,
        "smi": smi_out,
    }, indent=2))
    print("HW smi_keys " + ",".join(smi_out.keys()), flush=True)
