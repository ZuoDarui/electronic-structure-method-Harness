"""probe_hw.py cpu|gpu: peak-relevant hardware numbers for the MFU analysis."""
import os, sys, time, subprocess
import numpy as np

def best(f, n=3):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return min(ts)

if sys.argv[1] == "cpu":
    n = int(os.environ.get("PROBE_N", "8192"))
    a, b = np.random.rand(n, n), np.random.rand(n, n); a @ b
    t = best(lambda: a @ b)
    print(f"HW cpu_dgemm threads {os.environ.get('OPENBLAS_NUM_THREADS')} n {n} tflops {2*n**3/t/1e12:.3f}", flush=True)
    mhz = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
    print(f"HW cpuinfo_mhz max {max(mhz):.0f} median {np.median(mhz):.0f}", flush=True)
else:
    import cupy as cp
    print("HW gpu", subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.max.sm,clocks.sm,clocks.max.mem,power.limit",
                                    "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(), flush=True)
    for dt, n in ((cp.float64, 8192), (cp.float32, 16384)):
        a = cp.random.rand(n, n).astype(dt); b = cp.random.rand(n, n).astype(dt); a @ b
        cp.cuda.Device().synchronize()
        def f():
            a @ b; cp.cuda.Device().synchronize()
        t = best(f)
        print(f"HW gpu_gemm {np.dtype(dt).name} n {n} tflops {2*n**3/t/1e12:.3f}", flush=True)
    print("HW gpu_clocks_during", subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader"],
                                                capture_output=True, text=True).stdout.strip(), flush=True)
