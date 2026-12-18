"""gemm_probe.py <label>: quick node-speed probe before every run (FP64 GEMM 8192, best of 3, 48 threads)."""
import sys, time, numpy as np
a = np.random.rand(8192, 8192); b = np.random.rand(8192, 8192); a @ b
ts = []
for _ in range(3):
    t = time.perf_counter(); a @ b; ts.append(time.perf_counter() - t)
print(f"GEMM_PROBE {sys.argv[1] if len(sys.argv) > 1 else ''} tflops {2*8192**3/min(ts)/1e12:.2f}", flush=True)
