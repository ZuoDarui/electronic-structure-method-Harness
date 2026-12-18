"""node_probe.py: node-speed probe at the start of a scaling job (same work on every node):
FP64 GEMM 8192 (best of 3) and the CPU driver's occupied-only eigensolver at C172 (best of 2)."""
import time
from pathlib import Path
import numpy as np
from pyscf import lib
import hf_cfmm_torch as h
from make_alkane_xyz import write_xyz
from local_sgx import principal_axis
from large_link_scf import LeanBandedMetric
lib.num_threads(48)
a = np.random.rand(8192, 8192); b = np.random.rand(8192, 8192); a @ b
best = min((lambda: (lambda t: (a @ b, time.perf_counter() - t)[1])(time.perf_counter()))() for _ in range(3))
print(f"PROBE gemm_tflops {2*8192**3/best/1e12:.2f}", flush=True)
xyz = write_xyz(172, "probe_c172.xyz"); lines = Path(xyz).read_text().splitlines()
atoms = [l.split() for l in lines[2:] if l.strip()]
x = np.array([[float(v) for v in at[1:4]] for at in atoms]); o = np.argsort(x @ principal_axis(x), kind="stable")
p = Path("probe_c172_s.xyz"); p.write_text("\n".join([lines[0], lines[1]] + [lines[2 + i] for i in o]) + "\n")
mol = h.build_molecule_from_xyz(str(p))[0]
met = LeanBandedMetric(mol); hc = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
ts = []
for _ in range(2):
    t = time.perf_counter(); met.occupied(hc, mol.nelectron // 2); ts.append(time.perf_counter() - t)
print(f"PROBE eigh_c172_s {min(ts):.2f}", flush=True)
