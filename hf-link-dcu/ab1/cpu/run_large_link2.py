"""run_large_link2.py <carbons> <tau_final> <cfmm_theta> [cfmm_order]: the CPU LinK lean SCF
(run_large_link.py) with the CFMM-RI-J accuracy exposed (defaults there: order 12, theta 0.3)."""
import sys, time
from pathlib import Path
import numpy as np
from pyscf import lib, scf
import hf_cfmm_torch as h
from large_scf import peak_gib, rss_gib
from large_link_scf import LargeLinKRHF
from make_alkane_xyz import write_xyz
from local_sgx import principal_axis

nc, tau, theta = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
order = int(sys.argv[4]) if len(sys.argv) > 4 else 12
lib.num_threads(48)
xyz = write_xyz(nc, f"c{nc}h{2*nc+2}.xyz")
lines = Path(xyz).read_text().splitlines()
atoms = [l.split() for l in lines[2:] if l.strip()]
x = np.array([[float(v) for v in a[1:4]] for a in atoms])
o = np.argsort(x @ principal_axis(x), kind="stable")
p = Path(f"c{nc}h{2*nc+2}_sorted.xyz")
p.write_text("\n".join([lines[0], lines[1]] + [lines[2 + i] for i in o]) + "\n")
mol, _ = h.build_molecule_from_xyz(str(p))
print("SYSTEM", nc, "nao", mol.nao, "nelectron", mol.nelectron, "tau", tau, "cfmm_theta", theta, "cfmm_order", order, flush=True)
t = time.perf_counter(); dm0 = scf.hf.init_guess_by_atom(mol)
print("SAD", round(time.perf_counter() - t, 1), "s", flush=True)
solver = LargeLinKRHF(mol, link_tau=tau, max_iteration=60, diis_space=6, tau_loose=1e-8,
                      cfmm_options={"order": order, "theta": theta, "box_bohr": 6.0},
                      log=lambda m: print(m, flush=True))
e, dm = solver.kernel(dm0)
print("LARGE_RESULT", nc, mol.nao, repr(e), "peak_gib", round(peak_gib(), 1), flush=True)
