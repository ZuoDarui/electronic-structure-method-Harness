"""run_large_link.py <carbons> [tau] [max_iteration]: LargeLinKRHF on a straight-chain alkane."""
import sys, time
from pathlib import Path
import numpy as np
from pyscf import lib, scf
import hf_cfmm_torch as h
from large_scf import peak_gib, rss_gib
from large_link_scf import LargeLinKRHF
from make_alkane_xyz import write_xyz
from local_sgx import principal_axis
nc = int(sys.argv[1]); tau = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-10
maxit = int(sys.argv[3]) if len(sys.argv) > 3 else 60
tau_loose = float(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "none" else None
delta_diis = not (len(sys.argv) > 5 and sys.argv[5] == "plain_diis")
import os
memtrace = os.environ.get("LINK_MEMTRACE", "0") == "1"
lib.num_threads(48)
xyz = write_xyz(nc, f"c{nc}h{2*nc+2}.xyz")
lines = Path(xyz).read_text().splitlines()
atoms = [l.split() for l in lines[2:] if l.strip()]
xyz_arr = np.array([[float(v) for v in a[1:4]] for a in atoms])
order = np.argsort(xyz_arr @ principal_axis(xyz_arr), kind="stable")
sorted_xyz = Path(f"c{nc}h{2*nc+2}_sorted.xyz")
sorted_xyz.write_text("\n".join([lines[0], lines[1]] + [lines[2 + i] for i in order]) + "\n")
mol, _ = h.build_molecule_from_xyz(str(sorted_xyz))
print("SYSTEM", nc, "nao", mol.nao, "nelectron", mol.nelectron, "tau", tau, "tau_loose", tau_loose, "delta_diis", delta_diis, flush=True)
t = time.perf_counter(); dm0 = scf.hf.init_guess_by_atom(mol)
print("SAD", round(time.perf_counter() - t, 1), "s rss", round(rss_gib(), 2), flush=True)
solver = LargeLinKRHF(mol, link_tau=tau, max_iteration=maxit, diis_space=6, tau_loose=tau_loose, delta_diis=delta_diis, memtrace=memtrace,
                      log=lambda m: print(m, flush=True))
e, dm = solver.kernel(dm0)
print("LARGE_RESULT", nc, mol.nao, repr(e), "peak_gib", round(peak_gib(), 1), flush=True)
