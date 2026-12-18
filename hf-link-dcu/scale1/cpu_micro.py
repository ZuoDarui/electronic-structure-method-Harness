"""cpu_micro.py: per-component CPU timings on a dedicated 48-core node, to compare with the GPU phases.
  1. FP64 GEMM rate (numpy/OpenBLAS, 48 threads)
  2. CFMM-RI-J build alone (no concurrent K) with 48 and 8 threads, SAD density, C172/C344/C516
  3. occupied-orbital eigensolver of the CPU driver (LeanBandedMetric) at C172/C344"""
import time, sys
from pathlib import Path
import numpy as np
from pyscf import lib, scf
import hf_cfmm_torch as h
from make_alkane_xyz import write_xyz
from local_sgx import principal_axis
from large_link_scf import LeanBandedMetric

def mol_of(nc):
    xyz = write_xyz(nc, f"c{nc}.xyz"); lines = Path(xyz).read_text().splitlines()
    atoms = [l.split() for l in lines[2:] if l.strip()]
    x = np.array([[float(v) for v in a[1:4]] for a in atoms]); o = np.argsort(x @ principal_axis(x), kind="stable")
    p = Path(f"c{nc}_s.xyz"); p.write_text("\n".join([lines[0], lines[1]] + [lines[2 + i] for i in o]) + "\n")
    return h.build_molecule_from_xyz(str(p))[0]

lib.num_threads(48)
a = np.random.rand(8192, 8192); b = np.random.rand(8192, 8192); a @ b
t = time.perf_counter(); a @ b; dt = time.perf_counter() - t
print(f"GEMM fp64 8192: {2*8192**3/dt/1e12:.2f} TFLOP/s (48 threads)", flush=True)
for nc in (172, 344, 516):
    mol = mol_of(nc); dm = scf.hf.init_guess_by_atom(mol)
    hf = h.Hartree_Fock(mol, max_memory=65536, jk_engine="cfmm_rij", dense_backend="cpu", j_threads=48,
                        k_threads=48, k_engine="local_sgx", cfmm_options={"order": 12, "theta": 0.3, "box_bohr": 6.0})
    for thr in (48, 8):
        lib.num_threads(thr)
        t = time.perf_counter(); hf.build_ri_j(dm, "weigend"); t1 = time.perf_counter() - t
        t = time.perf_counter(); hf.build_ri_j(dm, "weigend"); t2 = time.perf_counter() - t
        print(f"J C{nc} nao {mol.nao} threads {thr}: first {t1:.1f} s, steady {t2:.1f} s", flush=True)
    lib.num_threads(48)
    if nc <= 344:
        met = LeanBandedMetric(mol); hcore = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
        t = time.perf_counter(); met.occupied(hcore, mol.nelectron // 2); te = time.perf_counter() - t
        print(f"eigh(occupied) C{nc}: {te:.1f} s", flush=True)
    del hf
