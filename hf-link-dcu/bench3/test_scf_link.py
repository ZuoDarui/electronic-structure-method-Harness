"""SCF with hf_link_torch (k_engine='link') vs PySCF RHF with DF-J + exact K.

test_scf_link.py <carbons> [tau]
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pyscf import gto, scf, lib
import hf_link_torch as h
from make_alkane_xyz import write_xyz
n = int(sys.argv[1]); tau = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-10
tmp = os.environ.get("LINK_TMP", "/tmp/zdr_link")
mol = gto.M(atom=str(write_xyz(n, f"{tmp}/scf_c{n}.xyz")), basis="cc-pvtz", verbose=0)
print("nao", mol.nao, flush=True)
t = time.perf_counter()
mf = scf.RHF(mol).density_fit(auxbasis="weigend", only_dfj=True)
mf.conv_tol = 1e-10; mf.verbose = 0
e_ref = mf.kernel(); t_ref = time.perf_counter() - t
print("PySCF DF-J + exact K", repr(e_ref), "s", round(t_ref, 1), flush=True)
hf = h.Hartree_Fock(mol, max_memory=16000, jk_engine="pyscf_reference", dense_backend="cpu",
                    k_engine="link", link_options={"tau": tau})
hcore = mol.intor("int1e_kin") + mol.intor("int1e_nuc"); S = mol.intor("int1e_ovlp")
t = time.perf_counter()
e, dm = hf.solve_rhf((mol.nelectron // 2, mol.nelectron // 2), hcore, S, mol, ene_nuc=mol.energy_nuc(), jk_mode="rijcosx",
                     auxbasis="weigend", incremental_k=True, kfull_every=5, tol=1e-8,
                     dm_init=scf.hf.init_guess_by_atom(mol))
print("hf_link_torch", repr(e), "dE", e - e_ref, "s", round(time.perf_counter() - t, 1),
      "iterations", hf.last_scf_result.get("iterations"), flush=True)
