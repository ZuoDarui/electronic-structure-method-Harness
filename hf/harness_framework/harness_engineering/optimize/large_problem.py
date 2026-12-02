"""Trusted DF-panel problems for systems whose dense DF tensor does not fit (e.g. water64/cc-pVTZ).

The dense contract hands the candidate B[P, p, q] (8 naux nao^2 bytes: 501 GB for water64).
The panel contract hands, for every atom A, the DF rows of A's AOs restricted to the AO
columns that carry a non-negligible factor:

    panel_A = B[:, ao(A), cols_A],   cols_A = { q : max_{P, p in A} |B[P,p,q]| > tau } U ao(A)

B is the same Coulomb-metric Cholesky factor PySCF's ``cholesky_eri`` builds
(B = L^-1 (P|pq), L L^T = (P|Q)); dropped entries are below tau in magnitude. Rows are
complete (both triangles), so every J/K contraction is a GEMM on one panel.

This module is trusted harness code (it imports PySCF); candidates only ever receive the
written arrays. It also provides the target-side counting used by foresight (panel widths
of a sample of atoms) and the proxy-side screening-error measurements of the error model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

SCHEMA = "hf.df-panels/1"


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_file(path, chunk=1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- molecules
def molecule(atom: str, basis: str, auxbasis: str = "weigend", max_memory=64000):
    from pyscf import df, gto
    mol = gto.M(atom=atom, basis=basis, unit="Angstrom", verbose=0, max_memory=max_memory)
    return mol, df.addons.make_auxmol(mol, auxbasis)


def metric_factor(auxmol):
    import scipy.linalg
    j2c = auxmol.intor("int2c2e", hermi=1)
    return scipy.linalg.cholesky(j2c, lower=True, check_finite=False)


def atom_rows(mol, auxmol, low, atom: int) -> np.ndarray:
    """B[:, ao(atom), :] (naux, nA, nao), identical to PySCF cholesky_eri rows up to rounding."""
    import scipy.linalg
    from pyscf import df
    sh0, sh1, ao0, ao1 = mol.aoslice_by_atom()[atom]
    naux = auxmol.nao_nr()
    j3c = df.incore.aux_e2(mol, auxmol, "int3c2e", aosym="s1",
                           shls_slice=(int(sh0), int(sh1), 0, mol.nbas, 0, auxmol.nbas))
    rhs = j3c.reshape(-1, naux).T
    del j3c
    rows = scipy.linalg.solve_triangular(low, rhs, lower=True, overwrite_b=True, check_finite=False)
    return rows.reshape(naux, int(ao1 - ao0), mol.nao_nr())


def column_max(rows: np.ndarray) -> np.ndarray:
    out = np.zeros(rows.shape[2])
    for p0 in range(0, rows.shape[0], 256):
        np.maximum(out, np.abs(rows[p0:p0 + 256]).max(axis=(0, 1)), out=out)
    return out


def panel_columns(colmax: np.ndarray, ao0: int, ao1: int, tau: float) -> np.ndarray:
    keep = colmax > tau
    keep[ao0:ao1] = True
    return np.flatnonzero(keep).astype(np.int64)


# ----------------------------------------------------------------------------- writing
def write_panels(atom: str, basis: str, out_dir: Path, tau: float, *, auxbasis="weigend",
                 max_memory=64000, log=print) -> dict:
    """Build every atom panel and write them as raw .npy files plus an index (trusted)."""
    out_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    mol, auxmol = molecule(atom, basis, auxbasis, max_memory)
    low = metric_factor(auxmol)
    n, naux = mol.nao_nr(), auxmol.nao_nr()
    slices = mol.aoslice_by_atom()
    files, rows_index, cols_all, offsets, widths = [], [], [], [0], []
    for a in range(mol.natm):
        t0 = time.perf_counter()
        rows = atom_rows(mol, auxmol, low, a)
        ao0, ao1 = int(slices[a][2]), int(slices[a][3])
        cols = panel_columns(column_max(rows), ao0, ao1, tau)
        panel = np.ascontiguousarray(rows[:, :, cols])
        del rows
        name = f"panel_{a:04d}.npy"
        np.save(out_dir / name, panel)
        files.append(name)
        rows_index.append([ao0, ao1])
        cols_all.append(cols)
        offsets.append(offsets[-1] + cols.size)
        widths.append(int(cols.size))
        del panel
        if log and (a < 3 or a % 16 == 0 or a == mol.natm - 1):
            log(f"panel {a + 1}/{mol.natm} nA={ao1 - ao0} width={cols.size}/{n} {time.perf_counter() - t0:.1f}s")
    np.savez(out_dir / "panel_index.npz", atom_rows=np.asarray(rows_index, dtype=np.int64),
             cols=np.concatenate(cols_all), offsets=np.asarray(offsets, dtype=np.int64))
    stored = sum(8 * naux * (r[1] - r[0]) * w for r, w in zip(rows_index, widths))
    index = {"schema": SCHEMA, "tau": tau, "nao": n, "naux": naux, "natm": mol.natm,
             "basis": basis, "auxbasis": auxbasis, "files": files, "widths": widths,
             "stored_bytes": stored, "dense_bytes": 8 * naux * n * n,
             "stored_fraction": stored / (8 * naux * n * n),
             "build_seconds": time.perf_counter() - started}
    (out_dir / "panel_index.json").write_text(json.dumps(index, indent=1) + "\n")
    return index


def load_panels(directory: Path, mmap=True) -> dict:
    """Read-only panel set: {'naux','nao','atom_rows','cols','blocks'} (blocks are memmaps)."""
    directory = Path(directory)
    index = json.loads((directory / "panel_index.json").read_text())
    with np.load(directory / "panel_index.npz") as archive:
        atom_rows_ = archive["atom_rows"].copy()
        cols = archive["cols"].copy()
        offsets = archive["offsets"].copy()
    blocks = [np.load(directory / name, mmap_mode="r" if mmap else None) for name in index["files"]]
    return {"naux": int(index["naux"]), "nao": int(index["nao"]), "tau": float(index["tau"]),
            "atom_rows": atom_rows_, "cols": [cols[offsets[a]:offsets[a + 1]] for a in range(len(blocks))],
            "blocks": blocks}


# ----------------------------------------------------------------------------- trusted J/K on panels
def panel_jk(panels: dict, density: np.ndarray, aux_block: int = 64):
    """Trusted reference J and K of an arbitrary symmetric density from DF panels (float64).

    J = sum_P <B_P, D> B_P ; K = sum_P B_P D B_P via D = V diag(w) V^T:
    K = sum_P (B_P V) diag(w) (B_P V)^T, evaluated in auxiliary blocks."""
    n, naux = panels["nao"], panels["naux"]
    d = 0.5 * (density + density.T)
    rho = np.zeros(naux)
    for (a0, a1), cols, block in zip(panels["atom_rows"], panels["cols"], panels["blocks"]):
        rho += block.reshape(naux, -1) @ d[a0:a1][:, cols].reshape(-1)
    j = np.zeros((n, n))
    for (a0, a1), cols, block in zip(panels["atom_rows"], panels["cols"], panels["blocks"]):
        j[a0:a1, cols] += (rho @ block.reshape(naux, -1)).reshape(a1 - a0, cols.size)
    w, v = np.linalg.eigh(d)
    k = np.zeros((n, n))
    for p0 in range(0, naux, aux_block):
        p1 = min(naux, p0 + aux_block)
        h = np.empty((n, p1 - p0, n))
        for (a0, a1), cols, block in zip(panels["atom_rows"], panels["cols"], panels["blocks"]):
            part = block[p0:p1].reshape(-1, cols.size) @ v[cols]              # ((p1-p0)*nA, n)
            h[a0:a1] = part.reshape(p1 - p0, a1 - a0, n).transpose(1, 0, 2)
        flat = h.reshape(n, -1)
        k += (flat * np.tile(w, p1 - p0)) @ flat.T
    return 0.5 * (j + j.T), 0.5 * (k + k.T)


# ----------------------------------------------------------------------------- target counting
def count_widths(atom: str, basis: str, atoms, taus, *, auxbasis="weigend", max_memory=64000) -> dict:
    """Panel widths of selected atoms for several thresholds: foresight's workload/memory count
    on the target itself, at a small fraction of the cost of building every panel."""
    mol, auxmol = molecule(atom, basis, auxbasis, max_memory)
    low = metric_factor(auxmol)
    slices = mol.aoslice_by_atom()
    out = []
    for a in atoms:
        t0 = time.perf_counter()
        rows = atom_rows(mol, auxmol, low, int(a))
        colmax = column_max(rows)
        ao0, ao1 = int(slices[a][2]), int(slices[a][3])
        out.append({"atom": int(a), "symbol": mol.atom_pure_symbol(int(a)), "nA": ao1 - ao0,
                    "widths": {f"{t:g}": int(panel_columns(colmax, ao0, ao1, t).size) for t in taus},
                    "seconds": time.perf_counter() - t0})
        del rows
    return {"nao": mol.nao_nr(), "naux": auxmol.nao_nr(), "natm": mol.natm, "atoms": out}


# ----------------------------------------------------------------------------- error model (proxies)
def screening_errors(atom: str, basis: str, taus, *, seed=20261123, auxbasis="weigend", max_memory=64000,
                     reference_density=None) -> dict:
    """Fixed-density screening errors (BORN Eq. 4, first term) on one proxy.

    For each tau: max |dJ|, |dK| on the gate's two random trial densities and their sum
    (seed and construction as science._prepare_worker), and at the reference density
    max |dF| (F = H + J - K/2) and dE = Tr[D (dJ - dK/2)]/2."""
    from pyscf import scf
    mol, auxmol = molecule(atom, basis, auxbasis, max_memory)
    if reference_density is None:
        # Before the dense rows exist, so PySCF keeps its DF tensor in memory (no scratch file).
        ref = scf.RHF(mol).density_fit(auxbasis=auxbasis)
        ref.max_memory = ref.with_df.max_memory = max_memory
        ref.conv_tol, ref.conv_tol_grad = 1e-8, 1e-9
        ref.kernel()
        reference_density = ref.make_rdm1()
        del ref
    low = metric_factor(auxmol)
    n, naux = mol.nao_nr(), auxmol.nao_nr()
    slices = mol.aoslice_by_atom()
    full_rows = [atom_rows(mol, auxmol, low, a) for a in range(mol.natm)]
    colmax = [column_max(r) for r in full_rows]
    rng = np.random.default_rng(seed)
    trial = rng.normal(size=(2, n, n)) * 0.2
    trial = (trial + trial.transpose(0, 2, 1)) * 0.5
    densities = {"trial0": trial[0], "trial1": trial[1], "trialsum": trial[0] + trial[1]}
    densities["reference"] = np.asarray(reference_density)

    def panels_for(tau):
        rows_index, cols, blocks = [], [], []
        for a in range(mol.natm):
            ao0, ao1 = int(slices[a][2]), int(slices[a][3])
            c = np.arange(n) if tau is None else panel_columns(colmax[a], ao0, ao1, tau)
            rows_index.append([ao0, ao1]); cols.append(c); blocks.append(np.ascontiguousarray(full_rows[a][:, :, c]))
        return {"nao": n, "naux": naux, "atom_rows": np.asarray(rows_index), "cols": cols, "blocks": blocks}

    exact = panels_for(None)
    base = {name: panel_jk(exact, d) for name, d in densities.items()}
    results = []
    for tau in taus:
        screened = panels_for(tau)
        stored = sum(b.size for b in screened["blocks"]) / (naux * n * n)
        row = {"tau": tau, "stored_fraction": stored}
        jk = {name: panel_jk(screened, d) for name, d in densities.items()}
        row["trial_j_max_abs"] = max(float(np.abs(jk[k][0] - base[k][0]).max()) for k in ("trial0", "trial1", "trialsum"))
        row["trial_k_max_abs"] = max(float(np.abs(jk[k][1] - base[k][1]).max()) for k in ("trial0", "trial1", "trialsum"))
        dj = jk["reference"][0] - base["reference"][0]
        dk = jk["reference"][1] - base["reference"][1]
        row["ref_fock_max_abs"] = float(np.abs(dj - 0.5 * dk).max())
        row["ref_energy_abs"] = abs(float(0.5 * np.vdot(reference_density, dj - 0.5 * dk)))
        results.append(row)
    return {"nao": n, "naux": naux, "natm": mol.natm, "taus": list(taus), "results": results}


# ----------------------------------------------------------------------------- public problem + private reference
def trial_densities(n: int, seed: int) -> np.ndarray:
    """Exactly the gate's construction (science._prepare_worker)."""
    rng = np.random.default_rng(seed)
    trial = rng.normal(size=(2, n, n)) * 0.2
    return (trial + trial.transpose(0, 2, 1)) * 0.5


def prepare_public(atom: str, basis: str, case_id: str, out_dir: Path, tau: float, *, seed=20261123,
                   auxbasis="weigend", max_memory=64000, log=print) -> dict:
    """Public panel problem: header.npz (small arrays + metadata committing to every panel file)
    and panels/ (raw .npy blocks). Mirrors science._prepare_worker's public fields."""
    import pyscf
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    index = write_panels(atom, basis, out_dir / "panels", tau, auxbasis=auxbasis, max_memory=max_memory, log=log)
    mol, auxmol = molecule(atom, basis, auxbasis, max_memory)
    n = mol.nao_nr()
    overlap = mol.intor_symmetric("int1e_ovlp")
    eigenvalues = np.linalg.eigvalsh(overlap)
    rank = int(np.count_nonzero(eigenvalues > 1e-10))
    if rank != n:
        raise ValueError("full-rank overlap above 1e-10 required")
    t0 = time.perf_counter()
    hashes = {name: sha256_file(out_dir / "panels" / name)
              for name in index["files"] + ["panel_index.npz", "panel_index.json"]}
    metadata = {
        "schema_version": 1, "id": case_id, "method": "RHF", "integral_mode": "df", "df_storage": "panels",
        "units": {"energy": "hartree", "geometry": "bohr"},
        "geometry_bohr": [[mol.atom_symbol(i), *map(float, mol.atom_coord(i))] for i in range(mol.natm)],
        "basis": basis, "ao_labels": mol.ao_labels(), "ao_representation": "real spherical Gaussian AO, PySCF ordering",
        "nao": n, "naux": int(auxmol.nao_nr()), "overlap_rank": rank, "lindep_tol": 1e-10,
        "nelectron": int(mol.nelectron), "charge": int(mol.charge), "spin": int(mol.spin), "dtype": "float64",
        "auxbasis": auxbasis, "random_seed": seed, "panel_tau": tau,
        "panel_files_sha256": hashes, "panel_stored_bytes": index["stored_bytes"],
        "conventions": {"df_panels": "for atom A: blocks[A][P, p-a0, j] = B[P, p, cols[A][j]], B the Coulomb-metric "
                                     "Cholesky factor ((pq|rs)~=sum_P B[P,p,q]B[P,r,s]); entries of B outside every "
                                     "panel are below panel_tau in magnitude",
                        "density": "spin-summed D=2*C_occ@C_occ.T", "fock": "F=H+J(D)-K(D)/2",
                        "energy": "E=Tr[D@(H+F)]/2+Enuc", "occupations": "ascending MO energies; 2 for nocc lowest then 0"},
        "provider": {"pyscf_version": pyscf.__version__, "numpy_version": np.__version__},
        "reference_boundary": "Independent SCF algorithm (PySCF DF-RHF on the unscreened factor); shared PySCF integrals.",
    }
    arrays = {"overlap": overlap,
              "hcore": mol.intor_symmetric("int1e_kin") + mol.intor_symmetric("int1e_nuc"),
              "enuc": np.asarray(mol.energy_nuc(), dtype=np.float64),
              "nelectron": np.asarray(mol.nelectron, dtype=np.int64),
              "trial_densities": trial_densities(n, seed)}
    identity = hashlib.sha256(_json({"metadata": metadata,
                                     "arrays": {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
                                                for k, v in arrays.items()}}).encode()).hexdigest()
    metadata["identity_sha256"] = identity
    np.savez(out_dir / "header.npz", **arrays, metadata_json=np.asarray(_json(metadata)))
    record = {"id": case_id, "problem_path": str((out_dir / "header.npz").resolve()),
              "input_sha256": sha256_file(out_dir / "header.npz"), "panels": str((out_dir / "panels").resolve()),
              "identity": {"case_id": case_id, "nao": n, "nelectron": int(mol.nelectron), "naux": int(auxmol.nao_nr()),
                           "scientific_input_sha256": identity, "panel_tau": tau},
              "panel_index": {k: index[k] for k in ("stored_bytes", "stored_fraction", "build_seconds", "widths")},
              "hash_seconds": time.perf_counter() - t0}
    (out_dir / "prepared.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def reference(atom: str, basis: str, out_path: Path, *, seed=20261123, auxbasis="weigend",
              max_memory=900000, energy_tol=1e-8, diis_cycles=40, restarts=4, restart_cycles=15,
              log=print) -> dict:
    """Trusted PySCF DF-RHF on the unscreened factor (same settings as science._prepare_worker):
    energy, density, MOs, J/K of the gate's trial densities and of the converged density."""
    import pyscf
    from pyscf import scf
    mol, _ = molecule(atom, basis, auxbasis, max_memory)
    mf = scf.RHF(mol).density_fit(auxbasis=auxbasis)
    mf.max_memory = max_memory
    mf.with_df.max_memory = max_memory
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = energy_tol, 1e-9, 150
    mf.verbose = 4
    # Convergence, as science._prepare_worker: |dE| <= 1e-8 (user requirement 2026-11-27) and orbital
    # gradient < 1e-9, both required. (The earlier 1e-12 was below the ~5e-11 floating-point jitter of a
    # ~5e3 Eh energy and could not be met.)
    def converged_check(env):
        return env["norm_gorb"] < 1e-9 and abs(env["e_tot"] - env["last_hf_e"]) < energy_tol
    mf.check_convergence = converged_check
    mf.max_cycle = diis_cycles
    t0 = time.perf_counter()
    energy = mf.kernel()
    stages = [{"stage": "diis", "converged": bool(mf.converged), "energy": float(energy)}]
    for restart in range(restarts):
        if mf.converged:
            break
        # DIIS stagnated: restart from the current density with an empty DIIS subspace.
        mf.max_cycle = restart_cycles
        energy = mf.kernel(dm0=mf.make_rdm1())
        stages.append({"stage": f"diis_restart{restart + 1}", "converged": bool(mf.converged), "energy": float(energy)})
    t_scf = time.perf_counter() - t0
    fock = mf.get_fock(dm=mf.make_rdm1())
    grad_norm = float(np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock)))
    if not mf.converged or not np.isfinite(energy) or grad_norm >= 1e-9:
        raise RuntimeError(f"trusted PySCF reference SCF did not converge (|g|={grad_norm:.2e}, {stages})")
    dm = mf.make_rdm1()
    trial = trial_densities(mol.nao_nr(), seed)
    out = {"energy": np.asarray(energy), "density": dm, "mo_coeff": mf.mo_coeff, "mo_energy": mf.mo_energy,
           "occupations": mf.mo_occ}
    timings = {"scf_seconds": t_scf, "cycles": int(mf.cycles) if hasattr(mf, "cycles") else None,
               "stages": stages, "final_orbital_gradient_norm": grad_norm,
               "convergence": {"orbital_gradient": 1e-9, "energy_change": energy_tol}}
    for name, d in (("0", trial[0]), ("1", trial[1]), ("sum", trial[0] + trial[1])):
        t1 = time.perf_counter()
        j, k = mf.get_jk(mol, d)
        out[f"j{name}"], out[f"k{name}"] = j, k
        timings[f"jk{name}_seconds"] = time.perf_counter() - t1
        if log:
            log(f"reference trial jk{name}: {timings[f'jk{name}_seconds']:.0f} s")
    final_j, final_k = mf.get_jk(mol, dm)
    out["final_j"], out["final_k"] = final_j, final_k
    meta = {"reference": "PySCF DF-RHF (unscreened cholesky_eri)", "auxbasis": auxbasis,
            "pyscf_version": pyscf.__version__, "numpy_version": np.__version__,
            "conv_tol": mf.conv_tol, "conv_tol_grad": mf.conv_tol_grad, "max_cycle": mf.max_cycle,
            "timings": timings, "nao": mol.nao_nr(), "seed": seed, "python": sys.version}
    np.savez(out_path, **out, converged=np.asarray(True), metadata_json=np.asarray(_json(meta)))
    return meta


# ----------------------------------------------------------------------------- CLI
def _atoms_of(xyz: Path, molecules: int) -> str:
    lines = Path(xyz).read_text().splitlines()
    rows = [line.split() for line in lines[2:2 + 3 * molecules]]
    return "; ".join(" ".join(row[:4]) for row in rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "1")))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("write"); p.add_argument("--xyz", type=Path, required=True)
    p.add_argument("--molecules", type=int, required=True); p.add_argument("--basis", default="cc-pvtz")
    p.add_argument("--tau", type=float, required=True); p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("count"); p.add_argument("--xyz", type=Path, required=True)
    p.add_argument("--molecules", type=int, required=True); p.add_argument("--basis", default="cc-pvtz")
    p.add_argument("--atoms", required=True); p.add_argument("--taus", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("errors"); p.add_argument("--systems", required=True,
                                               help="comma list of xyz:molecules (first molecules of each file)")
    p.add_argument("--basis", default="cc-pvtz")
    p.add_argument("--taus", required=True); p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("prepare"); p.add_argument("--xyz", type=Path, required=True)
    p.add_argument("--molecules", type=int, required=True); p.add_argument("--basis", default="cc-pvtz")
    p.add_argument("--tau", type=float, required=True); p.add_argument("--case-id", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("reference"); p.add_argument("--xyz", type=Path, required=True)
    p.add_argument("--molecules", type=int, required=True); p.add_argument("--basis", default="cc-pvtz")
    p.add_argument("--output", type=Path, required=True); p.add_argument("--max-memory-mb", type=float, default=900000)
    args = parser.parse_args(argv)
    from pyscf import lib
    lib.num_threads(args.threads)
    if args.command == "prepare":
        record = prepare_public(_atoms_of(args.xyz, args.molecules), args.basis, args.case_id, args.output, args.tau)
        print(json.dumps({k: record[k] for k in ("id", "input_sha256", "panel_index")})[:3000])
        return 0
    if args.command == "reference":
        meta = reference(_atoms_of(args.xyz, args.molecules), args.basis, args.output, max_memory=args.max_memory_mb)
        print(json.dumps(meta))
        return 0
    if args.command == "write":
        index = write_panels(_atoms_of(args.xyz, args.molecules), args.basis, args.output, args.tau)
        print(json.dumps({k: index[k] for k in ("nao", "naux", "tau", "stored_bytes", "stored_fraction", "build_seconds")}))
        return 0
    if args.command == "count":
        taus = [float(t) for t in args.taus.split(",")]
        data = count_widths(_atoms_of(args.xyz, args.molecules), args.basis,
                            [int(a) for a in args.atoms.split(",")], taus)
        data.update(taus=taus, molecules=args.molecules)
        args.output.write_text(json.dumps(data, indent=1) + "\n")
        print(json.dumps(data)[:2000])
        return 0
    if args.command == "errors":
        taus = [float(t) for t in args.taus.split(",")]
        out = []
        for item in args.systems.split(","):
            xyz, k = item.rsplit(":", 1)
            k = int(k)
            t0 = time.perf_counter()
            data = screening_errors(_atoms_of(Path(xyz), k), args.basis, taus, max_memory=200000)
            data.update(system=item, molecules=k, seconds=time.perf_counter() - t0)
            out.append(data)
            args.output.write_text(json.dumps(out, indent=1) + "\n")
            print(json.dumps({"molecules": k, "results": data["results"]}), flush=True)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
