"""Closed-shell RHF (large-target v5 = v4 + one pre-faulted panel work buffer): R3 without the final rebuild
+ mixed float32/float64 SCF on dense DF tensors; float64 on DF panels.

Stage 2 (operator level) relative to v3, panel operators only (same inputs, outputs and algorithm):
  panel_jk_occupied: one GEMM per AO row written straight into H (no tall per-atom GEMM, no
      transposed copy); auxiliary charges from those rows, so panels are read twice per build, not
      three times; K = 2 H H^T by BLAS syrk.
  panel_jk_density: the same row GEMMs; D = V+ V+^T - V- V-^T split by eigenvalue sign so
      K = syrk(B V+) - syrk(B V-) (no scaled copy of H).
Stage 2 iteration 2 (v4 -> v5, operator level): the panel work buffer is allocated once at its largest
size and its pages are faulted in by one thread before any BLAS call writes to it (48 BLAS threads
faulting fresh pages inside a GEMM cost ~110 s on water64); panel_jk_occupied processes at most
PANEL_COLUMN_BLOCK columns of C at a time (K and the charges are sums over columns), so the buffer is
naux*n*PANEL_COLUMN_BLOCK and the 448-column SAD build no longer needs a larger one.

Dense problems (``df_factors``) run exactly the v2 code. Panel problems (``df_panels``: per atom, the DF
rows of its AOs on the AO columns whose factor exceeds the provider's threshold) run the same algorithm
(occupied K, atomic-block SAD, DIIS, no final rebuild) with panel J/K kernels; float32 J/K is off for
panels because a float32 copy of the panels does not fit the target memory (foresight M_hat).
NumPy/SciPy only; no threads or processes are created (BLAS uses the threads the host provides).
"""

import numpy as np
from scipy.linalg import blas as _blas
from scipy.optimize import minimize

# ---- algorithm switches (the only lines that differ between Stage 1 variants)
K_ALGO = 'occupied'
GUESS = 'sad_block'
ACCEL = 'diis'
FINAL_REBUILD = False
PRECISION = 'mixed'

# ---- fixed algorithm constants
ADIIS_SWITCH = 0.1      # commutator norm above which ADIIS replaces DIIS (ACCEL="adiis")
MIXED_NAO_MIN = 200     # PRECISION="mixed": float32 J/K only for nao >= this
MIXED_SWITCH = 1e-3     # PRECISION="mixed": float32 while ||FDS-SDF|| > this, float64 afterwards
SAD_CYCLES = 12
BLOCK_AUX = 64          # auxiliary functions per DF block in every reference kernel

_Z = {"H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
       "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18}


def _sym(a):
    return 0.5 * (a + a.T)


def _integrals(problem):
    mode = problem["metadata"]["integral_mode"]
    if mode == "exact":
        return mode, problem["eri"]
    if mode == "df":
        if "df_panels" in problem:
            return "panels", problem["df_panels"]
        return mode, problem["df_factors"]
    raise ValueError("integral_mode must be exact or df")


# ---------------------------------------------------------------- J / K
def coulomb(mode, integrals, density):
    if mode == "exact":
        return np.einsum("pqrs,rs->pq", integrals, density, optimize=True)
    naux, n, _ = integrals.shape
    flat = integrals.reshape(naux, n * n)
    return (flat.T @ (flat @ density.reshape(n * n))).reshape(n, n)


def exchange_density(mode, integrals, density, block_size):
    """K for an arbitrary real symmetric density (used by build_jk)."""
    if mode == "exact":
        return np.einsum("prqs,rs->pq", integrals, density, optimize=True)
    n = density.shape[0]
    k = np.zeros((n, n))
    for start in range(0, integrals.shape[0], block_size):
        b = integrals[start:start + block_size]
        bd = b @ density
        k += np.einsum("Pps,Pqs->pq", bd, b, optimize=True)
    return k


def exchange_occupied(integrals, c_occ, block_size):
    """DF exchange of D = 2 C_o C_o^T: K = 2 sum_P (B_P C_o)(B_P C_o)^T."""
    n, nocc = c_occ.shape
    k = np.zeros((n, n), dtype=integrals.dtype)
    for start in range(0, integrals.shape[0], block_size):
        half = integrals[start:start + block_size] @ c_occ          # (P, n, nocc)
        flat = half.transpose(1, 0, 2).reshape(n, -1)               # (n, P*nocc)
        k += flat @ flat.T
    return 2.0 * k


def build_jk(problem, density, backend):
    if backend != "numpy":
        raise ValueError("backend must be numpy")
    mode, integrals = _integrals(problem)
    d = np.asarray(density, dtype=np.float64)
    if mode == "panels":
        j, k = panel_jk_density(integrals, d)
        return _sym(j), _sym(k)
    return _sym(coulomb(mode, integrals, d)), _sym(exchange_density(mode, integrals, d, BLOCK_AUX))


FUSED_STEP = 16  # Stage 2 iteration 1: auxiliary functions per fused J/K block (execution parameter)


def jk_occupied(integrals, density, c_occ, block_size):
    """Stage 2 iteration 1 (operator level): fused J/K, B read once per build."""
    naux, n, _ = integrals.shape
    nocc = c_occ.shape[1]
    j = np.zeros((n, n), dtype=integrals.dtype)
    k = np.zeros((n, n), dtype=integrals.dtype)
    for start in range(0, naux, FUSED_STEP):
        b = integrals[start:start + FUSED_STEP]
        p = b.shape[0]
        half = (b.reshape(p * n, n) @ c_occ).reshape(p, n, nocc)   # (B_P C)[p,i], one GEMM
        charges = 2.0 * np.einsum("Ppi,pi->P", half, c_occ)      # <B_P, 2 C C^T>
        j += np.tensordot(charges, b, axes=(0, 0))
        flat = half.transpose(1, 0, 2).reshape(n, p * nocc)
        k += flat @ flat.T
    return j, 2.0 * k



_SINGLE = {}


def single_precision_tensor(integrals):
    """Cached float32 copy of the DF tensor (PRECISION="mixed")."""
    key = (id(integrals), integrals.shape)
    if key not in _SINGLE:
        _SINGLE.clear()
        _SINGLE[key] = (integrals, integrals.astype(np.float32))
    return _SINGLE[key][1]


def release_single_precision():
    _SINGLE.clear()


def jk_occupied32(integrals, density, c_occ, block_size):
    """Reference float32 DF J/K: the same kernels as jk_occupied, evaluated in float32."""
    # Stage 2 iteration 1 (operator level): the fused kernel on the cached float32 tensor.
    j, k = jk_occupied(single_precision_tensor(integrals), density, c_occ.astype(np.float32), block_size)
    return j.astype(np.float64), k.astype(np.float64)


def fock_matrix(mode, integrals, hcore, density, c_occ, block_size, low_precision=False):
    if mode == "panels":
        if K_ALGO == "occupied" and c_occ is not None:
            j, k = panel_jk_occupied(integrals, density, c_occ)
        else:
            j, k = panel_jk_density(integrals, density)
        return _sym(hcore + j - 0.5 * k)
    if mode == "df" and K_ALGO == "occupied" and c_occ is not None:
        j, k = (jk_occupied32 if low_precision else jk_occupied)(integrals, density, c_occ, block_size)
    else:
        j = coulomb(mode, integrals, density)
        k = exchange_density(mode, integrals, density, block_size)
    return _sym(hcore + j - 0.5 * k)


# ---------------------------------------------------------------- DF panels (large systems)
PANEL_DENSITY_AUX = 256   # auxiliary functions per block in the arbitrary-density panel K
PANEL_COLUMN_BLOCK = 320  # columns of C per pass in panel_jk_occupied (sets the work-buffer size)
_PANEL_SCRATCH = {}


def _panel_scratch(count, minimum=0):
    """One reusable float64 work buffer for the half-transformed tensor of panel K, allocated at
    max(count, minimum) and pre-faulted by a single thread (fill) before BLAS writes to it."""
    buffer = _PANEL_SCRATCH.get("h")
    if buffer is None or buffer.size < count:
        _PANEL_SCRATCH.clear()
        buffer = None
        buffer = np.empty(max(count, minimum))
        buffer.fill(0.0)
        _PANEL_SCRATCH["h"] = buffer
    return buffer[:count]


def _panel_buffer_minimum(panels, n):
    return n * panels["naux"] * PANEL_COLUMN_BLOCK


def _panel_items(panels):
    return zip(panels["atom_rows"], panels["cols"], panels["blocks"])


def panel_coulomb(panels, density):
    """J = sum_P <B_P, D> B_P from row panels: one GEMV per panel for the charges, one for J."""
    naux, n = panels["naux"], density.shape[0]
    rho = np.zeros(naux)
    for (a0, a1), cols, block in _panel_items(panels):
        rho += block.reshape(naux, -1) @ density[a0:a1][:, cols].reshape(-1)
    j = np.zeros((n, n))
    for (a0, a1), cols, block in _panel_items(panels):
        j[a0:a1, cols] += (rho @ block.reshape(naux, -1)).reshape(a1 - a0, cols.size)
    return j


def _syrk(flat):
    """flat @ flat.T via BLAS syrk on the Fortran view of flat (no copy), symmetric result."""
    upper = _blas.dsyrk(1.0, flat.T, trans=1)
    return np.triu(upper) + np.triu(upper, 1).T


def panel_jk_occupied(panels, density, c_occ):
    """J and K of D = 2 C C^T: H[p, (P, i)] = (B_P C)[p, i] (one GEMM per AO row p, written in place),
    rho_P = 2 sum_{p,i} H[p,P,i] C[p,i], J = sum_P rho_P B_P, K = 2 H H^T."""
    naux = panels["naux"]
    n, ncol = c_occ.shape
    rho = np.zeros(naux)
    k = np.zeros((n, n))
    for c0 in range(0, ncol, PANEL_COLUMN_BLOCK):
        cblk = np.ascontiguousarray(c_occ[:, c0:c0 + PANEL_COLUMN_BLOCK])
        width = cblk.shape[1]
        h = _panel_scratch(n * naux * width, _panel_buffer_minimum(panels, n)).reshape(n, naux, width)
        for (a0, a1), cols, block in _panel_items(panels):
            cc = cblk[cols]
            for a in range(a1 - a0):
                row = h[a0 + a]
                np.matmul(block[:, a, :], cc, out=row)
                rho += row @ cblk[a0 + a]
        k += _syrk(h.reshape(n, naux * width))
    rho *= 2.0
    j = np.zeros((n, n))
    for (a0, a1), cols, block in _panel_items(panels):
        j[a0:a1, cols] += (rho @ block.reshape(naux, -1)).reshape(a1 - a0, cols.size)
    return j, 2.0 * k


def panel_jk_density(panels, density):
    """J and K of an arbitrary symmetric D = V+ V+^T - V- V-^T: K = sum_P (B_P V+)(B_P V+)^T - (B_P V-)(B_P V-)^T."""
    naux = panels["naux"]
    d = _sym(density)
    n = d.shape[0]
    w, v = np.linalg.eigh(d)
    k = np.zeros((n, n))
    for sign, mask in ((1.0, w > 0.0), (-1.0, w < 0.0)):
        factor = v[:, mask] * np.sqrt(np.abs(w[mask]))
        m = factor.shape[1]
        if m == 0:
            continue
        for p0 in range(0, naux, PANEL_DENSITY_AUX):
            p1 = min(naux, p0 + PANEL_DENSITY_AUX)
            p = p1 - p0
            h = _panel_scratch(n * p * m, _panel_buffer_minimum(panels, n)).reshape(n, p, m)
            for (a0, a1), cols, block in _panel_items(panels):
                fc = factor[cols]
                for a in range(a1 - a0):
                    np.matmul(block[p0:p1, a, :], fc, out=h[a0 + a])
            k += sign * _syrk(h.reshape(n, p * m))
    return panel_coulomb(panels, d), k


def panel_atomic_blocks(panels, atoms):
    """B[:, a, a] of every atom, read from its own panel."""
    blocks = []
    for (ao, _), (a0, a1), cols in zip(atoms, panels["atom_rows"], panels["cols"]):
        a0, a1 = int(a0), int(a1)
        start = int(np.searchsorted(cols, a0))
        if (ao.size != a1 - a0 or int(ao[0]) != a0
                or not np.array_equal(cols[start:start + a1 - a0], np.arange(a0, a1))):
            raise ValueError("panel rows do not match the atom AO ranges")
        blocks.append(np.ascontiguousarray(panels["blocks"][len(blocks)][:, :, start:start + a1 - a0]))
    return blocks


# ---------------------------------------------------------------- guesses
def _atom_slices(problem):
    labels = problem["metadata"].get("ao_labels")
    geometry = problem["metadata"].get("geometry_bohr")
    if not labels or not geometry:
        return None
    owners = np.array([int(str(label).split()[0]) for label in labels])
    symbols = [row[0] for row in geometry]
    atoms = []
    for index, symbol in enumerate(symbols):
        ao = np.flatnonzero(owners == index)
        if ao.size == 0 or symbol not in _Z:
            return None
        atoms.append((ao, _Z[symbol]))
    return atoms


def _fractional_occupations(energies, nelec):
    """Aufbau with the remaining electrons spread evenly over the next (near-)degenerate level."""
    occ = np.zeros_like(energies)
    remaining = float(nelec)
    order = np.argsort(energies)
    i = 0
    while remaining > 1e-12 and i < len(order):
        level = [order[i]]
        while i + len(level) < len(order) and energies[order[i + len(level)]] - energies[order[i]] < 1e-2:
            level.append(order[i + len(level)])
        take = min(remaining, 2.0 * len(level))
        occ[level] = take / len(level)
        remaining -= take
        i += len(level)
    return occ


def sad_guess(mode, integrals, hcore, overlap, problem, block_size, cycles=SAD_CYCLES):
    """Block-diagonal atomic densities, each solved in its own AO block with the
    molecular J of all atomic densities (which screens the other nuclei) and
    purely atomic exchange, fractional spherical occupations, mild damping."""
    atoms = _atom_slices(problem)
    if atoms is None:
        return None
    n = hcore.shape[0]
    if mode in ("df", "panels") and GUESS == "sad_block":
        return _sad_atomic_blocks(integrals, hcore, overlap, atoms, cycles)
    density = np.zeros((n, n))
    factors = []
    for _ in range(cycles):
        j = coulomb(mode, integrals, density)
        new = np.zeros((n, n))
        factors = []
        for ao, z in atoms:
            block = np.ix_(ao, ao)
            d_a = density[block]
            if mode == "df":
                b = integrals[:, ao][:, :, ao]
                k_a = np.einsum("Pps,Pqs->pq", b @ d_a, b, optimize=True)
            else:
                k_a = np.einsum("prqs,rs->pq", integrals[np.ix_(ao, ao, ao, ao)], d_a, optimize=True)
            f_a = _sym(hcore[block] + j[block] - 0.5 * k_a)
            s_a = overlap[block]
            w, v = np.linalg.eigh(s_a)
            x_a = v / np.sqrt(w)
            e, c = np.linalg.eigh(_sym(x_a.T @ f_a @ x_a))
            c = x_a @ c
            occ = _fractional_occupations(e, z)
            new[block] = (c * occ) @ c.T
            factors.append((ao, c[:, occ > 0] * np.sqrt(occ[occ > 0] / 2.0)))
        density = new if not density.any() else 0.5 * density + 0.5 * new
    # Final undamped atomic densities as D = 2 F F^T, so exchange can use the occupied-factor path.
    width = sum(f.shape[1] for _, f in factors)
    factor = np.zeros((n, width))
    column = 0
    for ao, f in factors:
        factor[ao, column:column + f.shape[1]] = f
        column += f.shape[1]
    return 2.0 * factor @ factor.T, factor


def _sad_atomic_blocks(integrals, hcore, overlap, atoms, cycles):
    """Same SAD model, but for a block-diagonal density the atomic blocks of J and K
    only involve B[:, a, a]: J_aa = sum_P c_P B_P[a,a] with c_P = sum_b <B_P[b,b], D_b>.
    The atomic DF blocks are extracted once, so no cycle touches the full tensor."""
    n = hcore.shape[0]
    if isinstance(integrals, dict):
        blocks = panel_atomic_blocks(integrals, atoms)
    else:
        blocks = [integrals[:, ao[:, None], ao[None, :]] for ao, _ in atoms]
    orth = []
    for ao, _ in atoms:
        w, v = np.linalg.eigh(overlap[np.ix_(ao, ao)])
        orth.append(v / np.sqrt(w))
    dens = [np.zeros((len(ao), len(ao))) for ao, _ in atoms]
    factors = [None] * len(atoms)
    for it in range(cycles):
        charges = sum(np.tensordot(b, d, axes=([1, 2], [0, 1])) for b, d in zip(blocks, dens))
        new = []
        for index, ((ao, z), b, d, x_a) in enumerate(zip(atoms, blocks, dens, orth)):
            j_a = np.tensordot(charges, b, axes=(0, 0))
            na = d.shape[0]
            # Stage 2 iteration 2 (operator level): K_aa as one GEMM instead of einsum(optimize=True).
            k_a = (b @ d).transpose(1, 0, 2).reshape(na, -1) @ b.transpose(1, 0, 2).reshape(na, -1).T
            f_a = _sym(hcore[np.ix_(ao, ao)] + j_a - 0.5 * k_a)
            e, c = np.linalg.eigh(_sym(x_a.T @ f_a @ x_a))
            c = x_a @ c
            occ = _fractional_occupations(e, z)
            new.append((c * occ) @ c.T)
            factors[index] = c[:, occ > 0] * np.sqrt(occ[occ > 0] / 2.0)
        dens = new if it == 0 else [0.5 * a + 0.5 * b for a, b in zip(dens, new)]
    width = sum(f.shape[1] for f in factors)
    factor = np.zeros((n, width))
    column = 0
    for (ao, _), f in zip(atoms, factors):
        factor[ao, column:column + f.shape[1]] = f
        column += f.shape[1]
    return 2.0 * factor @ factor.T, factor


# ---------------------------------------------------------------- SCF pieces
def orthogonalizer(overlap):
    values, vectors = np.linalg.eigh(overlap)
    if np.any(values <= 0.0):
        raise ValueError("Overlap must be positive definite")
    return vectors / np.sqrt(values)[None, :]


def diagonalize(fock_orth, x):
    energies, vectors = np.linalg.eigh(fock_orth)
    return energies, x @ vectors


def density_from(coeff, occupations):
    return (coeff * occupations) @ coeff.T


def energy_of(density, hcore, fock, enuc):
    return float(0.5 * np.vdot(density, hcore + fock) + enuc)


def commutator(fock, density, overlap, x):
    residual = fock @ density @ overlap
    residual = residual - residual.T
    return residual, x.T @ residual @ x


def pulay(focks, errors):
    m = len(focks)
    if m < 2:
        return focks[-1]
    vectors = np.stack([e.ravel() for e in errors])
    gram = vectors @ vectors.T
    scale = float(np.max(np.diag(gram)))
    if scale <= 0.0:
        return focks[-1]
    system = np.zeros((m + 1, m + 1))
    system[:m, :m] = gram / scale
    system[:m, m] = system[m, :m] = -1.0
    rhs = np.zeros(m + 1)
    rhs[m] = -1.0
    try:
        weights = np.linalg.lstsq(system, rhs, rcond=1e-12)[0][:m]
    except np.linalg.LinAlgError:
        return focks[-1]
    total = float(np.sum(weights))
    if not np.all(np.isfinite(weights)) or abs(total) < 1e-12 or np.max(np.abs(weights)) > 1e4:
        return focks[-1]
    return _sym(sum((w / total) * f for w, f in zip(weights, focks)))


def adiis(focks, densities):
    """Hu-Yang ADIIS: minimize the ARH energy over convex combinations (orthonormal basis)."""
    m = len(focks)
    if m < 2:
        return focks[-1]
    dn, fn = densities[-1], focks[-1]
    dd = [d - dn for d in densities]
    df = [f - fn for f in focks]
    linear = np.array([np.vdot(d, fn) for d in dd])
    quad = np.array([[np.vdot(di, fj) for fj in df] for di in dd])
    quad = 0.5 * (quad + quad.T)

    def objective(t):
        c = t * t / np.dot(t, t)
        value = 2.0 * c @ linear + c @ quad @ c
        grad_c = 2.0 * linear + 2.0 * quad @ c
        norm = np.dot(t, t)
        grad_t = 2.0 * t * (grad_c - np.dot(grad_c, c)) / norm
        return value, grad_t

    start = np.ones(m)
    start[-1] = 2.0
    result = minimize(objective, start, jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 200})
    t = result.x
    c = t * t / np.dot(t, t)
    if not np.all(np.isfinite(c)):
        return focks[-1]
    return _sym(sum(w * f for w, f in zip(c, focks)))


def canonicalize(coeff, fock, nocc):
    levels, columns = [], []
    for lo, hi in ((0, nocc), (nocc, coeff.shape[1])):
        if lo == hi:
            continue
        sub = coeff[:, lo:hi]
        e, r = np.linalg.eigh(_sym(sub.T @ fock @ sub))
        levels.append(e)
        columns.append(sub @ r)
    return np.concatenate(levels), np.concatenate(columns, axis=1)


# ---------------------------------------------------------------- driver
def solve(problem, options, backend):
    if backend != "numpy":
        raise ValueError("backend must be numpy")
    conv_tol = float(options.get("conv_tol", 1e-11))
    residual_tol = float(options.get("residual_tol", 1e-9))
    max_cycle = int(options.get("max_cycle", 150))
    diis_space = int(options.get("diis_space", 8))
    block_size = int(options.get("df_block_size", 32))
    memory_mb = float(options.get("memory_limit_mb", 2048))
    if max_cycle < 1 or diis_space < 0 or block_size < 1 or memory_mb <= 0:
        raise ValueError("invalid options")

    overlap = _sym(np.asarray(problem["overlap"], dtype=np.float64))
    hcore = _sym(np.asarray(problem["hcore"], dtype=np.float64))
    enuc = float(problem["enuc"])
    nelectron = int(problem["nelectron"])
    n = hcore.shape[0]
    if nelectron <= 0 or nelectron % 2 or nelectron > 2 * n:
        raise ValueError("invalid closed-shell electron count")
    nocc = nelectron // 2
    occupations = np.zeros(n)
    occupations[:nocc] = 2.0
    mode, integrals = _integrals(problem)
    if mode == "df":
        # Same blocking rule for every variant: BLOCK_AUX, reduced only if memory requires it.
        budget = int(memory_mb * 1024 * 1024)
        resident = integrals.nbytes + (16 + 2 * min(diis_space, max_cycle)) * 8 * n * n
        per_aux = 8 * n * n * 2
        block_size = int(min(BLOCK_AUX, max(1, (budget - resident) // max(per_aux, 1))))
    else:
        block_size = BLOCK_AUX
    x = orthogonalizer(overlap)
    mixed = PRECISION == "mixed" and mode == "df" and K_ALGO == "occupied" and n >= MIXED_NAO_MIN

    guess = sad_guess(mode, integrals, hcore, overlap, problem, block_size) if GUESS != "core" else None
    if guess is None:
        _, coeff = diagonalize(_sym(x.T @ hcore @ x), x)
    else:
        # One diagonalization of the SAD Fock gives an idempotent starting density.
        sad_density, sad_factor = guess
        sad_fock = fock_matrix(mode, integrals, hcore, sad_density, sad_factor, block_size, low_precision=mixed)
        _, coeff = diagonalize(_sym(x.T @ sad_fock @ x), x)

    def evaluate(coeff, low_precision=False):
        density = density_from(coeff, occupations)
        fock = fock_matrix(mode, integrals, hcore, density, coeff[:, :nocc], block_size,
                           low_precision=low_precision)
        energy = energy_of(density, hcore, fock, enuc)
        residual, error_orth = commutator(fock, density, overlap, x)
        return density, fock, energy, float(np.linalg.norm(residual)), _sym(x.T @ fock @ x), error_orth

    density, fock, energy, residual_norm, fock_orth, error_orth = evaluate(coeff, low_precision=mixed)
    low = mixed
    focks, errors, dens_orth, history = [], [], [], []
    xinv = overlap @ x  # x^T S x = I, so D_orth = (S x)^T D (S x)
    converged = False
    old_energy = energy
    for cycle in range(1, max_cycle + 1):
        old_energy = energy
        if diis_space >= 2:
            focks.append(fock_orth)
            errors.append(error_orth)
            dens_orth.append(xinv.T @ density @ xinv)
            if len(focks) > diis_space:
                focks.pop(0)
                errors.pop(0)
                dens_orth.pop(0)
            if ACCEL == "adiis" and float(np.linalg.norm(error_orth)) > ADIIS_SWITCH:
                effective = adiis(focks, dens_orth)
            else:
                effective = pulay(focks, errors)
        else:
            effective = fock_orth
        _, coeff = diagonalize(effective, x)
        if low and float(np.linalg.norm(error_orth)) <= MIXED_SWITCH:
            low = False                    # float64 from here on, never back
            release_single_precision()
        density, fock, energy, residual_norm, fock_orth, error_orth = evaluate(coeff, low_precision=low)
        history.append({"cycle": cycle, "energy": energy, "residual_norm": residual_norm})
        if low:
            continue                       # a float32 cycle is never the converged one
        if (abs(energy - old_energy) <= conv_tol and residual_norm <= residual_tol
                and float(np.linalg.norm(error_orth)) <= residual_tol):
            levels, canonical = canonicalize(coeff, fock, nocc)
            if nocc < n and levels[nocc - 1] > levels[nocc]:
                focks.clear(); errors.clear(); dens_orth.clear()
                continue
            coeff = canonical
            converged = True
            break
    release_single_precision()
    if converged and not FINAL_REBUILD:
        # Occupied/virtual rotations preserve D: the converged float64 Fock and energy still apply.
        density = density_from(coeff, occupations)
    else:
        if not converged:
            _, coeff = canonicalize(coeff, fock, nocc)
        density, fock, energy, residual_norm, fock_orth, error_orth = evaluate(coeff)
    mo_energy = np.linalg.eigvalsh(fock_orth)
    history[-1]["energy"] = energy
    history[-1]["residual_norm"] = residual_norm
    converged = bool(converged and abs(energy - old_energy) <= conv_tol and residual_norm <= residual_tol
                     and float(np.linalg.norm(error_orth)) <= residual_tol)
    return {"energy": energy, "density": density, "mo_coeff": coeff, "mo_energy": mo_energy,
             "occupations": occupations, "converged": converged, "history": history}
