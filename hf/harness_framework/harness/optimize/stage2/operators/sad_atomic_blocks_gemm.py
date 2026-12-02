"""Operator _sad_atomic_blocks, GEMM implementation: atomic exchange as one GEMM instead of einsum(optimize=True). Same inputs, outputs (density; the factor is gauge-free) and cost."""
import numpy as np


def _sym(a):
    return 0.5 * (a + a.T)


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


def _sad_atomic_blocks(integrals, hcore, overlap, atoms, cycles):
    """Same SAD model, but for a block-diagonal density the atomic blocks of J and K
    only involve B[:, a, a]: J_aa = sum_P c_P B_P[a,a] with c_P = sum_b <B_P[b,b], D_b>.
    The atomic DF blocks are extracted once, so no cycle touches the full tensor."""
    n = hcore.shape[0]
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
            # K_aa = sum_{P,s} (B_P D)[p,s] B_P[q,s] as one GEMM (no per-call einsum path search).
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


