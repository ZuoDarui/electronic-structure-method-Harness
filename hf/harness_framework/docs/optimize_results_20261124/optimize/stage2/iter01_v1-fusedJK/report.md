# Stage 2 iteration 1: v1-fusedJK

Candidate `solution.py` (sha256 3d1be2722a29), accuracy **accepted** 31/31, max |dE| 1.4210854715202004e-12

fock_matrix: J and K fused into one pass over B (STEP=16); snapshot bench 1.10x on water8, sub-block peak 37->11 MB, 32/32 snapshots within 1e-10.

Integrated sub-blocks: `fock_matrix`

### water8-ccpvtz-df

solve 5.12 s, 18 SCF cycles, nao=464, naux=568, peak RSS 1907 MB (after load 1907 MB), traced working-set peak 73 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `jk_occupied_fused` | 21 | 4.025 | 78.6% | 4.094 | 79.9% | 12.0 |
| `numpy.einsum` | 1044 | 0.304 | 5.9% | 0.304 | 5.9% | 8.2 |
| `numpy.linalg.eigh` | 334 | 0.224 | 4.4% | 0.224 | 4.4% | 6.9 |
| `solve` | 1 | 0.152 | 3.0% | 5.123 | 100.0% | 76.1 |
| `commutator` | 20 | 0.148 | 2.9% | 0.148 | 2.9% | 5.2 |
| `_sad_atomic_blocks` | 1 | 0.135 | 2.6% | 0.386 | 7.5% | 59.5 |
| `pulay` | 18 | 0.038 | 0.7% | 0.041 | 0.8% | 17.3 |
| `density_from` | 20 | 0.037 | 0.7% | 0.037 | 0.7% | 3.4 |
| `diagonalize` | 19 | 0.035 | 0.7% | 0.227 | 4.4% | 6.9 |
| `_sym` | 639 | 0.012 | 0.2% | 0.012 | 0.2% | 1.8 |
| `canonicalize` | 1 | 0.005 | 0.1% | 0.014 | 0.3% | 7.4 |
| `fock_matrix` | 21 | 0.003 | 0.1% | 4.100 | 80.0% | 12.0 |
| `_fractional_occupations` | 288 | 0.002 | 0.0% | 0.002 | 0.0% | 0.0 |
| `energy_of` | 20 | 0.002 | 0.0% | 0.002 | 0.0% | 1.7 |
| `_atom_slices` | 1 | 0.000 | 0.0% | 0.000 | 0.0% | 0.0 |

### water-ccpvdz-df

solve 0.01 s, 12 SCF cycles, nao=24, naux=71, peak RSS 76 MB (after load 36 MB), traced working-set peak 0 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `_sad_atomic_blocks` | 1 | 0.001 | 23.4% | 0.003 | 47.8% | 0.5 |
| `numpy.linalg.eigh` | 55 | 0.001 | 18.6% | 0.001 | 18.6% | 0.0 |
| `jk_occupied_fused` | 15 | 0.001 | 15.9% | 0.001 | 19.2% | 0.1 |
| `numpy.einsum` | 111 | 0.001 | 15.6% | 0.001 | 15.6% | 0.2 |
| `pulay` | 12 | 0.001 | 9.4% | 0.001 | 9.7% | 0.1 |
| `_sym` | 117 | 0.000 | 4.0% | 0.000 | 4.0% | 0.0 |
| `_fractional_occupations` | 36 | 0.000 | 3.9% | 0.000 | 3.9% | 0.0 |
| `solve` | 1 | 0.000 | 3.8% | 0.006 | 100.0% | 0.5 |
| `commutator` | 14 | 0.000 | 1.2% | 0.000 | 1.2% | 0.0 |
| `fock_matrix` | 15 | 0.000 | 0.9% | 0.001 | 20.6% | 0.1 |
| `_atom_slices` | 1 | 0.000 | 0.8% | 0.000 | 0.8% | 0.0 |
| `density_from` | 14 | 0.000 | 0.6% | 0.000 | 0.6% | 0.0 |
| `orthogonalizer` | 1 | 0.000 | 0.5% | 0.000 | 4.0% | 0.0 |
| `diagonalize` | 13 | 0.000 | 0.5% | 0.001 | 8.8% | 0.0 |
| `energy_of` | 14 | 0.000 | 0.4% | 0.000 | 0.4% | 0.0 |

### Change vs previous iteration

| case | previous s | now s | speedup |
|---|---:|---:|---:|
| water8-ccpvtz-df | 6.85 | 5.12 | 1.34x |
| water-ccpvdz-df | 0.01 | 0.01 | 1.12x |
