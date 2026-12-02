# Stage 2 iteration 0: v0-A4

Candidate `solution.py` (sha256 e9c24df0becf), accuracy **accepted** 31/31, max |dE| 1.4210854715202004e-12

Stage 1 winner A4-occK-blockSAD, unchanged.

### water8-ccpvtz-df

solve 6.85 s, 18 SCF cycles, nao=464, naux=568, peak RSS 1907 MB (after load 1907 MB), traced working-set peak 73 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `exchange_occupied` | 21 | 4.468 | 65.2% | 4.468 | 65.2% | 35.9 |
| `coulomb` | 21 | 1.111 | 16.2% | 1.111 | 16.2% | 1.7 |
| `numpy.linalg.eigh` | 334 | 0.271 | 4.0% | 0.271 | 4.0% | 6.9 |
| `numpy.einsum` | 288 | 0.270 | 3.9% | 0.270 | 3.9% | 8.2 |
| `solve` | 1 | 0.191 | 2.8% | 6.849 | 100.0% | 95.9 |
| `_sad_atomic_blocks` | 1 | 0.182 | 2.7% | 0.468 | 6.8% | 59.5 |
| `commutator` | 20 | 0.179 | 2.6% | 0.179 | 2.6% | 5.2 |
| `pulay` | 18 | 0.053 | 0.8% | 0.057 | 0.8% | 17.3 |
| `density_from` | 20 | 0.045 | 0.7% | 0.045 | 0.7% | 3.4 |
| `diagonalize` | 19 | 0.042 | 0.6% | 0.274 | 4.0% | 6.9 |
| `_sym` | 639 | 0.016 | 0.2% | 0.016 | 0.2% | 1.8 |
| `fock_matrix` | 21 | 0.009 | 0.1% | 5.592 | 81.7% | 37.7 |
| `canonicalize` | 1 | 0.006 | 0.1% | 0.017 | 0.2% | 7.4 |
| `energy_of` | 20 | 0.003 | 0.0% | 0.003 | 0.0% | 1.7 |
| `_fractional_occupations` | 288 | 0.003 | 0.0% | 0.003 | 0.0% | 0.0 |

### water-ccpvdz-df

solve 0.01 s, 12 SCF cycles, nao=24, naux=71, peak RSS 77 MB (after load 36 MB), traced working-set peak 0 MB

| sub-block | calls | self s | self share | incl. s | incl. share | peak extra MB |
|---|---:|---:|---:|---:|---:|---:|
| `_sad_atomic_blocks` | 1 | 0.002 | 25.9% | 0.003 | 52.9% | 0.5 |
| `numpy.linalg.eigh` | 55 | 0.001 | 19.5% | 0.001 | 19.5% | 0.0 |
| `numpy.einsum` | 36 | 0.001 | 13.8% | 0.001 | 13.8% | 0.2 |
| `pulay` | 12 | 0.001 | 10.1% | 0.001 | 10.5% | 0.1 |
| `exchange_occupied` | 15 | 0.001 | 8.6% | 0.001 | 8.6% | 0.2 |
| `_sym` | 117 | 0.000 | 4.8% | 0.000 | 4.8% | 0.0 |
| `solve` | 1 | 0.000 | 4.4% | 0.007 | 100.0% | 0.5 |
| `_fractional_occupations` | 36 | 0.000 | 4.1% | 0.000 | 4.1% | 0.0 |
| `coulomb` | 15 | 0.000 | 2.6% | 0.000 | 2.6% | 0.0 |
| `commutator` | 14 | 0.000 | 1.4% | 0.000 | 1.4% | 0.0 |
| `fock_matrix` | 15 | 0.000 | 1.1% | 0.001 | 12.8% | 0.2 |
| `_atom_slices` | 1 | 0.000 | 0.9% | 0.000 | 0.9% | 0.0 |
| `density_from` | 14 | 0.000 | 0.7% | 0.000 | 0.7% | 0.0 |
| `orthogonalizer` | 1 | 0.000 | 0.7% | 0.000 | 3.4% | 0.0 |
| `energy_of` | 14 | 0.000 | 0.6% | 0.000 | 0.6% | 0.0 |
