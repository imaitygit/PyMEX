# Validation

These tests check PyMEX against exact results or against itself.

## Bands: hBN two-band model

The [hBN tutorial](../tutorials/hbn_custom.md) model has exact band gaps.

| Point | Exact (eV) | PyMEX (eV) |
|---|---|---|
| \(\Gamma\) | 16.8134 | 16.8134 |
| M | 7.0292 | 7.0292 |
| K | 4.5000 | 4.5000 |

## Spin: identical up and down channels

With identical up and down models, the polarised run reproduces the
unpolarised singlet and the triplet. See
[tutorial 3](../tutorials/polarised.md).

## Exciton Hamiltonian kernel

The optimised kernel `H_optfull_thread` agrees with the original kernel to
\(4\times10^{-14}\) eV, with 1 and 2 threads.

## Exchange at finite Q

With the Wigner–Seitz \(\mathbf R\) set, \(V(\mathbf Q)\) is Hermitian for
\(\mathbf Q\) between \(k\)-grid points. On the grid, it gives the same
result as the plain \(\mathbf R\) set.

## Custom engine

The files written by `preprocess_custom.py` pass every check in `WAN2BSE`,
for all three `wf_location` options.

## Add a test

Add a section with: what you test, the reference, and the agreement.
