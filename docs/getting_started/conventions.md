# Conventions and units

## Units

| Quantity | Unit |
|---|---|
| Energy | eV |
| Length, positions | Å |
| \(\mathbf k\), \(\mathbf Q\) (inside the code) | Å\(^{-1}\), including \(2\pi\) |

## Coordinates

- You give exciton momenta \(\mathbf Q\) in **crystal coordinates**, in
  units of the reciprocal lattice vectors \(\mathbf b_1, \mathbf b_2, \mathbf b_3\).
  PyMEX converts them to Å\(^{-1}\).
- Lattice vectors are rows: \(\mathbf a_1, \mathbf a_2, \mathbf a_3\).
- Band indices count from 0 and follow Python ranges: `[6, 7]` means band 6 only.

## Gauge

PyMEX uses the lattice (periodic) gauge. Bloch phases use the lattice
vectors \(\mathbf R\) only, so \(H(\mathbf k + \mathbf G) = H(\mathbf k)\).
See [Electronic structure](../user_guide/methodology/electronic_structure.md).

## Signs

The potentials \(W\) and \(V\) are negative. The direct term therefore binds
the exciton, and the exchange term pushes bright states up.
See [Excitons](../user_guide/methodology/electronic_excitation.md).
