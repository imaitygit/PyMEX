![PyMEX logo](images/pymex_logo.png){ width="300" }

**Python package for Modelling Electronic eXcitations**

PyMEX solves the Bethe-Salpeter equation (BSE) in a basis of localised 
orthonormal orbitals, usually Wannier functions from [Wannier90](https://wannier90.readthedocs.io). 
It gives you exciton energies, exciton wavefunctions and optical spectra. 
It runs in parallel with MPI across nodes and with threads across cores.

<p align="center">
  <img src="../images/pymex_front.png" width="750"
       alt="Schematic of excitons in a WSe2/WS2/WSe2 moiré trilayer">
</p>

!!! note "Development version"
    These pages describe PyMEX v1.0, now in testing on the `develop` branch.
    Install it with `git clone --branch develop https://github.com/imaitygit/PyMEX.git`.


## Key capabilties

- Calculates electronic structure from a Wannier90 Hamiltonian or from your own tight-binding model.
- Builds the electron-hole interaction from Keldysh or Coulomb potentials,
  for monolayers, multilayers and bulk.
- Builds the BSE Hamiltonian at zero or
  finite exciton momentum \(Q\).
- Handles spin-unpolarised, collinearly spin-polarised, and spinor BSE. 
- Diagonalises the BSE Hamiltonian using LAPACK (i.e., Linear Algebra PACKage)/ LOBPCG (i.e., Locally Optimal Block Preconditioned Conjugate Gradient)/ ELPA (i.e., Eigenvalue Solvers for Petaflop Applications). 
- Computes optical conductivity and exciton wavefunctions.

## Explore PyMEX

<div class="grid cards" markdown>

- :material-download: **[Getting started](getting_started/index.md)**: Install PyMEX and run your first calculation.
- :material-book-open-variant: **[User guide](user_guide/index.md)**: Methods, input parameters, the outputs.
- :material-school: **[Tutorials](tutorials/index.md)**: Worked examples and sample inputs.
- :material-wrench: **[Developer guide](developer/index.md)**: How the code is organised and how to extend it.

</div>

## Citing PyMEX

If you use PyMEX, please cite [MaityNPJ2025](https://www.nature.com/articles/s41699-025-00538-4)
and [MaityNatCom2026](https://arxiv.org/abs/2606.16557).

```bibtex
@article{MaityNPJ2025,
  author  = {Maity, Indrajit and Mostofi, Arash A. and Lischner, Johannes},
  title   = {Atomistic theory of twist-angle dependent intralayer and
             interlayer exciton properties in twisted bilayer materials},
  journal = {npj 2D Materials and Applications},
  volume  = {9},
  pages   = {20},
  year    = {2025},
  doi     = {10.1038/s41699-025-00538-4}
}

@article{MaityNatCom2026,
  author  = {Maity, Indrajit and Mostofi, Arash A. and Rubio, {\'A}ngel and
             Lischner, Johannes},
  title   = {Moir{\'e} trapping of quadrupolar excitons in van der Waals trilayers},
  journal = {arXiv:2606.16557},
  year    = {2026}
}
```
