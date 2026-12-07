# Outputs

PyMEX writes large files in HDF5 format and smaller files as text files.
For `spin: polarized`, files carry a spin tag, for example
`Eigval_k_up_tb.hdf5` and `Eigval_k_dn_tb.hdf5`.

!!! tip "Look inside an HDF5 file"
    `h5ls -r file.hdf5` lists the datasets and their shapes. Useful for postprocessing. 

## Electronic structure 

| File | What it holds |
|---|---|
| `Eigval_k_tb.hdf5` | Band energies $\epsilon_{m\mathbf k}$ on the $k$-grid (dataset `Eigenvalues`, shape `(num_wann, nk)`). |
| `Eigvec_k_tb.hdf5` | Wavefunction coefficients $C_{nm}^{\mathbf k}$ on the $k$-grid (dataset `Eigenvectors`, shape `(num_wann, num_wann, nk)`). |
| `H_k_tb.hdf5`, `Grad_H_k_tb.hdf5` | $H_{nm}^{\mathbf k}$ (dataset `TB_Hamiltonian`, shape `(num_wann, num_wann, nk)`) and $\nabla_{\mathbf k} H_{nm}^{\mathbf k}$ (dataset `TB_Gradient_Hamiltonian`, shape `(num_wann, num_wann, nk, 3)`) on the $k$-grid. |
| `Eigval_kplusQ_tb.hdf5`, `Eigvec_kplusQ_tb.hdf5` | Band energies and coefficients at $\mathbf k + \mathbf Q$, with $\mathbf Q$ as the first axis. Finite $\mathbf Q$ only. |

`num_wann` is the number of Wannier functions, `nk` the number of \(k\)-points in the grid, and `nQ` the number of exciton momenta \(\mathbf Q\).

## Electron-hole interaction potentials

| File | What it holds |
|---|---|
| `Screened_coulomb.hdf5` | Screened Coulomb potential $W$ (dataset `W`, shape `(nR, sites, sites)`). |
| `Bare_coulomb.hdf5` | Bare Coulomb potential $V$ (dataset `V`, shape `(nR, sites, sites)`). |
| `Rvec_ws.txt`, `Weight_Rvec.txt` | Wigner–Seitz $\mathbf R$ vectors of the supercell and their weights $1/N_\text{deg}$. |
| `phi_q.txt`, `params.txt` | Multilayer potential $\phi_{ij}(q)$ and its parameters (2D only). |

`sites` is the number of atoms for `atom_centered` and `nearest_atom`, and
`num_wann` for `wf_centered`. `nR` is the number of Wigner–Seitz $\mathbf R$
vectors. 

## Excitonic structure

| File | What it holds |
|---|---|
| `H_exciton_tb.hdf5` | BSE Hamiltonian. For `unpolarized` or `spinorbit`, one dataset `exciton_H` with shape `(nQ, nc, nv, nk, nc, nv, nk)`. For `polarized`, one dataset per spin block (`exciton_H_up_up`, `exciton_H_dn_dn` and `exciton_H_up_dn`), each using that spin's `nc` and `nv`. |
| `Eigval_exciton_tb.hdf5` | Exciton energies. One dataset per \(\mathbf Q\) (`Q0`, `Q1`, …) with shape `(num_eigs,)`. |
| `Eigvec_exciton_tb.hdf5` | Exciton eigenvectors. One dataset per \(\mathbf Q\) (`Q0`, `Q1`, …) with shape `(nc·nv·nk, num_eigs)`. For `polarized`, the spin-up rows come first, followed by the spin-down rows. |

Here `nQ` is the number of exciton momenta \(\mathbf Q\), `nk` the number of \(k\)-points, `nc` and `nv` the numbers of conduction and valence bands in the BSE, and `num_eigs` the number of excitons kept. With ELPA, PyMEX also writes a reshaped copy, `<name>_reshaped.hdf5`, and deletes it whenever it rebuilds the Hamiltonian. 

## Optics

| File | What it holds |
|---|---|
| `Conductivity_exciton_tb.hdf5` | Exciton dipoles $d_S$ along $x$, $y$, $z$ (dataset `optical_conductivity`, shape `(nS, 3)`). |
| `sigma_<spin>_tb.txt` | Absorption spectrum, with columns photon energy (eV) and $\mathrm{Re}[\sigma_{\alpha\alpha}]$ for $\alpha = x, y, z$. |

`nS` is the number of excitons up to `photon_energy: max` above the lowest
exciton. `<spin>` is the value of `spin` in the input, for example
`sigma_unpolarized_tb.txt`.

## Exciton wavefunction
| File | What it holds |
|---|---|
| `Wfn_rh_exciton_tb.hdf5` | Exciton wavefunction with the hole fixed on one site. One dataset `exciton_wfn`, or `exciton_wfn_up` and `exciton_wfn_dn` for `polarized`. |
| `Wfn_re_exciton_tb.hdf5` | Exciton wavefunction with the electron fixed on one site, stored in the same way. |
| `Rvec_cell.txt`, `pos_wf.txt`, `S_indices.txt` | The cell vectors \(\mathbf R\) (one per cell, `nk` in total), the site positions, and the indices of the excitons in the wavefunction files. |

For `polarized`, the density is the sum of the two datasets, \(|\Psi_\uparrow|^2 + |\Psi_\downarrow|^2\). The position of each point is \(\mathbf R\) plus the site position.
