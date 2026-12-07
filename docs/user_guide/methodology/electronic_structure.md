# Electronic structure

PyMEX uses a real-space tight-binding Hamiltonian, $H_{n_1 n_2}^{\mathbf R}$, describing the interactions between orbitals $n_1$ and $n_2$, separated by a lattice vector $\mathbf R$. The orbitals are orthonormal and localized, such as Wannier functions.

## Bands

PyMEX Fourier-transforms the real-space Hamiltonian $H^{\mathbf R}$ into the reciprocal-space Hamiltonian $H^{\mathbf k}$ and diagonalises to obtain the electronic structure,

$$
H_{n_1 n_2}^{\mathbf k} = \sum_{{\mathbf R},{\mathbf T}}
\frac{H_{n_1 n_2}^{\mathbf R}}{N_\text{deg}^{\mathbf R}\,N_{n_1 n_2}^{\mathbf R}}\;
e^{i\mathbf k\cdot(\mathbf R + \mathbf T)},
\qquad
\sum_{n_2} H_{n_1 n_2}^{\mathbf k} \, C_{n_2 m}^{\mathbf k} = E_{m\mathbf k}\, C_{n_1 m}^{\mathbf k}.
$$

Here, $N_\text{deg}^{\mathbf R}$ is the Wigner–Seitz degeneracy (for example, those in `*_hr.dat`), and $\mathbf T$ runs over the $N_{n_1 n_2}^{\mathbf R}$ minimum-distance replicas of each hopping (for example, those in `*_wsvec.dat`).

??? info "Technical note on Wannier90 I/O"
    If `write_ndegen_applied = true` in `*.win`, the hopping list is already Wigner–Seitz expanded and the degeneracy weights are already applied. In such a case, PyMEX performs the standard Fourier transform without accounting for $\mathbf T$. For details, see the [Wannier90 documentation](https://wannier90.readthedocs.io/en/latest/).


## Gauge

The implementation uses the lattice gauge (also known as convention II in packages such as [PythTB](https://pythtb.readthedocs.io/en/latest/formalism.html)). 

!!! info "Keywords for this page"
    [Electronic structure parameters](../input/electronic_structure.md)
