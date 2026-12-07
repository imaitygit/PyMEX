# Electronic excitation

An exciton is an electron–hole pair bound by the Coulomb interaction. PyMEX solves the Bethe–Salpeter equation (BSE), written as an eigenvalue problem in the basis of electron–hole pairs. There is a vast literature on this. Pioneering papers include [Rohlfing and Louie (2000)](https://doi.org/10.1103/PhysRevB.62.4927) and the review by [Onida, Reining and Rubio (2002)](https://doi.org/10.1103/RevModPhys.74.601). Tight-binding-specific works include [Wu, Qu and MacDonald (2015)](https://doi.org/10.1103/PhysRevB.91.075310) and [Ridolfi, Lewenkopf and Pereira (2018)](https://doi.org/10.1103/PhysRevB.97.205409). PyMEX-specific works include [Maity, Mostofi and Lischner (2025)](https://doi.org/10.1038/s41699-025-00538-4) and [Maity et al. (2026)](https://arxiv.org/abs/2606.16557). This list is not exhaustive, and many groups have made significant progress over the years.


# Exciton
## The BSE Hamiltonian

The BSE Hamiltonian can be expressed as,

$$
\mathcal{H}_{cv\mathbf k \mathbf Q,\,c'v'\mathbf k' \mathbf Q} =
\big[\epsilon_{c\mathbf k+\mathbf Q} - \epsilon_{v\mathbf k}\big]\,
\delta_{cc'}\delta_{vv'}\delta_{\mathbf k\mathbf k'}
\;+\; K^{d}_{cv\mathbf k \mathbf Q,\,c'v'\mathbf k' \mathbf Q}
\;-\; \eta\, K^{x}_{cv\mathbf k \mathbf Q,\,c'v'\mathbf k' \mathbf Q} .
$$

Here, the first term represents the energy required to create a free electron–hole pair. $K^d$ is the direct term, which involves the screened potential, while $K^x$ is the exchange term, which involves the bare potential. The parameter $\eta$ depends on the spin configuration (see [Spin](#spin)). The eigenvalues correspond to the exciton energies $E^S_{\mathbf Q}$ for an exciton with momentum $\mathbf{Q}$, while the eigenvectors are the corresponding expansion coefficients $A^S_{cv\mathbf{k}\mathbf{Q}}$.

### Sites

PyMEX groups orbitals into sites $I$. A site is either one orbital (`wf_centered`) or all orbitals on one atom (`atom_centered`, `nearest_atom`). The potentials act between sites. 

### Direct term

The direct term is expressed as,

$$
K^{d}_{cv\mathbf k \mathbf Q,\,c'v'\mathbf k' \mathbf Q} = \int d\mathbf r\, d\mathbf r'\;
\psi^*_{c,\mathbf k+\mathbf Q}(\mathbf r)\,\psi_{c',\mathbf k'+\mathbf Q}(\mathbf r)\;
W(\mathbf r,\mathbf r')\;
\psi_{v\mathbf k}(\mathbf r')\,\psi^*_{v'\mathbf k'}(\mathbf r').
$$

Using a Wannier basis, $\psi_{m\mathbf k}(\mathbf r) = \frac{1}{\sqrt{N_k}}\sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R}\sum_n C^{\mathbf k}_{nm}\,\phi_n(\mathbf r-\mathbf R-\mathbf t_n)$, the direct term can be approximated as,

$$
K^{d}_{cv\mathbf k \mathbf Q,\,c'v'\mathbf k' \mathbf Q} \approx \frac{1}{N_k}\sum_{\mathbf R,n_1,n_3}
\big(C^{\mathbf k+\mathbf Q}_{n_1c}\big)^*\,C^{\mathbf k'+\mathbf Q}_{n_1c'}\;
C^{\mathbf k}_{n_3v}\,\big(C^{\mathbf k'}_{n_3v'}\big)^*\;
W(\mathbf R+\mathbf t_{n_3}-\mathbf t_{n_1})\;
e^{i(\mathbf k-\mathbf k')\cdot\mathbf R}.
$$

$\mathbf Q$ enters only through the conduction band coefficients. Its phases cancel, so the direct term depends only on $\mathbf k-\mathbf k'$.

### Exchange term

The exchange term is expressed as,

$$
K^{x}_{cv\mathbf k \mathbf Q,\,c'v'\mathbf k' \mathbf Q} = \int d\mathbf r\, d\mathbf r'\;
\psi^*_{c,\mathbf k+\mathbf Q}(\mathbf r)\,\psi_{v\mathbf k}(\mathbf r)\;
V(\mathbf r,\mathbf r')\;
\psi_{c',\mathbf k'+\mathbf Q}(\mathbf r')\,\psi^*_{v'\mathbf k'}(\mathbf r').
$$

Using the same Wannier basis, the exchange term can be approximated as,

$$
K^{x}_{cv\mathbf k \mathbf Q,\,c'v'\mathbf k' \mathbf Q} \approx \frac{1}{N_k}\sum_{\mathbf R,n_1,n_3}
\big(C^{\mathbf k+\mathbf Q}_{n_1c}\big)^*\,C^{\mathbf k}_{n_1v}\;
C^{\mathbf k'+\mathbf Q}_{n_3c'}\,\big(C^{\mathbf k'}_{n_3v'}\big)^*\;
V(\mathbf R+\mathbf t_{n_3}-\mathbf t_{n_1})\;
e^{i\mathbf Q\cdot\mathbf R}.
$$

### Sites

PyMEX groups orbitals into sites $I$. A site is either one orbital (`wf_centered`) or all orbitals on one atom (`atom_centered`, `nearest_atom`). The potentials act between sites.

### Direct term

The direct term is expressed as,

$$
K^{d}_{cv\mathbf k \mathbf Q,\,c'v'\mathbf k' \mathbf Q} = \int d\mathbf r\, d\mathbf r'\;
\psi^*_{c,\mathbf k+\mathbf Q}(\mathbf r)\,\psi_{c',\mathbf k'+\mathbf Q}(\mathbf r)\;
W(\mathbf r,\mathbf r')\;
\psi_{v\mathbf k}(\mathbf r')\,\psi^*_{v'\mathbf k'}(\mathbf r').
$$

Using a Wannier basis, $\psi_{m\mathbf k}(\mathbf r) = \frac{1}{\sqrt{N_k}}\sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R}\sum_n C^{\mathbf k}_{nm}\,\phi_n(\mathbf r-\mathbf R-\mathbf t_n)$, the direct term can be approximated as,

$$
K^{d}_{cv\mathbf k \mathbf Q,\,c'v'\mathbf k' \mathbf Q} \approx \frac{1}{N_k}\sum_{\mathbf R,n_1,n_3}
\big(C^{\mathbf k+\mathbf Q}_{n_1c}\big)^*\,C^{\mathbf k'+\mathbf Q}_{n_1c'}\;
C^{\mathbf k}_{n_3v}\,\big(C^{\mathbf k'}_{n_3v'}\big)^*\;
W(\mathbf R+\mathbf t_{n_3}-\mathbf t_{n_1})\;
e^{i(\mathbf k-\mathbf k')\cdot\mathbf R}.
$$

$\mathbf Q$ enters only through the conduction band coefficients. Its phases cancel, so the direct term depends only on $\mathbf k-\mathbf k'$.

### Exchange term

The exchange term is expressed as,

$$
K^{x}_{cv\mathbf k \mathbf Q,\,c'v'\mathbf k' \mathbf Q} = \int d\mathbf r\, d\mathbf r'\;
\psi^*_{c,\mathbf k+\mathbf Q}(\mathbf r)\,\psi_{v\mathbf k}(\mathbf r)\;
V(\mathbf r,\mathbf r')\;
\psi_{c',\mathbf k'+\mathbf Q}(\mathbf r')\,\psi^*_{v'\mathbf k'}(\mathbf r').
$$

Using the same Wannier basis, the exchange term can be approximated as,

$$
K^{x}_{cv\mathbf k \mathbf Q,\,c'v'\mathbf k' \mathbf Q} \approx \frac{1}{N_k}\sum_{\mathbf R,n_1,n_3}
\big(C^{\mathbf k+\mathbf Q}_{n_1c}\big)^*\,C^{\mathbf k}_{n_1v}\;
C^{\mathbf k'+\mathbf Q}_{n_3c'}\,\big(C^{\mathbf k'}_{n_3v'}\big)^*\;
V(\mathbf R+\mathbf t_{n_3}-\mathbf t_{n_1})\;
e^{i\mathbf Q\cdot\mathbf R}.
$$

### Spin

#### Spin structure of the Hamiltonian

With spin, the Wannier functions are two-component spinors,

$$
\phi_n(\mathbf r) =
\begin{pmatrix}
\phi_{n\uparrow}(\mathbf r)\\
\phi_{n\downarrow}(\mathbf r)
\end{pmatrix},
\qquad
\sum_s\!\int d\mathbf r\;
\phi^*_{ns}(\mathbf r)\,\phi_{n's}(\mathbf r) = \delta_{nn'} ,
$$

and each product $\psi^*\psi$ in $K^d$ and $K^x$ becomes a spinor inner product
$\psi^\dagger\psi$. Neither $W$ nor $V$ acts on spin. See [Marsili and co-workers](https://journals.aps.org/prb/pdf/10.1103/PhysRevB.103.155152) for an in-depth discussion.

Each of the four states in the direct and exchange integrals has its own spin label, i.e., $\psi_{c}\to s_1,\qquad \psi_{c'}\to s_2,\qquad \psi_{v}\to s_3,\qquad \psi_{v'}\to s_4$. Keeping only the spin indices, the Hamiltonian is a $4\times4$ matrix with rows $(s_1,s_3)$ and columns
$(s_2,s_4)$,

$$
\mathcal{H}_{s_1s_3,\,s_2s_4} =
\big(\epsilon_{s_1}-\epsilon_{s_3}\big)\,
\delta_{s_1s_2}\delta_{s_3s_4}
+ K^{d}_{s_1s_3,\,s_2s_4}
- K^{x}_{s_1s_3,\,s_2s_4}.
$$

So, if the bands have a definite spin, $K^{d}_{s_1s_3,\,s_2s_4} \;\propto\; \langle s_1|s_2\rangle\,\langle s_4|s_3\rangle$, and $K^{x}_{s_1s_3,\,s_2s_4} \;\propto\; \langle s_1|s_3\rangle\,\langle s_4|s_2\rangle$.

The three `spin` settings are three ways of treating this $4\times4$ structure,

| `spin` | Bands | Spin structure used | $\eta_x$ | Hamiltonian |
| --- | --- | --- | --- | --- |
| `spinorbit` | Spinor bands (Wannier index includes spin) | full $4\times4$, all coupled | 1 | One block |
| `polarized` | Separate up/down bands, each with its own band energies | spin-conserving $2\times2$ | 1 | $2\times2$ blocks |
| `unpolarized` | Spin-degenerate bands | singlet of the $4\times4$ | 2 | One block (singlet) |


??? info "Derivation: spin structure of the Hamiltonian"
    #### Spinors (`spinorbit`)

    With strong spin-orbit-coupling (SOC), bands have no definite spin. PyMEX computes all sixteen entries of the $4\times4$ matrix. 


    #### No spin–orbit coupling

    Without SOC every band has a definite spin, the overlaps become Kronecker deltas, and

    $$
    K^{d}_{s_1s_3,\,s_2s_4} = \delta_{s_1s_2}\,\delta_{s_3s_4}\,K^{d}_{s_1s_3},
    \qquad
    K^{x}_{s_1s_3,\,s_2s_4} = \delta_{s_1s_3}\,\delta_{s_2s_4}\,K^{x}_{s_1s_2}.
    $$

    In the basis $(\uparrow\uparrow,\ \downarrow\downarrow,\ \uparrow\downarrow,\ \downarrow\uparrow)$, the matrix becomes

    $$
    \mathcal{H}=\begin{pmatrix}
    \Delta E_{\uparrow\uparrow}+K^d_{\uparrow\uparrow}-K^x_{\uparrow\uparrow} & -K^x_{\uparrow\downarrow} & 0 & 0\\
    -K^x_{\downarrow\uparrow} & \Delta E_{\downarrow\downarrow}+K^d_{\downarrow\downarrow}-K^x_{\downarrow\downarrow} & 0 & 0\\
    0 & 0 & \Delta E_{\uparrow\downarrow}+K^d_{\uparrow\downarrow} & 0\\
    0 & 0 & 0 & \Delta E_{\downarrow\uparrow}+K^d_{\downarrow\uparrow}
    \end{pmatrix}.
    $$ 

    As a result, it splits into a $2\times2$ spin-conserving block, coupled by exchange, and two spin-flip blocks, which have no exchange.

    #### Spin-polarized (`polarized`)
    PyMEX builds the spin-conserving block and diagonalises it
    numerically,

    $$
    \mathcal{H} =
    \begin{pmatrix}
    \Delta E_{\uparrow}+K^d_{\uparrow\uparrow}-K^x_{\uparrow\uparrow}
    &
    -K^x_{\uparrow\downarrow}\\[2pt]
    -K^x_{\downarrow\uparrow}
    &
    \Delta E_{\downarrow}+K^d_{\downarrow\downarrow}-K^x_{\downarrow\downarrow}
    \end{pmatrix},
    \qquad
    K^x_{\downarrow\uparrow}
    =
    \big(K^x_{\uparrow\downarrow}\big)^\dagger .
    $$

    We omit the spin-flip blocks because they do not contribute to the spin-conserving optical conductivity in the absence of SOC.

    #### Spin-unpolarized (`unpolarized`)

    Up and down electronic bands are identical. In the basis of
    $(\uparrow\uparrow,\ \downarrow\downarrow,\ \uparrow\downarrow,\ \downarrow\uparrow)$
    the $4\times4$ matrix is then

    $$
    \mathcal{H}=\begin{pmatrix}
    \Delta E+K^d-K^x & -K^x & 0 & 0\\
    -K^x & \Delta E+K^d-K^x & 0 & 0\\
    0 & 0 & \Delta E+K^d & 0\\
    0 & 0 & 0 & \Delta E+K^d
    \end{pmatrix}.
    $$

    Rotating the spin-conserving pair to $(|\uparrow\uparrow\rangle \pm |\downarrow\downarrow\rangle)/\sqrt2$
    diagonalises the whole $4\times4$ matrix. The new basis is

    $$
    |S\rangle = \frac{|\uparrow\uparrow\rangle+|\downarrow\downarrow\rangle}{\sqrt2},
    \qquad
    |T_0\rangle = \frac{|\uparrow\uparrow\rangle-|\downarrow\downarrow\rangle}{\sqrt2},
    \qquad
    |T_{+1}\rangle = |\uparrow\downarrow\rangle,
    \qquad
    |T_{-1}\rangle = |\downarrow\uparrow\rangle,
    $$

    and in the basis $(S,\ T_0,\ T_{+1},\ T_{-1})$

    $$
    H=\begin{pmatrix}
    \Delta E+K^d-2K^x & 0 & 0 & 0\\
    0 & \Delta E+K^d & 0 & 0\\
    0 & 0 & \Delta E+K^d & 0\\
    0 & 0 & 0 & \Delta E+K^d
    \end{pmatrix}.
    $$

    The exchange enters the singlet $S$ twice and cancels in the triplets. The singlet is the only bright state in the usual electric-dipole approximation. This is why PyMEX solves for it directly as one block, with
    $\eta_x=2$. 

??? note "Numerical details on evaluation"
    PyMEX groups orbitals into sites $I$ and uses one distance per pair of sites, so the sums factorise,

    $$
    K^{d} = \frac{1}{N_k}\sum_{IJ} A_I\, W_{IJ}^{\mathbf k-\mathbf k'}\, B_J,
    \qquad
    K^{x} = \frac{1}{N_k}\sum_{IJ} D_I\, V_{IJ}^{\mathbf Q}\, E_J,
    $$

    $$
    A_I = \sum_{n_1\in I}\big(C^{\mathbf k+\mathbf Q}_{n_1c}\big)^* C^{\mathbf k'+\mathbf Q}_{n_1c'},
    \quad
    B_J = \sum_{n_3\in J} C^{\mathbf k}_{n_3v}\big(C^{\mathbf k'}_{n_3v'}\big)^*,
    $$

    $$
    D_I = \sum_{n_1\in I}\big(C^{\mathbf k+\mathbf Q}_{n_1c}\big)^* C^{\mathbf k}_{n_1v},
    \quad
    E_J = \sum_{n_3\in J}\big(C^{\mathbf k'}_{n_3v'}\big)^* C^{\mathbf k'+\mathbf Q}_{n_3c'},
    $$

    with the lattice Fourier transform $W_{IJ}^{\mathbf q} = \sum_{\mathbf R} w_{\mathbf R}\, W(\mathbf R+\mathbf t_J-\mathbf t_I)\, e^{i\mathbf q\cdot\mathbf R}$. Here $\mathbf R$ runs over the Wigner–Seitz cell of the supercell, with weights $w_{\mathbf R} = 1/N_\text{deg}$.

    **Each factor is built where it changes.**

    | Factor | Depends on | Built |
    |---|---|---|
    | $W^{\mathbf q}_{IJ}$ | $\mathbf q = \mathbf k-\mathbf k'$ only | once per run |
    | $V^{\mathbf Q}_{IJ}$ | $\mathbf Q$ | once per run, for every $\mathbf Q$ |
    | $E_J(c',v',\mathbf k')$ | the column | once per $\mathbf Q$ and spin block |
    | $u_J = \sum_I D_I V^{\mathbf Q}_{IJ}$ | the row | once per row |
    | $A_I$, $B_J$, $g_I = \sum_J W^{\mathbf k-\mathbf k'}_{IJ} B_J$ | the row and $\mathbf k'$ | once per row and $\mathbf k'$ |

    On a uniform $\mathbf k$-grid, $\mathbf q$ takes at most $N_k$ distinct values, because $e^{i\mathbf G\cdot\mathbf R}=1$. Since $W(\mathbf R)$ and $w_{\mathbf R}$ are real, $W^{-\mathbf q} = \big(W^{\mathbf q}\big)^*$, so PyMEX stores only one of each pair $\pm\mathbf q$, about $N_k/2$ matrices. It frees $W(\mathbf R)$ and $V(\mathbf R)$ as soon as $W^{\mathbf q}$ and $V^{\mathbf Q}$ are built.

    Each row $(c,v,\mathbf k)$ is then

    $$
    H_{cv\mathbf k,\,c'v'\mathbf k'} = (E_{c\mathbf k+\mathbf Q}-E_{v\mathbf k})\,\delta_{cc'}\delta_{vv'}\delta_{\mathbf k\mathbf k'}
    + \frac{1}{N_k}\Big[\sum_I A_I(c',\mathbf k')\, g_I(v',\mathbf k') - \eta \sum_J u_J\, E_J(c',v',\mathbf k')\Big],
    $$

    with $\eta$ as in the table above. The spin-polarised up–down block keeps only the exchange term.

    **Parallelisation.** MPI ranks share out the rows. Within a row, the $\mathbf k'$ loop is serial, and OpenMP threads share the work inside it: $u$, $A$, $B$ and $g$ over blocks of sites, and the matrix elements over blocks of $c'$. Each thread calls single-threaded BLAS on its own block. Many $\mathbf k$-points are best handled with more ranks, and many sites with more threads.


## Diagonalisation

PyMEX diagonalises the BSE Hamiltonian one $\mathbf Q$ at a time and keeps the lowest `num_eigs` excitons. Three solvers are available.

| Solver | Runs on | Finds | Use it for |
|---|---|---|---|
| `lapack` | one rank, with threads | all excitons, or the lowest `num_eigs` | small and medium matrices |
| `lobpcg` | all ranks, with threads | the lowest `num_eigs` | large matrices when you need up to a few thousand excitons |
| `elpa` | all ranks, with threads | all excitons, or the lowest `num_eigs` | large matrices when you need the full spectrum (needs ELPA installed) |

!!! info "Keywords for this page"
    [Exciton parameters](../input/electronic_excitation.md),
    [Electron-hole interaction parameters](../input/eh_interaction.md#include-which-terms-to-use)
