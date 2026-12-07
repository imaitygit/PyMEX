# Optics

## Optical conductivity
PyMEX computes the dipole of each exciton and turns it into optical conductivity. It works for $\mathbf Q = 0$, because light carries almost no momentum.

In the lattice gauge, the band dipole between bands $v$ and $c$ is

$$
d_{cv\mathbf k} = \sum_{n_1 n_2} \left(C_{n_2 v}^\mathbf k \right)^{*} C_{n_1 c}^{\mathbf k}
\Big[\nabla_{\mathbf k} H_{n_2 n_1}^{\mathbf k}
+ i(\mathbf t_{n_1} - \mathbf t_{n_2})\, H_{n_2 n_1}^{\mathbf k}\Big].
$$

Find more details in the work by
[Maity, Mostofi, and Lischner](https://www.nature.com/articles/s41699-025-00538-4).
The exciton dipole is $d_S = \sum_{cv\mathbf k} A^S_{cv\mathbf k}\, d_{cv\mathbf k}$,
with oscillator strength $f^\alpha_S = g_s |d^\alpha_S|^2$. PyMEX replaces the
delta functions in the optical conductivity by Gaussians of width $\sigma_b$,

$$
\mathrm{Re}\,[\sigma_{\alpha\alpha}(\omega)] \propto \sum_S f^\alpha_S\,
\frac{1}{\sqrt{2\pi}\,\sigma_b}
\exp\!\left[-\frac{(\omega - E_S)^2}{2\sigma_b^2}\right].
$$

For `unpolarized` runs, $g_s = 2$ and $d_S$ comes from one channel. For `spinorbit` runs, $g_s = 1$ and $d_S$ comes from one channel of spinor bands. For `polarized` runs, $g_s = 1$ and $d_S = d_S^\uparrow + d_S^\downarrow$.

??? note "Numerical details on evaluation"
    PyMEX builds $\nabla H + i\,\mathbf t H$ one block of rows at a time, for one
    direction at a time, so each rank holds only its own rows of the
    $(\mathbf t_{n_1} - \mathbf t_{n_2})$ array. MPI ranks share the rows of
    $H(\mathbf k)$ over all $\mathbf k$ evenly, and BLAS threads run the matrix
    products. The excitons are then shared over ranks for $d_S$.

    $\mathbf t$ must be the centres Wannier90 used to build $H(\mathbf R)$.
    If one centre moves by a lattice vector, the dipoles change.

!!! info "Keywords for this page"
    [Optics parameters](../input/optics.md)
