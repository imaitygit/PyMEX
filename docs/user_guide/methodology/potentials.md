# Electron-hole potentials

The electron and hole interact through the screened potential, $W$, in the direct term and the bare potential, $V$, in the exchange term. PyMEX builds both in real space, (see [Excitons](electronic_excitation.md#sites)), at distance $r = |\mathbf{R} + \mathbf{t}_{n_2} - \mathbf{t}_{n_1}|$. It uses the minimum image distances. Several screened potentials are available. Choose the one that suits your system, or add your own (see [Extensions](../../developer/extensions.md)).



## Rytova-Keldysh potential

A popular analytical screening potential for monolayer 2D materials (for example, MoS$_{2}$, hBN). For an exciton Bohr radius of ~1 nm, this is as accurate as full *ab initio* dielectric screening (see the paper by [Qiu and co-workers](https://doi.org/10.1103/PhysRevB.93.235435)).

$$
W(r) = -\frac{\pi}{2}\,\frac{e^2}{4\pi\epsilon_0\, r_0}
\left[H_0\!\left(\frac{r}{r_s}\right) - Y_0\!\left(\frac{r}{r_s}\right)\right],
\qquad r_s = \frac{2 r_0}{\epsilon_t + \epsilon_b}.
$$

Here, $r_0$ is the screening length (`rho0`), $H_0$ is the Struve function and $Y_0$ the Bessel function of the second kind, and $\epsilon_t$ and $\epsilon_b$ are the dielectric constants above and below. Below $r = a_0$, PyMEX uses the value at $a_0$. [The figure below](#fig_RK) shows the geometry.

![Rytova-Keldysh potential](../../images/RK_monolayer.png){ width="150" }
/// figure-caption | #fig_RK
2D layer with screening length $r_0$ between dielectrics $\epsilon_t$ and $\epsilon_b$.
///


## Multilayer Keldysh potential

For van der Waals heterostructures, PyMEX derives the potential $\phi_{ij}(q)$ between layers $i$ and $j$ with a transfer-matrix approach. It then transforms to real space via Hankel transform,

$$
W_{ij}(\rho) = \frac{1}{2\pi}\int_0^{q_\text{max}} q\, \phi_{ij}(q)\, J_0(q\rho)\, dq .
$$

Here, $q$ is the magnitude of the in-plane momentum and $\rho$ is the planar separation between orbitals. The screening length of layer $i$, $r_{0,i}$ (`rho0`), sets its in-plane polarisability $\chi_i = 2 r_{0,i}$. See the paper by [Maity and co-workers](https://arxiv.org/pdf/2606.16557) for more technical details. 

As an example, [Figure](#fig_multilayer) shows the geometry.

![Multilayer Keldysh potential](../../images/keldysh_multilayer.png){ width="400" }
/// figure-caption | #fig_multilayer
2D layers sandwiched between dielectrics $\epsilon_t$ and $\epsilon_b$. The top and bottom electrostatic potentials, $\phi_t$ and $\phi_b$, are connected through the layer ($L_i$), propagation ($P_i$), and electron source matrices.
///


??? tip "Numerical details for multilayers"
    The integral uses Gauss–Legendre quadrature with 200 points per segment, accurate to a few meV up to \(r \approx 100\) Å. Increase the number of points if you need better accuracy. 
    
    Also, beyond seven layers, the transfer-matrix approach based on symbolic manipulations becomes super slow, so maybe switch to bulk. 

## Bulk Coulomb potential

$$
V(r) = -\frac{e^2}{4\pi\epsilon_0\,\bar\epsilon\, r},
$$

regularised at short range by capping $V$ at its value at $r = \bar a$.

| Option | $\bar\epsilon$ | $\bar a$ |
|---|---|---|
| `coulomb_layered_analytic` | $(\epsilon_t + \epsilon_b)/2$ | mean `a0` of the two layers |
| `coulomb_bulk_analytic` | 1 | `a0` |
| `screened_bulk_analytic` | $\epsilon_\infty$ (`epsilon_inf`) | `a0` |

??? note "Numerical details on $\mathbf R$"

    The lattice Fourier transform is defined as,

    $$
    W_{IJ}(\mathbf q) = \sum_{\mathbf R} w_{\mathbf R}\, W_{IJ}(\mathbf R)\, e^{i\mathbf q\cdot\mathbf R}.
    $$

    PyMEX chooses $\mathbf R$ in the Wigner-Seitz cell of the supercell. For example, for an $N \times N$ grid with $N$ even, some $\mathbf R$ lie on the cell boundary and are shared by $N_\text{deg}$ equivalent images. Each of these gets weight $w_{\mathbf R} = 1/N_\text{deg}$, as in Wannier90. In all cases, the weights add up to $N_k$.

    This set is symmetric under $\mathbf R \to -\mathbf R$, which keeps $V(\mathbf Q)$ Hermitian for any $\mathbf Q$. This is important, for example, when dealing with finite-momentum excitons.
    ![Plain R set versus the Wigner-Seitz R set](../../images/ws_rvec.png)

!!! info "Keywords for this page"
    [Electron-hole interaction parameters](../input/eh_interaction.md)
