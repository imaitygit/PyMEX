# Electron-hole potentials

The `eh_interaction` block chooses the potentials entering the BSE Hamiltonian. Read theory, here: [Electron-hole potentials](../methodology/potentials.md).

```yaml
eh_interaction:
  space: real
  real:
    direct:   keldysh_multilayer_numeric
    exchange: coulomb_layered_analytic
    epsilon_t: 1.0
    epsilon_b: 1.0
    rho0: [45.09]
    zav: [4.7]
    thickness: 2.0
    a0: [3.2]
  include:
    direct: true
    exchange: true
    screen_exchange: false
```

## `real`: the potentials

| Keyword | Values | Default | What it does |
|---|---|---|---|
| `space` | `real` | required | Builds the potentials in real space. |
| `real: direct` | `keldysh_monolayer_analytic`, `keldysh_multilayer_numeric`, `screened_bulk_analytic` | required | Chooses the screened potential $W$. |
| `real: exchange` | `coulomb_layered_analytic`, `coulomb_bulk_analytic` | required | Chooses the bare potential $V$. |
| `real: epsilon_t` | number | `1.0` | Dielectric constant above the material. |
| `real: epsilon_b` | number | `1.0` | Dielectric constant below the material. |
| `real: rho0` | list (Å) | — | Screening length $r_{0}$, one per layer.  |
| `real: a0` | list (Å) | — | Lattice constant, one per layer. Sets the short-range cut-off. |
| `real: zav` | list (Å) | — | Height of each layer. If working with a 2D material, set it to the middle of the layer. |
| `real: thickness` | number (Å) | `2.5` | An orbital belongs to a layer if it lies within this distance of `zav`. |
| `real: epsilon_inf` | number | — | Dielectric constant for `screened_bulk_analytic`. |

`rho0`, `a0`, and `zav` must each contain one value per layer, with values provided in the same order. For example, when simulating MoS$_2$/WSe$_2$, the values for all three parameters must follow the layer order (i.e., MoS$_2$ first, WSe$_2$ second). 

## `include`: which terms to use

| Keyword | Values | Default | What it does |
|---|---|---|---|
| `include: direct` | `true`, `false` | `false` | Adds the direct term \(K^d\). |
| `include: exchange` | `true`, `false` | `false` | Adds the exchange term \(K^x\). |
| `include: screen_exchange` | `true`, `false` | `false` | Uses $W$ instead of $V$ in the exchange term. |
| `include: updn_exchange` | `true`, `false` | `true` | `polarized` only. `false` removes the exchange between up and down pairs. Use it to test its effect. |
