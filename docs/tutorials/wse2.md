# Tutorial 3: WSe2 11-band model

!!! abstract "In this tutorial"
    - Files: `examples/wse2`
    - Model: W $d$ and Se $p$ orbital-based tight-binding via Wannier90.

## 1. Get the Wannier90 files

Run Wannier90 for WSe2 with these lines in `WSe2.win`:

```text
write_hr = true
use_ws_distance = true
```

You need four files: `WSe2_hr.dat`, `WSe2_wsvec.dat`, `WSe2.win` and
`WSe2.wout`.

## 2. The input

```yaml
--8<-- "examples/wse2/pymex_tb.yaml"
```

Change these lines for your model:

- `vb_idx` and `cb_idx`: the top valence band and the bottom conduction band
  of your Wannier model.
- `rho0`, `zav`, `a0`: the screening length, the layer height and the
  lattice constant.
- `cb_shift`: the difference between your gap and the GW gap.

## 3. Run

```bash
PYMEX_THREAD=1 mpirun -np 4 python3 calc_bse.py
```

## 4. Optical conductivity

Run the `PP.py` from the `postprocess` folder (provided in the example directory).

![WSe2 excitons](../images/wse2.png)
/// caption
Lowest exciton pair ($S = 0, 1$), the A exciton at $K$ and $K'$. (a) Weight
$\sum_S |A^S_{cv\mathbf k}|^2$ on the $k$-mesh. (b, c) Exciton weight on the
bands, with the conduction or valence band fixed. (d)
$\mathrm{Re}\,\sigma/\sigma_0$ for $x$ and $y$.
///

All four plots were obtained with (see [Utilities](../user_guide/utilities.md) for details)
```
if __name__ == "__main__":
    material = "2D"
    lattice =  np.array([[3.3200000, 0.000000, 0.0000000],
                         [-1.660000, 2.875204, 0.0000000],
                         [0.0000000, 0.000000, 20.0000000]])
    kgrid = np.array([18, 18, 1])
    pp = PP(material=material, kgrid=kgrid, lattice=lattice, nv=2, nc=2)
    pp.plot_conductivity("sigma_unpolarized_tb.txt", save="sigma.png", show=True)
    pp.plot_exciton_kmap(S=[0, 1], ic=0, iv=0, axes=("kx", "ky"), save="exciton_kmap.png", show=True)
    pp.plot_exciton_weights([0, 1], nocc=7, ic=0, save="exciton_weights_fixed_c.png", show=True)
    pp.plot_exciton_weights([0, 1], nocc=7, iv=0, save="exciton_weights_fixed_v.png", show=True)
```

## Try next

- Increase `kgrid` until the lowest exciton converges.
- Add a substrate with `epsilon_b` and watch the binding energy drop.