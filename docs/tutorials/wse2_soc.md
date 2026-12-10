# Tutorial 6: WSe2 22-band model

!!! abstract "In this tutorial"
    - Files: `examples/wse2_soc`
    - Model: W $d$ and Se $p$ orbital-based tight-binding via Wannier90. This is spinor-BSE. 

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
--8<-- "examples/wse2_soc/pymex_tb.yaml"
```

## 3. Run

```bash
PYMEX_THREAD=1 mpirun -np 4 python3 calc_bse.py
```

## 4. Optical conductivity

Run the `PP.py` from the `postprocess` folder (provided in the example directory).

![WSe2 excitons](../images/wse2_soc.png)
/// caption
Lowest exciton pair ($S = 2, 3$), the A exciton at $K$ and $K'$. (a) Weight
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
    pp.plot_exciton_kmap(S=[2, 3], ic=1, iv=1, axes=("kx", "ky"), save="exciton_kmap.png", show=True)
    pp.plot_exciton_weights([2, 3], nocc=14, ic=1, save="exciton_weights_fixed_c.png", show=True)
    pp.plot_exciton_weights([2, 3], nocc=14, iv=1, save="exciton_weights_fixed_v.png", show=True)
```

## Try next

- What is the difference between Tutorial 3 and 6? 
- Can you identify singlet and triplets?