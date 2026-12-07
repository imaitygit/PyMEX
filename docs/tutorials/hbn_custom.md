# Tutorial 1: hBN two-band model

!!! abstract "In this tutorial"
    - Files: `examples/hbn/CustomTB`
    - Model: one $p_z$ orbital on B and one on N, nearest-neighbour hopping with a `custom_tb`. 

## The model

$$
H(\mathbf k) =
\begin{pmatrix}
\Delta/2 & -t\, f(\mathbf k)\\
-t\, f^*(\mathbf k) & -\Delta/2
\end{pmatrix},
\qquad
f(\mathbf k) = \sum_{j=1}^{3} e^{i\mathbf k\cdot\boldsymbol\delta_j},
\qquad
E_\pm(\mathbf k) = \pm\sqrt{(\Delta/2)^2 + t^2 |f(\mathbf k)|^2}.
$$

Here $\boldsymbol\delta_j$ are the vectors from a B atom to its three N
neighbours, of length $a/\sqrt{3}$. We use $t = 2.7$ eV, $\Delta = 4.5$ eV
and $a = 2.50$ Å.

## 1. The files

`hBN_hr.dat` holds $H(\mathbf R)$. Its first few lines are,

```text
--8<-- "examples/hbn/CustomTB/hBN_hr.dat:1:8"
```

`hBN_geom.yaml` includes the lattice, the atoms and the orbitals,

```yaml
--8<-- "examples/hbn/CustomTB/hBN_geom.yaml"
```

## 2. The input

```yaml
--8<-- "examples/hbn/CustomTB/pymex_tb.yaml"
```


## 3. Run

`calc_bse.py` contains,

```bash
--8<-- "examples/hbn/CustomTB/calc_bse.py"
```

Run with 1 threads and 2 mpi ranks via `PYMEX_THREADS=1 mpirun -n 2 python calc_Ham.py >& bse_out`. The calculations take approximately 0.2 seconds.

## 4. Optical conductivity 

Run the `PP.py` from the `postprocess` folder (provided in the example directory). 

![hBN excitons](../images/hBN_custom.png)
/// caption
Lowest exciton pair ($S = 0, 1$). (a) Weight $\sum_S |A^S_{cv\mathbf k}|^2$
on the $k$-mesh. (b, c) Exciton weight on the bands, with the conduction or
valence band fixed. (d) $\mathrm{Re}\,\sigma/\sigma_0$ for $x$ and $y$.
///

All four plots were obtained with (see [Utilities](../user_guide/utilities.md) for details)
```
if __name__ == "__main__":
    material = "2D"
    lattice =  np.array([[2.5120000, 0.000000, 0.0000000],  
                            [-1.256000, 2.175456, 0.0000000], 
                            [0.0000000, 0.000000, 10.0000000]]) 
    kgrid = np.array([18, 18, 1])
    pp = PP(material=material, kgrid=kgrid, lattice=lattice, nv=1, nc=1)
    pp.plot_conductivity("sigma_unpolarized_tb.txt", save="sigma.png", show=True)
    pp.plot_exciton_kmap(S=[0, 1], ic=0, iv=0, axes=("kx", "ky"), save="exciton_kmap.png", show=True)
    pp.plot_exciton_weights([0, 1], nocc=1, ic=0, save="exciton_weights_fixed_c.png", show=True)
    pp.plot_exciton_weights([0, 1], nocc=1, iv=0, save="exciton_weights_fixed_v.png", show=True)
```

## Try next

- Increase $k$-grid and watch the lowest exciton converge.
- Set `include: exchange: false` and see the difference. Are there any? (i.e., Singlet vs. triplet)
