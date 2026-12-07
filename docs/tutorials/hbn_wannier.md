!!! abstract "In this tutorial"
    - Files: `examples/hbn/WannierTB`
    - Model: $p_z$ orbital-based tight-binding via Wannier90. 

## 1. The files

PyMEX reads four Wannier90 output files.

| File | What PyMEX takes from it |
|---|---|
| `hBN.win` | lattice vectors and atomic positions |
| `hBN_hr.dat` | $H(\mathbf R)$ and the degeneracy weights |
| `hBN.wout` | Wannier centres (`Initial State`, or `Final State` with `using_mlwf: true`) |
| `hBN_wsvec.dat` | minimal-distance replicas (optional) |

The first few lines of `hBN_hr.dat` are,

```text
--8<-- "examples/hbn/WannierTB/hBN_hr.dat:1:8"
```

## 2. The input

```yaml
--8<-- "examples/hbn/WannierTB/pymex_tb.yaml"
```

Compared with tutorial 1, the `bse` block uses `engine: wannier90`, and
`wannier_io` lists the files above in place of `custom_tb_io`,

```yaml
bse:
  method: tb
  tb:
    engine: wannier90
  wannier_io:
    win_file: hBN.win
    hr_file: hBN_hr.dat
    wout_file: hBN.wout
    wsvec_file: hBN_wsvec.dat
    wf_location: atom_centered
    using_mlwf: false
```


## 3. Run

`calc_bse.py` contains,

```bash
--8<-- "examples/hbn/CustomTB/calc_bse.py"
```

Run with 1 threads and 2 mpi ranks via `PYMEX_THREADS=1 mpirun -n 2 python calc_Ham.py >& bse_out`. The calculations take approximately 0.4 seconds.

## 4. Optical conductivity 

Run the `PP.py` from the `postprocess` folder (provided in the example directory). 

![hBN excitons](../images/hBN_wannier.png)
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
- Set `include: exchange: false` and see the difference. Are there any? (i.e., Singlet vs. triplet).
- Compare Wannier TB and Custom TB model. 
