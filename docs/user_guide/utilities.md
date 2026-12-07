# Utilities

PyMEX includes a catch-all post-processing file named `PP.py` to post-process all standard outputs. You need to provide the material type, lattice vectors, $k$-grid, and the number of valence ($n_{v}$) and conduction bands ($n_{c}$) included in the BSE Hamiltonian. 
```python
  if __name__ == "__main__":
      material = "2D"
      lattice =  np.array([[2.5120000, 0.000000, 0.0000000],  
                          [-1.256000, 2.175456, 0.0000000], 
                          [0.0000000, 0.000000, 10.0000000]]) 
      kgrid = np.array([18, 18, 1])
      pp = PP(material=material, kgrid=kgrid, lattice=lattice, nv=1, nc=1)
```

## Outputs of electronic structure

### Electronic bands on the k-mesh

Plot $E_{n\mathbf k}$ against $k$, with the BSE bands marked.

```python
pp.plot_electronic_bands_k(nocc=1, save="pymex_bands_k.png", show=True)
```

Here, `nocc` is the number of occupied bands in `Eigval_k_tb.hdf5`. Use the options of `pp.plot_electronic_bands_k()` to adjust the plot.

### Electronic charge density

Plot valence and conduction band electron charge densities via,

```python
  pp.plot_electron_density(nocc=1, ic=0, k=0, save="pymex_electron_density.png", show=True)
  pp.plot_electron_density(nocc=1, iv=0, k=0, save="pymex_hole_density.png", show=True)
```

Use the options of `pp.plot_electron_density()` to adjust the plot.

## Outputs of electron-hole potentials

Plot $W$ and $V$ that went into constructing the BSE Hamiltonian. 
```
  pp.plot_potential(which="Screened", save="pymex_W.png")
  pp.plot_potential(which="Bare", save="pymex_V.png")
```

## Exciton wavefunctions

### Real space distributions
Plot the electron density with the hole fixed, or the hole density with the electron fixed.

```python
pp.plot_exciton_wfn([0, 1], fixed="hole", filename="Exciton_rh_tb.hdf5", save="pymex_exwfn_rh.png")
pp.plot_exciton_wfn([0, 1], fixed="electron", filename="Exciton_re_tb.hdf5", save="pymex_exwfn_re.png")
```

Here, `[0, 1]` are the exciton indices $S$, averaged over, for example a degenerate pair. `fixed` names the particle held in place. Use the options of `pp.plot_exciton_wfn()` to adjust the plot. See [Maity, Mostofi, and Lischner](https://www.nature.com/articles/s41699-025-00538-4) for more details. 

### Momentum space distrutions

## Outputs of optics

### Optical conductivity

Plot $\mathrm{Re}\,\sigma_{\alpha\alpha}/\sigma_0$ against photon energy.

```python
pp.plot_conductivity("sigma_unpolarized_tb.txt", save="sigma.png", show=True)
```

### Exciton sticks

Plot the spectrum with one stick per exciton, and label the brightest ones.

```python
pp.plot_exciton_sticks(eta=0.025, emax=6, save="exciton_sticks.png", show=True)
```

Here, `eta` is the Gaussian width used by PyMEX (`photon_energy: sigma`). The
labels give the exciton index $S$ to use in the wavefunction plots. Use the
options of `pp.plot_exciton_sticks()` to adjust the plot.


!!! tip "A note from experience"
    These plots are extremely useful for identifying issues with the calculations. Look for symmetry breaking, weird discontinuities, etc.
