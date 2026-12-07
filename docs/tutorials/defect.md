# Tutorial 4: Boron vacancy in hBN

!!! abstract "In this tutorial"
    - Set up a `spin: polarized` run
    - Check it against an unpolarised run
    - Files: `examples/vb_hbn/`

## The idea

If the up and down models are identical, the polarised run must give two
sets of excitons:

- the unpolarised singlet, \(\Delta E + K^d - 2K^x\);
- the triplet, \(\Delta E + K^d\).

This test checks the whole polarised set-up, including the up–down exchange.

## 1. Make identical spin channels

Use the same Wannier90 files for up and down. For example, copy
`WS2_hr.dat` to `WS2_up_hr.dat` and `WS2_dn_hr.dat`, and do the same for the
other three files.

## 2. The input

```yaml
--8<-- "examples/vb_hbn/pymex_tb.yaml"
```

- `bands` has one window per spin.
- `wannier_io` has one set of files per spin.
- `updn_exchange: true` keeps the exchange between up and down pairs.

## 3. Run both

Run the unpolarised input from [tutorial 2](wse2.md) and this input with the
same \(k\)-grid and bands.

## 4. Compare

```python
import h5py
import numpy as np

with h5py.File("Eigval_exciton_tb.hdf5", "r") as f:
  E_unpol = np.sort(np.real(f["Q0"][()]))
with h5py.File("Eigval_exciton_pol_tb.hdf5", "r") as f:
  E_pol = np.sort(np.real(f["Q0"][()]))

print("lowest unpolarised:", E_unpol[:4])
print("lowest polarised:  ", E_pol[:8])
```

Every unpolarised energy must appear in the polarised list. The other half of
the polarised list is the triplet. To get the triplet from an unpolarised
run, set `include: exchange: false`.

## 5. Switch off the up–down exchange

Set `updn_exchange: false` and rerun. Now the up and down blocks decouple. Each gives
\(\Delta E + K^d - K^x\), so the singlet and the triplet merge into one
pair of equal energies.
