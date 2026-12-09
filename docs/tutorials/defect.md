# Tutorial 4: Boron vacancy in hBN

!!! abstract "In this tutorial"
    - Files: `examples/vb_hbn/`
    - Set up a `spin: polarized` calculation for a point defect in hBN

## 1. The input

```yaml
--8<-- "examples/vb_hbn/pymex_tb.yaml"
```

Here, `bands` has one window per spin. `wannier_io` has one set of files per spin, and `updn_exchange: true` keeps the exchange between up and down pairs.

## 2. Run calculations

Run the spin-polarized calcilation with 
```
PYMEX_THREADS=1 mpirun -np 2 python3 calc_bse.py
```

Copy the `sigma_polarized_tb.txt` to `sigma_polarized_flip_tb.txt`. Now, set the `updn_exchange: false` and rerun. 

## 3. Compare 

Note the differences between the two calculations.
```py
--8<-- "examples/vb_hbn/compare.py"
```
