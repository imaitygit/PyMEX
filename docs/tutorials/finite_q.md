# Tutorial 4: Finite Q

!!! abstract "In this tutorial"
    - Compute exciton bands along \(\Gamma\)–M–K–\(\Gamma\)
    - Plot them
    - Files: `examples/finite_q/`

## 1. The input

```yaml
--8<-- "examples/finite_q/pymex_tb.yaml"
```

Only the `qpoints` block differs from the WS2 input:

- `hspoints` lists the corners of the path, in crystal coordinates.
- `num_points: 10` puts 10 points on each segment.

The path starts at \(\Gamma\), so PyMEX also computes the spectrum.

## 2. Run

```bash
export OMP_NUM_THREADS=8
mpirun -n 4 python run_pymex.py
```

PyMEX computes the conduction bands at every \(\mathbf k + \mathbf Q\) and
writes one Hamiltonian per \(\mathbf Q\). The run takes about as long as one
\(\Gamma\)-only run per \(\mathbf Q\) point.

## 3. Plot the bands

Use `plot_eigval.py` from [Utilities](../user_guide/utilities.md) with
`eigval_file = "Eigval_exciton_fq_tb.hdf5"`.

## 4. Results

!!! note "To complete"
    Add the exciton band figure.

## Things to know

- `gamma_k_shift` does not work with finite \(\mathbf Q\).
- \(\mathbf Q\) can lie between \(k\)-grid points. The
  [Wigner–Seitz R set](../user_guide/methodology/potentials.md#the-lattice-vectors-r)
  keeps the exchange Hermitian there.
