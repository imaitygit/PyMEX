# First run

This run uses the hBN two-band model in `examples/hbn/CustomTB`. It needs no
Wannier90 files and runs in seconds. Start in the `PyMEX` folder from the
[Installation](installation.md) page.

## 1. Copy the example

```bash
cp -r examples/hbn/CustomTB my_first_run
cd my_first_run
```

The folder holds four files.

- `pymex_tb.yaml`, the input file. 
- `hBN_hr.dat`, the tight-binding Hamiltonian.
- `hBN_geom.yaml`, the geometry file containing lattice, atoms and orbitals. 
- `calc_bse.py`, the run script.

## 2. The run script

`calc_bse.py` contains

```python
from pymex import rank, root          # import PyMEX first: sets up MPI and threads
from pymex.bse import BSE

bse = BSE("pymex_tb.yaml")            # read the input, build bands and potentials
bse.write_exciton_H()                 # build the exciton Hamiltonian
bse.diagon_BSE()                      # diagonalise it
bse.optical_conductivity()            # compute the absorption spectrum
```

## 3. Run it

```bash
PYMEX_THREADS=2 mpirun -n 2 python calc_Ham.py
```

This uses 2 MPI ranks with 2 threads each. PyMEX prints each stage and a
memory estimate as it goes.

## 4. Look at the result

The absorption spectrum is in `sigma_unpolarized_tb.txt`. The
[Utilities](../user_guide/utilities.md) page shows how to plot it and the
excitons, and the [hBN tutorial](../tutorials/CustomTB/hbn.md) explains each
step in detail.
