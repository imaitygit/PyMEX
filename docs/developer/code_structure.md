# Code structure

## Modules

| Module | What it does |
|---|---|
| `bse.py` | The `BSE` class: set-up, exciton Hamiltonian, diagonalisation, spectra, wavefunctions. |
| `wan90tobse.py` | `WAN2BSE`: reads the Wannier90 files, builds \(H(\mathbf k)\), maps orbitals to sites. |
| `potential.py` | `POTENTIAL`: real-space potentials, minimum image, \(\mathbf R\) sets. |
| `cyfunc.pyx` | Cython and OpenMP kernels: BSE rows, multilayer Keldysh, wavefunctions. |
| `read_yaml.py` | Reads the input and checks it. |
| `preprocess_custom.py` | Turns a custom model into Wannier90-format files. |
| `generic_func.py`, `mpi_env.py` | `print_f`, `abort_f` and the MPI communicator. |

## The flow of a run

```text
BSE(input)                 read_yaml   -> check the input
  |                        WAN2BSE     -> H(k), bands, sites
  |                        POTENTIAL   -> W(R), V(R), R set
write_exciton_H()          cyfunc      -> H_optfull_thread, one row at a time
diagon_BSE()               LAPACK / ELPA, one Q at a time
optical_conductivity()     dipoles, d_S, spectrum
get_exciton_wfn()          cyfunc      -> opt_exciton_r
```

## Conventions

- **Errors**: call `abort_f(message)`. It prints on root and stops every
  rank. Do not use `raise` or `sys.exit` on one rank only.
- **Printing**: call `print_f(message)`. It prints on root only.
- **Gauge**: the lattice gauge, \(H(\mathbf k+\mathbf G) = H(\mathbf k)\).
- **Units**: Å and eV. Inside the code, \(\mathbf k\) and \(\mathbf Q\) are
  in Å\(^{-1}\) and include \(2\pi\).
- **MPI**: root reads large arrays and broadcasts them in chunks. Ranks send
  results to root, and root writes them to HDF5.
- **HDF5**: write large datasets in chunks, one \(\mathbf Q\) at a time. Read
  only the bands you need.
- **Spin**: loop over spin channels. Keep the unpolarised path as the
  one-channel case.

## Cython kernels

After you edit `cyfunc.pyx`, rebuild:

```bash
python setup.py build_ext --inplace
```

Keep the loop style of the existing kernels: `prange` over the outer loop,
`nogil` helpers, and the same order of sums, so results stay reproducible
from thread count to thread count.
