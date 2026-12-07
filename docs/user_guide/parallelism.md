# Parallelism and performance

PyMEX runs in parallel at two levels. (i) Message-Passing-Interface (MPI) ranks share out the work, such as rows of the Hamiltonian, $k$-points, etc; (ii) Threads work inside each rank. The Cython kernels use OpenMP threads, and numpy's linear algebra uses BLAS threads.


## What runs in parallel

| Stage | Shared over ranks (MPI) | Distrbuted over threads |
|---|---|---|
| Electronic structure | $k$-points | BLAS |
| Potentials $W$, $V$ | $\mathbf R$ or orbitals | Cython |
| BSE Hamiltonian | rows | Cython, BLAS for $W(\mathbf q)$ and $V(\mathbf Q)$ |
| Diagonalisation | `lapack`, root only<br>`lobpcg`, rows of $H$<br>`elpa`, blocks of $H$ | BLAS<br>BLAS<br>|
| Dipoles and optical conductivity | rows of $H(\mathbf k)$, then excitons | BLAS |
| Wavefunctions | excitons | BLAS |

!!! tip "Choose the layout"

    | Orbitals (Wannier functions) | Laptop, 10 cores, 16 GB | Cluster node, 128 cores, 256 GB |
    |---|---|---|
    | ~10 | 10 ranks × 1 threads | 128 ranks × 1 threads |
    | ~100 | 10 ranks × 1 threads | 128 ranks × 1 threads |
    | ~1,000 | 2 ranks × 5 threads | 32 ranks × 4 threads |
    | ~10,000 | too large | 4 ranks × 32 threads or 2 ranks × 64 threads |

    Ranks are fastest but each one holds its own copy of the large arrays, while threads share one copy. So move towards fewer ranks and more threads as the system grows. Also, take a look at the memory estimate PyMEX prints at start-up to make more informed choices.

    For the diagonalisation, the size that matters is the BSE matrix, $n_c \times n_v \times N_k$ rows.

    | BSE matrix rows | Solver |
    |---|---|
    | up to ~10,000 | `lapack` (root only, so more threads per rank help) |
    | larger, lowest few thousand excitons | `lobpcg` |
    | larger, full spectrum | `elpa` |


## Where the time goes

Approximate scaling for each $\mathbf Q$, to help you plan a run.

| Stage | Scales as | Notes |
|---|---|---|
| Potentials | orbitals$^2 \times N_k$ | Once per run, reused on restart. |
| BSE Hamiltonian | $(n_c n_v N_k)^2$ × orbitals | PyMEX writes one $\mathbf Q$ at a time. |
| Diagonalisation | $(n_c n_v N_k)^3$ | Use `lobpcg` or `elpa` for large matrices. |
| Dipoles and spectrum | $N_k \times$ orbitals$^{2}$ $\times n_{c/v}$ | |

## Set the threads

Choose the threads per rank with one variable. PyMEX sets every library to the same number before numpy loads.

```bash
PYMEX_THREADS=32 mpirun -n 4 python run_pymex.py
```

If `PYMEX_THREADS` is not set, PyMEX uses `OMP_NUM_THREADS`, and otherwise 1.

At start-up PyMEX also

- lowers the threads if ranks × threads would exceed the cores on a node,
- gives each rank its own cores if the launcher did not bind them (on Linux).

!!! warning "Import PyMEX first"
    The thread settings only work if PyMEX is imported before numpy, scipy or h5py. Make `import mpi_env` (or `from bse import BSE`) the first line of your run script.

On a cluster, ask for $T$ cores per rank and bind each rank to its own cores. With SLURM, use this.

```bash
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=32
export PYMEX_THREADS=$SLURM_CPUS_PER_TASK
srun --cpu-bind=cores python run_pymex.py
```

With Open MPI across several nodes, use `mpirun --map-by ppr:4:node:pe=32 --bind-to core -x PYMEX_THREADS`.

## Check the layout

PyMEX prints the layout it uses at start-up.

```text
Parallel layout: 4 MPI rank(s) x 32 thread(s)
```

If it had to change something, it adds a note.

```text
Parallel layout: 6 MPI rank(s) x 1 thread(s)
  NOTE: 6 ranks x 10 threads > 10 cores on node: using 1 thread(s) per rank.
```
