"""
Eigensolvers for Hermitian matrices. Pure linear algebra: no files,
spins or Q points (bse.py reads H and writes the results).

  dense_eigh          one rank, LAPACK; all or the lowest num_eigs eigenpairs
  lobpcg_distributed  H split by rows over MPI ranks; lowest num_eigs eigenpairs

For lobpcg_distributed, root runs SciPy's LOBPCG and every product Y = H X is
shared out: root broadcasts X, each rank multiplies its rows (BLAS, so threads
help), and root gathers Y. Needs only numpy, scipy and mpi4py.
"""
import warnings
import numpy as np
from mpi4py import MPI
import scipy.linalg
from scipy.sparse.linalg import LinearOperator, lobpcg
from .mpi_env import comm, rank, size, root
from .generic_func import abort_f


# ---------------------------------------------------------------------------
# One rank: LAPACK
# ---------------------------------------------------------------------------
def dense_eigh(H, num_eigs=None):
  """
  All eigenpairs (num_eigs None or >= n, numpy) or the lowest num_eigs (scipy).
  Returns (eigval, eigvec, solver_name).
  """
  n = H.shape[0]
  if num_eigs is None or num_eigs >= n:
    eigval, eigvec = np.linalg.eigh(H)
    return eigval, eigvec, "numpy.linalg.eigh (full spectrum)"
  eigval, eigvec = scipy.linalg.eigh(H, subset_by_index=[0, num_eigs - 1])
  return eigval, eigvec, f"scipy.linalg.eigh (lowest {num_eigs} eigenpairs)"


# ---------------------------------------------------------------------------
# Many ranks: H split by rows, LOBPCG on root
# ---------------------------------------------------------------------------
def dist_matmat(H_loc, X, counts, displs):
  """
  Y = H X with H split by rows over ranks. Call on every rank at the same
  time. X (n, k) is needed on root only; Y is returned on root only.
  """
  n = int(counts.sum())
  k = comm.bcast(X.shape[1] if rank == root else None, root=root)
  X = np.ascontiguousarray(X, dtype=np.complex128) if rank == root \
      else np.empty((n, k), dtype=np.complex128)
  comm.Bcast(X, root=root)
  Y_loc = np.ascontiguousarray(H_loc @ X)
  Y = np.empty((n, k), dtype=np.complex128) if rank == root else None
  comm.Gatherv(Y_loc, [Y, counts * k, displs * k, MPI.C_DOUBLE_COMPLEX], root=root)
  return Y


def lobpcg_distributed(H_loc, r0, r1, num_eigs, tol=1e-6, maxiter=500, seed=0):
  """
  Lowest num_eigs eigenpairs of a Hermitian matrix split by rows.
    H_loc  : rows r0:r1 of H on this rank, shape (r1 - r0, n)
  Returns (eigval, eigvec, max_residual) on root, (None, None, None) elsewhere.
  """
  counts = np.array(comm.allgather(r1 - r0))
  displs = np.concatenate(([0], np.cumsum(counts)[:-1]))
  n = int(counts.sum())
  k = min(num_eigs, n)

  # Diagonal of H on root: starting guess and preconditioner
  d_loc = np.ascontiguousarray(np.real(H_loc[np.arange(r1 - r0), np.arange(r0, r1)]))
  d = np.empty(n) if rank == root else None
  comm.Gatherv(d_loc, [d, counts, displs, MPI.DOUBLE], root=root)

  # Other ranks: do one share of the product each time root asks, until told to stop
  if rank != root:
    while comm.bcast(None, root=root):
      dist_matmat(H_loc, None, counts, displs)
    return None, None, None

  def matmat(X):
    comm.bcast(True, root=root)                   # tell the other ranks: one more product
    return dist_matmat(H_loc, X, counts, displs)

  H = LinearOperator((n, n), dtype=np.complex128, matmat=matmat,
                     matvec=lambda x: matmat(x.reshape(-1, 1)).ravel())

  # Preconditioner: inverse of the (shifted) diagonal, i.e. the pair energies
  shift = d - d.min() + 1.0
  M = LinearOperator((n, n), dtype=np.complex128,
                     matmat=lambda R: R / shift[:, None],
                     matvec=lambda r: r / shift)

  # Starting guess: one unit vector on each of the k lowest diagonal entries
  rng = np.random.default_rng(seed)
  X0 = 1e-3 * (rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k)))
  X0[np.argsort(d)[:k], np.arange(k)] += 1.0

  try:
    with warnings.catch_warnings():
      warnings.simplefilter("ignore")             # convergence is checked below
      eigval, eigvec = lobpcg(H, X0, M=M, largest=False, tol=tol, maxiter=maxiter)
    order = np.argsort(eigval)
    eigval, eigvec = eigval[order], eigvec[:, order]
    residual = np.linalg.norm(matmat(eigvec) - eigvec * eigval, axis=0).max()
  except Exception as e:
    abort_f(f"ERROR: LOBPCG failed: {e}. Aborting...")

  comm.bcast(False, root=root)                    # release the other ranks
  return eigval, eigvec, residual
