"""
How PyMEX uses MPI ranks and threads. setup() runs once, on `import pymex`
(mpi_env.py), before NumPy, SciPy, h5py or any Cython module loads: thread pools
read their size and CPU affinity when they load.

    mpirun -n 8 python run.py                    # 1 thread per rank (default)
    PYMEX_THREADS=4 mpirun -n 8 python run.py    # 4 threads per rank

Rules
  * ranks per node x threads <= cores on the node (threads reduced, with a note)
  * each rank on its own cores (launcher binding kept, else pinned; macOS cannot pin)
  * one thread pool at a time: P.kernel() gives OpenMP the threads and BLAS 1,
    P.blas() gives BLAS the threads. Enter them outside loops (~1 ms each time).
pyelpa, if installed, is imported before mpi4py, which it requires.
Input errors (bad thread count, missing threadpoolctl) stop the run; anything the
machine cannot fully give is reduced and noted, printed by P.report().
"""
import os
import sys
import socket
from contextlib import contextmanager

_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


class Parallel:
  def __init__(self, comm, node_comm, threads, cores, notes):
    self.comm = comm
    self.rank = comm.Get_rank()
    self.size = comm.Get_size()
    self.node_comm = node_comm
    self.local_rank = node_comm.Get_rank()
    self.local_size = node_comm.Get_size()
    self.threads = threads          # passed to Cython kernels as num_threads
    self.cores = cores              # CPU ids this rank may use
    self.notes = notes

  # -- thread-pool control -----------------------------------------------------------
  def _limits(self, n):
    from threadpoolctl import threadpool_limits      # checked in setup()
    return threadpool_limits(limits=n, user_api="blas")

  @contextmanager
  def kernel(self):
    """Cython prange kernels: OpenMP gets self.threads, BLAS gets 1."""
    lim = self._limits(1)
    try:
      yield self.threads
    finally:
      if lim is not None:
        lim.restore_original_limits()

  @contextmanager
  def blas(self):
    """NumPy / BLAS phases: BLAS gets self.threads."""
    lim = self._limits(self.threads)
    try:
      yield self.threads
    finally:
      if lim is not None:
        lim.restore_original_limits()

  def report(self, out=print):
    """Root prints ranks, hosts, threads and cores of every rank, then the notes."""
    rows = self.comm.gather((self.rank, socket.gethostname(), self.local_rank,
                             self.threads, _fmt(self.cores)), root=0)
    if self.rank == 0:
      out(f"Parallel layout: {self.size} MPI rank(s) x {self.threads} thread(s)")
      for r, host, lr, t, c in rows:
        out(f"  rank {r:4d}  {host}  local {lr:3d}  threads {t:3d}  cores {c}")
      for n in self.notes:
        out(f"  NOTE: {n}")


def setup(threads=None, pin=True, thread_level="funneled"):
  """
  threads      : threads per rank. None -> PYMEX_THREADS, then OMP_NUM_THREADS, then 1.
  pin          : if the launcher did not bind ranks, give each rank its own cores (Linux).
  thread_level : MPI thread support; only the main thread calls MPI, so "funneled".
  """
  notes = []
  late = [m for m in ("numpy", "scipy", "h5py") if m in sys.modules]
  if late:
    notes.append(f"{', '.join(late)} imported before pymex: thread pools may already "
                 "exist; import pymex first in the main script.")

  # pyelpa (optional) refuses to load once mpi4py is imported, so it is imported
  # here, first. It loads NumPy, so the thread variables are set before it to the
  # requested count; if setup() lowers the count below, P.blas() and P.kernel()
  # apply the lower value at run time.
  req = threads if threads is not None else os.environ.get(
          "PYMEX_THREADS", os.environ.get("OMP_NUM_THREADS", "1")).split(",")[0]
  if str(req).strip().isdigit() and int(req) >= 1:
    for var in _THREAD_ENV:
      os.environ[var] = str(int(req))
  try:
    import pyelpa  # noqa: F401
  except Exception as e:                              # not installed, or failed to load
    if not isinstance(e, ImportError) or "pyelpa" not in str(e):
      notes.append(f"pyelpa could not be loaded ({type(e).__name__}: {e}); "
                   "diagonalize: library: elpa will not be available.")

  import mpi4py
  mpi4py.rc.thread_level = thread_level
  from mpi4py import MPI
  comm = MPI.COMM_WORLD
  node = comm.Split_type(MPI.COMM_TYPE_SHARED)        # ranks on this node
  lr, ln = node.Get_rank(), node.Get_size()

  # -- input errors stop the run ----------------------------------------------------
  src = "threads"
  if threads is None:
    src = "PYMEX_THREADS" if "PYMEX_THREADS" in os.environ else "OMP_NUM_THREADS"
    threads = os.environ.get(src, "1").split(",")[0]   # OMP_NUM_THREADS may be "4,2"
  raw = str(threads).strip()
  threads = int(raw) if raw.isdigit() else 0
  if threads < 1:
    _abort(comm, f"{src} must be a positive integer, got '{raw}'.")
  try:
    import threadpoolctl  # noqa: F401
  except ImportError:
    _abort(comm, "threadpoolctl is not installed: pip install threadpoolctl")

  # -- cores: keep launcher binding, otherwise pin disjoint blocks ---------------------
  can_pin = hasattr(os, "sched_getaffinity")         # Linux only (not macOS)
  if can_pin:
    mine = sorted(os.sched_getaffinity(0))
  else:
    mine = list(range(os.cpu_count() or 1))
  allsets = node.allgather(mine)
  disjoint = len(set().union(*map(set, allsets))) == sum(map(len, allsets))
  identical = all(s == allsets[0] for s in allsets)
  own = disjoint                                      # rank has cores of its own

  if ln > 1 and identical and not disjoint:          # unbound: all ranks see all cores
    pool = allsets[0]
    per = max(1, len(pool) // ln)
    if threads > per:
      notes.append(f"{ln} ranks x {threads} threads > {len(pool)} cores on node: "
                   f"using {per} thread(s) per rank.")
      threads = per
    if ln > len(pool):
      notes.append(f"{ln} ranks on a node with {len(pool)} cores: ranks share cores.")
    elif pin and can_pin:
      mine = pool[lr * per: lr * per + threads]
      os.sched_setaffinity(0, mine)
      own = True
      notes.append("launcher did not bind ranks; pinned each rank to its own cores.")
    elif not can_pin:
      mine = pool[lr * per: lr * per + threads]     # nominal share, not enforced
      notes.append("no CPU-affinity API on this OS (macOS): threads limited so that "
                   "ranks x threads <= cores, but ranks are not pinned.")
  else:                                               # bound by launcher (or one rank)
    if threads > len(mine):
      notes.append(f"{threads} threads requested but rank has {len(mine)} core(s): "
                   f"using {len(mine)}.")
      threads = len(mine)
    if not disjoint:
      notes.append("ranks on a node share cores (overlapping binding): check "
                   "--bind-to / --cpu-bind and cpus-per-task.")

  # -- one size for every thread pool, set before the libraries load -----------------
  for var in _THREAD_ENV:
    os.environ[var] = str(threads)
  if own:                                             # bind OpenMP threads only to own cores;
    os.environ.setdefault("OMP_PROC_BIND", "close")  # with shared cores, binding would put
    os.environ.setdefault("OMP_PLACES", "cores")     # every rank on the same first cores

  notes = list(dict.fromkeys(n for ns in comm.allgather(notes) for n in ns))
  return Parallel(comm, node, threads, mine, notes)


def _abort(comm, msg):
  """Rank 0 prints msg, then every rank stops (abort_f cannot be imported this early)."""
  if comm.Get_rank() == 0:
    print(f"ERROR: {msg}", flush=True)
  comm.Abort(1)


def _fmt(cores):
  """CPU ids as ranges, e.g. [0, 1, 2, 5] -> '0-2,5'."""
  cores = sorted(cores)
  if not cores:
    return "-"
  out, a = [], cores[0]
  for x, y in zip(cores, cores[1:] + [None]):
    if y != x + 1:
      out.append(f"{a}" if a == x else f"{a}-{x}")
      a = y
  return ",".join(out)
