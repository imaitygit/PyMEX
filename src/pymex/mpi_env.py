"""
Parallel environment, set up once on import: thread counts first, then MPI.
Everything in PyMEX takes comm, size, rank, root and P from here.
"""
from . import pymex_parallel

P = pymex_parallel.setup()          # threads: PYMEX_THREADS, else OMP_NUM_THREADS, else 1

from mpi4py import MPI             
comm = P.comm
size = P.size
rank = P.rank
root = 0                            # rank that reads input, writes files and prints