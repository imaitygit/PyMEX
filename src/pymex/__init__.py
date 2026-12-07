"""PyMEX: Python package for Modelling Electronic eXcitations"""
from importlib.metadata import version, PackageNotFoundError

try:
  __version__ = version("PyMEX")      # set in pyproject.toml
except PackageNotFoundError:          # running from source without installing
  __version__ = "unknown"

# MPI and thread pools are set up first, before NumPy, SciPy, h5py or any
# Cython module loads (see pymex_parallel.setup)
from .mpi_env import comm, size, rank, root, MPI, P   
