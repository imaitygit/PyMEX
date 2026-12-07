# PyMEX is installed with pip install -e . (no path setup needed).
# Import it first so MPI and the thread pools are set up before NumPy loads.
import pymex  # noqa: F401
