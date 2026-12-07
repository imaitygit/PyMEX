# Installation

## On a laptop (macOS)

**1. Install MPI and OpenMP**

```bash
brew install open-mpi libomp
```

**2. Get PyMEX (Choose the version)**

```bash
git clone --branch develop https://github.com/imaitygit/PyMEX.git
cd PyMEX
```

!!! note "Development version"
    PyMEX v1.0 is in testing on the `develop` branch. The default branch
    (`main`) still holds the legacy version. 

**3. Install**

```bash
python3 -m venv venv_pymex
source venv_pymex/bin/activate
pip install ".[plot]"
```

**4. Check**

```bash
mpirun -n 2 python -c "import pymex; print('rank', pymex.rank, 'of', pymex.size)"
```

You should see one line per rank.

## On a cluster (e.g., ARCHER2)

**1. Load the modules**

```bash
module load PrgEnv-gnu cray-python
```

**2. Get PyMEX**, in `/work` so the compute nodes can read it

```bash
cd /work/<project>/<project>/<user>
git clone --branch v1.0.0 https://github.com/imaitygit/PyMEX.git
cd PyMEX
```

**3. Install**

```bash
python -m venv --system-site-packages venv_pymex
source venv_pymex/bin/activate
pip install cython
CC=cc pip install --no-build-isolation .
```

**4. Check**, in a job script

```bash
srun -n 2 python -c "import pymex; print('rank', pymex.rank, 'of', pymex.size)"
```

??? info "General information"
    - `v1.0.0` is the release. See the [Changelog](../about/changelog.md) for others.
    To update, run `git fetch --tags`, `git checkout v1.1.0` and repeat step 3.
    - Import PyMEX at the top of your scripts, before `numpy`.
    - On macOS without `libomp`, PyMEX still installs, with a warning, and the
    kernels run on one thread.
    - On other clusters, load the site's MPI and Python, then run
    `MPICC=mpicc pip install --no-binary=mpi4py mpi4py` before step 3.
    - For diagonalisation across nodes, install the site's ELPA and its Python
    bindings `pyelpa`, then set `diagonalize: library: elpa`.
    - Developers can install with `pip install -e ".[test,plot]"`. You never need
    to run `setup.py` yourself; after changing `cyfunc.pyx`, run
    `pip install -e .` again.
