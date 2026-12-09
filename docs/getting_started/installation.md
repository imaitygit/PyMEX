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


??? info "ELPA installation"

    ELPA diagonalises large BSE matrices across MPI ranks. On a laptop,
    `library: lapack` is usually enough.

    **1. On macOS**

    *1a. Install the tools*

    ```bash
    brew install gcc gcc@15 open-mpi scalapack openblas autoconf automake libtool make
    pip install cython pytest
    ```

    *1b. Get ELPA*

    ```bash
    git clone --branch new_release_2026.02.002 --depth 1 https://github.com/marekandreas/elpa.git elpa-2026.02.002
    cd elpa-2026.02.002 && ./autogen.sh && mkdir build && cd build
    ```

    *1c. Build and install*

    ```bash
    export OMPI_FC=gfortran-15
    ../configure --prefix=$HOME/soft/elpa-2026.02.002 \
      CC=mpicc CXX=mpicxx FC=mpifort CPP="gcc-15 -E" CFLAGS="-O3" FCFLAGS="-O3" \
      SCALAPACK_LDFLAGS="-L$(brew --prefix scalapack)/lib -lscalapack -L$(brew --prefix openblas)/lib -lopenblas" \
      PYTHON_INCLUDE="-I$(python -c 'import sysconfig; print(sysconfig.get_paths()["include"])')" \
      NUMPY_INCLUDE="-I$(python -c 'import numpy; print(numpy.get_include())')" \
      --disable-sse-kernels --disable-sse-assembly-kernels \
      --disable-avx-kernels --disable-avx2-kernels --disable-avx512-kernels \
      --disable-affinity-checking --disable-mpi-module \
      --with-test-programs=no --disable-c-tests --enable-python
    gmake FORTRAN_CPP="cpp-15 -P -traditional -Wall -Werror"
    gmake FORTRAN_CPP="cpp-15 -P -traditional -Wall -Werror" install
    ```

    gfortran 16.2 hides ELPA's C interface (GCC bug PR126872), hence
    gfortran 15.

    **2. On HPC services**

    Load a compiler (GCC 15 or earlier), MPI and ScaLAPACK, then follow 1b
    and configure with

    ```bash
    ../configure --prefix=$HOME/soft/elpa-2026.02.002 \
      CC=mpicc CXX=mpicxx FC=mpifort CFLAGS="-O3" FCFLAGS="-O3" \
      SCALAPACK_LDFLAGS="-L/path/to/scalapack/lib -lscalapack" \
      PYTHON_INCLUDE="-I$(python -c 'import sysconfig; print(sysconfig.get_paths()["include"])')" \
      NUMPY_INCLUDE="-I$(python -c 'import numpy; print(numpy.get_include())')" \
      --with-test-programs=no --disable-c-tests --enable-python
    make -j 8 && make install
    ```

    On Cray systems (ARCHER2), use `CC=cc CXX=CC FC=ftn`.

    **3. Make `pyelpa` visible and check**

    ```bash
    echo "$HOME/soft/elpa-2026.02.002/lib/python3.13/site-packages" > \
      "$(python -c 'import site; print(site.getsitepackages()[0])')/elpa.pth"
    mpirun -n 2 python -c "from pyelpa import DistributedMatrix; print('pyelpa OK')"
    ```

    Replace `3.13` with your Python version. Then set `library: elpa` under
    `diagonalize:`.