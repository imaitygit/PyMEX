"""
Builds the Cython kernels (pymex.cyfunc). Everything else is in pyproject.toml.
OpenMP is used when the compiler supports it; otherwise the kernels are built
for one thread and a warning is printed (e.g. macOS without libomp).
"""
import os
import sys
import tempfile

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def openmp_candidates():
    """(compile flags, link flags) to try, best first."""
    cands = []
    if sys.platform == "darwin":                       # Apple clang needs libomp
        for prefix in (os.environ.get("LIBOMP_PREFIX"),
                       "/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
            if prefix and os.path.isdir(prefix):
                cands.append((["-Xpreprocessor", "-fopenmp", f"-I{prefix}/include"],
                              [f"-L{prefix}/lib", "-lomp", f"-Wl,-rpath,{prefix}/lib"]))
    cands.append((["-fopenmp"], ["-fopenmp"]))         # GCC, Intel, Cray, LLVM clang
    return cands


class BuildExt(build_ext):
    def build_extensions(self):
        cflags, lflags = self.find_openmp()
        for ext in self.extensions:
            ext.extra_compile_args += cflags
            ext.extra_link_args += lflags
        super().build_extensions()

    def find_openmp(self):
        for cflags, lflags in openmp_candidates():
            if self.compiles(cflags, lflags):
                print(f"PyMEX: building with OpenMP ({' '.join(cflags)})")
                return cflags, lflags
        print("PyMEX WARNING: no OpenMP found, the Cython kernels will run on one thread. "
              "On macOS: brew install libomp, then reinstall.")
        return [], []

    def compiles(self, cflags, lflags):
        """True if a small OpenMP program compiles and links with these flags."""
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "omp_test.c")
            with open(src, "w") as f:
                f.write("#include <omp.h>\nint main(void){return omp_get_max_threads() < 1;}\n")
            try:
                obj = self.compiler.compile([src], output_dir=d, extra_postargs=cflags)
                self.compiler.link_executable(obj, os.path.join(d, "omp_test"),
                                              extra_postargs=lflags)
                return True
            except Exception:
                return False


ext = Extension("pymex.cyfunc", ["src/pymex/cyfunc.pyx"],
                include_dirs=[numpy.get_include(), "src/pymex"],
                extra_compile_args=["-O3"])

setup(ext_modules=cythonize([ext], compiler_directives={"language_level": 3}),
      cmdclass={"build_ext": BuildExt})
