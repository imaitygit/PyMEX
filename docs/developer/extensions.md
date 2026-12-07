# Extensions and roadmap

PyMEX cannot do everything yet. This page lists what is missing and where
to add it. If you need one of these, open an issue or contact the authors.

## Planned

| Feature | Where it goes | Notes |
|---|---|---|
| `spin: spinorbit` (spinor BSE) | `bse.py`, `read_yaml.check_spin` | One block with spinor bands and \(\eta = 1\). The kernel already takes `eta_x`. |
| Wavefunctions at finite \(\mathbf Q\) | `get_exciton_wfn` | Needs the bands at \(\mathbf k + \mathbf Q\). |
| Exchange in reciprocal space | `potential.py` | For bulk systems, where the real-space sum converges slowly. |
| Cache \(W(\mathbf k-\mathbf k')\) | `H_optfull_thread` | Each \(\mathbf k - \mathbf k'\) repeats across rows. |
| Package and API docs | `pyproject.toml`, `mkdocstrings` | `pip install pymex` and docs built from docstrings. |

## Add a new potential

1. Write the function in `potential.py`. It returns an array of shape
   `(nR, sites, sites)` in eV, negative for attraction.
2. Add its name to the allowed values in `read_yaml.py`.
3. Add a row to [Electron-hole interaction](../user_guide/input/eh_interaction.md)
   and the formula to [Electron-hole potentials](../user_guide/methodology/potentials.md).

## Add a new tight-binding engine

The easiest route is to convert your model to Wannier90-format files, as
`custom_tb` does with `preprocess_custom.py`. Then the rest of PyMEX works
unchanged.
