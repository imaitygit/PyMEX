# Extensions and roadmap

PyMEX cannot do everything yet. This page lists what is missing and where
to add it. If you need one of these, open an issue or contact the authors.

## Planned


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
