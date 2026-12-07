# General

These keywords sit at the top level of the input file.

```yaml
excitation: exciton
restart: from_scratch
material: 2D
spin: unpolarized
```

| Keyword | Values | Default | What it does |
|---|---|---|---|
| `excitation` | `exciton` | required | Sets the type of calculation. PyMEX also uses it in default file names. |
| `restart` | `from_scratch`, `auto` or any other value | required | `from_scratch` recomputes the electronic structure and the electron-hole potentials. Any other value reuses the files already on disk. |
| `material` | `0D`, `1D`, `2D`, `3D` | required | Sets the periodic directions. PyMEX uses it for distances and potentials. |
| `spin` | `unpolarized`, `polarized`, `spinorbit` | required | Sets the spin treatment. See [Spin](../methodology/electronic_excitation.md#spin). |

