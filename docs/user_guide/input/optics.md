# Optics

## Optical conductivity
The `absorption` block sets the energy grid of the spectrum. Read theory here, [Optical conductivity](../methodology/optical_conductivity.md).

```yaml
absorption:
  photon_energy:
    min: -0.5
    max: 6.0
    step: 0.005
    sigma: 0.025
```

| Keyword | Values | Default | What it does |
|---|---|---|---|
| `photon_energy: min` | eV | required | Start of the grid, relative to the lowest exciton. |
| `photon_energy: max` | eV | required | End of the grid, relative to the lowest exciton. PyMEX uses every exciton up to this energy. |
| `photon_energy: step` | eV, > 0 | required | Grid spacing. |
| `photon_energy: sigma` | eV, > 0 | required | Width of the Gaussian broadening. |

