# Input parameters

PyMEX reads one YAML file, usually called `pymex_tb.yaml`. The file has a
few top-level keywords and one block for each stage of the calculation.

```yaml
excitation: exciton      # General
restart: from_scratch
material: 2D
spin: unpolarized

bse:                     # Electronic structure and exciton momenta
  ...
eh_interaction:          # Electron-hole interaction
  ...
diagonalize:             # Excitons
  ...
absorption:              # Optics
  ...
system: cpu              # Files and system
io:
  ...
```

| Page | Keywords |
|---|---|
| [General](general.md) | `excitation`, `restart`, `material`, `spin` |
| [Electronic structure](electronic_structure.md) | `bse: method`, `bse: tb`, `bse: wannier_io`, `bse: custom_tb_io` |
| [Electron-hole potentials](eh_interaction.md) | `eh_interaction` |
| [Excitons](electronic_excitation.md) | `bse: qpoints`, `diagonalize` |
| [Optics](optics.md) | `absorption` |

## How to read the tables

- **Required** means PyMEX stops if the keyword is missing.
- Otherwise the table gives the default.
- Keywords are case-insensitive. File names keep their case.
- `[a|b|c]` in a comment lists the allowed values.

!!! tip
    Start from a file in [Sample inputs](../../tutorials/sample_inputs.md)
    rather than from an empty file.

!!! warning "Draft"
    These tables follow the current development code. Check them against
    `read_yaml.py` before each release.
