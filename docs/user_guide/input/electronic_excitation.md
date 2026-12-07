# Excitons

These keywords choose the exciton momenta and how PyMEX diagonalises the BSE.

Theory: [Excitons](../methodology/electronic_excitation.md).

## `bse: qpoints`: exciton momenta

```yaml
bse:
  qpoints:
    hspoints:
      - [0.0, 0.0, 0.0]          # Gamma
      - [0.5, 0.0, 0.0]          # M
    num_points: 10
```

| Keyword | Values | Default | What it does |
|---|---|---|---|
| `qpoints: hspoints` | list of `[q1, q2, q3]` | required | Corners of the \(\mathbf Q\) path, in crystal coordinates. |
| `qpoints: num_points` | integer | required | Number of points on each segment between corners. |

For optics only, give \(\Gamma\) alone:

```yaml
    hspoints: [[0.0, 0.0, 0.0]]
    num_points: 1
```

The path must contain \(\Gamma\) if you want spectra or wavefunctions.

## `diagonalize`

```yaml
diagonalize:
  library: lapack
```

| Keyword | Values | Default | What it does |
|---|---|---|---|
| `library` | `lapack`, `elpa` | `lapack` | `lapack` diagonalises on one rank. `elpa` shares the matrix across all ranks. |
| `num_eigs` | integer | all | Keeps only the lowest `num_eigs` excitons. |

Use `elpa` when the matrix does not fit in the memory of one rank. It needs
ELPA and `pyelpa` (see [Installation](../../getting_started/installation.md)).
