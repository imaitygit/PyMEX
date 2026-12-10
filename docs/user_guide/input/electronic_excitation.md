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
| `library` | `lapack`, `elpa`, `lobpcg` | `lapack` | `lapack` uses one rank. `elpa` and `lobpcg` share the matrix across ranks. |
| `num_eigs` | integer | all | Keeps the lowest `num_eigs` excitons. |
| `tol` | number | `1e-6` | `lobpcg` convergence threshold. |
| `maxiter` | integer | `500` | `lobpcg` maximum iterations. |

Use `lapack` for matrices that fit on one node, `elpa` for larger ones, and
`lobpcg` when ELPA is not available and only a small fraction of the
excitons is needed (see [Installation](../../getting_started/installation.md)).
