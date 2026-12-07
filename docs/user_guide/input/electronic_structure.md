# Electronic structure

These keywords define the tight-binding model, the bands and the $k$-grid in the `bse` block. Read theory, here: [Electronic structure](../methodology/electronic_structure.md).

## `tb`: bands and k-grid

```yaml
bse:
  method: tb
  tb:
    engine: wannier90
    bands:
      vb_idx: [6, 7]
      cb_idx: [7, 8]
    kgrid: [6, 6, 1]
    cb_shift: 0.0
```

| Keyword | Values | Default | What it does |
|---|---|---|---|
| `method` | `tb` | required | Uses tight-binding model. |
| `tb: engine` | `wannier90`, `custom_tb` | required | Chooses where $H(\mathbf R)$ comes from. |
| `tb: bands: vb_idx` | `[start, end]` | required | Valence bands included in the BSE Hamiltonian. Python range() function. |
| `tb: bands: cb_idx` | `[start, end]` | required | Conduction bands in the BSE, as `vb_idx`. Python range() function. |
| `tb: kgrid` | `[n1, n2, n3]` | required | $k$-grid for the electronic bands and the BSE. |
| `tb: cb_shift` | number (eV) | `0.0` | Shifts all conduction bands up by this amount. "Scissor"-shift. |
| `tb: gamma_k_shift` | number (eV) | none | Shifts selected bands to fix $\Gamma\rightarrow K$ (Experimental) |
| `tb: electric_field_z` | number (eV/Å) | none | Adds a uniform field along \(z\) to \(H(\mathbf k)\). |

For `spin: polarized`, give one band window per spin,

```yaml
    bands:
      up: {vb_idx: [6, 7], cb_idx: [7, 8]}
      dn: {vb_idx: [6, 7], cb_idx: [7, 8]}
```

## `wannier_io`: Wannier90 files

Use this block with `engine: wannier90`.

```yaml
  wannier_io:
    hr_file: WS2_hr.dat
    wsvec_file: WS2_wsvec.dat
    win_file: WS2.win
    wout_file: WS2.wout
    wf_location: wf_centered
    using_mlwf: false
```

| Keyword | Values | Default | What it does |
|---|---|---|---|
| `hr_file` | file name | required | \(H(\mathbf R)\) (`*_hr.dat`). |
| `wsvec_file` | file name | required | Minimum-distance replicas (`*_wsvec.dat`). |
| `win_file` | file name | required | Lattice, atoms and `num_wann` (`*.win`). |
| `wout_file` | file name | required | Wannier-function centres (`*.wout`). |
| `wf_location` | `atom_centered`, `nearest_atom`, `wf_centered` | `atom_centered` | Groups orbitals into sites. See [Sites](../methodology/electronic_excitation.md#sites). |
| `using_mlwf` | boolean | `false` | `true` uses the final (maximally localised) centres. `false` uses the initial projections. |

Ask Wannier90 for these files with `write_hr = true` and `use_ws_distance = true`. 

For `spin: polarized`, run Wannier90 once per spin and list each set of
files under `up:` and `dn:`. Both runs need the same `num_wann`, lattice and
orbital positions.

```yaml
  wannier_io:
    wf_location: wf_centered
    using_mlwf: false
    up:
      hr_file: WS2_up_hr.dat
      wsvec_file: WS2_up_wsvec.dat
      win_file: WS2_up.win
      wout_file: WS2_up.wout
    dn:
      hr_file: WS2_dn_hr.dat
      ...
```

## `custom_tb_io`: your own model

Use this block with `engine: custom_tb`. You provide two files (see below).

```yaml
  custom_tb_io:
    hr_file: hBN_hr.dat
    geometry_file: hBN_geom.yaml
    wf_location: atom_centered
```

| Keyword | Values | Default | What it does |
|---|---|---|---|
| `hr_file` | file name | required | $H(\mathbf R)$ in Wannier90 `_hr.dat` format. For `polarized`, give one under `up:` and one under `dn:`. |
| `geometry_file` | file name | required | Lattice, atoms, and the atom each orbital sits on. |
| `wf_location` | as above | `atom_centered` | As above. |

The basis must be orthonormal and localised.

### The `*_hr.dat` file

```text
 comment line
           2               <- num_wann
           5               <- number of R vectors
    1    1    1    1    1  <- degeneracy of each R, 15 per line
   R1   R2   R3    m    n   Re(H_mn)   Im(H_mn)
```

Here, $\mathbf R$ is given in units of the lattice vectors. Within each
$\mathbf R$, the row index `m` runs fastest. Every $\mathbf R$ needs its
partner $-\mathbf R$, with $H(-\mathbf R) = H(\mathbf R)^\dagger$.


### The geometry file

```yaml
--8<-- "examples/hbn/CustomTB/hBN_geom.yaml"
```

`lattice` gives $\mathbf a_1, \mathbf a_2, \mathbf a_3$ as rows and `atoms` gives each symbol and Cartesian position (all in Å), while `orbitals` lists each orbital's atom index (from 0) and label in `hr_file` order, with an optional position such as `[0, pz, x, y, z]` to place it away from its atom.
