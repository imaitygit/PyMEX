"""
preprocess_custom.py
Custom tight-binding model -> the Wannier90-format files PyMEX reads.

Input
  hr_file       : H(R) in Wannier90 _hr.dat format (any source)
  geometry_file : YAML with the lattice, the atoms and, for every orbital
                  (in hr_file order), the atom it sits on:
                    lattice:   [[a1], [a2], [a3]]          # Angstrom
                    atoms:     [[symbol, x, y, z], ...]    # Cartesian, Angstrom
                    orbitals:  [[atom_index, label], ...]  # 0-based atom index
                  Optional per orbital: [atom_index, label, x, y, z] to give
                  the centre explicitly (default: the atom's position).
Orthonormal, localised orbitals are assumed (no overlap matrix).

Output (next to hr_file; seed = hr_file without "_hr.dat"):
  <seed>.win        num_wann, mp_grid, unit_cell_cart, atoms_cart
  <seed>.wout       orbital centres (Initial and Final State, identical)
  <seed>_wsvec.dat  one image per (R, m, n) with T = 0 (plain lattice sum)
hr_file itself is not changed.

Usage
  python preprocess_custom.py hBN_hr.dat hBN_geom.yaml --kgrid 6 6 1
"""
import os
import argparse
import numpy as np
import yaml


def read_hr(hr_file):
  """num_wann, R (nR, 3), ndegen (nR,), H (nR, nW, nW) as written (not divided by ndegen)."""
  with open(hr_file) as f:
    lines = f.read().splitlines()
  nW, nR = int(lines[1].split()[0]), int(lines[2].split()[0])
  n_deg_lines = (nR + 14) // 15
  ndegen = np.array([int(x) for l in lines[3:3 + n_deg_lines] for x in l.split()])
  if len(ndegen) != nR:
    raise SystemExit(f"ERROR: {hr_file}: {len(ndegen)} ndegen values, expected {nR}.")
  data = np.array([l.split() for l in lines[3 + n_deg_lines:3 + n_deg_lines + nR * nW * nW]],
                  dtype=float)
  if data.shape != (nR * nW * nW, 7):
    raise SystemExit(f"ERROR: {hr_file}: expected {nR * nW * nW} rows of 7 columns.")
  data = data.reshape(nR, nW, nW, 7)                 # [R, n (column), m (row, fastest), :]
  R = data[:, 0, 0, :3].astype(int)
  H = (data[..., 5] + 1j * data[..., 6]).transpose(0, 2, 1)   # -> [R, m, n]
  return nW, R, ndegen, H


def read_geometry(geometry_file, nW):
  with open(geometry_file) as f:
    g = {k.lower(): v for k, v in yaml.safe_load(f).items()}
  A = np.array(g["lattice"], dtype=float)
  if A.shape != (3, 3) or abs(np.linalg.det(A)) < 1e-8:
    raise SystemExit("ERROR: 'lattice' must be a non-singular 3 x 3 list (Angstrom).")
  atoms = [(str(a[0]), np.array(a[1:4], dtype=float)) for a in g["atoms"]]
  orbitals = g["orbitals"]
  if len(orbitals) != nW:
    raise SystemExit(f"ERROR: {len(orbitals)} orbitals in the geometry file, "
                     f"but num_wann = {nW} in the hr file.")
  centres = np.zeros((nW, 3))
  for i, orb in enumerate(orbitals):
    ia = int(orb[0])
    if not 0 <= ia < len(atoms):
      raise SystemExit(f"ERROR: orbital {i} refers to atom {ia}, but there are {len(atoms)} atoms.")
    centres[i] = np.array(orb[2:5], dtype=float) if len(orb) >= 5 else atoms[ia][1]
  return A, atoms, centres


def check_hermitian(R, ndegen, H, tol=1e-6):
  """H(-R)/ndegen(-R) must equal [H(R)/ndegen(R)]^dagger."""
  index = {tuple(r): i for i, r in enumerate(R)}
  Hn = H / ndegen[:, None, None]
  for i, r in enumerate(R):
    j = index.get(tuple(-r))
    if j is None:
      raise SystemExit(f"ERROR: R = {tuple(int(x) for x in r)} is in the hr file but -R is not.")
    err = np.abs(Hn[j] - Hn[i].conj().T).max()
    if err > tol:
      raise SystemExit(f"ERROR: H(-R) != H(R)^dagger for R = {tuple(int(x) for x in r)} (max diff {err:.2e} eV).")


def preprocess(hr_file, geometry_file, kgrid=(6, 6, 1)):
  """Write <seed>.win, <seed>.wout, <seed>_wsvec.dat; return the four file names."""
  nW, R, ndegen, H = read_hr(hr_file)
  A, atoms, centres = read_geometry(geometry_file, nW)
  check_hermitian(R, ndegen, H)

  seed = hr_file[:-len("_hr.dat")] if hr_file.endswith("_hr.dat") else os.path.splitext(hr_file)[0]
  win_file, wout_file, wsvec_file = f"{seed}.win", f"{seed}.wout", f"{seed}_wsvec.dat"

  with open(win_file, "w") as f:
    f.write(f"num_wann = {nW}\n")
    f.write(f"mp_grid = {kgrid[0]} {kgrid[1]} {kgrid[2]}\n\n")
    f.write("begin unit_cell_cart\nAng\n")
    for a in A:
      f.write(f"  {a[0]:14.8f} {a[1]:14.8f} {a[2]:14.8f}\n")
    f.write("end unit_cell_cart\n\nbegin atoms_cart\nAng\n")
    for sym, p in atoms:
      f.write(f"  {sym:3s} {p[0]:14.8f} {p[1]:14.8f} {p[2]:14.8f}\n")
    f.write("end atoms_cart\n")

  with open(wout_file, "w") as f:
    f.write(" |  Length Unit                               :  Ang          |\n")
    f.write(f" |  Number of Wannier Functions               : {nW:5d}          |\n")
    for block in ("Initial State", "Final State"):
      f.write(f" {block}\n")
      for i, p in enumerate(centres):
        f.write(f"  WF centre and spread {i + 1:5d}  ( {p[0]:10.6f}, {p[1]:10.6f}, "
                f"{p[2]:10.6f} )     1.00000000\n")

  with open(wsvec_file, "w") as f:
    f.write("## written by preprocess_custom.py with use_ws_distance=.true. (all T = 0)\n")
    for r in R:
      for m in range(nW):
        for n in range(nW):
          f.write(f"{r[0]:5d}{r[1]:5d}{r[2]:5d}{m + 1:5d}{n + 1:5d}\n{1:5d}\n{0:5d}{0:5d}{0:5d}\n")

  print(f"{hr_file}: num_wann = {nW}, nR = {len(R)}, Hermitian OK")
  print(f"Wrote {win_file}, {wout_file}, {wsvec_file}")
  return {"hr_file": hr_file, "win_file": win_file, "wout_file": wout_file,
          "wsvec_file": wsvec_file}


if __name__ == "__main__":
  p = argparse.ArgumentParser(description="Custom TB model -> Wannier90-format files for PyMEX.")
  p.add_argument("hr_file")
  p.add_argument("geometry_file")
  p.add_argument("--kgrid", type=int, nargs=3, default=[6, 6, 1])
  a = p.parse_args()
  preprocess(a.hr_file, a.geometry_file, tuple(a.kgrid))
