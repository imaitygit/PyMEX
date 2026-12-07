#-----------------------------|
#email: i.maity@imperial.ac.uk|
#Author: Indrajit Maity       |
#-----------------------------|

import numpy as np
import sys
from .generic_func import *
#from read_inp import *
from .constants import *
from functools import partial
from collections import namedtuple
from scipy.spatial import KDTree
print_f = partial(print, flush=True)

#MPI
from .mpi_env import comm, size, rank, root

#|=========================|
#| WANNIER902BSE conversion|
#|=========================|

class WAN2BSE(object):
  """
  Hamiltonian, Coefficients, Structure;
  Everything based on Wannier90 I/O; 
  """
  # data attributes
  def __init__(self, win_f, hr_f, wsvec_f, wf_f):
    """
    win_f: Wannier90 input file
    hr_f: Wannier90 hamiltonian
    wsvec_f: Wannier90 WS cell wrap (R, T vectors) 
    wf_f: Wannier90 output with the location of WF
    """
    self.win_f = win_f
    self.hr_f = hr_f
    self.wsvec_f = wsvec_f
    self.wf_f = wf_f
    self.check_consistency()


  def get_kgrid(self):
    """
    Returns the k-grid used in the simulations
    An equivalent R-grid in real-space is chosen throughout
    this version.
    """
    f = open(self.win_f, "r")
    lines = f.readlines()
    f.close()

    for i in range(len(lines)):
      # Drop comments ('!' or '#') and lowercase
      line = lines[i].split("!")[0].split("#")[0].casefold()
      if "mp_grid" in line:
        # Accept '=', ':' or spaces as separators
        values = line.replace("=", " ").replace(":", " ").split()[1:]
        try:
          kgrid = np.array([int(v) for v in values])
        except ValueError:
          abort_f(f"ERROR: mp_grid values must be integers in {self.win_f}: '{lines[i].strip()}'. Aborting...")
        if len(kgrid) != 3 or np.any(kgrid < 1):
          abort_f(f"ERROR: mp_grid needs 3 positive integers in {self.win_f}: '{lines[i].strip()}'. Aborting...")
        return kgrid
    # Reached end of file without finding mp_grid
    abort_f(f"ERROR: 'mp_grid' not found in {self.win_f}. Aborting...")


  def get_atom(self):
    """
    Reads the Wannier90 *.win file and extracts
    the positions of the atoms in angstroms.

    If lattice is provided, fractional coordinates
    (begin atoms_frac) are converted to Cartesian.
    """
    with open(self.win_f, "r") as f:
      lines = f.readlines()

    atoms = []

    i = 0
    while i < len(lines):
      # Drop comments ('!' or '#'), lowercase, collapse repeated spaces
      line_lower = " ".join(lines[i].split("!")[0].split("#")[0].casefold().split())

      # Atoms in Cartesian coordinates
      if line_lower == "begin atoms_cart":
        i += 1
        scale = 1.0
        # Optional units line: 'ang' (default) or 'bohr'
        if i < len(lines) and lines[i].split("!")[0].split("#")[0].strip().casefold() in ("ang", "bohr"):
          if lines[i].strip().casefold().startswith("bohr"):
            scale = Bohr_to_Ang
          i += 1
        while i < len(lines) and "end atoms_cart" not in " ".join(lines[i].casefold().split()):
          parts = lines[i].split("!")[0].split("#")[0].split()
          if parts:
            try:
              atom_name = parts[0]
              coords = [scale*float(parts[1]), scale*float(parts[2]), scale*float(parts[3])]
            except (IndexError, ValueError):
              abort_f(f"ERROR: bad line in atoms_cart of {self.win_f}: '{lines[i].strip()}'. Aborting...")
            atoms.append([atom_name] + coords)
          i += 1
        if i == len(lines):
          abort_f(f"ERROR: 'end atoms_cart' missing in {self.win_f}. Aborting...")

      # Atoms in fractional coordinates
      elif line_lower == "begin atoms_frac":
        lattice = self.get_lattice()
        i += 1
        while i < len(lines) and "end atoms_frac" not in " ".join(lines[i].casefold().split()):
          parts = lines[i].split("!")[0].split("#")[0].split()
          if parts:
            try:
              atom_name = parts[0]
              frac_coords = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
            except (IndexError, ValueError):
              abort_f(f"ERROR: bad line in atoms_frac of {self.win_f}: '{lines[i].strip()}'. Aborting...")
            cart_coords = frac_coords @ lattice
            atoms.append([atom_name] + list(cart_coords))
          i += 1
        if i == len(lines):
          abort_f(f"ERROR: 'end atoms_frac' missing in {self.win_f}. Aborting...")
      else:
        i += 1

    del lines
    if not atoms:
      abort_f(f"ERROR: no atoms found in {self.win_f} (need 'begin atoms_cart' or 'begin atoms_frac'). Aborting...")
    return np.array(atoms, dtype=object)


  def map_WF(
    self,
    using_mlwf: bool = False,
    mode: str = "atom_centered",
    cutoff: float = 0.6,
  ):
    """
    Map Wannier functions to spatial centers.

    Parameters
    ----------
    using_mlwf : bool
      Whether MLWF positions are used.
    mode : str
      'atom_centered' | 'nearest_atom' | 'wf_centered'
    cutoff : float
      Distance cutoff for atom_centered mode (Angstrom).
    """
    atoms = self.get_atom()              # (Nat, 4) [id, x, y, z]
    wf_pos = self.get_WF_loc(using_mlwf) # (Nwf, 3)

    if mode == "atom_centered":
      return self._map_atom_centered(atoms, wf_pos, cutoff)

    elif mode == "nearest_atom":
      return self._map_nearest_atom(atoms, wf_pos)

    elif mode == "wf_centered":
      return self._map_wf_centered(wf_pos)

    else:
      abort_f(f"ERROR: Unknown WF mapping mode '{mode}'. Must be one of: atom_centered, nearest_atom, wf_centered. Aborting...")


  def _map_wf_centered(self, wf_pos):
    """
    Map Wannier functions treating each WF as its own center.
    This is the safest option if unsure about correct mapping but can
    be prone to slight errors if the WF positions somehow breaks symmetries.
    Also, the supercell to solve BSE is generally much larger than the home unit cell,
    so, the Wannier functions to atom mapping do not go for image checking. 
    Wannier90 pretty much always gives ordered Wannier functions: so, it's
    extremely unlikely that d-like orbitals of Wannier functions get shuflled 
    (for example, Mo's d-orbital will be like [0, 1, 2, 3, 4] and unlikely [0, 40, 20, 10, 1])

    Output format per row:
      0 : sequential WF center index
      1 : WF start index
      2 : WF end index (exclusive)
      3 : x position
      4 : y position
      5 : z position
    """
    wf_pos = np.asarray(wf_pos, dtype=float)
    if wf_pos.ndim != 2 or wf_pos.shape[1] != 3:
      abort_f(f"ERROR: wf_pos must have shape (Nwf, 3), got {wf_pos.shape}. Aborting...")

    Nwf = wf_pos.shape[0]
    map_wf = np.empty((Nwf, 6), dtype=object)
    idx = np.arange(Nwf)
    map_wf[:, 0] = idx          # WF center index
    map_wf[:, 1] = idx          # WF start index
    map_wf[:, 2] = idx + 1      # WF end index (exclusive)
    map_wf[:, 3:] = wf_pos      # WF coordinates

    return map_wf


  def _map_atom_centered(self, atoms, wf_pos, cutoff):
    """
    Map Wannier functions to atoms (atom-centered WFs).

    Aborts if any WF is dropped, claimed by two atoms, or if an atom's
    WFs do not form one contiguous index block.

    Output format per row:
      0 : atom index
      1 : WF start index
      2 : WF end index (exclusive)
      3 : x position
      4 : y position
      5 : z position
    """
    num_wf = wf_pos.shape[0]
    owner = -np.ones(num_wf, dtype=int)   # atom that owns each WF, -1 = none
    map_wf = np.empty((atoms.shape[0], 6), dtype=object)
    atom_xyz = atoms[:, 1:].astype(float)  # numeric copy for fast distances

    for i in range(atoms.shape[0]):
      # Distances from atom i to all WFs at once
      dist = np.linalg.norm(wf_pos - atom_xyz[i], axis=1)
      tmp = np.where(dist < cutoff)[0]

      if len(tmp) == 0:
        abort_f(f"ERROR: No Wannier functions found near atom {i} within cutoff {cutoff}. Aborting...")

      # A WF within the cutoff of two atoms
      shared = tmp[owner[tmp] >= 0]
      if len(shared) > 0:
        abort_f(f"ERROR: WFs {shared.tolist()} are within {cutoff} Å of atom {i} and of "
                f"atom(s) {owner[shared].tolist()}; reduce cutoff. Aborting...")
      owner[tmp] = i

      # Gaps inside the block: these WFs would be swallowed by start/end
      if len(tmp) != tmp.max() - tmp.min() + 1:
        gaps = sorted(set(range(tmp.min(), tmp.max() + 1)) - set(tmp.tolist()))
        abort_f(f"ERROR: Atom {i}: WFs {gaps} lie inside its block {tmp.min()}..{tmp.max()} "
                f"but are not within {cutoff} Å of it; increase cutoff or use "
                f"mode='nearest_atom' or mode='wf_centered'. Aborting...")

      map_wf[i, 1] = tmp.min()
      map_wf[i, 2] = tmp.max() + 1
      map_wf[i, 3:] = atoms[i, 1:]

    # WFs that no atom picked up
    dropped = np.where(owner < 0)[0]
    if len(dropped) > 0:
      abort_f(f"ERROR: WFs {dropped.tolist()} are not within {cutoff} Å of any atom; "
              f"increase cutoff or use mode='nearest_atom' or mode='wf_centered'. Aborting...")

    # Order rows by WF start index
    sorted_ind = np.argsort(map_wf[:, 1])
    map_wf_r = map_wf[sorted_ind]
    map_wf_r[:, 0] = np.arange(atoms.shape[0])
    return map_wf_r


  def _map_nearest_atom(self, atoms, wf_pos):
    """
    Map Wannier functions to the nearest atom.

    Aborts if an atom's WFs do not form one contiguous index block.

    Output format per row:
      0 : atom center index
      1 : WF start index
      2 : WF end index (exclusive)
      3 : x position
      4 : y position
      5 : z position
    """
    atoms_xyz = atoms[:, 1:].astype(float)
    wf_pos = wf_pos.astype(float)

    map_wf = np.empty((atoms.shape[0], 6), dtype=object)

    # Nearest atom for every WF, computed once (KD-tree search)
    _, nearest = KDTree(atoms_xyz).query(wf_pos)

    for i in range(atoms.shape[0]):
      # WFs whose nearest atom is atom i
      tmp = np.where(nearest == i)[0]

      if len(tmp) == 0:
        abort_f(f"ERROR: No Wannier functions assigned to atom {i} as nearest atom. Aborting...")

      # Gaps inside the block: these WFs would be swallowed by start/end
      if len(tmp) != tmp.max() - tmp.min() + 1:
        gaps = sorted(set(range(tmp.min(), tmp.max() + 1)) - set(tmp.tolist()))
        abort_f(f"ERROR: Atom {i}: WFs {gaps} lie inside its block {tmp.min()}..{tmp.max()} "
                f"but are nearer to another atom; use mode='wf_centered'. Aborting...")

      map_wf[i, 1] = tmp.min()
      map_wf[i, 2] = tmp.max() + 1
      map_wf[i, 3:] = atoms_xyz[i]

    # Order rows by WF start index
    sorted_ind = np.argsort(map_wf[:, 1])
    map_wf_r = map_wf[sorted_ind]
    map_wf_r[:, 0] = np.arange(atoms.shape[0])
    return map_wf_r


  def get_WF_loc(self, using_mlwf: bool = False):
    """
    Extracts the location of the Wannier functions
    (in Angstroms)
    """
    f = open(self.wf_f, "r")
    lines = f.readlines()
    f.close()

    # Find the number of Wannier Functions and the length unit
    num_wf = None
    factor = 1.0
    for i in range(len(lines)):
      line_lower = lines[i].casefold()
      if "number of wannier functions" in line_lower:
        try:
          num_wf = int(lines[i].split()[6])
        except (IndexError, ValueError):
          abort_f(f"ERROR: cannot read number of Wannier functions in {self.wf_f}: '{lines[i].strip()}'. Aborting...")
      if "length unit" in line_lower and "bohr" in line_lower:
        factor = Bohr_to_Ang
    if num_wf is None:
      abort_f(f"ERROR: 'Number of Wannier Functions' not found in {self.wf_f}. Aborting...")

    # MLWF centres are in the 'Final State' block, projections in 'Initial State'
    block = "final state" if using_mlwf else "initial state"

    # The locations of WF in angstroms
    rloc = np.zeros((num_wf, 3), dtype=float)
    found = False
    for i in range(len(lines)):
      if block in lines[i].casefold():
        found = True
        if i + num_wf >= len(lines):
          abort_f(f"ERROR: '{block}' block in {self.wf_f} is truncated (expected {num_wf} WFs). Aborting...")
        for j in range(i+1, i+1+num_wf):
          if "wf centre and spread" not in lines[j].casefold():
            abort_f(f"ERROR: '{block}' block in {self.wf_f} has {j-i-1} WFs, expected {num_wf}. Aborting...")
          # Read only what is between '(' and ')', split at commas:
          # independent of the WF index width and of number widths
          try:
            inside = lines[j][lines[j].index("(")+1 : lines[j].index(")")]
            rloc[j-i-1] = [float(v) for v in inside.split(",")]
          except ValueError:
            abort_f(f"ERROR: cannot read WF centre in {self.wf_f}: '{lines[j].strip()}'. Aborting...")
    del lines
    if not found:
      abort_f(f"ERROR: '{block}' block not found in {self.wf_f} (corrupt or incomplete .wout?). Aborting...")
    return rloc * factor


  def get_lattice(self):
    """
    Extracts real-space lattice vectors.
    """
    with open(self.win_f, "r") as f:
      lines = f.readlines()

    A = np.zeros((3, 3), dtype=float)
    for i, line in enumerate(lines):
      # Drop comments ('!' or '#'), lowercase, collapse repeated spaces
      line_lower = " ".join(line.split("!")[0].split("#")[0].lower().split())
      if line_lower == "begin unit_cell_cart":
        j = i + 1
        while j < len(lines) and not lines[j].split("!")[0].split("#")[0].strip():
          j += 1
        units_line = lines[j].split("!")[0].split("#")[0].strip().lower() if j < len(lines) else ""

        # Units line is optional in Wannier90 (default: Angstrom)
        if units_line.startswith("bohr"):
          factor = Bohr_to_Ang
          k = j + 1
        elif units_line.startswith("ang"):
          factor = 1.0
          k = j + 1
        else:
          factor = 1.0
          k = j  

        # Read the next 3 lines as lattice vectors (stop at 'end unit_cell_cart')
        vec_count = 0
        while vec_count < 3 and k < len(lines):
          line_clean = lines[k].split("!")[0].split("#")[0].strip()
          if "end unit_cell_cart" in " ".join(line_clean.lower().split()):
            break
          parts = line_clean.split()
          if parts:
            try:
              A[vec_count] = [float(parts[0]), float(parts[1]), float(parts[2])]
            except (IndexError, ValueError):
              abort_f(f"ERROR: bad lattice vector in {self.win_f}: '{lines[k].strip()}'. Aborting...")
            vec_count += 1
          k += 1

        if vec_count < 3:
          abort_f(f"ERROR: unit_cell_cart in {self.win_f} needs 3 lattice vectors, found {vec_count}. Aborting...")

        del lines
        return A * factor

    # Reached end of file without finding unit_cell_cart
    abort_f(f"ERROR: 'begin unit_cell_cart' not found in {self.win_f}. Aborting...")


  # Reciprocal lattice vectors extraction
  def get_reciprocal(self):
    """
    Get reciprocal lattice vectors
    """
    A = self.get_lattice()
    # Lattice vectors must span 3D (non-zero cell volume)
    if abs(np.linalg.det(A)) < 1e-8:
      abort_f(f"ERROR: lattice vectors in {self.win_f} are linearly dependent (zero cell volume). Aborting...")
    # Since B_i.A_j = 2\pi*\delta_{ij}
    B = 2*np.pi*np.linalg.inv(A.T)
    return B

  
  # get k-points_reciprocal list from win
  def get_kpoints_reciprocal(self):
    """
    K-points lists from the Wannier90 input
    (fractional coordinates, in units of the reciprocal lattice vectors)
    """
    f = open(self.win_f, "r")
    lines = f.readlines()
    f.close()

    # number of k-points: uniform grid (reuses the checked mp_grid reader)
    nk = int(np.prod(self.get_kgrid()))

    # k in fractional (reciprocal-lattice) units
    k_c = np.zeros((nk, 3), dtype=float)
    found = False
    for i in range(len(lines)):
      # Drop comments ('!' or '#'), lowercase, collapse repeated spaces
      line_lower = " ".join(lines[i].split("!")[0].split("#")[0].casefold().split())
      if line_lower == "begin kpoints":
        found = True
        count = 0
        j = i + 1
        while j < len(lines) and "end kpoints" not in " ".join(lines[j].casefold().split()):
          parts = lines[j].split("!")[0].split("#")[0].split()
          if parts:
            if count == nk:
              abort_f(f"ERROR: more k-points in {self.win_f} than mp_grid gives ({nk}). Aborting...")
            try:
              k_c[count] = [float(parts[0]), float(parts[1]), float(parts[2])]
            except (IndexError, ValueError):
              abort_f(f"ERROR: bad k-point line in {self.win_f}: '{lines[j].strip()}'. Aborting...")
            count += 1
          j += 1
        if j == len(lines):
          abort_f(f"ERROR: 'end kpoints' missing in {self.win_f}. Aborting...")
        if count != nk:
          abort_f(f"ERROR: {count} k-points in {self.win_f}, but mp_grid gives {nk}. Aborting...")
        break
    del lines
    if not found:
      abort_f(f"ERROR: 'begin kpoints' not found in {self.win_f}. Aborting...")
    return k_c


  # get k-points list from win
  def get_kpoints(self):
    """
    K-points lists from the Wannier90 input
    (Cartesian, in angstrom^-1)
    """
    return self.get_kpoints_reciprocal() @ self.get_reciprocal()


  def ndegen_applied(self):
    """
    True if *.win sets write_ndegen_applied = true. Then hr.dat already
    holds the Wigner-Seitz replicas and degeneracy weights, and wsvec.dat must
    not be applied on top.
    """
    with open(self.win_f) as f:
      for line in f:
        tokens = line.split("!")[0].split("#")[0].replace("=", " ").replace(":", " ").split()
        if len(tokens) >= 2 and tokens[0].lower() == "write_ndegen_applied":
          return tokens[1].lower() in ("true", ".true.", "t", ".t.")
    return False


# Hamiltonian in real-space
  def get_Hr(self):
    """
    Construction of the Hamitonian (H_n1,n2(r))
    from the hr_f file.
    H(R) is divided by the Wigner-Seitz degeneracy of each R.
    """
    # Read the header lines and the degeneracy weights (not the whole file)
    try:
      with open(self.hr_f, "r") as f:
        f.readline()                       # comment/date line
        N_w = int(f.readline().split()[0])  # Number of Wannier functions
        N_ws = int(f.readline().split()[0]) # Number of Wigner-Seitz grid points
        # Degeneracy weight of each R (15 per line)
        ndegen = []
        while len(ndegen) < N_ws:
          line = f.readline()
          if not line:
            raise ValueError("file ended inside the degeneracy block")
          ndegen += [int(x) for x in line.split()]
    except FileNotFoundError:
      abort_f(f"ERROR: hr file '{self.hr_f}' not found. Aborting...")
    except (IndexError, ValueError):
      abort_f(f"ERROR: cannot read header or degeneracy weights of {self.hr_f}. Aborting...")
    ndegen = np.array(ndegen, dtype=float)
    if len(ndegen) != N_ws or np.any(ndegen < 1):
      abort_f(f"ERROR: expected {N_ws} positive degeneracy weights in {self.hr_f}, got {len(ndegen)}. Aborting...")

    # skip lines: header + degeneracy lines (15 per line)
    # Note, also number 3
    skip = linecounter(15, N_ws) + 3
    n_lines = N_ws * N_w * N_w

    # Read the matrix-element block in one go (columns: R1 R2 R3 m n Re Im)
    try:
      data = np.loadtxt(self.hr_f, skiprows=skip, max_rows=n_lines, ndmin=2)
    except ValueError:
      abort_f(f"ERROR: bad number in the matrix elements of {self.hr_f}. Aborting...")
    if data.shape != (n_lines, 7):
      abort_f(f"ERROR: {self.hr_f} has {data.shape[0]} matrix-element lines with "
              f"{data.shape[1] if data.ndim == 2 else 0} columns, expected {n_lines} lines with 7 columns "
              f"(num_wann={N_w}, nrpts={N_ws}). Truncated file? Aborting...")

    # Wannier90 order per R: n (column) outer, m (row) inner
    m_idx = data[:, 3].astype(int).reshape(N_ws, N_w, N_w)
    n_idx = data[:, 4].astype(int).reshape(N_ws, N_w, N_w)
    ref = np.arange(1, N_w + 1)
    if not (np.all(m_idx == ref[None, None, :]) and np.all(n_idx == ref[None, :, None])):
      abort_f(f"ERROR: Wannier indices in {self.hr_f} are not in the expected Wannier90 order. Aborting...")

    # Lattice vectors of each R block (taken from its first line)
    R_all = data[:, :3].reshape(N_ws, N_w * N_w, 3)
    if not np.all(R_all == R_all[:, :1, :]):
      abort_f(f"ERROR: R vector changes inside a block in {self.hr_f}. Aborting...")
    r_ws = R_all[:, 0, :].copy()

    # h_r_ab[R, m, n]: reshape to (R, n, m), then swap the last two axes
    # Column-major (Fortran) to row-major (NumPy C-order) conversion
    h_r_ab = (data[:, 5] + 1j * data[:, 6]).reshape(N_ws, N_w, N_w).transpose(0, 2, 1).copy()
    del data, m_idx, n_idx, R_all

    # Divide by the Wigner-Seitz degeneracy of each R (as Wannier90 does)
    h_r_ab /= ndegen[:, None, None]
    return r_ws, h_r_ab


  def get_Rimproved(self):
    """
    Reads the Wannier90 wsvec file: for every (R, a, b), the lattice
    vectors T of the minimum-distance replicas.
    Returns a list of VectorData(R_base=[R1, R2, R3, a, b], T_vec=(N_T, 3)).
    """
    VectorData = namedtuple('VectorData', ['R_base', 'T_vec'])
    with open(self.wsvec_f) as f:
      lines = f.readlines()[1:]   
    data = []
    i = 0
    while i < len(lines):
      parts = lines[i].split()
      if not parts:               # tolerate blank lines
        i += 1
        continue
      bad = f"ERROR: bad or truncated entry in {self.wsvec_f} at line {i+2}: '{lines[i].strip()}'. Aborting..."
      # Entry header: R1 R2 R3 a b, then the number of replicas
      if len(parts) != 5 or i + 1 >= len(lines):
        abort_f(bad)
      try:
        R_base = np.array(parts, dtype=np.float64)
        nline  = int(lines[i+1])
      except ValueError:
        abort_f(bad)
      if nline < 1 or i + 2 + nline > len(lines):
        abort_f(bad)
      # One T vector per line
      try:
        T_vec = np.array([lines[i+2+j].split()[:3] for j in range(nline)], dtype=np.float64)
      except ValueError:
        abort_f(bad)
      if T_vec.shape != (nline, 3):
        abort_f(bad)
      data.append(VectorData(R_base, T_vec))
      i += 2 + nline

    if not data:
      abort_f(f"ERROR: no entries found in {self.wsvec_f}. Aborting...")
    return data


  def get_Hk_and_grad_Hk(self, method="tb",
                               kpt = None,
                               minimum_dist_replica=True,
                               Ez=None,
                               map_wf=None):
    """
    H(k) and grad_k H(k) from the real-space Wannier Hamiltonian
    (lattice convention), vectorised over orbitals and replicas.

    With minimum_dist_replica, every (R, a, b) element is spread over its
    N_abR minimum-distance replicas R+T (Wannier90 wsvec), each with weight
    H_ab(R)/N_abR. All replica terms of one R are handled at once: the
    phases are computed for every term, then summed into their (a, b)
    element with np.bincount. Memory per R ~ num_wann^2 x <N_abR> x ~80 B.
    """
    A = self.get_lattice()
    if method != "tb":
      abort_f(f"ERROR: Unknown method '{method}' in get_Hk_and_grad_Hk. Must be: tb. Aborting...")
    if kpt is None:
      abort_f(f"ERROR: No kpt found for rank: {rank}! Aborting...")

    # hr.dat already includes the replicas
    if minimum_dist_replica and self.ndegen_applied():
      minimum_dist_replica = False
    
    # Safeguarding
    if minimum_dist_replica and self.wsvec_f is None:
      abort_f("ERROR: 'wsvec_file' is required unless write_ndegen_applied = true in the .win file. Aborting...")  

    # One k-point (shape (3,)) or several (shape (nk, 3))
    k = np.atleast_2d(kpt)

    # Real-space hamiltonain
    r_ws, h_r_ab = self.get_Hr()
    num_k = len(k) 
    num_r = h_r_ab.shape[0]; num_a = h_r_ab.shape[1] 
    num_b = h_r_ab.shape[2]
    num_ab = num_a * num_b
    h_k_ab = np.zeros((num_k, num_a, num_b), dtype=complex)
    grad_h_k_ab = np.zeros((num_k, num_a, num_b, 3), dtype=complex)
    R_cart = r_ws @ A                       # lattice vectors in Angstrom

    if minimum_dist_replica:
      R_improved = self.get_Rimproved()
      # wsvec.dat must have one entry per (R, a, b), in the same order as h_r_ab
      if len(R_improved) != h_r_ab.size:
        abort_f(f"ERROR: {self.wsvec_f} has {len(R_improved)} entries, expected {h_r_ab.size} "
                f"(nrpts x num_wann^2 from {self.hr_f}). Files from different runs? Aborting...")
      R_ = [r.R_base for r in R_improved]
      R_reshaped = np.array(R_).reshape((*h_r_ab.shape, -1))
      # Each entry stores its own R, a, b: they must match hr.dat
      same_R = np.all(R_reshaped[..., :3] == r_ws[:, None, None, :])
      same_a = np.all(R_reshaped[..., 3] == np.arange(1, num_a + 1)[None, :, None])
      same_b = np.all(R_reshaped[..., 4] == np.arange(1, num_b + 1)[None, None, :])
      if not (same_R and same_a and same_b):
        abort_f(f"ERROR: entries in {self.wsvec_f} do not match the R vectors and Wannier "
                f"indices of {self.hr_f}. Files from different runs? Aborting...")
      del R_, R_reshaped

      for i in range(num_r):
        entries = R_improved[i*num_ab:(i+1)*num_ab]           # all (a, b) of this R
        N_abR   = np.array([e.T_vec.shape[0] for e in entries])
        # One row per replica term: which (a, b) it adds to, its vector R+T, its weight
        ab   = np.repeat(np.arange(num_ab), N_abR)
        Vec  = R_cart[i] + np.concatenate([e.T_vec for e in entries]) @ A
        wgt  = h_r_ab[i].reshape(-1)[ab] / N_abR[ab]
        del entries
        for ik in range(num_k):
          tmp_ = wgt * np.exp(1j * (Vec @ k[ik]))
          h_k_ab[ik] += (np.bincount(ab, tmp_.real, num_ab)
                         + 1j*np.bincount(ab, tmp_.imag, num_ab)).reshape(num_a, num_b)
          for x in range(3):
            g = 1j * tmp_ * Vec[:, x]
            grad_h_k_ab[ik, :, :, x] += (np.bincount(ab, g.real, num_ab)
                                         + 1j*np.bincount(ab, g.imag, num_ab)).reshape(num_a, num_b)
        del ab, Vec, wgt
    else:
      for ik in range(num_k):
        phase = np.exp(1j * (R_cart @ k[ik]))               # one phase per R
        h_k_ab[ik] = np.tensordot(phase, h_r_ab, axes=(0, 0))
        for x in range(3):
          grad_h_k_ab[ik, :, :, x] = np.tensordot(1j * phase * R_cart[:, x], h_r_ab, axes=(0, 0))

    # Addition of vertical external field term (if Ez is not None)
    if Ez is not None:
      pos_wf = map_wf[:, 3:6].astype(float)
      ind_wf = map_wf[:, 0:3].astype(int)
      z_orbital = np.repeat(pos_wf[:, 2], ind_wf[:, 2] - ind_wf[:, 1])
      if z_orbital.shape[0] != num_a:
        abort_f("ERROR: Mismatch in number of Wannier functions and orbital mapping. Aborting...")
      z0 = np.mean(z_orbital)
      di = np.diag_indices(num_a)
      h_k_ab[:, di[0], di[1]] += -Ez * (z_orbital - z0)
    return np.moveaxis(h_k_ab, 0, -1),\
           np.moveaxis(grad_h_k_ab, 0, 2)


  def get_num_wann(self):
    """
    Extract number of Wannier functions
    """
    with open(self.win_f) as f:
      for line in f:
        # Drop comments ('!' or '#') and lowercase
        line = line.split("!")[0].split("#")[0].lower()
        if "num_wann" in line:
          # Accept both '=' and ':' as separators, then split and strip spaces
          parts = line.replace(":", "=").split("=")
          if len(parts) == 2:
            try:
              return int(parts[1].strip())
            except ValueError:
              abort_f(f"ERROR: num_wann must be an integer in {self.win_f}: '{line.strip()}'. Aborting...")
    # Reached end of file without finding num_wann
    abort_f(f"ERROR: 'num_wann' not found in {self.win_f}. Aborting...")


  def check_consistency(self):
    """
    Check that the Wannier90 files belong to the same run:
    num_wann agrees in .win, _hr.dat and .wout.
    """
    # num_wann from .win
    nw_win = self.get_num_wann()

    # num_wann from the _hr.dat header (second line)
    with open(self.hr_f) as f:
      f.readline()
      try:
        nw_hr = int(f.readline().split()[0])
      except (IndexError, ValueError):
        abort_f(f"ERROR: cannot read num_wann from the header of {self.hr_f}. Aborting...")

    # num_wann from .wout
    nw_wout = None
    with open(self.wf_f) as f:
      for line in f:
        if "number of wannier functions" in line.casefold():
          try:
            nw_wout = int(line.split()[6])
          except (IndexError, ValueError):
            abort_f(f"ERROR: cannot read number of Wannier functions in {self.wf_f}: '{line.strip()}'. Aborting...")
          break
    if nw_wout is None:
      abort_f(f"ERROR: 'Number of Wannier Functions' not found in {self.wf_f}. Aborting...")

    if not (nw_win == nw_hr == nw_wout):
      abort_f(f"ERROR: num_wann differs between files ({self.win_f}: {nw_win}, "
              f"{self.hr_f}: {nw_hr}, {self.wf_f}: {nw_wout}). "
              f"Files from different Wannier90 runs? Aborting...")


