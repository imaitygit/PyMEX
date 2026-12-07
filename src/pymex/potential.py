#-------------------------------------|
#email: indrajit.maity02@gmail.com    |
#author: Indrajit Maity               |
#-------------------------------------|

import numpy as np
import sys, scipy, time, re
from scipy import special
from .constants import *
from functools import partial
from .wan90tobse import *
from .generic_func import *
from mpi4py import MPI
import h5py
import sympy as sp
print_f = partial(print, flush=True)

#=========================|
# Potential ( multilayer )|
#=========================|

# MPI setup
from .mpi_env import comm, size, rank, root

class POTENTIAL(object):
  """
  """
  # data attributes
  def __init__(self,wan2bse, material, kgrid=None, using_mlwf=False):
    self.wan2bse = wan2bse
    self.A = self.wan2bse.get_lattice()
    self.material_type = material
    self.kgrid = kgrid 
    if self.kgrid is None:
      self.kgrid = self.wan2bse.get_kgrid()
    self.A_s = unit2super(self.kgrid, self.A)


  def distribute_full(self, num_p, rank, size):
    """
    Distributes num_p points across size processes in a balanced way.
    Args: 
      num_p: Total points to distribute (int)
      rank: Current MPI rank (int)
      size: Total number of processes (int)
    Returns:
      np.array: [start_idx, end_idx] for current rank
    """
    if num_p < size:
      if rank == 0:
        print_f("WARNING: Inefficient parallelisation (some processes will be idle).")
        print_f(f"Maxmimum (optimum) mpi processes for this is {num_p}")

    base = num_p // size
    rem = num_p % size

    # Distribute remainder among the first 'rem' ranks
    if rank < rem:
      start = rank * (base + 1)
      end = start + base + 1
    else:
      start = rem * (base + 1) + (rank - rem) * base
      end = start + base
    return np.array([start, end])


  def get_Rvec(self):
    """
    Generate real-space lattice points R = i*a1 + j*a2 + k*a3.
    Returns:
      np.ndarray: Array of shape (N, 3) containing all lattice points
    """
    nx, ny, nz = self.kgrid
    a1, a2, a3 = self.A
    R_list = []

    def get_symmetric_range(n):
      half = n // 2
      if n % 2 == 1:
        return range(-half, half + 1)
      else:
        return range(-half, half)

    for i in get_symmetric_range(nx):
      for j in get_symmetric_range(ny):
        for k in get_symmetric_range(nz):
          R = i * a1 + j * a2 + k * a3
          R_list.append(R)

    return np.array(R_list)


  def get_Rvec_ws(self, tol=1e-6):
    """
    Lattice vectors R in the Wigner-Seitz cell of the Born-von Karman supercell,
    with weights 1/N_deg (a boundary R is shared by N_deg equivalent images),
    as Wannier90's ndegen. sum(weights) = nk.
    The set is symmetric under R -> -R, so V(Q) is Hermitian for any Q.
    Used for the potentials and the BSE kernel (weighted Fourier sums);
    get_Rvec (one R per cell) stays for the exciton wavefunctions.
    Returns:
      Rvec (nR, 3), weights (nR,)
    """
    A   = np.asarray(self.A, dtype=float)
    A_s = np.asarray(self.A_s, dtype=float)
    rng = [range(-n, n + 1) if n > 1 else [0] for n in self.kgrid]
    img = [range(-2, 3)     if n > 1 else [0] for n in self.kgrid]
    T   = np.array([a * A_s[0] + b * A_s[1] + c * A_s[2]
                    for a in img[0] for b in img[1] for c in img[2]])
    R_list, w_list = [], []
    for i in rng[0]:
      for j in rng[1]:
        for k in rng[2]:
          r  = i * A[0] + j * A[1] + k * A[2]
          r2 = r @ r
          d2 = np.sum((r - T)**2, axis=1)           # distance to every supercell image
          if d2.min() >= r2 - tol:                  # r is (one of) the closest images
            R_list.append(r)
            w_list.append(1.0 / np.sum(np.abs(d2 - r2) < tol))
    Rvec, weights = np.array(R_list), np.array(w_list)
    if not np.isclose(weights.sum(), np.prod(self.kgrid)):
      abort_f(f"ERROR: Wigner-Seitz weights sum to {weights.sum():.6f}, "
              f"expected {np.prod(self.kgrid)}. Aborting...")
    return Rvec, weights


  def build_tvec_ab(self, R, wanfuncs_pos, n_images=1, chunk_size=500):
    """
    Croschecking against plain distance vs image distances.
    """

    n = len(wanfuncs_pos)
    tvec_ab = np.empty((n, n, 3), dtype=float)

    rng = np.arange(-n_images, n_images + 1)

    if self.material_type == "2d":
      g1, g2, g3 = np.meshgrid(rng, rng, [0], indexing='ij')
    elif self.material_type == "3d":
      g1, g2, g3 = np.meshgrid(rng, rng, rng, indexing='ij')
    elif self.material_type == "1d":
      g1, g2, g3 = np.meshgrid(rng, [0], [0], indexing='ij')
    else:
      g1, g2, g3 = np.meshgrid([0], [0], [0], indexing='ij')

    # flatten in same order as original loops
    n1s = g1.ravel()
    n2s = g2.ravel()
    n3s = g3.ravel()

    # shift vectors: shape (n_shifts, 3)
    shifts = (n1s[:, None] * self.A_s[0] +
      n2s[:, None] * self.A_s[1] +
      n3s[:, None] * self.A_s[2])

    pos = wanfuncs_pos[:, :3]

    for a_start in range(0, n, chunk_size):
      a_end = min(a_start + chunk_size, n)

      # raw displacements: shape (chunk, n, 3)
      delta = R[:3] + pos[np.newaxis, :, :] - pos[a_start:a_end, np.newaxis, :]

      # initialise with zero shift
      best_vec   = delta.copy()
      best_dist2 = np.einsum('abi,abi->ab', best_vec, best_vec)
      best_n1    = np.zeros_like(best_dist2, dtype=int)
      best_n2    = np.zeros_like(best_dist2, dtype=int)
      best_n3    = np.zeros_like(best_dist2, dtype=int)

      for k in range(len(shifts)):
        trial = delta + shifts[k]
        dist2 = np.einsum('abi,abi->ab', trial, trial)
        n1, n2, n3 = n1s[k], n2s[k], n3s[k]

        better = dist2 < best_dist2

        # tie-breaking: identical to original shift < best_shift tuple comparison
        tie = np.abs(dist2 - best_dist2) < 1e-10
        lex = ((n1 < best_n1)
          | ((n1 == best_n1) & (n2 < best_n2))
          | ((n1 == best_n1) & (n2 == best_n2) & (n3 < best_n3)))

        take = better | (tie & lex)
        best_vec[take]   = trial[take]
        best_dist2[take] = dist2[take]
        best_n1[take]    = n1
        best_n2[take]    = n2
        best_n3[take]    = n3

      tvec_ab[a_start:a_end] = best_vec

    return tvec_ab


  def rho(self,vec):
    """
    Computes the distance between two-points
    using Periodic Boundary Conditions.
    @input
      vec: sepration vector;
         (R + (tn1-tn3)) with PBC.
    @output
      norm of the vector (in-plane coordinate)
      Required for the LFT of the Keldysh potential.
    """
    # In-plane distances (x,y)
    return np.linalg.norm(vec[:2])



  def Struve(self, x):
    """
    Struve function
    @input
      v: order, 0 (default)
      x: argument
    @output
      Struve function of order v
  """
    return scipy.special.struve(0,x)


  def Bessel0(self, x):
    """
    Bessel function
    @input
      x: argument
    @output
      Bessel function of 2nd kind, 0th-order and real
      argument
    """
    return scipy.special.y0(x)


  def set_params_dict(self, chi_list, zav,
                      epsilon_t_val=1.0, epsilon_b_val=1.0):
    """
    Sets the parameters dictionary for sympy substitution.
    Args:
      chi_list: List of chi values for each layer.
    Returns:
      dict: parameters dictionary for sympy substitution.
    """
    C, epsilon_b, epsilon_t = sp.symbols('C epsilon_b epsilon_t', real=True)
    params_dict = {}

    params_dict[epsilon_b] = epsilon_b_val
    params_dict[epsilon_t] = epsilon_t_val
    n_layers = len(chi_list)
    for i in range(n_layers):
      chi_sym = sp.symbols(f'chi_{i+1}')
      params_dict[chi_sym] = chi_list[i]

    if n_layers > 1:
      for i in range(n_layers-1):
        d_sym = sp.symbols(f'd_{i+1}{i+2}')
        params_dict[d_sym] = zav[i+1]-zav[i]
    # C = e*e/(epsilon_0) Note that I absorbed extra e
    # before the Hankel transform in the potential expression
    params_dict[C] = 180.7 # in eV.Angstrom units
    return params_dict


  def symbolic_to_numeric(self, phi_q_symbolic, q_sym):
      """
      Convert symbolic expression to numerical function
      phi_q_symbolic: sympy expression like -180.7/(q*(75.74*q + 2.0))
      q_sym: sympy symbol for q
      """
      return sp.lambdify(q_sym, phi_q_symbolic, 'numpy')


  def get_phi_q(self, phi_dict, params_dict):
    """
    Substitute all parameters except q and evaluate if floats are present
    """
    q_sym = sp.symbols('q')
    subs_dict = {k: v for k, v in params_dict.items() if k != q_sym}
    
    phi_dict_q = {}
    for key, expr in phi_dict.items():
      if subs_dict:
        expr = expr.subs(subs_dict)
        if any(isinstance(v, float) for v in subs_dict.values()):
          expr = expr.evalf()
      phi_dict_q[key] = expr
    return phi_dict_q


  def keldysh_multilayer_numeric(self, Rvec, wanfuncs, epsilon_t_val,
                                epsilon_b_val, r0_list, a0_list, zav,
                                thickness=2.5):
    r"""
    Keldysh potential with numerical integration
    This forms the basis for n-layer systems using
    transfer matrix method.
    Some notes:
      \chi_i = 2 * r_list[i] (always in Angstrom)
      r0_list: Always like this, [layer1, layer2, ..., layern]
      a0_list: Always like this, [layer1, layer2, ..., layern]
      d_list: Always like this, [d_12, d_23, ..., d_(n-1)n]

    Uses Cython (in cyfuc.pyx) with prange for the inner loop.
    GL quadrature nodes passed as numpy arrays — no hardcoded C.
    """
    from .cyfunc import fill_keldysh_Rvec, fill_keldysh_wan
    from numpy.polynomial.legendre import leggauss

    if not (len(r0_list) == len(a0_list) == len(zav)):
      abort_f(f"ERROR: r0, a0 and zav need one entry per layer "
              f"(got {len(r0_list)}, {len(a0_list)}, {len(zav)}). Aborting...")
      
    screened_file = "Screened_coulomb.hdf5"
    chi_list  = [2.0 * r0 for r0 in r0_list]
    n_layers  = len(chi_list)
    wanfuncs  = np.array(wanfuncs, dtype=np.float64)
    num_Rvec  = Rvec.shape[0]; num_wan = wanfuncs.shape[0]

    # Get momentum dependent potential — unchanged from original
    if rank == root:
      phi_dict, success = multilayer_potential(n_layers)
      if not success:
        print_f("Error in computing symbolic potential. Exiting...")
        comm.Abort(1)

      params_dict = self.set_params_dict(chi_list, zav,
                                        epsilon_t_val, epsilon_b_val)
      phi_dict_q  = self.get_phi_q(phi_dict, params_dict)

      filename = "phi_q.txt"
      with open(filename, "w") as f:
        for key, value in phi_dict.items():
          f.write(f"{key}: {value}\n")
      print_f(f"Saved phi_ij(q) expressions to {filename}")

      params_filename = "params.txt"
      with open(params_filename, "w") as f:
        for key, value in params_dict.items():
          f.write(f"{key}: {value}\n")
      print_f(f"Saved screened potential parameters to {params_filename}")
    else:
      phi_dict    = None
      params_dict = None
      phi_dict_q  = None

    # Broadcast — unchanged from original
    phi_dict    = comm.bcast(phi_dict,    root=root)
    params_dict = comm.bcast(params_dict, root=root)
    phi_dict_q  = comm.bcast(phi_dict_q,  root=root)

    lambdified_phi_dict = self.get_lambdified_phi_dict(phi_dict_q)
    layer_bounds        = self.set_layer_bounds(zav)

    if rank == root:
      print_f("Starting Cython GL Hankel transforms for multilayer Keldysh...")

    # ── precompute once on all ranks ──────────────────────────────────

    # GL nodes and weights — 2 segments of n_gl points
    # [0, q_max/4] + [q_max/4, q_max] 
    # ACCURACY NOTE: with n_gl = 200 the Hankel transform is accurate to a few meV
    # for distances up to ~100 Å.
    # Beyond that J0(q r) is under-resolved (e.g. ~5 meV error at 200 Å).
    # For large supercells (largest minimum-image distance > 100 Å) increase n_gl,
    # roughly n_gl ≈ 200 * r_max / 100. Cost scales linearly with n_gl.
    n_gl    = 200
    q_max   = 20.0
    q_split = q_max / 4.0
    xi, wi  = leggauss(n_gl)

    # segment 1: [0, q_split]
    q1 = 0.5 * q_split * (xi + 1.0)
    w1 = 0.5 * q_split * wi
    # segment 2: [q_split, q_max]
    q2 = 0.5 * (q_max - q_split) * (xi + 1.0) + q_split
    w2 = 0.5 * (q_max - q_split) * wi

    # concatenate into single arrays — shape (2*n_gl,)
    gl_q = np.concatenate([q1, q2]).astype(np.float64)
    gl_w = np.concatenate([w1, w2]).astype(np.float64)

    # layer index per WF — replaces find_layers in inner loop
    layer1_arr = np.zeros(num_wan, dtype=np.int32)
    for n in range(num_wan):
      l1, _ = self.find_layers(layer_bounds, thickness,
                                wanfuncs[n, 5], wanfuncs[n, 5])
      layer1_arr[n] = l1

    # a_av matrix — replaces per-point a_av computation
    a_av_mat = np.zeros((n_layers, n_layers), dtype=np.float64)
    for l1 in range(n_layers):
      for l2 in range(n_layers):
        a_av_mat[l1, l2] = 0.5 * (a0_list[l1] + a0_list[l2])

    # phi_key index — replaces string construction in inner loop
    keys        = sorted(lambdified_phi_dict.keys())
    n_keys      = len(keys)
    phi_key_idx = np.full((n_layers, n_layers), -1, dtype=np.int32)
    for idx, phi_key in enumerate(keys):
      l1, l2 = self._parse_layer_pair(phi_key, n_layers)
      phi_key_idx[l1, l2] = idx
    # Every layer pair needs a phi(q); a -1 left here would be read as a key index in Cython
    if np.any(phi_key_idx < 0):
      missing = [(i + 1, j + 1) for i, j in zip(*np.where(phi_key_idx < 0))]
      abort_f(f"ERROR: no phi(q) for layer pair(s) {missing} (keys: {keys}). Aborting...")

    # phi(q) on GL nodes — shape (n_keys, 2*n_gl)
    # evaluated in Python where lambdified sympy runs freely
    phi_q_vals = np.zeros((n_keys, 2 * n_gl), dtype=np.float64)
    for idx, phi_key in enumerate(keys):
      phi_func = lambdified_phi_dict[phi_key]
      try:
        phi_q_vals[idx] = np.asarray(phi_func(gl_q), dtype=np.float64)
      except Exception:
        phi_q_vals[idx] = np.array([phi_func(q) for q in gl_q],
                                    dtype=np.float64)
      bad = ~np.isfinite(phi_q_vals[idx])                                   
      if bad.any() and rank == root:                                       
        print_f(f"WARNING: {int(bad.sum())} non-finite values of {phi_key}(q) on the GL grid "
                f"(q >= {gl_q[bad].min():.2f} 1/Å) set to 0. Check phi_q.txt.")  
      phi_q_vals[idx][bad] = 0.0  

    # image shift vectors — 2D, n_images=1
    rng        = list(range(-1, 2))
    shifts     = np.array([(s1, s2, 0) for s1 in rng for s2 in rng],
                            dtype=np.float64)
    shift_vecs = np.ascontiguousarray(shifts @ self.A_s, dtype=np.float64)

    # contiguous arrays for Cython
    Rvec_c = np.ascontiguousarray(Rvec[:, :3],      dtype=np.float64)
    pos_c  = np.ascontiguousarray(wanfuncs[:, 3:6],  dtype=np.float64)

    # Decide how to parallelize — same condition as original
    if num_Rvec > num_wan**2:
      start, end = self.distribute_full(num_Rvec, rank, size)
      shape      = (end - start, num_wan, num_wan)
      Vr_local   = np.zeros(shape, dtype=np.float64)

      fill_keldysh_Rvec(
        Vr_local, Rvec_c, pos_c, shift_vecs,
        layer1_arr, a_av_mat, phi_key_idx,
        phi_q_vals, gl_q, gl_w, n_gl, int(start))

      local_indices = np.arange(start, end, dtype=np.int32)
      send_data     = (local_indices, Vr_local)

    else:
      start, end = self.distribute_full(num_wan, rank, size)
      shape      = (num_Rvec, end - start, num_wan)
      Vr_local   = np.zeros(shape, dtype=np.float64)

      fill_keldysh_wan(
        Vr_local, Rvec_c, pos_c, shift_vecs,
        layer1_arr, a_av_mat, phi_key_idx,
        phi_q_vals, gl_q, gl_w, n_gl, int(start))

      local_indices = np.arange(start, end, dtype=np.int32)
      send_data     = (local_indices, Vr_local)

    # Gather chunks at root — identical to original
    all_data = comm.gather(send_data, root=root)

    # Write results at root — identical to original
    if rank == root:
      Vr_full = np.zeros((num_Rvec, num_wan, num_wan), dtype=float)

      if num_Rvec > num_wan**2:
        for indices, chunk in all_data:
          for local_i, global_i in enumerate(indices):
            Vr_full[global_i, :, :] = chunk[local_i, :, :]
      else:
        for indices, chunk in all_data:
          for local_i, global_i in enumerate(indices):
            Vr_full[:, global_i, :] = chunk[:, local_i, :]

      # Write to HDF5
      with h5py.File(screened_file, "w") as f:
        f.create_dataset("W", data=Vr_full)
        print_f(f"Screened Coulomb potential written to {screened_file}")
    return None


  def get_lambdified_phi_dict(self, phi_dict):
    """
    Convert ALL symbolic expressions to numerical functions using mpmath
    No overflow issues, computed once and stored
    """ 
    q_sym = sp.Symbol('q')
    lambdified_phi_dict = {}
    
    for key, expr in phi_dict.items():
      lambdified_phi_dict[key] = sp.lambdify(q_sym, expr, 'numpy')    
    return lambdified_phi_dict



  # def Hankel_transform(self, f_q_func, r, r_min=1.5, q_max=20):
  #   """
  #   Compute Hankel transform for isotropic functions.
  #   Applies r_min cutoff: if r < r_min, uses r = r_min.
  #   Uses adaptive quadrature up to q_max.
  #   """
  #   effective_r = max(r, r_min)

  #   def f_q_debug(q):
  #     val = f_q_func(q)
  #     if not np.isfinite(val) or abs(val) > 1e10:
  #       print_f(f"  WARNING: f_q_func({q:.6f}) = {val:.4e}")
  #     return val

  #   integrand     = lambda q: f_q_debug(q) * scipy.special.j0(q * effective_r) * q
  #   result, error = scipy.integrate.quad(
  #     integrand, 0, q_max,
  #     limit=500, epsrel=1e-5, epsabs=1e-7
  #   )
  #   if error > 1e-4 * abs(result):
  #     print_f(f"  WARNING: Hankel quadrature error {error:.2e} > 1e-4 * result {result:.2e}")
  #   return result / (2 * np.pi)


  def find_layers(self, layer_bounds, thickness, n1_z, n3_z):
    """
    Find the layers of two z-coordinates. A z belongs to layer i if
      layer_bounds[i] - thickness <= z < layer_bounds[i] + thickness.
    Aborts if a z matches no layer, or more than one (overlapping layer
    windows, i.e. layers closer than 2 * thickness).
    """
    def layer_of(z):
      hits = [i for i, bound in enumerate(layer_bounds)
              if bound - thickness <= z < bound + thickness]
      if not hits:
        abort_f(f"ERROR: z = {z:.3f} Å is not within ±{thickness} Å of any layer "
                f"(zav = {np.round(layer_bounds, 3).tolist()}). Check zav or thickness. Aborting...")
      if len(hits) > 1:
        abort_f(f"ERROR: z = {z:.3f} Å lies in the windows of layers {hits} "
                f"(zav = {np.round(layer_bounds, 3).tolist()}, thickness = {thickness} Å): "
                f"the layers are closer than 2 * thickness. Reduce thickness. Aborting...")
      return hits[0]
    return layer_of(n1_z), layer_of(n3_z)

  
  def set_layer_bounds(self, zav):
    """
    Computes layer boundaries as cumulative sum of z-values.
    Always returns a NumPy array.
    """
    zav = np.asarray(zav, dtype=float)
    # return np.cumsum(zav)
    return zav

  def _parse_layer_pair(self, phi_key, n_layers):
    """
    Layer indices (0-based) of a phi_dict key.
      'phi_1_12' -> (0, 11)  any number of layers (separator between indices)
      'phi_12'   -> (0, 1)   one digit per layer: only unambiguous for <= 9 layers
    """
    m = re.search(r"_(\d+)_(\d+)$", phi_key)
    if m:
      return int(m.group(1)) - 1, int(m.group(2)) - 1
    m = re.search(r"(\d)(\d)$", phi_key)
    if m and n_layers <= 9:
      return int(m.group(1)) - 1, int(m.group(2)) - 1
    abort_f(f"ERROR: cannot read layer indices from phi key '{phi_key}' for {n_layers} layers "
            f"(use keys like 'phi_<i>_<j>' for 10 or more layers). Aborting...")

  def _image_shifts(self, n_images=1):
    """
    Minimum-image shift vectors, in the same (lexicographic) order as the
    original loops. Returns (shifts as an (n_shifts, 3) array, index of (0,0,0)).
    """
    rng = list(range(-n_images, n_images + 1))
    ranges = {"3d": (rng, rng, rng),
              "2d": (rng, rng, [0]),
              "1d": (rng, [0], [0]),
              "0d": ([0], [0], [0])}.get(self.material_type)
    if ranges is None:
      abort_f(f"ERROR: material_type must be '0d', '1d', '2d' or '3d', "
              f"got '{self.material_type}'. Aborting...")
    idx = [(n1, n2, n3) for n1 in ranges[0] for n2 in ranges[1] for n3 in ranges[2]]
    shifts = np.array(idx, dtype=float) @ np.asarray(self.A_s, dtype=float)[:3]
    return shifts, idx.index((0, 0, 0))


  def min_image(self, R, t_n1_m, t_n3_m, n_images=1, vector=False):
    """
    Minimum image of the displacement R + t_n3_m - t_n1_m, for one pair
    (positions of shape (3,)) or many pairs at once (positions broadcasting
    to (..., 3)).
      vector=False: the distance, shape (...)
      vector=True : the displacement vector, shape (..., 3)
    One loop over the image shifts; per pair only the best squared distance
    and the index of the best shift are kept. Ties (equal distance within
    1e-10) take the lexicographically smallest shift, as in the original loops.
    """
    shifts, k0 = self._image_shifts(n_images)
    # float() also accepts rows of the object-dtype map_wf array
    delta = (np.asarray(R, dtype=float)[:3] + np.asarray(t_n3_m, dtype=float)[..., :3]
             - np.asarray(t_n1_m, dtype=float)[..., :3])
    dx, dy, dz = delta[..., 0], delta[..., 1], delta[..., 2]
    best_d2 = dx * dx + dy * dy + dz * dz        # zero shift
    best_k  = np.full(best_d2.shape, k0)
    for k, (sx, sy, sz) in enumerate(shifts):
      d2     = (dx + sx)**2 + (dy + sy)**2 + (dz + sz)**2
      better = d2 < best_d2
      tie    = ~better & (np.abs(d2 - best_d2) < 1e-10) & (k < best_k)
      best_k = np.where(better | tie, k, best_k)
      best_d2 = np.where(better, d2, best_d2)    # ties keep the old distance
    if vector:
      return delta + shifts[best_k]
    return np.sqrt(best_d2)


  def get_distvec(self, R, t_n1_m, t_n3_m, n_images=1):
    """Minimum-image displacement vector R + t_n3_m - t_n1_m (see min_image)."""
    return self.min_image(R, t_n1_m, t_n3_m, n_images, vector=True)


  def get_dist(self, R, t_n1_m, t_n3_m, n_images=1):
    """Minimum-image distance |R + t_n3_m - t_n1_m| (see min_image)."""
    return self.min_image(R, t_n1_m, t_n3_m, n_images, vector=False)


  def keldysh_monolayer_analytic(self, Rvec, wanfuncs, epsilon_t,
                                epsilon_b, r0, a0):
    """
    Keldysh potential at a particular point in real space;
    Monolayer TMDs and e-h separated in a layer.
    Args:
      epsilon_t, epsilon_b: dielectric constants above and below the layer
      r0: screening length
      a0: in-plane lattice constant (for regularisation)
    Screening function from: 
    https://journals.aps.org/prl/supplemental/10.1103/PhysRevLett.113.076802/SM_2Dexcitons.pdf
    Vectorised: all orbital pairs of a block of rows are done at once.
    """
    screened_file = "Screened_coulomb.hdf5"
    num_Rvec = Rvec.shape[0]
    num_wan = wanfuncs.shape[0]
    # rescale r0 based on dielectric constant
    epsilon_s = 2 / (epsilon_t + epsilon_b)
    r0_s = r0 * epsilon_s 

    # f=(pi/2)*(e^2/4\pi\epsilon_0) is the prefactor
    # Set up in a way that the potential is in eV.
    f = 22.59
    U = 1.0
    # Setting the on-site term
    # Convention: Phys. Rev. B 91, 075310 (2015).
    V_onsite = -U * f * (self.Struve(a0/r0_s) - self.Bessel0(a0/r0_s)) * 1.0 / (r0)

    pos = wanfuncs[:, 3:6].astype(float)       # orbital positions (Angstrom)
    ROW_CHUNK = 512                             # rows per block: ~100 B x ROW_CHUNK x num_wan

    def keldysh_rows(R, row_start, row_end):
      """W between orbitals row_start:row_end and all orbitals, for lattice vector R."""
      W = np.empty((row_end - row_start, num_wan), dtype=float)
      for c0 in range(row_start, row_end, ROW_CHUNK):
        c1 = min(c0 + ROW_CHUNK, row_end)
        r  = self.get_dist(R, pos[c0:c1, None, :], pos[None, :, :])   # (c1-c0, num_wan)
        Wc = np.full_like(r, V_onsite)                                 # r <= a0: on-site value
        far = r > a0
        x = r[far] / r0_s
        Wc[far] = -f * (self.Struve(x) - self.Bessel0(x)) * 1.0 / (r0)
        W[c0 - row_start:c1 - row_start] = Wc
      return W

    # Decide how to parallelize
    if num_Rvec > num_wan**2:
      start, end = self.distribute_full(num_Rvec, rank, size)
      Vr_local = np.zeros((end - start, num_wan, num_wan), dtype=float)
      for local_i, i in enumerate(range(start, end)):
        Vr_local[local_i] = keldysh_rows(Rvec[i], 0, num_wan)
      local_indices = np.arange(start, end, dtype=np.int32)
      send_data = (local_indices, Vr_local)

    else :
      # Parallelize only over n1_m dimension
      start, end = self.distribute_full(num_wan, rank, size)
      Vr_local = np.zeros((num_Rvec, end - start, num_wan), dtype=float)
      for i in range(num_Rvec):
        Vr_local[i] = keldysh_rows(Rvec[i], start, end)
      local_indices = np.arange(start, end, dtype=np.int32)
      send_data = (local_indices, Vr_local)

    # Gather chunks at root
    all_data = comm.gather(send_data, root=root)

    # Write results at root
    if rank == root:
      Vr_full = np.zeros((num_Rvec, num_wan, num_wan), dtype=float)

      if num_Rvec > num_wan**2:
        for indices, chunk in all_data:
          Vr_full[indices, :, :] = chunk
      else:
        for indices, chunk in all_data:
          Vr_full[:, indices, :] = chunk

      # Write to HDF5
      with h5py.File(screened_file, "w") as f_h5:
          f_h5.create_dataset("W", data=Vr_full)
      print_f(f"Screened Coulomb potential written to {screened_file}")
    return None


  def coulomb_layered_analytic(self, Rvec, wanfuncs, epsilon_t,
                      epsilon_b, a0_list, zav,
                      thickness=2.5):
    """
    Unscreened Coulomb potential in real space for layered materials.
    @input
      epsilon_t, epsilon_b: dielectric constants above and below
      a0_list: in-plane lattice constant of each layer (on-site regularisation)
      zav: average z of each layer; thickness: layer thickness (Angstrom)
    Very similar parallelisation strategy as in the Keldysh potential 
    (see monolayer_keldysh above).
    Vectorised: all orbital pairs of a block of rows are done at once.
    """
    bare_file   = "Bare_coulomb.hdf5"
    num_Rvec    = Rvec.shape[0]
    num_wan     = wanfuncs.shape[0]
    epsilon_bg  = 0.5 * (epsilon_t + epsilon_b)
    layer_bounds = self.set_layer_bounds(zav)

    f = 14.38; U = 1.0                          # e^2/(4 pi eps0) in eV*Angstrom
    pos = wanfuncs[:, 3:6].astype(float)        # orbital positions (Angstrom)

    # Layer of every orbital, found once (instead of once per pair)
    layer = np.empty(num_wan, dtype=int)
    for n_m in range(num_wan):
      layer[n_m], _ = self.find_layers(layer_bounds, thickness, pos[n_m, 2], pos[n_m, 2])
    a0_orb = np.asarray(a0_list, dtype=float)[layer]   # a0 of each orbital's layer

    ROW_CHUNK = 512                              # rows per block: ~100 B x ROW_CHUNK x num_wan

    def coulomb_rows(R, row_start, row_end):
      """V between orbitals row_start:row_end and all orbitals, for lattice vector R."""
      V = np.empty((row_end - row_start, num_wan), dtype=float)
      for c0 in range(row_start, row_end, ROW_CHUNK):
        c1 = min(c0 + ROW_CHUNK, row_end)
        r    = self.get_dist(R, pos[c0:c1, None, :], pos[None, :, :])  # (c1-c0, num_wan)
        a_av = 0.5 * (a0_orb[c0:c1, None] + a0_orb[None, :])           # (c1-c0, num_wan)
        onsite = r <= a_av
        Vc = np.empty_like(r)
        Vc[onsite]  = -U * f * (1 / a_av[onsite]) * 1.0 / (epsilon_bg)
        Vc[~onsite] = -f * (1 / r[~onsite]) * 1.0 / (epsilon_bg)
        V[c0 - row_start:c1 - row_start] = Vc
      return V

    if num_Rvec > num_wan**2:
      start, end = self.distribute_full(num_Rvec, rank, size)
      Vr_local   = np.zeros((end - start, num_wan, num_wan), dtype=float)
      for local_i, i in enumerate(range(start, end)):
        Vr_local[local_i] = coulomb_rows(Rvec[i], 0, num_wan)
      local_indices = np.arange(start, end, dtype=np.int32)
      send_data     = (local_indices, Vr_local)
    else:
      start, end = self.distribute_full(num_wan, rank, size)
      Vr_local   = np.zeros((num_Rvec, end - start, num_wan), dtype=float)
      for i in range(num_Rvec):
        Vr_local[i] = coulomb_rows(Rvec[i], start, end)
      local_indices = np.arange(start, end, dtype=np.int32)
      send_data     = (local_indices, Vr_local)

    all_data = comm.gather(send_data, root=root)
    if rank == root:
      Vr_full = np.zeros((num_Rvec, num_wan, num_wan), dtype=float)
      if num_Rvec > num_wan**2:
        for indices, chunk in all_data:
          Vr_full[indices, :, :] = chunk
      else:
        for indices, chunk in all_data:
          Vr_full[:, indices, :] = chunk

      with h5py.File(bare_file, "w") as f_h5:
        f_h5.create_dataset("V", data=Vr_full)
      print_f(f"Bare Coulomb potential written to {bare_file}")
    return None


  #---------------------------------------------------------------------
  # Bulk potentials (bare and screened)
  #---------------------------------------------------------------------

  def _build_realspace_potential(self, Rvec, wanfuncs, w_of_r,
                                 out_file, dataset, label):
    """
    W[R, n1, n3] = w_of_r(r, rows), with r the minimum-image distance
    |R + t_n3 - t_n1|, computed block by block and written to out_file.
      w_of_r(r, rows): r has shape (len(rows), num_wan) -- orbitals `rows`
                       (a slice) against all orbitals; returns the potential
                       for those pairs (same shape).
    Parallelisation: over R if num_Rvec > num_wan**2, else over n1.
    Rows are handled in blocks of ROW_CHUNK so that temporary memory stays
    ~100 B x ROW_CHUNK x num_wan.
    """
    num_Rvec  = Rvec.shape[0]
    num_wan   = wanfuncs.shape[0]
    pos       = np.asarray(wanfuncs[:, 3:6], dtype=float)
    Rvec      = np.asarray(Rvec[:, :3], dtype=float)
    ROW_CHUNK = 512

    def rows_block(R, row_start, row_end):
      """Potential between orbitals row_start:row_end and all orbitals, for one R."""
      W = np.empty((row_end - row_start, num_wan), dtype=float)
      for c0 in range(row_start, row_end, ROW_CHUNK):
        c1 = min(c0 + ROW_CHUNK, row_end)
        r  = self.get_dist(R, pos[c0:c1, None, :], pos[None, :, :])
        W[c0 - row_start:c1 - row_start] = w_of_r(r, slice(c0, c1))
      return W

    if num_Rvec > num_wan**2:
      start, end = self.distribute_full(num_Rvec, rank, size)
      Vr_local   = np.zeros((end - start, num_wan, num_wan), dtype=float)
      for local_i, i in enumerate(range(start, end)):
        Vr_local[local_i] = rows_block(Rvec[i], 0, num_wan)
    else:
      # Parallelize only over n1_m dimension
      start, end = self.distribute_full(num_wan, rank, size)
      Vr_local   = np.zeros((num_Rvec, end - start, num_wan), dtype=float)
      for i in range(num_Rvec):
        Vr_local[i] = rows_block(Rvec[i], start, end)
    send_data = (np.arange(start, end, dtype=np.int32), Vr_local)

    # Gather chunks at root and write
    all_data = comm.gather(send_data, root=root)
    if rank == root:
      Vr_full = np.zeros((num_Rvec, num_wan, num_wan), dtype=float)
      for indices, chunk in all_data:
        if num_Rvec > num_wan**2:
          Vr_full[indices, :, :] = chunk
        else:
          Vr_full[:, indices, :] = chunk
      with h5py.File(out_file, "w") as fh:
        fh.create_dataset(dataset, data=Vr_full)
      print_f(f"{label} written to {out_file}")
    return None


  #---------------------------------------------------------------------
  # Bulk potentials (bare and screened)
  #---------------------------------------------------------------------
  def coulomb_bulk_analytic(self, Rvec, wanfuncs, a0):
    """
    Unscreened Coulomb potential for a bulk (3D periodic) crystal; single
    uniform medium, no layers and no substrate (exchange term):
      V(r) = -e^2/(4 pi eps_0 max(r, a0))
    Writes Bare_coulomb.hdf5, dataset "V".
    """
    self._bulk_coulomb(Rvec, wanfuncs, a0, epsilon=1.0,
                       out_file="Bare_coulomb.hdf5", dataset="V",
                       label="Unscreened Coulomb potential (bulk)")
    return None


  def screened_bulk_analytic(self, Rvec, wanfuncs, epsilon_inf, a0):
    """
    Screened Coulomb potential for a bulk (3D periodic) crystal; electronic
    screening only (direct term):
      W(r) = -e^2/(4 pi eps_0 epsilon_inf max(r, a0))
    Writes Screened_coulomb.hdf5, dataset "W".
    """
    self._bulk_coulomb(Rvec, wanfuncs, a0, epsilon=epsilon_inf,
                       out_file="Screened_coulomb.hdf5", dataset="W",
                       label=f"Screened Coulomb potential (bulk, "
                             f"epsilon_inf = {epsilon_inf})")
    return None


  def _bulk_coulomb(self, Rvec, wanfuncs, a0, epsilon, out_file, dataset, label):
    """
    Shared formula for the bulk potentials: V(r) = -f / (epsilon max(r, a0)).
    r <= a0 uses r = a0 (on-site term).
    """
    a0      = float(np.atleast_1d(a0)[0])     # accept a number or a one-element list
    epsilon = float(epsilon)
    f       = 14.399645                       # e^2/(4 pi eps_0), eV*Angstrom

    def w_of_r(r, rows):
      return -f / (epsilon * np.maximum(r, a0))

    self._build_realspace_potential(Rvec, wanfuncs, w_of_r, out_file, dataset, label)
    return None