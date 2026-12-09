try:
  from pyelpa import DistributedMatrix
  HAS_ELPA = True
except Exception:
  HAS_ELPA = False

from .mpi_env import comm, size, rank, root, MPI, P     

import os
import shutil
import sys
import time
from functools import partial
from itertools import combinations

import numpy as np
import h5py
from scipy.sparse import issparse
from scipy.spatial import KDTree

from .wan90tobse import *
from .generic_func import *
from .read_yaml import *
from .potential import *
from .dft2bse import *
from .addsoc import *
from .cyfunc import *
from .eigensolvers import dense_eigh, lobpcg_distributed


class BSE(object):
  """
  Construct the BSE matrix, diagonalize, and post-process.
  Note on HDF5 I/O (04/07/2025): 
  In the previous PyMEX package, we used driver='mpio' and collective write. 
  But in many instances, the performance was terrible. As a 
  result, switching to collecting to root node and writing a single 
  file. 
  """

  def __init__(self, inp_file):
    """
    Initializes the attributes
    """
    self.t0 = time.time()

    # --------------------
    # Get input parameters
    # --------------------
    self.inp_file = inp_file 
    self.config = print_yaml(self.inp_file)
    self.restart = self.config.get("restart", {})
    self.check_all()  
    self.check_parallel_layout(self.estimate_memory_from_config())

    #-----------------------------------------------
    # Set up single particle bands and wavefunctions
    #-----------------------------------------------
    # When "tb": eigenvalues and eigenfunctions are 
    #             generated using Wannier90|custom Hamiltonian.
    # NOTE: Custom Hamiltonian still has to have orthogonal basis.
    # Spin: unpolarized/spinorbit -> one channel; polarized -> up and dn
    #       channels, each with its own Wannier90 files.

    self.spin   = self.config["spin"]
    spin_labels = ["up", "dn"] if self.spin == "polarized" else [None]
 
    engine = self.config["bse"][self.config["bse"]["method"]]["engine"]
    if engine == "custom_tb":
      # Custom model: write the missing Wannier90-format files from
      # custom_tb_io (hr_file + geometry_file), then run as engine: wannier90
      self.config["bse"]["wannier_io"] = self._custom_tb_to_wannier_io(spin_labels)
      engine = "wannier90"

    if engine == "wannier90":
      wannier = self.config["bse"]["wannier_io"]
      # One WAN2BSE per spin channel (just one for unpolarized/spinorbit)
      self.wan2bse_spin = []
      for s in spin_labels:
        files = wannier if s is None else wannier[s]
        self.wan2bse_spin.append(WAN2BSE(files["win_file"],
                                         files["hr_file"],
                                         files.get("wsvec_file"),
                                         files["wout_file"]))
      # Geometry (lattice, WF mapping, potential) is shared by all channels
      self.wan2bse = self.wan2bse_spin[0]
 
      # Polarized: both channels must describe the same orbitals in the same cell
      if len(self.wan2bse_spin) > 1:
        up, dn = self.wan2bse_spin
        if up.get_num_wann() != dn.get_num_wann():
          abort_f(f"ERROR: num_wann differs between spin up ({up.get_num_wann()}) and "
                  f"spin dn ({dn.get_num_wann()}). Aborting...")
        if not np.allclose(up.get_lattice(), dn.get_lattice(), atol=1e-6):
          abort_f("ERROR: lattice vectors differ between spin up and spin dn files. Aborting...")
    else:
      abort_f(f"ERROR: BSE engine '{engine}' not implemented yet. Work in progress. Aborting...")

    if self.config["bse"]["method"] == "tb":
      self._setup_tb()
    if rank == root:
      print_f("Received single-particle eigenvalues and Cnmk's")

      print_f(f"Time spent so far: {time.time() - self.t0:.4f} secs.\n")
     
    #---------------------------------------------------------------------
    # Set up electron-hole interactions (Screened Coulomb + Bare Coulomb)
    #---------------------------------------------------------------------
    # Electron-Hole interaction/potential
    # if tb: self.kvec is set though _setup_tb()
    engine = self.config["bse"]["tb"]["engine"]
    kgrid  = self.config["bse"]["tb"]["kgrid"]

    self.material = self.config["material"]
    if rank == root:
      print_f(f"Material dimensionality: {self.material}")

    if engine in ("wannier90", "custom_tb"):
      # Lattice, WF mapping and potential from the Wannier90 files
      using_mlwf = self.config["bse"]["wannier_io"].get("using_mlwf", False)
      self.A = self.wan2bse.get_lattice()
      if not hasattr(self, "wanfuncs"):
        self.map_wannier_functions()

      # One potential is built from the shared
      # geometry (self.wan2bse = first channel); check the channels agree.
      self._check_spin_channels_share_geometry()
      self.potential = POTENTIAL(self.wan2bse, self.material, kgrid=kgrid,
                                 using_mlwf=using_mlwf)
    else:
      # custom_tb: lattice, orbital mapping and potential from its own reader
      # (to be added: set self.A, self.wanfuncs and self.potential here)
      abort_f(f"ERROR: electron-hole set-up for engine '{engine}' not implemented yet. Aborting...")


    # R for weighted Fourier sums (potentials, BSE kernel). Wigner-Seitz cell of
    # the supercell, weights 1/N_deg -> V(Q) Hermitian for any Q
    self.Rvec, self.weight_Rvec = self.potential.get_Rvec_ws()
    # R for the real-space exciton wavefunctions. One per cell, no weights
    self.Rvec_wfn = self.potential.get_Rvec()
    if rank == root:
      print_f("Writing Supercell lattice vectors (Angstrom)")
      np.savetxt("Rvec_ws.txt", self.Rvec, fmt="%.8f")                       
      np.savetxt("Weight_Rvec.txt", self.weight_Rvec, fmt="%.8f")   
      # For post-processing (pp.py), written here so they exist without get_exciton_wfn
      np.savetxt("Rvec.txt", self.Rvec_wfn, fmt="%.8f")
      np.savetxt("pos_wf.txt", self.wanfuncs, fmt="%.8f")     


    # Construct potential files from scratch
    if (not self.pot_files_exist() or
        self.restart == "from_scratch"):
      pot_in_r = self.config.get("eh_interaction", {}).get("space", {})
      if pot_in_r == "real":
        if rank == root:
          print_f("Using real-space potentials for el-hole interaction.")
        self.get_potential_in_realspace()
      else:
        abort_f(f"{pot_in_r}-space not implemented yet. Exiting...")

    if rank == root:      
      print_f("El-Hole potential in real-space is done.")
      print_f(f"Time spent so far: {time.time() - self.t0:.3f} secs.\n")

    # ---------------- Set up Done -------------
    # -----x----x-----x-----x-----x-----x----x--


  def get_precomputed_potential(self):
    """
    Get the precomputed electron-hole potential
    """
    if getattr(self, '_potential_loaded', False):
      return
    add_direct = self.config.get("eh_interaction", {}).get("include", 
                                {}).get("direct", {})
    add_exchange = self.config.get("eh_interaction", {}).get("include", 
                          {}).get("exchange", {})
    screened_exchange = self.config.get("eh_interaction", {}).get("include",
                          {}).get("screen_exchange", {})

    # Load Direct term 
    if add_direct:
      self.V_r_keld = self.load_and_distribute_hdf5_array(
        "Screened_coulomb.hdf5", "W")
    else:
      self.V_r_keld = np.zeros((self.Rvec.shape[0],
                        self.wanfuncs.shape[0],
                        self.wanfuncs.shape[0]),
                        dtype=float)
    # Load Exchange term
    if add_exchange:
      if not screened_exchange:
        self.V_r_coul = self.load_and_distribute_hdf5_array(
          "Bare_coulomb.hdf5", "V")
      else:
        self.V_r_coul = self.V_r_keld
    else:
      self.V_r_coul = np.zeros((self.V_r_keld.shape))

    # Stored potentials must match the current R set and sites
    # (e.g. an old file built with get_Rvec instead of get_Rvec_ws)
    expected = (self.Rvec.shape[0], self.wanfuncs.shape[0], self.wanfuncs.shape[0])
    for label, arr, fname in (("W", self.V_r_keld, "Screened_coulomb.hdf5"),
                              ("V", self.V_r_coul, "Bare_coulomb.hdf5")):
      if arr.shape != expected:
        abort_f(f"ERROR: {label} in {fname} has shape {arr.shape}, expected "
                f"{expected} (nR, sites, sites). It was built with a different "
                f"R set or site map; rerun with restart: from_scratch. Aborting...")
    self._potential_loaded = True


  def get_potential_in_realspace(self):
    """
    Get the electron-hole potential in real-space
    """
    add_direct = self.config.get("eh_interaction", {}).get("include",
                                    {}).get("direct", {})
    add_exchange = self.config.get("eh_interaction", {}).get("include",
                              {}).get("exchange", {})
    screened_exchange = self.config.get("eh_interaction", {}).get("include",
                              {}).get("screen_exchange", {})
    params = self.config.get("eh_interaction", {}).get("real", {})

    if add_direct:
      potname = self.setup_potname()
      if potname == "keldysh_monolayer_analytic":
        self.potential.keldysh_monolayer_analytic(self.Rvec,
                                                  self.wanfuncs,
                                                  params["epsilon_t"], params["epsilon_b"],
                                                  num_if_list(params["rho0"]),
                                                  num_if_list(params["a0"]))
      elif potname == "keldysh_multilayer_numeric":
        self.potential.keldysh_multilayer_numeric(self.Rvec,
                                                  self.wanfuncs,
                                                  params["epsilon_t"], params["epsilon_b"],
                                                  list_if_num(params["rho0"]),
                                                  list_if_num(params["a0"]),
                                                  list_if_num(params["zav"]),
                                                  params.get("thickness", 2.5))
      elif potname == "screened_bulk_analytic":
        self.potential.screened_bulk_analytic(self.Rvec,
                                              self.wanfuncs,
                                              params["epsilon_inf"],
                                              list_if_num(params["a0"]))
      else:
        if rank == root:
          print_f(f"Potential '{potname}' not implemented yet.")
          print_f("Exiting...")
        comm.Abort(1)

    if add_exchange:
      if not screened_exchange:
        exname = params.get("exchange", "coulomb_layered_analytic")
        if exname == "coulomb_layered_analytic":
          self.potential.coulomb_layered_analytic(self.Rvec,
                                          self.wanfuncs,
                                          params["epsilon_t"], params["epsilon_b"],
                                          list_if_num(params["a0"]),
                                          list_if_num(params["zav"]),
                                          params.get("thickness", 2.5))
        elif exname == "coulomb_bulk_analytic":
          self.potential.coulomb_bulk_analytic(self.Rvec,
                                          self.wanfuncs,
                                          list_if_num(params["a0"]))
        else:
          if rank == root:
            print_f(f"Exchange potential '{exname}' not implemented yet.")
            print_f("Exiting...")
          comm.Abort(1)


  def setup_potname(self):
    """
    Set up potential name for the real-space electron-hole
    screened potential.
    New style:       real.direct  (the function name itself)
    Published style: real.potential + real.layer + real.type (deprecated)
    """
    cfg = self.config.get("eh_interaction", {}).get("real", {})
    if "direct" in cfg:
      return cfg["direct"]
    potname_1 = cfg.get("potential", "")
    potname_2 = cfg.get("layer", "")
    potname_3 = cfg.get("type", "")
    potname = f"{potname_1}_{potname_2}_{potname_3}"
    if rank == root:
      print_f("Note: 'potential/layer/type' is deprecated; use "
              f"'direct: {potname}' instead.")
    return potname


  def _custom_tb_to_wannier_io(self, spin_labels):
    """
    engine: custom_tb -> a wannier_io block.
    custom_tb_io gives hr_file (or up:/dn: hr_file) and geometry_file. The
    missing .win, .wout and _wsvec.dat are written next to each hr_file
    (on root) by preprocess_custom.preprocess; the rest of PyMEX then runs
    exactly as engine: wannier90.
    """
    from .preprocess_custom import preprocess
    cio   = self.config["bse"]["custom_tb_io"]
    kgrid = tuple(self.config["bse"]["tb"]["kgrid"])
    wannier = {"wf_location": cio.get("wf_location"), "using_mlwf": False}
    for s in spin_labels:
      hr_file = cio["hr_file"] if s is None else cio[s]["hr_file"]
      files = None
      if rank == root:
        try:
          files = preprocess(hr_file, cio["geometry_file"], kgrid)
        except SystemExit as e:
          abort_f(f"{e} Aborting...")
      files = comm.bcast(files, root=root)
      if s is None:
        wannier.update(files)
      else:
        wannier[s] = files
    return wannier


  def map_wannier_functions(self):
    """
    Wannier functions mapping (through Wannier90 io)
    """
    wf_loc = self.config.get("bse", {}).get("wannier_io", {}
                                            ).get("wf_location")
    using_mlwf = self.config.get("bse", {}).get("wannier_io", {}
                                             ).get("using_mlwf", False)
    
    # Defaults
    if not isinstance(wf_loc, str) or wf_loc.strip() == "":
      wf_loc = "atom_centered"    
    self.wanfuncs = self.wan2bse.map_WF(using_mlwf=using_mlwf,
                                        mode=wf_loc)
    if rank == root: 
      print_f()
      print_f(f"Mapped Wannier functions with {wf_loc} method.")
      if using_mlwf:
        print_f("Final positions of Wannier functions include MLWF centers.")        


  def print_self_vars_with_memory(self):
    """
    Take a look at what is "self"
    """
    for name, value in vars(self).items():
      if isinstance(value, np.ndarray):
        size_bytes = value.nbytes
      else:
        size_bytes = sys.getsizeof(value)
      size_mb = size_bytes / (1024**2)  # bytes to MB
      print_f(f"{name}: {type(value)} - approx. {size_mb:.2f} MB")


  def _set_spin_channel(self, s, label):
    """
    Select spin channel s (label 'up'/'dn', or None for a single channel):
    its Hamiltonian source, its file-name tag and its band window.
    """
    self.wan2bse     = self.wan2bse_spin[s]
    self._spin_label = label
    self._spin_tag   = "" if label is None else f"_{label}"
 
 
  def _tbf(self, name):
    """
    File name for the current spin channel, tag placed before '_tb':
    'H_k_tb.hdf5' -> 'H_k_up_tb.hdf5'. Names without '_tb' get the tag
    before the extension. Unchanged for a single channel.
    """
    tag = getattr(self, "_spin_tag", "")
    if not tag:
      return name
    stem, ext = os.path.splitext(name)
    head, sep, tail = stem.rpartition("_tb")
    if sep:
      return f"{head}{tag}_tb{tail}{ext}"
    return f"{stem}{tag}{ext}"
 
 
  def _bands(self):
    """
    Band window (vb_idx, cb_idx) for the current spin channel.
    Polarized inputs may give bands per spin (up:/dn:); otherwise
    the same window is used for every channel.
    """
    bands = self.config["bse"]["tb"]["bands"]
    label = getattr(self, "_spin_label", None)
    if label is not None and label in bands:
      return bands[label]
    return bands
 
 
  def _setup_tb(self):
    """
    Compute Eigenvalues and eigenvectors for TB set up, for every spin
    channel (one for unpolarized/spinorbit, up and dn for polarized).
    Hamiltonian in real-space is constructed from i/o of Wannier90.
    Note on memory consumption (C_nm_k at each Q): 
    total elements = nQ * num_orb * num_orb * nk
    if nQ=1,num_orb=8000, nk=9, the memory required is:
      1 * 8000 * 8000 * 9 * 16 bytes ~ 9 GB.
    Overall, we need 2*C_nm_k and 2*E_vk memory for this i.e., in the above example,
    we would need approximately 18 GB. The memorey required to store eigenvalues are small.
    Results per channel: self.E_vk_spin[s], self.C_nv_k_spin[s],
    self.E_ckplusQ_spin[s], self.C_nc_kplusQ_spin[s]. For a single channel,
    self.E_vk, self.C_nv_k, self.E_ckplusQ, self.C_nc_kplusQ are set as before.
    """
    if getattr(self, '_tb_setup_done', False):
      return
    
    # k and k+Q points (shared by all spin channels)
    self.kvec = self.set_kgrid_tb()
    # self.kvec = self.set_kgrid_tb_gamma_centered()
    
    hspoints = self.config.get("bse", {}).get("qpoints", {}).get("hspoints", {})
    numpoints_per_segment = self.config.get("bse", {}).get("qpoints", {}
                                           ).get("num_points", {})
    Qvec = self.get_interpolated_points(hspoints, numpoints_per_segment)
 
    # One pass per spin channel
    spin_labels = ["up", "dn"] if self.spin == "polarized" else [None]
    self.E_vk_spin, self.C_nv_k_spin = [], []
    self.E_ckplusQ_spin, self.C_nc_kplusQ_spin = [], []
    for s, label in enumerate(spin_labels):
      self._set_spin_channel(s, label)
      if rank == root and label is not None:
        print_f(f"----- Spin channel: {label} -----")
      self._setup_tb_channel(Qvec)
      self.E_vk_spin.append(self.E_vk)
      self.C_nv_k_spin.append(self.C_nv_k)
      self.E_ckplusQ_spin.append(self.E_ckplusQ)
      self.C_nc_kplusQ_spin.append(self.C_nc_kplusQ)
 
    # Back to the first channel (shared geometry, default file names)
    self._set_spin_channel(0, spin_labels[0])
    self.E_vk, self.C_nv_k = self.E_vk_spin[0], self.C_nv_k_spin[0]
    self.E_ckplusQ, self.C_nc_kplusQ = self.E_ckplusQ_spin[0], self.C_nc_kplusQ_spin[0]
    self._tb_setup_done = True
 
 
  def _setup_tb_channel(self, Qvec):
    """
    TB eigenvalues/eigenvectors of the current spin channel
    (the former body of _setup_tb). Sets self.E_vk, self.C_nv_k,
    self.E_ckplusQ, self.C_nc_kplusQ.
    """
    if np.allclose(Qvec, 0, atol=1e-8):
      if rank == root:
        print_f("Q=0 exciton momentum calculation!")
        print_f("Will compute tight binding eigenvalues and eigenvectors with k-grid")
        print_f("Please wait...")
      # To compute the eigenvalues or eigenvectors or load 
      if (not self.tb_files_at_kgrid_exist() or
          self.restart == "from_scratch"):
        self._get_tb_solution_at_kgrid()
 
      self.E_vk   = self.get_E_vk()
      self.C_nv_k = self.get_C_nv_k()
 
      tb_config = self.config.get("bse", {}).get("tb", {})
      shift     = tb_config.get("gamma_k_shift")
      wannier_io_config = self.config.get("bse", {}).get("wannier_io", {})
      wf_location       = wannier_io_config.get("wf_location", None)
      if not hasattr(self, 'wanfuncs'):
        self.map_wannier_functions()
 
      # Gamma-K shift is a single-channel hack: unpolarized only
      # (check_bse stops other spin modes that set gamma_k_shift)
      if shift and self.spin == "unpolarized":
        if wf_location == "atom_centered":
          if rank == root:
            print_f(f"Shifting d-character bands at folded Gamma up by {shift} eV.")
            print_f(f"Make sure you know what you are doing!")
 
          bands_shifted_file = "bands_shifted.npy"
          # Reuse saved shifted bands, unless restarting from scratch
          reuse = False
          if rank == root and self.restart != "from_scratch" and os.path.isfile(bands_shifted_file):
            E_vk_loaded = np.load(bands_shifted_file)
            # Saved bands must match the current band window and k-grid
            if E_vk_loaded.shape == self.E_vk.shape:
              reuse = True
            else:
              print_f(f"'{bands_shifted_file}' has shape {E_vk_loaded.shape}, expected "
                      f"{self.E_vk.shape}. Recomputing.")
          reuse = comm.bcast(reuse, root=root)
 
          if reuse:
            if rank == root:
              print_f(f"Found '{bands_shifted_file}', loading pre-computed shifted bands.")
            else:
              E_vk_loaded = None
            self.E_vk = comm.bcast(E_vk_loaded, root=root)
            if rank == root:
              print_f(f"Done loading and broadcasting '{bands_shifted_file}'.")
          else:
            self.E_vk = self.selective_gamma_k_shift(self.C_nv_k, self.E_vk,
                                                    self.wanfuncs, shift)
 
          comm.Barrier()  # inside atom_centered block, covers both branches
 
        else:
          if rank == root:
            print_f(f"WARNING: gamma_K_shift is set to {shift} eV but "
                    f"wf_location = '{wf_location}' — shift requires "
                    f"wf_location: atom_centered. Skipping shift.")
 
      # Note that Q=0
      self.E_ckplusQ = np.expand_dims(self.get_E_ck(), axis=0)
      self.C_nc_kplusQ = np.expand_dims(self.get_C_nc_k(), axis=0)
 
    else:
      # gamma_k_shift adjusts the k-grid bands of a Q = 0 run only
      if self.config.get("bse", {}).get("tb", {}).get("gamma_k_shift"):
        abort_f("ERROR: gamma_k_shift is only supported for Q = 0. Remove it, or use "
                "hspoints: [[0.0, 0.0, 0.0]]. Aborting...")
      if rank == root:
        print_f("Calculations involve finite Q exciton.")
        print_f("Will compute tight binding eigenvalues and eigenvectors with k+Q grid")
        print_f("Please wait...")
      if (not self.tb_files_at_kplusQgrid_exist() or 
          self.restart == "from_scratch"):
        self._get_tb_solution_at_kplusQgrid(Qvec)
      # Valence bands at k (and H_k, grad H_k for the optical step) come from the k-grid files
      if (not self.tb_files_at_kgrid_exist() or
          self.restart == "from_scratch"):
        self._get_tb_solution_at_kgrid()
      self.E_vk = self.get_E_vk()
      self.C_nv_k = self.get_C_nv_k()
      # Note that Q contains non-zero vectors
      self.E_ckplusQ = self.get_E_ckplusQ()
      self.C_nc_kplusQ = self.get_C_nc_kplusQ()
    
    #------------------------------
    # Note: Adding a rigid shift
    #------------------------------
    cb_shift = self.config.get("bse", {}).get("tb", {}).get("cb_shift", 0.0)  # rigid CB shift (eV)
    if rank == root:
      print_f(f"Rigid CB shift will be applied: {cb_shift} eV")
      print_f(f"before shift: min(E_ckplusQ) = {np.min(self.E_ckplusQ):.4f} eV, max(E_ckplusQ) = {np.max(self.E_ckplusQ):.4f} eV")
    self.E_ckplusQ += cb_shift
    if rank == root:
      print_f(f"after shift: min(E_ckplusQ) = {np.min(self.E_ckplusQ):.4f} eV, max(E_ckplusQ) = {np.max(self.E_ckplusQ):.4f} eV")


  def pot_files_exist(self):
    """
    Check if the potential files have already been computed.
    If computed and not corrupt then return True.
    """
    files = []
    add_direct = self.config.get("eh_interaction", {}).get("include",
                                {}).get("direct", {})
    add_exchange = self.config.get("eh_interaction", {}).get("include",
                          {}).get("exchange", {})
    screened_exchange = self.config.get("eh_interaction", {}).get("include",
                          {}).get("screen_exchange", {})
    if add_direct:
      files.append(("Screened_coulomb.hdf5", "W"))
    if add_exchange and not screened_exchange:
      files.append(("Bare_coulomb.hdf5", "V"))

    for fname, dset in files:
      if not os.path.exists(fname):
        return False
      try:
        with h5py.File(fname, "r") as f:
          if dset not in f:
            return False
      except OSError:
        return False
    return True

  def tb_files_at_kgrid_exist(self):
    """
    Check if the tb files have already been computed.
    If computed and not corrupt then return True.
    """
    for fname, dset in [("Eigval_k_tb.hdf5", "Eigenvalues"),
                        ("Eigvec_k_tb.hdf5", "Eigenvectors")]:
      fname = self._tbf(fname)           # spin-channel file name
      if not os.path.exists(fname):
        return False
      try:
        with h5py.File(fname, "r") as f:
          if dset not in f:
            return False
      except OSError:
        return False
    return True


  def selective_gamma_k_shift(self, C_nv_k, E_vk, wanfuncs, shift):
    """
    Wannier90-specific version of the Gamma-K shift.
    Exploits fixed Wannier90 d-orbital ordering (dz2, dxz, dyz, dx2-y2, dxy)
    to directly compare dx2-y2+dxy vs dz2+dxz+dyz summed over all atoms
    per layer. At each k-point the top n_shift bands by two_dom-rest score
    are shifted, provided the score exceeds score_tol.
    If n_shift is None, all bands are scored and eligible for shifting.
    """
    n_shift    = self.config.get("bse", {}).get("tb", {}).get("num_shifts_per_k", None)
    score_tol  = self.config.get("bse", {}).get("tb", {}).get("shift_score_tol", 0.1)
    zav        = list_if_num(self.config.get("eh_interaction", {}).get("real", {}).get("zav", []))

    zav        = np.array(zav)
    z_tol      = 1.0
    n_layers   = len(zav)

    if rank == root and n_shift is None:
      print_f("num_shifts_per_k not set — scoring all bands per k-point.")

    shell_sizes   = (wanfuncs[:, 2] - wanfuncs[:, 1]).astype(int)
    d_shell_idx   = np.where(shell_sizes == 5)[0]
    d_atom_shells = [
      np.arange(wanfuncs[i, 1], wanfuncs[i, 2]).astype(int)
      for i in d_shell_idx
    ]
    d_atom_z = wanfuncs[d_shell_idx, 5]

    if len(d_atom_shells) == 0:
      if rank == root:
        print_f("ERROR: could not identify d orbital indices. Check wanfuncs format.")
      comm.Abort(1)

    layer_atoms = [[] for _ in range(n_layers)]
    for atom_i, z in enumerate(d_atom_z):
      for l, z_l in enumerate(zav):
        if np.abs(z - z_l) < z_tol:
          layer_atoms[l].append(atom_i)
          break

    # if rank == root:
    #   for l, atoms in enumerate(layer_atoms):
    #     print_f(f"Layer {l} (zav={zav[l]:.3f} Å): atoms {atoms}")

    n_val, n_kpts = E_vk.shape
    E_vk_shifted  = E_vk.copy()

    for k in range(n_kpts):
      scores = np.zeros(n_val)
      for v in range(n_val):
        best_score = -np.inf
        for l, atoms in enumerate(layer_atoms):
          layer_two_dom = 0.0
          layer_rest    = 0.0
          for atom_i in atoms:
            d_idx             = d_atom_shells[atom_i]
            d_orbital_weights = np.abs(C_nv_k[d_idx, v, k])**2
            layer_two_dom    += d_orbital_weights[3] + d_orbital_weights[4]
            layer_rest       += d_orbital_weights[0] + d_orbital_weights[1] + d_orbital_weights[2]
          best_score = max(best_score, layer_two_dom - layer_rest)
        scores[v] = best_score

      top_n = np.argsort(scores)[::-1][:n_shift]

      for v in top_n:
        if scores[v] > score_tol:
          E_vk_shifted[v, k] += shift
          status = "SHIFT"
        elif scores[v] > 0:
          status = "skip (weak)"
        else:
          status = "skip (neg)"
        # if rank == root:
        #   print_f(f"v={v:3d} k={k:3d} | score={scores[v]:.4f} → {status}")

    if rank == root:
      np.save("bands_unshifted.npy", E_vk)
      np.save("bands_shifted.npy",   E_vk_shifted)

    return E_vk_shifted


  def tb_files_at_kplusQgrid_exist(self):
    """
    Check if the tb files have already been computed.
    If computed and not corrupt then return True.
    """
    for fname, dset in [("Eigval_kplusQ_tb.hdf5", "Eigenvalues"),
                        ("Eigvec_kplusQ_tb.hdf5", "Eigenvectors")]:
      fname = self._tbf(fname)           # spin-channel file name
      if not os.path.exists(fname):
        return False
      try:
        with h5py.File(fname, "r") as f:
          if dset not in f or not f.attrs.get("complete", False):
            return False
      except OSError:
        return False
    return True


  def _chunk_send_Cnmk(self, arr, dest, chunk_wann=100, chunk_axis=0):
    n = arr.shape[chunk_axis]
    for start in range(0, n, chunk_wann):
      end = min(start + chunk_wann, n)
      slc = [slice(None)] * arr.ndim
      slc[chunk_axis] = slice(start, end)
      comm.Send(np.ascontiguousarray(arr[tuple(slc)]), dest=dest, tag=0)


  def _chunk_recv_Cnmk(self, shape, dtype, source, chunk_wann=100, chunk_axis=0):
    arr = np.empty(shape, dtype=dtype)
    n = shape[chunk_axis]
    for start in range(0, n, chunk_wann):
      end = min(start + chunk_wann, n)
      chunk_shape = list(shape)
      chunk_shape[chunk_axis] = end - start
      buf = np.empty(chunk_shape, dtype=dtype)
      comm.Recv(buf, source=source, tag=0)
      slc = [slice(None)] * len(shape)
      slc[chunk_axis] = slice(start, end)
      arr[tuple(slc)] = buf
    return arr


  def _get_tb_solution_at_kgrid(self):
    """
    Compute tight-binding eigenvalues and eigenvectors at all k-points.

    Memory footprint (num_wann=10000, num_k=10):
      local arrays per rank  : num_wann^2 x my_count x 16 bytes ~ few GB
      global arrays on root  : eigvec/H_k ~ 16 GB each,
                              grad_H_k   ~ 48 GB
      => root requires ~81 GB; all other ranks hold only their local slice.

    MPI strategy — serialised chunked Send/Recv:
      Root issues a tag-99 green-light to each rank r before receiving from
      it. Ranks block on comm.recv(tag=99) and only then post their Sends.
      This ensures at most one rank has live OFI rendezvous state at a time,
      eliminating the "OFI rendezvous resource exhaustion" warning that
      occurred when all N-1 ranks posted simultaneously.

      Within each rank's transfer, large arrays are chunked along wann axis 0
      (CHUNK_WANN=100 rows) to keep individual messages at ~32 MB (eigvec/H_k)
      or ~96 MB (grad_H_k). eigval (~160 KB total) is sent unchunked.

    HDF5 output (root only):
      gzip level 4 reduces on-disk size by 2-5x. Downstream readers need
      no changes — HDF5 decompresses transparently on any slice access.
      chunks= is required by HDF5 to enable compression.
    """
    CHUNK_WANN = 100

    set_Ez = self.config.get("bse", {}).get("tb", {}).get("electric_field_z", None)
    if not hasattr(self, 'wanfuncs'):
      self.map_wannier_functions()
    if set_Ez is not None and rank == root:
      print_f(f"Vertical electric field applied: {set_Ez} eV/Å")

    num_kpt  = len(self.kvec)
    dim      = 3
    num_wann = self.wan2bse.get_num_wann()

    my_start, my_end = self.distribute_full(num_kpt, rank, size)
    my_count = max(0, my_end - my_start)

    if my_count > 0:
      local_eigval      = np.zeros((num_wann,           my_count),      dtype=np.float64)
      local_eigvec      = np.zeros((num_wann, num_wann, my_count),      dtype=np.complex128)
      local_h_ab_k      = np.zeros((num_wann, num_wann, my_count),      dtype=np.complex128)
      local_grad_h_ab_k = np.zeros((num_wann, num_wann, my_count, dim), dtype=np.complex128)

      for i, ikpt in enumerate(range(my_start, my_end)):
        kpt = self.kvec[ikpt]
        try:
          H_k, Grad_H_k = self.get_Hk_at_kpt(kpt, Ez=set_Ez, map_wf=self.wanfuncs)
        except Exception as e:
          print_f(f"[Rank {rank}] get_Hk_at_kpt failed at ikpt={ikpt}: {e}")
          comm.Abort(1)
        H_k      = H_k.reshape((num_wann, num_wann))
        Grad_H_k = Grad_H_k.reshape((num_wann, num_wann, dim))
        self.is_hermitian(H_k)
        eigval, eigvec = np.linalg.eigh(H_k)
        local_eigval[:,    i]         = eigval
        local_eigvec[:, :, i]         = eigvec
        local_h_ab_k[:, :, i]         = H_k
        local_grad_h_ab_k[:, :, i, :] = Grad_H_k
    else:
      local_eigval = local_eigvec = local_h_ab_k = local_grad_h_ab_k = None

    if rank == root:
      global_eigval      = np.zeros((num_wann,           num_kpt),      dtype=np.float64)
      global_eigvec      = np.zeros((num_wann, num_wann, num_kpt),      dtype=np.complex128)
      global_h_ab_k      = np.zeros((num_wann, num_wann, num_kpt),      dtype=np.complex128)
      global_grad_h_ab_k = np.zeros((num_wann, num_wann, num_kpt, dim), dtype=np.complex128)

      if my_count > 0:
        global_eigval[:,    my_start:my_end]          = local_eigval
        global_eigvec[:, :, my_start:my_end]          = local_eigvec
        global_h_ab_k[:, :, my_start:my_end]          = local_h_ab_k
        global_grad_h_ab_k[:, :, my_start:my_end, :] = local_grad_h_ab_k

      for r in range(size):
        if r == root:
          continue
        r_start, r_end = self.distribute_full(num_kpt, r, size)
        r_count = max(0, r_end - r_start)
        if r_count == 0:
          continue

        comm.send(None, dest=r, tag=99)

        recv_val = np.empty((num_wann, r_count), dtype=np.float64)
        comm.Recv(recv_val, source=r, tag=0)
        global_eigval[:, r_start:r_end] = recv_val

        global_eigvec[:, :, r_start:r_end] = self._chunk_recv_Cnmk(
          shape=(num_wann, num_wann, r_count),
          dtype=np.complex128, source=r,
          chunk_wann=CHUNK_WANN, chunk_axis=0,
        )
        global_h_ab_k[:, :, r_start:r_end] = self._chunk_recv_Cnmk(
          shape=(num_wann, num_wann, r_count),
          dtype=np.complex128, source=r,
          chunk_wann=CHUNK_WANN, chunk_axis=0,
        )
        global_grad_h_ab_k[:, :, r_start:r_end, :] = self._chunk_recv_Cnmk(
          shape=(num_wann, num_wann, r_count, dim),
          dtype=np.complex128, source=r,
          chunk_wann=CHUNK_WANN, chunk_axis=0,
        )

    else:
      if my_count > 0:
        comm.recv(source=root, tag=99)

        comm.Send(local_eigval, dest=root, tag=0)
        self._chunk_send_Cnmk(local_eigvec,      dest=root, chunk_wann=CHUNK_WANN, chunk_axis=0)
        self._chunk_send_Cnmk(local_h_ab_k,      dest=root, chunk_wann=CHUNK_WANN, chunk_axis=0)
        self._chunk_send_Cnmk(local_grad_h_ab_k, dest=root, chunk_wann=CHUNK_WANN, chunk_axis=0)

    if rank == root:
      try:
        c_w = min(64, num_wann)
        c_k = min(64, num_kpt)
        with h5py.File(self._tbf("Eigval_k_tb.hdf5"),    "w") as f_val,  \
            h5py.File(self._tbf("Eigvec_k_tb.hdf5"),    "w") as f_vec,  \
            h5py.File(self._tbf("H_k_tb.hdf5"),         "w") as f_hmat, \
            h5py.File(self._tbf("Grad_H_k_tb.hdf5"),    "w") as f_grad_hmat:
          f_val.create_dataset(
            "Eigenvalues",             data=global_eigval,
            chunks=(c_w, c_k),         compression="gzip", compression_opts=4)
          f_vec.create_dataset(
            "Eigenvectors",            data=global_eigvec,
            chunks=(c_w, c_w, c_k),    compression="gzip", compression_opts=4)
          f_hmat.create_dataset(
            "TB_Hamiltonian",          data=global_h_ab_k,
            chunks=(c_w, c_w, c_k),    compression="gzip", compression_opts=4)
          f_grad_hmat.create_dataset(
            "TB_Gradient_Hamiltonian", data=global_grad_h_ab_k,
            chunks=(c_w, c_w, c_k, dim), compression="gzip", compression_opts=4)
          print_f("TB solution written to HDF5 (gzip level 4)")
      except Exception as e:
        print_f(f"[Rank {rank}] HDF5 write failed: {e}")
        comm.Abort(1)


  def _get_tb_solution_at_kplusQgrid(self, Qvec):
    """
    Compute tight-binding eigenvalues and eigenvectors at k+Q points.
    Only eigenvalues/eigenvectors are kept: H(k+Q) and grad H(k+Q) are not
    needed (the optical step uses H_k, grad H_k at Q = 0 from the k-grid).

    One Q at a time: every rank solves its k-points for this Q, root
    receives them rank by rank and writes them straight into the HDF5 file.
    Root never holds a full Q (or all Q) in memory:
      per rank : num_wann^2 x my_count x 16 bytes (one Q)
      root     : the same, plus one received rank block at a time

    MPI strategy — as in _get_tb_solution_at_kgrid: root green-lights each
    rank (tag=99) before receiving; eigenvectors are chunked along wann axis 0.

    HDF5 output (root only): gzip level 4, chunks of one (Q, k) slab, so each
    rank's block is written without rewriting other compressed chunks.
    """
    CHUNK_WANN = 100

    set_Ez = self.config.get("bse", {}).get("tb", {}).get("electric_field_z", None)
    if not hasattr(self, 'wanfuncs'):
      self.map_wannier_functions()
    if set_Ez is not None and rank == root:
      print_f(f"Vertical electric field applied: {set_Ez} eV/Å")

    num_kpt  = len(self.kvec)
    num_wann = self.wan2bse.get_num_wann()

    # k+Q from the same k-grid as self.kvec (Cartesian -> crystal); Q in crystal coordinates
    B            = np.asarray(self.wan2bse.get_reciprocal(), dtype=float)
    kvec_recip   = np.round(self.kvec @ np.linalg.inv(B), 12)
    kplusQ_recip = (Qvec[:, None, :] + kvec_recip[None, :, :]) % 1.0
    kplusQ       = kplusQ_recip @ B
    num_Q        = kplusQ.shape[0]

    my_start, my_end = self.distribute_full(num_kpt, rank, size)
    my_count = max(0, my_end - my_start)

    # Root creates the output datasets once; each Q is written as soon as it is done
    if rank == root:
      c_w = min(64, num_wann)
      try:
        f_val = h5py.File(self._tbf("Eigval_kplusQ_tb.hdf5"), "w")
        f_vec = h5py.File(self._tbf("Eigvec_kplusQ_tb.hdf5"), "w")
        d_val = f_val.create_dataset(
          "Eigenvalues",  shape=(num_Q, num_wann, num_kpt), dtype=np.float64,
          chunks=(1, c_w, 1), compression="gzip", compression_opts=4)
        d_vec = f_vec.create_dataset(
          "Eigenvectors", shape=(num_Q, num_wann, num_wann, num_kpt), dtype=np.complex128,
          chunks=(1, c_w, c_w, 1), compression="gzip", compression_opts=4)
      except Exception as e:
        print_f(f"[Rank {rank}] HDF5 create failed: {e}")
        comm.Abort(1)

    for iQ in range(num_Q):

      # Solve this Q on every rank's k-points
      if my_count > 0:
        local_eigval = np.zeros((num_wann,           my_count), dtype=np.float64)
        local_eigvec = np.zeros((num_wann, num_wann, my_count), dtype=np.complex128)
        for i, ikpt in enumerate(range(my_start, my_end)):
          kpt = kplusQ[iQ, ikpt, :]
          try:
            H_kplusQ, _ = self.get_Hk_at_kpt(kpt, Ez=set_Ez, map_wf=self.wanfuncs)
          except Exception as e:
            print_f(f"[Rank {rank}] get_Hk_at_kpt failed at iQ={iQ}, ikpt={ikpt}: {e}")
            comm.Abort(1)
          H_kplusQ = H_kplusQ.reshape((num_wann, num_wann))
          self.is_hermitian(H_kplusQ)
          eigval, eigvec = np.linalg.eigh(H_kplusQ)
          local_eigval[:, i]    = eigval
          local_eigvec[:, :, i] = eigvec

      # Root writes its own block, then receives and writes each rank's block
      if rank == root:
        if my_count > 0:
          d_val[iQ, :, my_start:my_end]    = local_eigval
          d_vec[iQ, :, :, my_start:my_end] = local_eigvec
        for r in range(size):
          if r == root:
            continue
          r_start, r_end = self.distribute_full(num_kpt, r, size)
          r_count = max(0, r_end - r_start)
          if r_count == 0:
            continue
          comm.send(None, dest=r, tag=99)
          recv_val = np.empty((num_wann, r_count), dtype=np.float64)
          comm.Recv(recv_val, source=r, tag=0)
          d_val[iQ, :, r_start:r_end] = recv_val
          d_vec[iQ, :, :, r_start:r_end] = self._chunk_recv_Cnmk(
            shape=(num_wann, num_wann, r_count),
            dtype=np.complex128, source=r,
            chunk_wann=CHUNK_WANN, chunk_axis=0,
          )
        print_f(f"  k+Q solution: Q {iQ + 1}/{num_Q} written")
      else:
        if my_count > 0:
          comm.recv(source=root, tag=99)
          comm.Send(local_eigval, dest=root, tag=0)
          self._chunk_send_Cnmk(local_eigvec, dest=root, chunk_wann=CHUNK_WANN, chunk_axis=0)

    if rank == root:
      f_val.attrs["complete"] = True        # set only after every Q is written
      f_vec.attrs["complete"] = True
      f_val.close()
      f_vec.close()
      print_f("TB k+Q solution written to HDF5 (gzip level 4)")


  def set_kgrid_tb(self):
    """
    Set up Wannier90-style k-point grids
    """
    kgrid = self.config.get("bse", {}).get("tb", {}).get("kgrid", {})
    # Generate points along each axis: 0, 1/N, 2/N, ..., (N-1)/N
    kx = np.arange(kgrid[0]) / kgrid[0]
    ky = np.arange(kgrid[1]) / kgrid[1]
    kz = np.arange(kgrid[2]) / kgrid[2]

    # Create meshgrid and flatten to get all combinations
    kxv, kyv, kzv = np.meshgrid(kx, ky, kz, indexing='ij')
    kpoints = np.vstack([kxv.ravel(), kyv.ravel(), kzv.ravel()]).T
    B = self.wan2bse.get_reciprocal()
    return kpoints @ B 


  def set_kgrid_tb_gamma_centered(self):
    """
    Set up Gamma-centered k-point grids
    
    For odd N:  includes Gamma point exactly at origin
                e.g., N=5: [-2/5, -1/5, 0, 1/5, 2/5]
    
    For even N: Gamma point is between grid points
                e.g., N=4: [-3/8, -1/8, 1/8, 3/8]
    """
    kgrid = self.config.get("bse", {}).get("tb", {}).get("kgrid", {})
    
    def make_gamma_centered_grid(N):
      """Generate Gamma-centered grid for N points"""
      if N % 2 == 1:  # Odd: Gamma point on grid
        return (np.arange(N) - N // 2) / N
      else:  # Even: Gamma point between grid points
        return (np.arange(N) + 0.5 - N / 2) / N
    
    kx = make_gamma_centered_grid(kgrid[0])
    ky = make_gamma_centered_grid(kgrid[1])
    kz = make_gamma_centered_grid(kgrid[2])
    
    # Create meshgrid and flatten to get all combinations
    kxv, kyv, kzv = np.meshgrid(kx, ky, kz, indexing='ij')
    kpoints = np.vstack([kxv.ravel(), kyv.ravel(), kzv.ravel()]).T
    
    B = self.wan2bse.get_reciprocal()
    return kpoints @ B


  def check_all(self):
    """
    Preparatory safety checks. Always perform them 
    so that compute time is not wasted. Most things
    are not intentionally default. So, the user 
    knows reasonably what is being done.
    """
    width = 70
    # Top-level sections every input must have (keys are lowercased by read_yaml)
    required = ["excitation", "material", "spin", "bse", "eh_interaction",
                "absorption", "system", "diagonalize"]
    if rank == root:
      print_f(f"\n")
      print_f(width*"+")
      print_f("Start of Warning|Error messages".center(width))
      print_f()
      missing = [key for key in required if key not in self.config]
      if missing:
        abort_f(f"ERROR: missing input section(s): {', '.join(missing)}. Aborting...")
      check_excitation(self.config["excitation"])
      check_material(self.config["material"])
      check_spin(self.config["spin"])
      check_bse(self.config["bse"])
      check_tb_io(self.config["bse"], self.config["spin"])
      check_eh_interaction(self.config["eh_interaction"])
      check_absorption(self.config["absorption"])
      check_system(self.config["system"])
      check_diagonalization(self.config["diagonalize"])
      print_f()
      print_f("End of Warning|Error messages".center(width))
      print_f(width*"+")

      print_f()
      print_f("~~~Passed the preliminary checks~~~".center(width))
      print_f()
      print_f("|"+width*"-"+"|")
      print_f(("|"+"Start of OUTPUT".center(width)+"|"))
      print_f("|"+width*"-"+"|")
      print_f()


  def gaussian(self, E, Eex, sigma):
    """
    Gaussian function as a representation of the delta function
    Args:
      E: Energy that's a variable
      Eex: Exciton discrete values
      sigma: Half-width at half-maximum
    Returns:
      Gaussian function value at E
    """
    return np.exp((-(E-Eex)**2.)/(2*sigma**2))* 1/(sigma*np.sqrt(2*np.pi))

  
  def select_Gamma(self):
    """
    Index of Q = 0 in the Q list (bse: qpoints, crystal coordinates).
    Optical spectra and exciton wavefunctions are computed at Q = 0 only,
    so the Q list must contain it.
    """
    qcfg = self.config.get("bse", {}).get("qpoints", {})
    Qvec = self.get_interpolated_points(qcfg.get("hspoints", {}), qcfg.get("num_points", {}))
    Gamma_idx = np.where(np.all(np.abs(Qvec) < 1e-8, axis=1))[0]
    if Gamma_idx.size == 0:
      abort_f("ERROR: Q = 0 is not in bse: qpoints: hspoints. Optical spectra and exciton "
              "wavefunctions need Q = 0; add [0, 0, 0] to the Q list. Aborting...")
    return Gamma_idx[0]


  def load_and_distribute_eigensol(self, filename, target_idx,
                                    chunk_size=10_000_000):
    """
    Load and distribute eigenvals/eigenvecs at the specific target index
    """
    if rank == root:
      print_f(f"Using {filename} to load BSE solutions.")
      try:
        with h5py.File(filename, 'r') as f:
          data = np.array(f[f"Q{target_idx}"])
      except Exception as e:
        abort_f(f"ERROR: cannot read Q{target_idx} from {filename} ({e}). Aborting...")
    else:
      data = None
    shape = comm.bcast(data.shape if rank == root else None, root=root)
    dtype = comm.bcast(data.dtype if rank == root else None, root=root)
    if rank != root:
      data = np.empty(shape, dtype=dtype)

    flat = data.ravel()
    total = flat.size

    for i in range(0, total, chunk_size):
      end = min(i + chunk_size, total)
      comm.Bcast(flat[i:end], root=root)
    return data   


  def get_Hk_at_kpt(self, kpt, Ez=None, map_wf=None):
    """
    Compute H_ab_k with Wannier90 derived Hamiltonian
    at that specific kpt for that specific rank.
    Returns:
      H_ab_k: shape (n_a, n_b, n_k)
      grad_H_ab_k: shape (n_a, n_b, n_k, 3)
    """
    H_ab_k, grad_H_ab_k = self.wan2bse.get_Hk_and_grad_Hk(method="tb", kpt=kpt, Ez=Ez, map_wf=map_wf)
    return H_ab_k, grad_H_ab_k


  def get_Hk_and_grad_Hk_wannier(self):
    """
    Compute H_ab_k and grad_H_ab_k from Wannier functions
    Returns:
      H_ab_k: shape (n_a, n_b, n_k)
      grad_H_ab_k: shape (n_a, n_b, n_k, 3)
    """
    # Get data and metadata at root
    if rank == root:
      H_ab_k, grad_H_ab_k = self.wan2bse.get_Hk_and_grad_Hk(method="dft")
      shape_H = H_ab_k.shape
      dtype_H = H_ab_k.dtype
      shape_grad = grad_H_ab_k.shape
      dtype_grad = grad_H_ab_k.dtype
    else:
      shape_H, dtype_H, shape_grad, dtype_grad = None, None, None, None

    # Broadcast metadata
    shape_H = comm.bcast(shape_H, root=root)
    dtype_H = comm.bcast(dtype_H, root=root)
    shape_grad = comm.bcast(shape_grad, root=root)
    dtype_grad = comm.bcast(dtype_grad, root=root)

    # Allocate arrays on non-root ranks
    if rank != root:
      H_ab_k = np.empty(shape_H, dtype=dtype_H)
      grad_H_ab_k = np.empty(shape_grad, dtype=dtype_grad)

    # Broadcast H_ab_k in chunks
    flat_H = H_ab_k.ravel()
    total_elements_H = flat_H.size
    chunk_size = 10_000_000  # ~80MB for float64

    for i in range(0, total_elements_H, chunk_size):
      end = min(i + chunk_size, total_elements_H)
      comm.Bcast(flat_H[i:end], root=root)

    # Broadcast grad_H_ab_k in chunks
    flat_grad = grad_H_ab_k.ravel()
    total_elements_grad = flat_grad.size

    for i in range(0, total_elements_grad, chunk_size):
      end = min(i + chunk_size, total_elements_grad)
      comm.Bcast(flat_grad[i:end], root=root)

    return H_ab_k, grad_H_ab_k


  def load_Hk_and_grad_Hk(self, Hk_file=None,
                          gradHk_file=None,
                          chunk_size=10_000_000):
    """
    Load and broadcast H_ab_k and grad_H_ab_k mostly for TB.
    Default files are those of the current spin channel.
    """
    Hk_file     = Hk_file     or self._tbf("H_k_tb.hdf5")
    gradHk_file = gradHk_file or self._tbf("Grad_H_k_tb.hdf5")

    if rank == root:
      with h5py.File(Hk_file, "r") as f:
        H_ab_k = f["TB_Hamiltonian"][:]
      with h5py.File(gradHk_file, "r") as f:
        grad_H_ab_k = f["TB_Gradient_Hamiltonian"][:]
      H_shape, H_dtype = H_ab_k.shape, H_ab_k.dtype
      G_shape, G_dtype = grad_H_ab_k.shape, grad_H_ab_k.dtype
    else:
      H_ab_k = grad_H_ab_k = None
      H_shape = G_shape = None
      H_dtype = G_dtype = None

    # Broadcast metadata
    H_shape = comm.bcast(H_shape, root=root)
    H_dtype = comm.bcast(H_dtype, root=root)
    G_shape = comm.bcast(G_shape, root=root)
    G_dtype = comm.bcast(G_dtype, root=root)

    # Allocate memory on non-root ranks
    if rank != root:
      H_ab_k = np.empty(H_shape, dtype=H_dtype)
      grad_H_ab_k = np.empty(G_shape, dtype=G_dtype)

    # Broadcast helper
    def bcast_array(array):
      flat = array.ravel()
      total = flat.size
      for i in range(0, total, chunk_size):
        comm.Bcast(flat[i:i+chunk_size], root=root)
      return array

    # Broadcast actual data
    H_ab_k = bcast_array(H_ab_k)
    grad_H_ab_k = bcast_array(grad_H_ab_k)
    return H_ab_k, grad_H_ab_k


  def _chunked_gather_and_write_H(self, local_data, dset, key, total_Q,
                                  target_memory_gb=0.5,
                                  completion_msg=None):
    import math

    try:
      items     = list(local_data.items()) if local_data else []
      num_items = len(items)

      # ── 1. Broadcast item_shape from first rank that has data ──
      has_data = np.array([1 if num_items > 0 else 0], dtype=np.int32)
      all_has  = np.zeros(size, dtype=np.int32)
      comm.Allgather(has_data, all_has)
      src_rank = int(np.argmax(all_has))

      shape_buf = np.zeros(3, dtype=np.int64)
      if rank == src_rank:
        shape_buf[:] = items[0][1].shape
      comm.Bcast(shape_buf, root=src_rank)
      item_shape = tuple(shape_buf.tolist())
      item_size  = int(np.prod(item_shape))

      # ── 2. Share per-rank counts ──
      local_count = np.array([num_items], dtype=np.int64)
      all_counts  = np.zeros(size, dtype=np.int64)
      comm.Allgather(local_count, all_counts)

      # ── 3. Compute chunk size ──
      bytes_per_item = item_size * np.dtype(np.complex128).itemsize
      chunk_size     = max(1, int(target_memory_gb * 1024**3 / (bytes_per_item * size)))
      local_chunks   = math.ceil(num_items / chunk_size) if num_items > 0 else 0
      max_chunks     = int(comm.allreduce(local_chunks, op=MPI.MAX))

    except Exception as e:
      import traceback
      print_f(f"Rank {rank} failed during setup:\n{traceback.format_exc()}")
      comm.Abort(1)

    if rank == root:
      print_f(f"chunk_size={chunk_size}  "
              f"({bytes_per_item * chunk_size * size / 1024**3:.3f} GB/gather) "
              f"| {max_chunks} chunk(s)")
      print_f(f"Writing data for Q-point {key+1}/{total_Q} to HDF5...")

    # ── 4. Chunked Gatherv loop ──
    for c in range(max_chunks):
      lo = c * chunk_size
      hi = min(num_items, lo + chunk_size)

      if lo < num_items:
        chunk_items = items[lo:hi]
        c_keys = np.ascontiguousarray(
          [[ck, cv, ck2] for (ck, cv, ck2), _ in chunk_items], dtype=np.int64)
        c_vals = np.ascontiguousarray(
          [v for _, v in chunk_items], dtype=np.complex128)
      else:
        c_keys = np.empty((0, 3),           dtype=np.int64)
        c_vals = np.empty((0, *item_shape), dtype=np.complex128)

      # All ranks share chunk sizes for this iteration
      local_n  = np.array([len(c_keys)], dtype=np.int64)
      chunk_ns = np.zeros(size, dtype=np.int64)
      comm.Allgather(local_n, chunk_ns)
      total_n = int(chunk_ns.sum())

      if total_n == 0:
        continue

      # ── Gatherv for keys (n, 3) ──
      if rank == root:
        try:
          recv_keys = np.empty((total_n, 3), dtype=np.int64)
        except MemoryError:
          import traceback
          print_f(f"Root failed to allocate recv_keys at chunk {c}:\n{traceback.format_exc()}")
          comm.Abort(1)
      else:
        recv_keys = None

      comm.Gatherv(
        c_keys.ravel(),
        (recv_keys, (chunk_ns * 3).tolist()) if rank == root else None,
        root=root,
      )

      # ── Gatherv for values (n, *item_shape) ──
      if rank == root:
        try:
          recv_vals = np.empty((total_n, *item_shape), dtype=np.complex128)
        except MemoryError:
          import traceback
          print_f(f"Root failed to allocate recv_vals at chunk {c}:\n{traceback.format_exc()}")
          comm.Abort(1)
      else:
        recv_vals = None

      comm.Gatherv(
        c_vals.ravel(),
        (recv_vals, (chunk_ns * item_size).tolist()) if rank == root else None,
        root=root,
      )

      # ── Write to HDF5 (outside any collective) ──
      if rank == root:
        try:
          recv_keys = recv_keys.reshape(total_n, 3)
          for i in range(total_n):
            ci, vi, ki = recv_keys[i]
            dset[key, ci, vi, ki, :, :, :] = recv_vals[i]
        except Exception as e:
          import traceback
          print_f(f"Root failed writing chunk {c} to HDF5:\n{traceback.format_exc()}")
          comm.Abort(1)
        del recv_keys, recv_vals

    comm.Barrier()
    if rank == root and completion_msg:
      print_f(f"Q-point {key + 1}/{total_Q}: {completion_msg}")
      print_f()


  def _chunked_gather_and_write_conductivity(self, local_indices, local_conductivity,
                                            dset, target_memory_gb=0.5,
                                            completion_msg=None):
    import math

    try:
      num_items = len(local_indices)

      # ── 1. Share per-rank counts via Allgather ──
      local_count = np.array([num_items], dtype=np.int64)
      all_counts  = np.zeros(size, dtype=np.int64)
      comm.Allgather(local_count, all_counts)
      total_items = int(all_counts.sum())

      # ── 2. Compute chunk size (bytes of conductivity values only) ──
      bytes_per_item = 3 * np.dtype(np.complex128).itemsize   # 3 × 16 B
      chunk_size     = max(1, int(target_memory_gb * 1024**3 / (bytes_per_item * size)))
      local_chunks   = math.ceil(num_items / chunk_size) if num_items > 0 else 0
      max_chunks     = int(comm.allreduce(local_chunks, op=MPI.MAX))

    except Exception as e:
      import traceback
      print_f(f"Rank {rank} failed during setup:\n{traceback.format_exc()}")
      comm.Abort(1)

    if rank == root:
      print_f(f"chunk_size={chunk_size}  "
              f"({bytes_per_item * chunk_size * size / 1024**3:.3f} GB/gather) "
              f"| {max_chunks} chunk(s) | {total_items} total BSE states")
      print_f("Writing conductivity to HDF5...")

    # ── 3. Chunked Gatherv loop ──
    for c in range(max_chunks):
      lo = c * chunk_size
      hi = min(num_items, lo + chunk_size)

      if lo < num_items:
        c_indices = np.ascontiguousarray(local_indices[lo:hi],      dtype=np.int64)
        c_values  = np.ascontiguousarray(local_conductivity[lo:hi], dtype=np.complex128)
      else:
        c_indices = np.empty(0,      dtype=np.int64)
        c_values  = np.empty((0, 3), dtype=np.complex128)

      # All ranks share their chunk sizes for this iteration
      local_n  = np.array([len(c_indices)], dtype=np.int64)
      chunk_ns = np.zeros(size, dtype=np.int64)
      comm.Allgather(local_n, chunk_ns)
      total_n = int(chunk_ns.sum())

      if total_n == 0:
        continue

      # ── Gatherv for indices ──
      if rank == root:
        try:
          recv_idx = np.empty(total_n, dtype=np.int64)
        except MemoryError:
          import traceback
          print_f(f"Root failed to allocate recv_idx at chunk {c}:\n{traceback.format_exc()}")
          comm.Abort(1)
      else:
        recv_idx = None

      comm.Gatherv(
        c_indices,
        (recv_idx, chunk_ns.tolist()) if rank == root else None,
        root=root,
      )

      # ── Gatherv for conductivity values (flattened to 1-D for MPI) ──
      if rank == root:
        try:
          recv_vals = np.empty(total_n * 3, dtype=np.complex128)
        except MemoryError:
          import traceback
          print_f(f"Root failed to allocate recv_vals at chunk {c}:\n{traceback.format_exc()}")
          comm.Abort(1)
      else:
        recv_vals = None

      comm.Gatherv(
        c_values.ravel(),
        (recv_vals, (chunk_ns * 3).tolist()) if rank == root else None,
        root=root,
      )

      # ── Write to HDF5 (outside any collective) ──
      if rank == root and total_n > 0:
        try:
          dset[recv_idx, :] = recv_vals.reshape(total_n, 3)
        except Exception as e:
          import traceback
          print_f(f"Root failed writing chunk {c} to HDF5:\n{traceback.format_exc()}")
          comm.Abort(1)
        del recv_idx, recv_vals

    comm.Barrier()
    if rank == root and completion_msg:
      print_f(completion_msg)
      print_f()

  def _band_dipoles(self, H_k, gradH_k, Cc_k, Cv_k, tau, units):
    """
    Band dipoles d[c, v, k, d] = <vk| grad_d H + i t_d H |ck> in the lattice gauge,
    with t_ab = t_b - t_a (plain difference). Only the given (k, r0, r1) units
    (k-point and block of orbital rows) are summed; the caller adds up the
    units of all ranks.
      H_k     : (num_wan, num_wan, num_k)
      gradH_k : (num_wan, num_wan, num_k, 3)
      Cc_k    : (num_wan, n_c, num_k)   conduction coefficients
      Cv_k    : (num_wan, n_v, num_k)   valence coefficients
      tau     : (num_wan, 3)            orbital positions
      units   : list of (k, r0, r1)
    Returns d with shape (n_c, n_v, num_k, 3).
    """
    n_c, n_v, num_k = Cc_k.shape[1], Cv_k.shape[1], Cc_k.shape[2]
    d_out = np.zeros((n_c, n_v, num_k, 3), dtype=np.complex128)
    for y, r0, r1 in units:
      Cc   = Cc_k[:, :, y]                                   # (num_wan, n_c)
      Cv_r = Cv_k[r0:r1, :, y].conj()                        # rows r0:r1 of conj(Cv)
      H_r  = H_k[r0:r1, :, y]                                # rows r0:r1 of H
      for d in range(3):
        t_r = tau[None, :, d] - tau[r0:r1, None, d]          # rows r0:r1 of t_ab = t_b - t_a
        M_r = gradH_k[r0:r1, :, y, d] + 1j * t_r * H_r       # rows r0:r1 of grad H + i t H
        d_out[:, :, y, d] += (Cv_r.T @ (M_r @ Cc)).T         # (n_v, n_c) -> (n_c, n_v)
    return d_out


  def optical_conductivity(self, Gamma_only=True):
    """
    Optical conductivity (Q = 0).
      unpolarized: singlet, spin factor 2 in f_S
      spinorbit  : spinor bands, spin factor 1
      polarized  : eigenvector = (A_up, A_dn), first n_up = nc_up*nv_up*nk
                   entries are up; dipole d_S = d_up + d_dn, spin factor 1
    """
    absorption_spin = self.spin                
    io_files = self.set_exciton_io_files()
    method = self.config.get("bse", {}).get("method", {})
    Conductivity_file = io_files["conductivity_file"]
    photon_energy = self.config.get("absorption", {}).get("photon_energy", {})
    photon_min = photon_energy.get("min", {})
    photon_max = photon_energy.get("max", {})
    step = photon_energy.get("step", {})
    sigma =  photon_energy.get("sigma", {})

    if Gamma_only:
      # Load data at root and distribute
      # BSE solutions
      Gamma_idx = self.select_Gamma()
      eigvals = self.load_and_distribute_eigensol(io_files["eigenval_file"], Gamma_idx)
      eigvecs = self.load_and_distribute_eigensol(io_files["eigenvec_file"], Gamma_idx)

      # Get how many BSE eigenvalues to work with
      Emin = np.min(eigvals)
      threshold = Emin + photon_max 
      S_to_include = np.sum(eigvals <= threshold)
      # Fewer states computed (num_eigs) than the photon window needs: the top is missing
      if S_to_include == len(eigvals) and eigvals[-1] < threshold and rank == root:
        print_f(f"WARNING: only {len(eigvals)} BSE states were computed (num_eigs); the spectrum "
                f"above {eigvals[-1]:.3f} eV is missing. Increase diagonalize: num_eigs.")

      # Spin channels: one (unpolarized/spinorbit) or up and dn (polarized)
      if self.spin == "polarized":
        spin_labels = ["up", "dn"]
        C_c = self.C_nc_kplusQ_spin; C_v = self.C_nv_k_spin
      else:
        spin_labels = [None]
        C_c = [self.C_nc_kplusQ]; C_v = [self.C_nv_k]
      num_k = self.C_nv_k.shape[2]

      # Size of each channel's part of the eigenvector: nc * nv * nk
      n_s = [C_c[s].shape[2] * C_v[s].shape[1] * num_k for s in range(len(spin_labels))]
      if eigvecs.shape[0] != sum(n_s):
        abort_f(f"ERROR: eigenvectors have {eigvecs.shape[0]} rows, but the band windows "
                f"give {sum(n_s)} (spin: {self.spin}). Rediagonalize. Aborting...")

      # H(k) and grad H(k) of each channel (files H_k[_up/_dn]_tb.hdf5)
      H_ab_k, grad_H_ab_k = [], []
      for s, label in enumerate(spin_labels):
        self._set_spin_channel(s, label)
        H_s, grad_H_s = self.load_Hk_and_grad_Hk()
        H_ab_k.append(H_s); grad_H_ab_k.append(grad_H_s)
      self._set_spin_channel(0, spin_labels[0])

      if rank == root:
        print_f()
        print_f("Computed Fourier transformed Hamiltonian and it's derivative.")
        print_f("Computing dipole operators.")
        print_f(f"Including {S_to_include} BSE eigenvalues based on photon energies.")

      Slist = self.distribute_full(S_to_include, rank, size)
      local_size = Slist[1] - Slist[0]
      wanfuncs_pos = self.wan2bse.get_WF_loc()
      num_wan_orb = wanfuncs_pos.shape[0]

      # Single-particle dipoles d_cvk, computed once (independent of S).
      tau = np.asarray(wanfuncs_pos, dtype=float)                 # (num_wan, 3)
      glist = self.distribute_full(num_k * num_wan_orb, rank, size)
      g0, g1 = glist[0], glist[1]
      units = [(y, max(g0 - y * num_wan_orb, 0), min(g1 - y * num_wan_orb, num_wan_orb))
               for y in range(g0 // num_wan_orb, -(-g1 // num_wan_orb))]

      d_cvk = []
      with P.blas():
        for s in range(len(spin_labels)):
          d_s = self._band_dipoles(H_ab_k[s], grad_H_ab_k[s], C_c[s][Gamma_idx], C_v[s],
                                   tau, units)
          d_s = comm.allreduce(d_s)                   # sum over all units
          d_cvk.append(d_s.reshape(-1, 3))
      d_cvk = np.concatenate(d_cvk)                   # (re, 3)

      # Local computation of conductivity: d_S = sum_cvk A^S_cvk d_cvk
      local_conductivity = np.ascontiguousarray(eigvecs[:, Slist[0]:Slist[1]].T @ d_cvk)

      # Prepare data to send to root
      local_indices = np.arange(Slist[0], Slist[1], dtype=np.int32)

      if rank == root:
        print_f(f"Writing dipole operators to {Conductivity_file}")
        try:
          f = h5py.File(Conductivity_file, "w")
          dset = f.create_dataset(
            "optical_conductivity",
            shape=(S_to_include, 3),
            dtype=np.complex128,
          )
        except Exception as e:
          abort_f(f"Error creating HDF5 file {Conductivity_file}: {e}")
      else:
        dset = None

      self._chunked_gather_and_write_conductivity(
        local_indices, local_conductivity, dset,
        completion_msg=f"Conductivity written to {Conductivity_file}.")
      comm.Barrier()
      if rank == root:
        f.close()

      # Save absorption spectra
      # Spin factor: singlet of spin-degenerate bands 2; spinor / polarized 1
      spin_factor = 2.0 if absorption_spin == "unpolarized" else 1.0
      if rank == root:
        print_f(f"Reading {Conductivity_file} to extract the ansorption spectra.")
        with h5py.File(Conductivity_file, "r") as f:
          dset = f["optical_conductivity"][:]  
          x_component = dset[:, 0]
          y_component = dset[:, 1]
          z_component = dset[:, 2]
          f_S_x = spin_factor * np.abs(x_component)**2 
          f_S_y = spin_factor * np.abs(y_component)**2 
          f_S_z = spin_factor * np.abs(z_component)**2 
        omega_photon = np.arange(Emin + photon_min, Emin + photon_max + step, step)
        smeared_x = self.set_gaussian_smearing(omega_photon, eigvals[:S_to_include], 
                                              f_S_x, sigma)
        smeared_y = self.set_gaussian_smearing(omega_photon, eigvals[:S_to_include], 
                                              f_S_y, sigma)
        smeared_z = self.set_gaussian_smearing(omega_photon, eigvals[:S_to_include], 
                                              f_S_z, sigma)
        data_to_save = np.column_stack((omega_photon, smeared_x, smeared_y, smeared_z))
        header = "photon_energy_eV smeared_x smeared_y smeared_z"
        filename = f"sigma_{absorption_spin}_tb.txt"
        np.savetxt(filename, data_to_save, header=header)
        print_f(f"{filename} written for plotting absoprtion spectra.")

    else:
      abort_f("Not Implemented error! Use Gamma_only (Q=0). Aborting...")


  def set_gaussian_smearing(self, omega_photon, omega_S, f_S, sigma):
    """
    Gaussian smeared values. 
    """
    prefactor = 1 / (np.sqrt(2 * np.pi) * sigma)
    omega_diff = omega_photon[:, None] - omega_S[None, :]
    gaussians = prefactor * np.exp(-0.5 * (omega_diff / sigma) ** 2)
    smeared = np.dot(gaussians, f_S)
    return smeared      


  def load_and_distribute_hdf5_array(self, filename, dataset_key,
                                    chunk_size=10_000_000):
    """
    Generic function to load the data from an HDF5 file on root node
    and distribute across all in chunks.
    """
    if rank == root:
      with h5py.File(filename, 'r') as f:
        data = np.array(f[dataset_key])
    else:
      data = None

    shape = comm.bcast(data.shape if rank == root else None, root=root)
    dtype = comm.bcast(data.dtype if rank == root else None, root=root)

    if rank != root:
      data = np.empty(shape, dtype=dtype)

    flat = data.ravel()
    total = flat.size

    for i in range(0, total, chunk_size):
      end = min(i + chunk_size, total)
      comm.Bcast(flat[i:end], root=root)
    return data

  def get_interpolated_points(self, hspoints, numpoints_per_segment):
    """
    Generate interpolated points between consecutive high-symmetry points.
    Each segment includes its initial point but excludes its final point,
    so boundary points between segments are not duplicated.
    Returns original points if interpolation is not needed.
    Args:
      hspoints (list/np.ndarray): High-symmetry points (e.g., [[0.5,0,0], [0,0,0]]).
      numpoints_per_segment (int): Points per segment. Returns original if ==1.
    Returns:
      np.ndarray: Flattened interpolated points, shape (N, 3).
    """
    hspoints = np.asarray(hspoints)
    if len(hspoints) == 1 or numpoints_per_segment == 1:
      return hspoints
    interpolated_segments = []
    for i in range(len(hspoints) - 1):
      p1 = hspoints[i]; p2 = hspoints[i + 1]
      t = np.linspace(0, 1, numpoints_per_segment, endpoint=False)
      segment = p1 + t[:, np.newaxis] * (p2 - p1)
      interpolated_segments.append(segment)
    return np.vstack(interpolated_segments)

  def get_Qvec(self):
    """
    Exciton momenta Q in Cartesian coordinates (1/Angstrom), the same units as
    kvec (converted with the same matrix as the k-points, get_reciprocal()).
    Input: bse: qpoints: hspoints in crystal coordinates (units of b1, b2, b3),
    num_points per segment.
    """
    qcfg   = self.config.get("bse", {}).get("qpoints", {})
    Q_crys = self.get_interpolated_points(qcfg.get("hspoints", {}),
                                          qcfg.get("num_points", {}))
    return np.asarray(Q_crys, dtype=float) @ np.asarray(
                             self.wan2bse.get_reciprocal(), dtype=float)

  def compute_all_Q(self, k_points):
    """
    Compute all Q = k" - k for an array of k-points.
    Q is in fractional coordinates. 
    Args:
      k_points (np.ndarray): Array of shape (N, 3) representing N k-points in 
                            fractional coordinates.
    Returns:
      np.ndarray: Array of shape (N^2, 3) containing all Q vectors.
    """
    N = len(k_points); Q_list = []
    # Generate all Q = k_i - k_j
    for i in range(N):
      for j in range(N):
        Q = (k_points[i] - k_points[j]) % 1
        Q_list.append(Q)
    Q_all = np.array(Q_list)  
    # Remove duplicate Q vectors (keep unique ones)
    Q_unique = np.unique(Q_all, axis=0)
    return Q_unique


  def find_nearby_points(self, Qpoints, Qpoints_large, 
                        tolerance=1e-3, decimals=6):
    """
    Faster for large datasets using KDTree.
    """
    Qpoints_rounded = np.round(Qpoints, decimals=decimals)
    Qpoints_large_rounded = np.round(Qpoints_large, decimals=decimals)

    tree = KDTree(Qpoints_large_rounded)
    matching_indices = tree.query_ball_point(Qpoints_rounded, r=tolerance)
    matching_indices = np.unique(np.concatenate(matching_indices)).astype(np.int64)
    return np.unique(Qpoints_large_rounded[matching_indices], axis=0)


  def write_Qpoints_to_file(self, Qpoints, filename='Selected_Q.txt'):
    """
    Writes Nx3 Qpoints array to text file.
    Args:
      Qpoints (np.ndarray): Nx3 array of Q-points
      filename (str): Output filename
    """
    header = f"Selected Q-points (total {len(Qpoints)})\n" \
              "Qx\t\tQy\t\tQz"
  
    # Format numbers to scientific notation with 8 decimals
    np.savetxt(filename, 
               Qpoints,
               header=header,
               fmt='%.6f',
               delimiter='\t')
    return None

    
  def find_reshuffle_indices(self, k_points, Qpoints, tol=1e-3):
    """
    Finds indices that reshuffle k to match k" = k + Q.
    Args:
      k_points (np.ndarray): Nx3 original k-points
      Qpoints (np.ndarray): Mx3 Q-points (must produce exact reshuffling)
      tol (float): Numerical tolerance
    Returns:
      dict: {Q_index: permutation_array} for each Q that produces valid reshuffling
    """
    k_tree = KDTree(k_points)
    results = {}
    # Write selected Q-points to file
    self.write_Qpoints_to_file(Qpoints, filename='Selected_Q.txt')
    for Q_idx, Q in enumerate(Qpoints):
      k_dprime = np.mod(k_points + Q, 1)  # Compute all k"
      # Find which original k-point matches each k"
      _, orig_indices = k_tree.query(k_dprime, distance_upper_bound=tol)
      # Verify perfect reshuffling
      if np.setdiff1d(orig_indices, np.arange(len(k_points))).size == 0:
        results[Q_idx] = orig_indices  # Store permutation indices
    return results 


 # write_exciton_H for bse.py: your current version plus the optional memory: write_rows.
# Same kernel (your H_optfull_fast), same reading/writing (_chunked_gather_and_write_H).

  def write_exciton_H(self):
    """
    Save the electron-hole Hamiltonian to an HDF5 file.
      unpolarized : one block "exciton_H", singlet (exchange x 2)
                    To get triplet, set- exchange: false
      spinorbit   : one block "exciton_H", spinor bands (exchange x 1)
      polarized   : blocks "exciton_H_up_up", "exciton_H_dn_dn" and
                    "exciton_H_up_dn" (exchange x 1); dn_up = (up_dn)^dagger
                    is not stored.
    """
    self.get_precomputed_potential()

    Ham_file = self.set_exciton_io_files()["Ham_file"]

    system = self.config.get("system", {})
    method = self.config.get("bse", {}).get("method", {})
    if rank == root:
      print_f()
      print_f(f"Constructing the BSE Hamiltonian with {system} ({method}, spin: {self.spin})")
      print_f("Please wait...")

    Qvec = self.get_Qvec()
    num_Q = Qvec.shape[0]; num_k = self.C_nv_k.shape[2]

    # Exchange prefactor: singlet 2, spinor or spin-polarised 1
    # Always solving for singlet for unpolarised calculations.
    # To get triplet, set- exchange: false. 
    eta_x = {"unpolarized": 2.0, 
             "spinorbit": 1.0, 
             "polarized": 1.0}[self.spin]

    # Spin blocks: (bra channel, ket channel, dataset, diagonal block)
    updn_exchange = self.config.get("eh_interaction", {}).get("include", {}).get("updn_exchange", True)
    if self.spin == "polarized":
      C_c = self.C_nc_kplusQ_spin; C_v = self.C_nv_k_spin
      E_c = self.E_ckplusQ_spin;   E_v = self.E_vk_spin
      blocks = [(0, 0, "exciton_H_up_up", True),
                (1, 1, "exciton_H_dn_dn", True)]
      if updn_exchange:                                   # up-dn exchange coupling (test switch)
        blocks.append((0, 1, "exciton_H_up_dn", False))
      elif rank == root:
        print_f("NOTE: updn_exchange = false: up and dn channels are not coupled (H_up_dn = 0).")
    else:
      C_c = [self.C_nc_kplusQ]; C_v = [self.C_nv_k]
      E_c = [self.E_ckplusQ];   E_v = [self.E_vk]
      blocks = [(0, 0, "exciton_H", True)]

    if any(C.shape[0] != num_Q for C in C_c):                                   
      abort_f(f"ERROR: {num_Q} Q points in the input, but C_nc_kplusQ has "     
              f"{C_c[0].shape[0]}. Rerun the TB setup. Aborting...")            

    # Reusable stuffs
    # Reordering for Cython speed-ups 
    kbo = lambda C: np.ascontiguousarray(np.transpose(C, (2, 1, 0)))   # (orb, band, k) -> (k, band, orb)
    mywanfuncs = self.wanfuncs.astype(int)
    try:
      qidx = QIndex(self.kvec, self.wan2bse.get_reciprocal(), self.Rvec)   # q = k - k' bookkeeping
    except ValueError as e:
      abort_f(f"ERROR: {e} Aborting...")

    # Numpy's BLAS to compute lattice Fourier transform of the potentials and pass
    with P.blas():
      # Lattice Fourier transform for Bare Coulomb
      V_Q = compute_W_all(self.V_r_coul, self.Rvec, self.weight_Rvec,
                          np.ascontiguousarray(Qvec, dtype=float))     
      del self.V_r_coul; self.V_r_coul = None

      # Lattice Fourier transform for Screened Coulomb
      W_q = compute_W_all(self.V_r_keld, self.Rvec, self.weight_Rvec, qidx.q_cart)  # W(q) for every q
      del self.V_r_keld; self.V_r_keld = None
      
    C_v_kbo = [kbo(C) for C in C_v]

    if rank == root:
      f = h5py.File(Ham_file, "w")
      if self.spin == "polarized":
        f.attrs["updn_exchange"] = bool(updn_exchange)    # read back by _read_H_eh

    for s_bra, s_ket, dset_name, diag_block in blocks:
      num_c  = C_c[s_bra].shape[2]; num_v  = C_v[s_bra].shape[1]     # rows    (bra channel)
      num_cp = C_c[s_ket].shape[2]; num_vp = C_v[s_ket].shape[1]     # columns (ket channel)

      if rank == root:
        dset = f.create_dataset(
          dset_name,
          shape=(num_Q, num_c, num_v, num_k, num_cp, num_vp, num_k),
          dtype=np.complex128,
          chunks=(1, 1, 1, 1, num_cp, num_vp, num_k),         
          # compression="gzip", compression_opts=1
        )
      else:
        dset = None

      comm.Barrier()

      # Rows (c, v, k) of this rank: the same for every Q
      plist = self.distribute_full(num_c * num_v * num_k, rank, size)
      c_, v_, k_ = np.mgrid[0:num_c, 0:num_v, 0:num_k]
      myelem = np.column_stack((c_.ravel(), v_.ravel(), k_.ravel()))
      assigned = myelem[plist[0]:plist[1]]
      n_rows = plist[1] - plist[0]

      # memory: write_rows (optional) = gather and write every write_rows rows of a
      # rank instead of once per Q, so a rank never holds more than that many rows.
      # Not set: once per Q, exactly as before.
      write_rows = self.config.get("memory", {}).get("write_rows", None)
      max_rows   = int(comm.allreduce(n_rows, op=MPI.MAX))
      per_write  = max(1, int(write_rows) if write_rows else max_rows)
      n_writes   = max(1, -(-max_rows // per_write))     # same on every rank (collective)

      for iQ in range(num_Q):
        counter = 0
        myQ = Qvec[iQ]

        # Per Q: conduction coefficients in (k, band, orbital) layout and the
        # exchange column densities of the ket channel, shared by all rows of this Q
        C_c_kbo  = kbo(C_c[s_bra][iQ])
        C_cp_kbo = C_c_kbo if s_ket == s_bra else kbo(C_c[s_ket][iQ])
        E_cols   = exchange_columns(C_cp_kbo, C_v_kbo[s_ket], mywanfuncs, P.threads)

        for w in range(n_writes):
          local_data = {}
          with P.kernel() as nt:
            for c, v, k in assigned[w * per_write:(w + 1) * per_write]:
              local_data[(c, v, k)] = H_optfull_fast(
                C_c_kbo, C_v_kbo[s_bra],
                E_c[s_bra][iQ], E_v[s_bra],
                c, v, k,
                mywanfuncs, W_q, qidx.row(k), V_Q[iQ], E_cols,
                eta_x=eta_x,
                Cc_ket=C_cp_kbo,
                diag_block=diag_block,
                num_threads=nt
              )
              counter = counter + 1
              if rank == root and counter % max(1, n_rows // 10) == 0:       # about every 10 %
                print_f(f"Root Computed [{dset_name}, Q{iQ}, {counter}/{n_rows}]")

          # Chunked gather to avoid memory exhaustion issues
          self._chunked_gather_and_write_H(local_data, dset, iQ, num_Q,
                                           completion_msg=f"{dset_name} is written to {Ham_file}."
                                           if w == n_writes - 1 else None)
          comm.Barrier()

    # Remove the old *_reshaped.hdf5 (ELPA's cached copy of the previous H)
    if rank == root:
      f.close()
      reshaped = Ham_file.replace(".hdf5", "_reshaped.hdf5")                    
      if os.path.exists(reshaped):                                              
        os.remove(reshaped)                                                     
        print_f(f"Removed old {reshaped} (H was rewritten).")                   


    # Potentials were freed after the Fourier transforms above
    self._potential_loaded = False
    if rank == root:
      print_f("Memory freed after write_exciton_H.")



  def diagonalize_bse_lapack(self, io_files, t_diag, t0, num_eigs=None):
    """
    Single-node BSE Hamiltonian diagonalization using LAPACK.
    Runs only on root -- use for small matrices or testing.
    Parameters
    ----------
    io_files  : dict [Ham_file, eigenval_file, eigenvec_file]
    t_diag    : float [diagonalization start time]
    t0        : float [global start time]
    num_eigs  : int or None -- None=full spectrum, int=lowest N eigenpairs
    """
    if rank == root:
      print_f(f"Diagonalizing BSE Hamiltonian, read from {io_files['Ham_file']}.")
      with h5py.File(io_files["Ham_file"], "r") as f, \
          h5py.File(io_files["eigenval_file"], "w") as eigval_file, \
          h5py.File(io_files["eigenvec_file"], "w") as eigvec_file:
        nQ   = f["exciton_H_up_up" if self.spin == "polarized" else "exciton_H"].shape[0]
        for iQ in range(nQ):
          H_eh = self._read_H_eh(f, iQ)                # (re, re), spin blocks assembled
          re   = H_eh.shape[0]
          self.is_hermitian(H_eh)
          with P.blas():                              # LAPACK on root's BLAS threads
            eigval, eigvec, solver = dense_eigh(H_eh, num_eigs)
          if iQ == 0:
            print_f(f"Using solver: {solver} | matrix size: {re}x{re}")
          eigval_file.create_dataset(f"Q{iQ}", data=eigval)
          eigvec_file.create_dataset(f"Q{iQ}", data=eigvec)
          print_f(f"  Q{iQ}: {eigval[:min(24, len(eigval))]}")
      print_f(f"Eigensolutions written to: {io_files['eigenval_file']}, {io_files['eigenvec_file']}")
      print_f(f"Time spent during diagonalization: {time.time() - t_diag:.3f} secs.")
      print_f(f"Time spent so far: {time.time() - t0:.3f} secs.")


  # Reading rows or columns of the BSE Hamiltonian from HDF5.
  # Datasets have shape (nQ, a, b, k, a', b', k'); at fixed Q they are seen as a
  # matrix with rows (a, b, k) and columns (a', b', k'), k fastest.
  @staticmethod
  def _read_rows(dset, iQ, r0, r1):
    """Rows r0:r1 of dset[iQ] as a (r1 - r0, ncol) matrix."""
    A, B, K = dset.shape[1:4]
    ncol = int(np.prod(dset.shape[4:]))
    out = np.empty((r1 - r0, ncol), dtype=np.complex128)
    r = r0
    while r < r1:                                 # one contiguous k-range per (a, b)
      a, rem = divmod(r, B * K)
      b, k = divmod(rem, K)
      k_end = min(K, k + r1 - r)
      out[r - r0 : r - r0 + k_end - k] = dset[iQ, a, b, k:k_end].reshape(k_end - k, ncol)
      r += k_end - k
    return out


  @staticmethod
  def _read_cols(dset, iQ, c0, c1):
    """Columns c0:c1 of dset[iQ] as a (nrow, c1 - c0) matrix."""
    A, B, K = dset.shape[4:7]
    nrow = int(np.prod(dset.shape[1:4]))
    out = np.empty((nrow, c1 - c0), dtype=np.complex128)
    c = c0
    while c < c1:
      a, rem = divmod(c, B * K)
      b, k = divmod(rem, K)
      k_end = min(K, k + c1 - c)
      out[:, c - c0 : c - c0 + k_end - k] = dset[iQ, :, :, :, a, b, k:k_end].reshape(nrow, k_end - k)
      c += k_end - k
    return out


  def _read_H_rows(self, f, iQ, r0, r1):
    """
    Rows r0:r1 of the BSE Hamiltonian at iQ, read straight from the file,
    so each rank holds only its own rows. Same layout as _read_H_eh:
    one block, or [[up_up, up_dn], [up_dn^dagger, dn_dn]] for polarized.
    """
    if self.spin != "polarized":
      return self._read_rows(f["exciton_H"], iQ, r0, r1)

    uu, dd = f["exciton_H_up_up"], f["exciton_H_dn_dn"]
    n_up = int(np.prod(uu.shape[1:4]))
    n_dn = int(np.prod(dd.shape[1:4]))
    use_ud = f.attrs.get("updn_exchange", True)
    blocks = []
    if r0 < n_up:                                  # rows in the up part
      a, b = r0, min(r1, n_up)
      up_dn = self._read_rows(f["exciton_H_up_dn"], iQ, a, b) if use_ud \
              else np.zeros((b - a, n_dn), dtype=np.complex128)
      blocks.append(np.hstack([self._read_rows(uu, iQ, a, b), up_dn]))
    if r1 > n_up:                                  # rows in the dn part
      a, b = max(r0, n_up) - n_up, r1 - n_up
      dn_up = self._read_cols(f["exciton_H_up_dn"], iQ, a, b).conj().T if use_ud \
              else np.zeros((b - a, n_up), dtype=np.complex128)
      blocks.append(np.hstack([dn_up, self._read_rows(dd, iQ, a, b)]))
    return np.vstack(blocks)


  def diagonalize_bse_lobpcg(self, io_files, t_diag, t0, num_eigs):
    """
    Lowest num_eigs eigenpairs with LOBPCG, for matrices too large for LAPACK.
    Every rank reads and keeps only its own rows of H (about 16 re^2 / size
    bytes per rank). Root runs the solver and writes the results in the same
    format as diagonalize_bse_lapack.
    """
    tol     = self.config["diagonalize"]["tol"]
    maxiter = self.config["diagonalize"]["maxiter"]

    with h5py.File(io_files["Ham_file"], "r") as f:
      if self.spin == "polarized":
        nQ = f["exciton_H_up_up"].shape[0]
        re = int(np.prod(f["exciton_H_up_up"].shape[1:4]) + np.prod(f["exciton_H_dn_dn"].shape[1:4]))
      else:
        nQ = f["exciton_H"].shape[0]
        re = int(np.prod(f["exciton_H"].shape[1:4]))
    r0, r1 = self.distribute_full(re, rank, size)

    if rank == root:
      print_f(f"Diagonalizing BSE Hamiltonian, read from {io_files['Ham_file']}.")
      print_f(f"Using solver: LOBPCG (lowest {min(num_eigs, re)} eigenpairs, {size} ranks) "
              f"| matrix size: {re}x{re}")
      eigval_file = h5py.File(io_files["eigenval_file"], "w")
      eigvec_file = h5py.File(io_files["eigenvec_file"], "w")

    for iQ in range(nQ):
      with h5py.File(io_files["Ham_file"], "r") as f:
        H_loc = self._read_H_rows(f, iQ, r0, r1)
      with P.blas():                                  # matrix products on BLAS threads
        eigval, eigvec, residual = lobpcg_distributed(H_loc, r0, r1, num_eigs, tol, maxiter)
      del H_loc
      if rank == root:
        eigval_file.create_dataset(f"Q{iQ}", data=eigval)
        eigvec_file.create_dataset(f"Q{iQ}", data=eigvec)
        print_f(f"  Q{iQ}: {eigval[:min(24, len(eigval))]}")
        if residual > 10 * tol:
          print_f(f"  WARNING: Q{iQ} not fully converged (max residual {residual:.1e} > {tol:.0e}). "
                  f"Increase diagonalize: maxiter.")

    if rank == root:
      eigval_file.close()
      eigvec_file.close()
      print_f(f"Eigensolutions written to: {io_files['eigenval_file']}, {io_files['eigenvec_file']}")
      print_f(f"Time spent during diagonalization: {time.time() - t_diag:.3f} secs.")
      print_f(f"Time spent so far: {time.time() - t0:.3f} secs.")



  def diagonalize_bse_elpa(self, io_files, t_diag, t0, num_eigs=None):
    """
    Diagonalise BSE Hamiltonian using ELPA complex Hermitian solver.
    """
    # File names and setup
    ham_file      = io_files["Ham_file"]
    reshaped_file = ham_file.replace(".hdf5", "_reshaped.hdf5")
    eigval_file   = io_files["eigenval_file"]
    eigvec_file   = io_files["eigenvec_file"]
    job_id        = os.environ.get("SLURM_JOB_ID", "local")
    tmp_dir       = os.path.join(os.getcwd(), f"tmp_eigvec_{job_id}")

    self._elpa_preprocess_ham(ham_file, reshaped_file)
    self._elpa_setup_tmp(tmp_dir)
    self._elpa_setup_outputs(eigval_file, eigvec_file)

    # Prepare for diagonalization with ELPA
    if rank == root:
      with h5py.File(reshaped_file, "r", locking=False) as f:
        nQ = len(f.keys())
        re = f["Q0"].shape[0]
    else:
      nQ = re = None
    nQ = comm.bcast(nQ, root=root)
    re = comm.bcast(re, root=root)

    nev_solve = re if num_eigs is None else min(num_eigs, re)
    nblk      = min(64, max(1, re // size))

    if rank == root:
      print_f(f"Using ELPA (complex) | size: {re}x{re} | "
            f"nev_solve: {nev_solve} | nblk: {nblk} | ranks: {size}")

    for iQ in range(nQ):

      # Create distributed matrix for ELPA
      a = DistributedMatrix.from_comm_world(re, nev_solve, nblk,
                                            dtype=np.complex128)
      rows, cols    = a.get_global_index(np.arange(a.na_rows),
                                        np.arange(a.na_cols))
      h_rows_needed = np.unique(rows[rows < re])
      H_local       = self._elpa_read_H_rows(reshaped_file, iQ, h_rows_needed)
      self._elpa_fill_matrix(a, rows, cols, H_local, h_rows_needed)

      # Diagonalise at iQ
      if rank == root:
        print_f(f"  Q{iQ}: diagonalizing...")
        t1 = time.time()

      diag_data  = a.compute_eigenvectors()
      eigval_raw = diag_data["eigenvalues"]
      eigvec_dm  = diag_data["eigenvectors"]

      if rank == root:
        print_f(f"  Q{iQ}: diagonalization done in {time.time()-t1:.3f}s")
        t2 = time.time()

      # Write tmp eigenvectors
      evec_rows, evec_cols = eigvec_dm.get_global_index(
        np.arange(eigvec_dm.na_rows), np.arange(eigvec_dm.na_cols))
      self._elpa_write_tmp(eigvec_dm, evec_rows, evec_cols,
                          nev_solve, re, iQ, tmp_dir)
      comm.Barrier()

      # Assemble eigenvectors on root and write final outputs
      if rank == root:
        print_f(f"  Q{iQ}: all ranks wrote tmp in {time.time()-t2:.3f}s")
        # self._elpa_assemble(re, nev_solve, eigval_raw, iQ,
        #                     tmp_dir, eigval_file, eigvec_file, reshaped_file)
        self._elpa_assemble(re, nev_solve, eigval_raw, iQ,
                            tmp_dir, eigval_file, eigvec_file)
        print_f(f"  Q{iQ}: total post-diag {time.time()-t2:.3f}s")
      comm.Barrier()

    # Cleanup temporary files
    self._elpa_cleanup_tmp(tmp_dir, nQ)

    if rank == root:
      print_f(f"Eigensolutions written to: {eigval_file}, {eigvec_file}")
      print_f(f"Diagonalization time: {time.time()-t_diag:.3f}s")
      print_f(f"Total time:           {time.time()-t0:.3f}s")

  # ELPA diagonalization private helper functions
  def _elpa_preprocess_ham(self, ham_file, reshaped_file):
    """
    Reshape(iQ,c,v,k,c,v,k) → (iQ, re, re) where re = num_c*num_v*num_k
     - Done only on root, then reshaped file is read by all ranks in parallel.
     - Uses chunked read/write to avoid memory issues for large matrices.
     - If reshaped file already exists, skip preprocessing (useful for testing).
    """
    if rank == root:
      if os.path.exists(reshaped_file):
        print_f("Reshaped file exists, skipping preprocessing.")
      else:
        print_f(f"Preprocessing {ham_file} → {reshaped_file}")
        with h5py.File(ham_file, "r", locking=False) as f_in, \
            h5py.File(reshaped_file, "w", locking=False) as f_out:
          nQ = f_in["exciton_H_up_up" if self.spin == "polarized" else "exciton_H"].shape[0]
          for iQ in range(nQ):
            H_eh = self._read_H_eh(f_in, iQ)           # (re, re), spin blocks assembled
            re   = H_eh.shape[0]
            self.is_hermitian(H_eh)

            # Chunked write to avoid memory issues; 
            ds = f_out.create_dataset(f"Q{iQ}", shape=(re, re),
                                      dtype=np.complex128, chunks=(256, re))
            for start in range(0, re, 256):
              end = min(start + 256, re)
              ds[start:end, :] = H_eh[start:end, :]
              f_out.flush()
            del H_eh
            print_f(f"  Q{iQ}: reshaped to ({re}, {re})")
    comm.Barrier()


  def _elpa_setup_tmp(self, tmp_dir):
    """
    Create temporary directory for storing partial 
    eigenvector results from each rank.
    """
    if rank == root:
      if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
      os.makedirs(tmp_dir)
      print_f(f"Created {tmp_dir}/")
    comm.Barrier()


  def _elpa_setup_outputs(self, eigval_file, eigvec_file):
    """
    Remove existing output files on root to avoid appending to old data.
    """
    if rank == root:
      for f in [eigval_file, eigvec_file]:
        if os.path.exists(f):
          os.remove(f)
    comm.Barrier()


  def _elpa_read_H_rows(self, reshaped_file, iQ, h_rows_needed):
    """
    Read only the needed rows of H for the current rank.
    """
    with h5py.File(reshaped_file, "r", locking=False) as f:
      return f[f"Q{iQ}"][h_rows_needed, :]
    

  def _elpa_fill_matrix(self, a, rows, cols, H_local, h_rows_needed):
    t0 = time.time()

    re = H_local.shape[1]

    valid_rows = rows < re
    valid_cols = cols < re

    rows_f = rows[valid_rows]
    cols_f = cols[valid_cols]

    pos = np.searchsorted(h_rows_needed, rows_f)

    assert np.all(pos < len(h_rows_needed))
    assert np.all(h_rows_needed[pos] == rows_f)

    H_rows = H_local[pos, :]

    row_idx = np.where(valid_rows)[0]
    col_idx = np.where(valid_cols)[0]

    a.data[np.ix_(row_idx, col_idx)] = H_rows[:, cols_f]

    if rank == root:
        print_f(f"  fill_elpa_matrix: done in {time.time()-t0:.3f}s")


  def _elpa_write_tmp(self, eigvec_dm, evec_rows, evec_cols,
                      nev_solve, re, iQ, tmp_dir):
    valid_col_mask = evec_cols < nev_solve
    valid_row_mask = evec_rows < re

    valid_col_idx = evec_cols[valid_col_mask]   # global col indices in [0, nev_solve)
    valid_row_idx = evec_rows[valid_row_mask]   # global row indices in [0, re)

    # Extract the valid 2D block — no column expansion, no zero padding
    local_block = eigvec_dm.data[valid_row_mask, :][:, valid_col_mask]
    # shape: (n_valid_rows, n_valid_cols)

    np.save(os.path.join(tmp_dir, f"rows_rank{rank}_Q{iQ}.npy"), valid_row_idx)
    np.save(os.path.join(tmp_dir, f"cols_rank{rank}_Q{iQ}.npy"), valid_col_idx)
    np.save(os.path.join(tmp_dir, f"eigvec_rank{rank}_Q{iQ}.npy"), local_block)

  # def _elpa_assemble(self, re, nev_solve, eigval_raw, iQ,
  #                    tmp_dir, eigval_file, eigvec_file, reshaped_file):
  def _elpa_assemble(self, re, nev_solve, eigval_raw, iQ,
                     tmp_dir, eigval_file, eigvec_file):
    t0          = time.time()
    eigvec_full = np.zeros((re, nev_solve), dtype=np.complex128)

    all_row_idx = []
    all_col_idx = []
    for r in range(size):
      row_idx = np.load(os.path.join(tmp_dir, f"rows_rank{r}_Q{iQ}.npy"))
      col_idx = np.load(os.path.join(tmp_dir, f"cols_rank{r}_Q{iQ}.npy"))
      block   = np.load(os.path.join(tmp_dir, f"eigvec_rank{r}_Q{iQ}.npy"))
      eigvec_full[np.ix_(row_idx, col_idx)] = block
      all_row_idx.append(row_idx)
      all_col_idx.append(col_idx)

    # Sanity check — union of rows/cols must cover full range
    unique_rows = np.unique(np.concatenate(all_row_idx))
    unique_cols = np.unique(np.concatenate(all_col_idx))
    if len(unique_rows) != re:
      abort_f(f"ERROR: Q{iQ}: row coverage error, got {len(unique_rows)} unique rows, expected {re}. Aborting...")
    if len(unique_cols) != nev_solve:
      abort_f(f"ERROR: Q{iQ}: col coverage error, got {len(unique_cols)} unique cols, expected {nev_solve}. Aborting...")

    print_f(f"  assemble: read {size} tmp files in {time.time()-t0:.3f}s")

    eigenval          = eigval_raw[:nev_solve]
    # norms             = np.linalg.norm(eigvec_full, axis=0)
    # norms[norms == 0] = 1.0
    # eigvec            = eigvec_full / norms
    # print_f(f"  assemble: normalise done in {time.time()-t1:.3f}s")

    t2 = time.time()

    with h5py.File(eigval_file, "a") as ef, \
        h5py.File(eigvec_file, "a") as vf:
      ef.create_dataset(f"Q{iQ}", data=eigenval)
      vf.create_dataset(f"Q{iQ}", data=eigvec_full,
                        chunks=(min(256, re), nev_solve),
                        dtype=np.complex128)

    print_f(f"  assemble: write done in {time.time()-t2:.3f}s")
    print_f(f"  assemble: total {time.time()-t0:.3f}s")
    print_f(f"  Q{iQ}: eigenvalues[:24] = {eigenval[:min(24, nev_solve)]}")

    # # ── One-time residual check on Q0 — commenting out after confirming correctness ──
    # if iQ == 0:
    #   n_check  = min(10, nev_solve)
    #   V        = eigvec_full[:, :n_check]         # (re, n_check)
    #   lam      = eigenval[:n_check]
    #   with h5py.File(reshaped_file, "r", locking=False) as f:
    #     H      = f["Q0"][:]                  # (re, re) — remove if re is large
    #   residual = np.linalg.norm(H @ V - V * lam, axis=0)
    #   print_f(f"  residual check Q0 (first {n_check} vecs): "
    #           f"max={residual.max():.2e}, mean={residual.mean():.2e}")
    #   del H


  def _elpa_cleanup_tmp(self, tmp_dir, nQ):
    comm.Barrier()
    for iQ in range(nQ):
      for fname in [f"rows_rank{rank}_Q{iQ}.npy",
                    f"cols_rank{rank}_Q{iQ}.npy",
                    f"eigvec_rank{rank}_Q{iQ}.npy"]:
        path = os.path.join(tmp_dir, fname)
        if os.path.exists(path):
          os.remove(path)
    comm.Barrier()
    if rank == root and os.path.exists(tmp_dir):
      shutil.rmtree(tmp_dir)
      print_f(f"Cleaned up {tmp_dir}/")



  def diagon_BSE(self):
    """
    Loads and diagonalizes the BSE Hamiltonian for each Q point.
    At the moment, we support LAPACK (through numpy), ELPA 
    (Eigensolver Library for Parallel Applications), and 
    SLEPc (not publicly released yet). 
    """
    # Synchornize and time-track for diagonalization
    comm.Barrier()
    t_diag = time.time()

    io_files = self.set_exciton_io_files()
    diagon_method = self.config.get("diagonalize", {}).get("library", {})
    num_eigs = self.config.get("diagonalize", {}).get("num_eigs", None)

    # Diagonalization through "elpa" (scalable)
    if diagon_method == "elpa":
      if not HAS_ELPA:
        if rank == root:
          print_f("ERROR: pyelpa not found. Install ELPA or use 'lapack'.")
        comm.Abort(1)
      self.diagonalize_bse_elpa(io_files, t_diag, self.t0, num_eigs=num_eigs)

    # standard "lapack" routine (Basic diagonalization in the root node)
    elif diagon_method == "lapack":  
      self.diagonalize_bse_lapack(io_files, t_diag, self.t0, num_eigs=num_eigs)

    # Locally optimal block preconditioned conjugate gradient 
    elif diagon_method == "lobpcg":
      self.diagonalize_bse_lobpcg(io_files, t_diag, self.t0, num_eigs=num_eigs)

    else:
      if rank == root:
        print_f(f"Unknown diagonalization library: {diagon_method}")
        print_f("Supported options are: 'lapack', 'elpa', 'slepc'")
        print_f("Exiting...")
      comm.Abort(1)


  def set_exciton_io_files(self):
    """
    Set up I/O files for exciton calculations.
    """
    prefix = self.config.get("excitation", "")
    files = {
      "Ham_file": self.config.get("io", {}).get("exciton_hamiltonian_file", f"H_{prefix}.hdf5"),
      "eigenval_file": self.config.get("io", {}).get("exciton_eigenval_file", f"Eigval_{prefix}.hdf5"),
      "eigenvec_file": self.config.get("io", {}).get("exciton_eigenvec_file", f"Eigvec_{prefix}.hdf5"),
      "conductivity_file": self.config.get("io", {}).get("exciton_conductivity_file", f"Conductivity_{prefix}.hdf5"),
      "wfn_rh_file":self.config.get("io", {}).get("exciton_wfn_rh_file", f"Wfn_rh_{prefix}.hdf5"),
      "wfn_re_file":self.config.get("io", {}).get("exciton_wfn_re_file", f"Wfn_re_{prefix}.hdf5")
    }
    return files


  def _read_H_eh(self, f, iQ):
    """
    BSE Hamiltonian at Q point iQ as a (re, re) matrix.
      unpolarized / spinorbit: dataset "exciton_H"
      polarized: [[up_up, up_dn], [up_dn^dagger, dn_dn]], re = n_up + n_dn
    """
    def as_matrix(dset):
      H = dset[iQ]
      m1, n1, p1, m2, n2, p2 = H.shape
      return H.reshape((m1 * n1 * p1, m2 * n2 * p2))
    if self.spin != "polarized":
      return as_matrix(f["exciton_H"])
    H_uu = as_matrix(f["exciton_H_up_up"])
    H_dd = as_matrix(f["exciton_H_dn_dn"])
    if f.attrs.get("updn_exchange", True):
      H_ud = as_matrix(f["exciton_H_up_dn"])
    else:                                                 # up and dn not coupled
      H_ud = np.zeros((H_uu.shape[0], H_dd.shape[0]), dtype=np.complex128)
    return np.block([[H_uu, H_ud], [H_ud.conj().T, H_dd]])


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


  def get_C_nc_k(self):
    """
    Returns the coefficients for conduction bands
    C_nc_k = C_nm_k[n][c][k]
    where n is the wannier index, c is the conduction band index
    and k is the k-point index.
    """
    method    = self.config.get("bse", {}).get("method", {})
    cnmk_inp  = self._bands()                   # band window of this spin channel
    cb_start  = cnmk_inp["cb_idx"][0]
    cb_end    = cnmk_inp["cb_idx"][1]
 
    if rank == root:
      C_nm_k = self.get_C_tb(self._tbf("Eigvec_k_tb.hdf5"))
 
      # slice on root first — only num_wann x num_c x num_k gets broadcast
      C_nc_k = self.c_nc_k(C_nm_k, cb_start, cb_end)
      del C_nm_k  # free memory immediately, before broadcast starts
      shape = C_nc_k.shape
      dtype = C_nc_k.dtype
    else:
      shape, dtype = None, None
 
    # broadcast metadata so non-root ranks can allocate correctly
    shape = comm.bcast(shape, root=root)
    dtype = comm.bcast(dtype, root=root)
 
    if rank != root:
      C_nc_k = np.empty(shape, dtype=dtype)
 
    # guarantee C-contiguous so ravel() returns a view, not a copy
    C_nc_k = np.ascontiguousarray(C_nc_k)
 
    # chunked Bcast — each chunk ~80 MB
    flat = C_nc_k.ravel()
    chunk_size = 10_000_000
    for i in range(0, flat.size, chunk_size):
      end = min(i + chunk_size, flat.size)
      comm.Bcast(flat[i:end], root=root)
 
    return C_nc_k


  def get_C_nc_kplusQ(self):
    """
    Returns the coefficients for conduction bands at k+Q.
    C_nc_kplusQ = C_nm_k[Q, n, c, kplusQ]
    where n is the wannier index, c is the conduction band index,
    kplusQ is the k-point index, and Q is the exciton momentum index.
    """
    method   = self.config.get("bse", {}).get("method", {})
    cnmk_inp = self._bands()                    # band window of this spin channel
    cb_start = cnmk_inp["cb_idx"][0]
    cb_end   = cnmk_inp["cb_idx"][1]
 
    if rank == root:
       # read only the conduction-band columns: num_Q x num_wann x num_c x num_k
      C_nm_k = self.get_C_tb(self._tbf("Eigvec_kplusQ_tb.hdf5"), slice(cb_start, cb_end))
      C_nc_kplusQ = self.c_nc_kplusQ(C_nm_k, 0, cb_end - cb_start)   # already sliced; phase fix

      del C_nm_k  # free memory immediately, before broadcast starts
      shape = C_nc_kplusQ.shape
      dtype = C_nc_kplusQ.dtype
    else:
      shape, dtype = None, None
 
    # broadcast metadata so non-root ranks can allocate correctly
    shape = comm.bcast(shape, root=root)
    dtype = comm.bcast(dtype, root=root)
 
    if rank != root:
      C_nc_kplusQ = np.empty(shape, dtype=dtype)
 
    # guarantee C-contiguous so ravel() returns a view, not a copy
    C_nc_kplusQ = np.ascontiguousarray(C_nc_kplusQ)
 
    # chunked Bcast — each chunk ~80 MB
    flat = C_nc_kplusQ.ravel()
    chunk_size = 10_000_000
    for i in range(0, flat.size, chunk_size):
      end = min(i + chunk_size, flat.size)
      comm.Bcast(flat[i:end], root=root)
 
    return C_nc_kplusQ


  def get_C_nv_k(self):
    """
    Returns the coefficients for valence bands only.
    C_nv_k = C_nm_k[n][v][k]
    where n is the wannier index, v is the valence band index,
    and k is the k-point index.
    """
    method    = self.config.get("bse", {}).get("method", {})
    cnmk_inp  = self._bands()                   # band window of this spin channel
    vb_start  = cnmk_inp["vb_idx"][0]
    vb_end    = cnmk_inp["vb_idx"][1]
 
    if rank == root:
      C_nm_k = self.get_C_tb(self._tbf("Eigvec_k_tb.hdf5"))
 
      # slice on root first — only num_wann x num_v x num_k gets broadcast
      C_nv_k = self.c_nv_k(C_nm_k, vb_start, vb_end)
      del C_nm_k  # free memory immediately, before broadcast starts
      shape = C_nv_k.shape
      dtype = C_nv_k.dtype
    else:
      shape, dtype = None, None
 
    # broadcast metadata so non-root ranks can allocate correctly
    shape = comm.bcast(shape, root=root)
    dtype = comm.bcast(dtype, root=root)
 
    if rank != root:
      C_nv_k = np.empty(shape, dtype=dtype)
 
    # guarantee C-contiguous so ravel() returns a view, not a copy
    C_nv_k = np.ascontiguousarray(C_nv_k)
 
    # chunked Bcast — each chunk ~80 MB
    flat = C_nv_k.ravel()
    chunk_size = 10_000_000
    for i in range(0, flat.size, chunk_size):
      end = min(i + chunk_size, flat.size)
      comm.Bcast(flat[i:end], root=root)
 
    return C_nv_k
 

  def get_E_ck(self):
    """
    Returns the Electronic single particle bands
    for conduction bands
    Mind: Python starts from 0 and so do we. 
    """
    method = self.config.get("bse", {}).get("method", {})
    bands_data = self._bands()                  # band window of this spin channel
    cb_start = bands_data["cb_idx"][0] 
    cb_end = bands_data["cb_idx"][1]
    if method == "tb":
      return self.get_E_tb(self._tbf("Eigval_k_tb.hdf5"))[cb_start:cb_end]
    else:
      if rank == root:
        print_f("Unknown method! Aborting...")
      comm.Abort(1)


  def get_E_ckplusQ(self):
    """
    Omly relevant for k+Q for the TB method.
    Method DFT reshuffles to extract E_ckplusQ. 
    Mind: Python starts from 0 and so do we.
    """
    method = self.config.get("bse", {}).get("method", {})
    bands_data = self._bands()                  # band window of this spin channel
    cb_start = bands_data["cb_idx"][0]
    cb_end = bands_data["cb_idx"][1]
    if method == "tb":
      return self.get_E_tb(self._tbf("Eigval_kplusQ_tb.hdf5"))[:,cb_start:cb_end,:]
    else:
      if rank == root:
        print_f("You must set method to 'tb' to do this!")
        print_f("Exiting...")
      comm.Abort(1)


  def get_E_vk(self):
    """
    Returns the Electronic single particle bands
    for valence bands
    Mind: Python starts from 0 and so do we.
    """
    method = self.config.get("bse", {}).get("method", {})
    bands_data = self._bands()                  # band window of this spin channel
    vb_start = bands_data["vb_idx"][0] 
    vb_end = bands_data["vb_idx"][1] 
    if method == "tb":
      return self.get_E_tb(self._tbf("Eigval_k_tb.hdf5"))[vb_start:vb_end]
    else:
      if rank == root:
        print_f("Unknown method! Aborting...")
      comm.Abort(1)


  def get_E_tb(self, filename):
    """
    Load the E_nk file (num_band x num_kpt dimension)
    Data is loaded on the root and distributed to all participating
    ranks. 
    """
    return self.load_and_distribute_hdf5_array(filename, dataset_key="Eigenvalues")


  def get_C_tb(self, filename, bands=None):
    """
    Load the C_nm_k file (num_band x num_band x num_kpt, or with a leading Q axis).
    bands: optional slice of band columns (second-to-last axis), read
    directly from HDF5 so only those bands are loaded.
    Note that this is called at root. No need to broadcast it.
    """
    with h5py.File(filename, "r") as eigvec_file:
      if bands is None:
        return eigvec_file["Eigenvectors"][:]
      return eigvec_file["Eigenvectors"][..., bands, :]
    

  def phasefix(self, C_nm_k):
    """
    Fixes the phase of single-particle wave-functions
    by choosing the sum of basis-set coeffs of wfns 
    to be a real number. 
    Ref: Rohlfing and Louie, PRB 62 (2000).
    Args:
      C_nm_k: Linear Combination of Atomic or Atomic-like
              Orbital coefficients
    Returns:
      C_nm_k: Phase fixed coeeficients
    """
    if rank == root:
      print_f("Fixing the phases of single-particle eigenvectors (Cnmk's)")
    if C_nm_k.ndim == 3:
      # for each Bloch wave-functions (m)
      for i in range(C_nm_k.shape[1]):
        # for each electronic k-point
        for j in range(C_nm_k.shape[2]):
          # Sum over Basis-set coefficients
          # Basis sets could come from TB/DFT
          s = np.sum(C_nm_k[:,i,j])
          phase = np.exp(-1j*np.angle(s))
          C_nm_k[:,i,j] = phase*C_nm_k[:,i,j]

          # Check if phase fixing worked
          if abs(np.imag(np.sum(C_nm_k[:,i,j]))) > 10**-8:
            abort_f("ERROR: Phase fixing didn't work properly. Aborting...")
    elif C_nm_k.ndim == 4:
      for iQ in range(C_nm_k.shape[0]):
        # for each Bloch wave-functions (m)
        for i in range(C_nm_k.shape[2]):
          # for each electronic k-point
          for j in range(C_nm_k.shape[3]):
            # Sum over Basis-set coefficients
            # Basis sets could come from TB/DFT
            s = np.sum(C_nm_k[iQ,:,i,j])
            phase = np.exp(-1j*np.angle(s))
            C_nm_k[iQ,:,i,j] = phase*C_nm_k[iQ,:,i,j]

            # Check if phase fixing worked
            if abs(np.imag(np.sum(C_nm_k[iQ,:,i,j]))) > 10**-8:
              abort_f("ERROR: Phase fixing didn't work properly. Aborting...")
    return C_nm_k



  def c_nc_k(self,C_nm_k,cb_min,cb_max):
    """
    Separate Conduction band manifold
    (num_wann x num_bloch x num_kpt)
    """
    return self.phasefix(np.ascontiguousarray(C_nm_k[:, cb_min:cb_max, :]))

  def c_nc_kplusQ(self,C_nm_k,cb_min,cb_max):
    """
    Separate Conduction band manifold
    (num_Q x num_wann x num_bloch x num_kpt)
    """
    return self.phasefix(np.ascontiguousarray(C_nm_k[:, :, cb_min:cb_max, :]))


  def c_nv_k(self,C_nm_k,vb_min,vb_max):
    """
    Separate Valence band manifold
    """
    return self.phasefix(np.ascontiguousarray(C_nm_k[:, vb_min:vb_max, :]))


  def is_hermitian(self, M, tol=1e-8, n_samples=500):
    """
    Abort if M is not Hermitian (relative tolerance tol). Matrices larger than
    10000 are checked on n_samples random pairs. The check is local to the
    calling rank, so that rank prints the message.
    """
    re = M.shape[0]
    if re > 10000:
      rng   = np.random.default_rng(seed=42)
      idx_i = rng.choice(re, n_samples, replace=False)
      idx_j = rng.choice(re, n_samples, replace=False)
      diff  = np.abs(M[idx_i, idx_j] - M[idx_j, idx_i].conj())
      scale = np.abs(M[idx_i, idx_j]) + 1.0
      rel   = diff / scale
      if not np.all(rel < tol):
        worst = np.argmax(rel)
        print_f(f"ERROR [rank {rank}]: not Hermitian (sampled {n_samples} pairs) — "
                f"max relative: {rel.max():.2e}, max absolute: {diff.max():.2e}")
        print_f(f"  Worst pair: i={idx_i[worst]}, j={idx_j[worst]}, "
                f"M[i,j]={M[idx_i[worst], idx_j[worst]]:.6e}, "
                f"M[j,i]*={M[idx_j[worst], idx_i[worst]].conj():.6e}")
        comm.Abort(1)
    else:
      diff  = np.abs(M - M.conj().T)
      scale = np.abs(M) + 1.0
      rel   = diff / scale
      if not np.all(rel < tol):
        worst = np.unravel_index(np.argmax(rel), rel.shape)
        print_f(f"ERROR [rank {rank}]: not Hermitian (full {re}x{re}) — "
                f"max relative: {rel.max():.2e}, max absolute: {diff.max():.2e}")
        print_f(f"  Worst element: i={worst[0]}, j={worst[1]}, "
                f"M[i,j]={M[worst[0], worst[1]]:.6e}, "
                f"M[j,i]*={M[worst[1], worst[0]].conj():.6e}")
        comm.Abort(1)


  def _exciton_wfn_block(self, A, Rvec, kvec, C_free, C_fixed, n3list, s_chunk=64):
    """
    Exciton envelope in real space for a block of excitons, one spin channel,
    one row per orbital n1 of the free particle:
      Psi_S(n1, R) = sum_k e^{ik.R} sum_c C_free[n1,c,k] sum_v A^S[c,v,k] h[v,k]
      h[v,k] = conj( sum_{n3 in fixed site} C_fixed[n3,v,k] )
    Each sum is done once and the last step is one matrix product (BLAS);
    call it inside P.blas().
      A       : (nS, n_c, n_v, nk)  exciton coefficients of the block
      Rvec    : (nR, 3)  cells (pass -Rvec when the electron is fixed)
      kvec    : (nk, 3)
      C_free  : (num_wan, n_c, nk) coefficients of the free particle
      C_fixed : (num_wan, n_v, nk) coefficients of the fixed particle
      n3list  : [id, first, end] of the fixed site
    Returns Psi with shape (nS, num_wan, nR).
    """
    nS, nk, nR = A.shape[0], kvec.shape[0], Rvec.shape[0]
    Ck = np.ascontiguousarray(C_free.transpose(2, 0, 1))             # (nk, num_wan, n_c)

    # Fixed particle and phases, shared by all excitons
    h = C_fixed[n3list[1]:n3list[2]].sum(axis=0).conj()               # (n_v, nk)
    phase = np.exp(1j * (kvec @ Rvec.T))                              # (nk, nR)

    Psi = np.empty((nS, Ck.shape[1], nR), dtype=np.complex128)
    for s0 in range(0, nS, s_chunk):
      s1 = min(nS, s0 + s_chunk)
      B = np.einsum("scvk,vk->kcs", A[s0:s1], h)                      # (nk, n_c, ns)
      G = np.matmul(Ck, B)                                            # (nk, num_wan, ns)
      Psi_r = phase.T @ G.reshape(nk, -1)                             # (nR, num_wan*ns)
      Psi[s0:s1] = Psi_r.reshape(nR, Ck.shape[1], s1 - s0).transpose(2, 1, 0)
    return Psi


  def get_exciton_wfn(self, r_fixed, fixed="rh", num_S=None, S_indices=None):
    """
    Computes the exciton wave-function in real-space
    for a fixed position of the hole or the electron
    Parameters:
      r_fixed: (x,y,z)- position of the fixed particle in Angstrom
      fixed: "rh" -> hole fixed at r_fixed, wfn over electron positions
        "re" -> electron fixed at r_fixed, wfn over hole positions
      num_S: number of exciton indices to use, states 0..num_S-1
        (ignored if S_indices is given)
      S_indices: explicit list/array of exciton state indices to use,
        e.g. [3, 47, 112]. Overrides num_S if provided.
    Output: one row per orbital of the free particle, shape (num_S, num_wann, nR);
      the weight of a site is the sum of |Psi|^2 over its orbitals (pp.py does this)
    Spin:
      unpolarized / spinorbit: dataset "exciton_wfn"
      polarized: datasets "exciton_wfn_up" and "exciton_wfn_dn"; the spin parts
        are orthogonal, so |Psi_S|^2 = |Psi_up|^2 + |Psi_dn|^2 (not |Psi_up + Psi_dn|^2)
    """
    if fixed not in ("rh", "re"):
      abort_f(f"ERROR: fixed must be 'rh' or 're', got {fixed!r}. Aborting...")
    particle = "hole" if fixed == "rh" else "electron"
    r_fixed = np.asarray(r_fixed, dtype=float)

    if S_indices is None:
      if num_S is None:
        abort_f("ERROR: Must specify either num_S or S_indices. Aborting...")
      S_indices = list(range(num_S))
    else:
      S_indices = list(S_indices)
    num_S = len(S_indices)


    io_files = self.set_exciton_io_files()
    Exciton_wfn_file = io_files[f"wfn_{fixed}_file"]
    n3 = self.get_fixed_loc(r_fixed)
    if n3 is None:
      abort_f(f"ERROR: Use a {particle} position ({fixed}) that falls within 0.5 Ang. Aborting...")
    else:
      if rank == root:
        print_f()
        print_f(f"Computing {num_S} exciton wave function by fixing "
          f"{particle} @{r_fixed}")
        print_f(f"Using exciton indices: {S_indices}")
        print_f(f"Wannier Functions from {n3[1]} to {n3[2]} will be used")
        print_f(f"By default, I will use Gamma point for visualization!")

    map_wf = self.wanfuncs                   
    pos_wf = map_wf[:, 3:6].astype(float)
    ind_wf = map_wf[:, 0:3].astype(int)

    Gamma_idx = self.select_Gamma()
    eigvecs = self.load_and_distribute_eigensol(
      io_files["eigenvec_file"], Gamma_idx)

    # Spin channels: one (unpolarized/spinorbit) or up and dn (polarized)
    if self.spin == "polarized":
      spin_labels = ["up", "dn"]
      C_c = self.C_nc_kplusQ_spin; C_v = self.C_nv_k_spin
    else:
      spin_labels = [None]
      C_c = [self.C_nc_kplusQ]; C_v = [self.C_nv_k]
    n_spin = len(spin_labels)
    num_k  = self.C_nv_k.shape[2]
    # Size of each channel's part of the eigenvector: nc * nv * nk
    n_s = [C_c[s].shape[2] * C_v[s].shape[1] * num_k for s in range(n_spin)]
    if eigvecs.shape[0] != sum(n_s):
      abort_f(f"ERROR: eigenvectors have {eigvecs.shape[0]} rows, but the band windows "
              f"give {sum(n_s)} (spin: {self.spin}). Rediagonalize. Aborting...")

    # Distribute exciton indices across MPI ranks
    Slist = self.distribute_full(num_S, rank, size)
    local_size = Slist[1] - Slist[0]
    local_S_indices = S_indices[Slist[0]:Slist[1]]
    n_rows = int(ind_wf[:, 2].max())                                     # number of orbitals
    local_exciton_wfn = np.zeros(
      (n_spin, local_size, n_rows, self.Rvec_wfn.shape[0]),
      dtype=np.complex128)

    # Psi_S(re, rh) = sum_{cvk} A_cvk psi_ck(re) psi*_vk(rh)   (per spin channel)
    #   rh fixed: kernel(A_cvk, R, C_c, C_v)
    #   re fixed: kernel(A^T, -R, conj(C_v), conj(C_c)), A: (c,v,k) -> (v,c,k)
    # All local excitons of a channel at once, as matrix products (BLAS threads)
    n3_int = n3[0:3].astype(int)
    with P.blas():
      offset = 0
      for s in range(n_spin):
        n_c, n_v = C_c[s].shape[2], C_v[s].shape[1]
        A = eigvecs[offset:offset + n_s[s]][:, local_S_indices].T.reshape(
          (local_size, n_c, n_v, num_k))                                  # (S, c, v, k)
        if fixed == "rh":
          local_exciton_wfn[s] = self._exciton_wfn_block(
            A, self.Rvec_wfn, self.kvec, C_c[s][Gamma_idx], C_v[s], n3_int)
        else:
          local_exciton_wfn[s] = self._exciton_wfn_block(
            A.transpose(0, 2, 1, 3), -self.Rvec_wfn, self.kvec,
            C_v[s].conj(), C_c[s][Gamma_idx].conj(), n3_int)
        offset += n_s[s]

    local_indices = np.arange(Slist[0], Slist[1], dtype=np.int32)
    send_data = (local_indices, local_exciton_wfn)
    all_data = comm.gather(send_data, root=root)
    if rank == root:
      dset_names = (["exciton_wfn"] if n_spin == 1
                    else [f"exciton_wfn_{label}" for label in spin_labels])
      try:
        print_f(f"Writing {Exciton_wfn_file} for exciton wfns.")
        with h5py.File(Exciton_wfn_file, "w") as f:
          for s, dset_name in enumerate(dset_names):
            dset = f.create_dataset(
              dset_name,
              shape=(num_S, n_rows, self.Rvec_wfn.shape[0]),
              dtype=np.complex128)
            for indices, values in all_data:
              dset[indices, :, :] = values[s]
          f.attrs["fixed"] = fixed
          f.attrs["r_fixed"] = r_fixed
          f.attrs["per_orbital"] = True
      except Exception as e:
        abort_f(f"Error writing HDF5 file '{Exciton_wfn_file}': {e}")

      # Save Rvec, pos_wf, and S_indices for reference
      # (Rvec, not -Rvec: output index j is the free particle in cell +R_j)
      np.savetxt("Rvec.txt", self.Rvec_wfn, fmt="%.8f")                     
      np.savetxt("pos_wf.txt", map_wf, fmt="%.8f")
      np.savetxt("S_indices.txt", np.array(S_indices), fmt="%d")


  def get_exciton_wfn_at_rh(self, rh, num_S=None, S_indices=None):
    """
    Hole fixed at rh. Wrapper kept for backward compatibility.
    """
    return self.get_exciton_wfn(rh, fixed="rh",
      num_S=num_S, S_indices=S_indices)


  def get_exciton_wfn_at_re(self, re, num_S=None, S_indices=None):
    """
    Electron fixed at re. Counterpart of get_exciton_wfn_at_rh.
    """
    return self.get_exciton_wfn(re, fixed="re",
      num_S=num_S, S_indices=S_indices)


  def get_fixed_loc(self, r_fixed):
    """
    For a given hole-location, find the Wannier functions
    that corresponds to n3. See Eqn.7 of our paper.
    https://www.nature.com/articles/s41699-025-00538-4
    """
    wf_loc = self.config.get("bse", {}).get("wannier_io", {}
      ).get("wf_location")
    using_mlwf = self.config.get("bse", {}).get("wannier_io", {}
      ).get("using_mlwf", False)
    # Defaults
    if not isinstance(wf_loc, str) or wf_loc.strip() == "":
      wf_loc = "atom_centered"
    map_wf = self.wan2bse.map_WF(using_mlwf=using_mlwf,
      mode=wf_loc)
    r_fixed = np.asarray(r_fixed)
    if r_fixed.shape != (3,):
      if rank == root:
        print_f("Input 'r_fixed' must be a 3-element vector.")
      comm.Abort(1)

    for i in range(map_wf.shape[0]):
      pos = map_wf[i, 3:6]
      if np.linalg.norm(pos - r_fixed) < 0.5:
        return map_wf[i, :]
    return None


  def estimate_memory_from_config(self):
    """
    Estimate peak memory per rank for each main function.
    Quick estimate for the user: small effects (boundary R points,
    per-rank k-slices, temporary read buffers) are left out.
    Spin: polarized has two channels (up, dn) with their own band windows;
    the BSE matrix size is re = n_up + n_dn, n_s = nc_s * nv_s * nk.
    """
    method        = self.config.get("bse", {}).get("method", {})
    spin          = self.config["spin"]
    labels        = ["up", "dn"] if spin == "polarized" else [None]
    bands         = self.config["bse"][method]["bands"]
    bands_s       = [bands.get(l, bands) for l in labels]      # per-channel window (as _bands())
    nc_s          = [b["cb_idx"][1] - b["cb_idx"][0] for b in bands_s]
    nv_s          = [b["vb_idx"][1] - b["vb_idx"][0] for b in bands_s]
    nc, nv        = sum(nc_s), sum(nv_s)                       # summed over channels
    kgrid         = self.config["bse"][method]["kgrid"]
    nk            = kgrid[0] * kgrid[1] * kgrid[2]
    nR            = nk
    n_s           = [c * v * nk for c, v in zip(nc_s, nv_s)]
    re            = sum(n_s)
    n_ch          = len(labels)
    diagon_method = self.config.get("diagonalize", {}).get("library", "lapack")
    num_eigs      = self.config.get("diagonalize", {}).get("num_eigs", None)
    nev           = re if num_eigs is None else min(num_eigs, re)

    # Number of Q points (1 for Q=0)
    qcfg = self.config.get("bse", {}).get("qpoints", {})
    Qvec = self.get_interpolated_points(qcfg.get("hspoints", {}), qcfg.get("num_points", {}))
    nQ   = 1 if np.allclose(Qvec, 0, atol=1e-8) else Qvec.shape[0]

    # Input block for the chosen engine (both use a Wannier90-format hr file)
    engine   = self.config["bse"][method]["engine"]
    io_key   = {"wannier90": "wannier_io", "custom_tb": "custom_tb_io"}[engine]
    io_cfg   = self.config["bse"][io_key]
    io_ch    = io_cfg["up"] if spin == "polarized" else io_cfg  # same num_wann in both channels
    nW       = self._read_nwann_from_hr(io_ch["hr_file"])

    add_direct        = self.config.get("eh_interaction", {}).get("include", {}).get("direct", False)
    add_exchange      = self.config.get("eh_interaction", {}).get("include", {}).get("exchange", False)
    screened_exchange = self.config.get("eh_interaction", {}).get("include", {}).get("screen_exchange", False)
    mem_limit_gb      = self.config.get("memory", {}).get("limit_gb", 256.0)
    add_coul          = add_exchange and not screened_exchange

    ranks_per_node = int(os.environ.get("SLURM_NTASKS_PER_NODE", size))
    n_threads      = int(os.environ.get("OMP_NUM_THREADS", 1))

    c128 = 16; f64 = 8
    gb   = lambda b: b / 1024**3
    fmt  = lambda b: f"{gb(b):>8.2f} GB" if b >= 1024**3 else f"{b/1024**2:>8.1f} MB"

    # BSE rows held per rank before the gather (largest spin block, one Q)
    n_max     = max(n_s)
    rows_rank = -(-n_max // size)                             # ceil(n_max / size)
    # Spin blocks read before assembling H (polarized only)
    n_blocks  = (n_s[0]**2 + n_s[1]**2 + n_s[0] * n_s[1]) if spin == "polarized" else 0

    # write_exciton_H (H_optfull_fast): site-basis potentials, built once
    nS      = nW                                      # sites (<= nW; = nW for wf_centered)
    nq_W    = min(nk, nk // 2 + 4)                    # stored q = k - k' (one of each +-q)
    nQ_all  = Qvec.shape[0]                           # V(Q) is built for every Q in the list
    ncv     = max(c * v for c, v in zip(nc_s, nv_s))  # largest spin block (columns)
    vr      = nR * nS * nS * f64                      # one V(R) array
    vr_coul = 0 if (add_exchange and screened_exchange) else vr   # zeros array if exchange off
    W_q     = nq_W * nS * nS * c128
    V_Q     = nQ_all * nS * nS * c128
    C_in    = nW * nv * nk * c128 + nW * nc * nk * nQ * c128
    C_kbo   = nW * (nv + 2 * max(nc_s)) * nk * c128   # (k, band, orbital) copies

    funcs = {
        "_setup_tb": {
          "eigvec"         : nW * nW * nk * nQ * c128,
          "H_k (tmp)"      : nW * nW * nk * nQ * c128,
          "grad_H_k (tmp)" : nW * nW * nk * nQ * 3 * c128,
          "H(R) (hr.dat)"  : nR * nW * nW * c128,
        },
        "POTENTIAL": {
          "W or V + gathered chunks"  : 2 * nR * nW * nW * f64 if (add_direct or add_coul) else 0,
        },
        "write_exciton_H (potentials)": {
          "C_nv_k + C_nc_kplusQ"         : C_in,
          "V_r_keld"                     : vr,
          "V_r_coul, then W_q (in turn)" : max(vr_coul, W_q),
          "V_Q (all Q)"                  : V_Q,
        },
        "write_exciton_H (rows)": {
          "C_nv_k + C_nc_kplusQ"         : C_in,
          "C copies (k, band, orb)"      : C_kbo,
          "W_q"                          : W_q,
          "V_Q (all Q)"                  : V_Q,
          "E_cols (one Q)"               : nk * ncv * nS * c128,
          "H rows (local_data)"          : rows_rank * n_max * c128,
        },
      }

    if diagon_method == "elpa":
      funcs["_elpa_preprocess_ham"] = {
          "H_eh (full)"          : re * re * c128,
          "spin blocks (tmp)"    : n_blocks * c128,
        }
      funcs["diagon_BSE"] = {
          "H + eigvec (distributed)" : 2 * re * re * c128 // size,
          "H rows read (tmp)"        : int(re * re * c128 / np.sqrt(size)),
          "eigvec assembled (root)"  : re * nev * c128,
        }
    else:
      funcs["diagon_BSE"] = {
          "H_eh"                : re * re * c128,
          "eigvec"              : re * nev * c128,
          "workspace (approx.)" : re * re * c128,
        }

    funcs["optical_conductivity"] = {
          "C_nv_k"      : nW * nv * nk * c128,
          "C_nc_kplusQ" : nW * nc * nk * nQ * c128,
          "H_k"         : n_ch * nW * nW * nk * c128,
          "grad_H_k"    : n_ch * nW * nW * nk * 3 * c128,
          "eigvec"      : re * nev * c128,
        }
    funcs["get_exciton_wfn"] = {
          "C_nv_k"      : nW * nv * nk * c128,
          "C_nc_kplusQ" : nW * nc * nk * nQ * c128,
          "eigvec"      : re * nev * c128,
        }

    notes = {
      "_setup_tb"            : "root; H(R) on every rank; one spin channel at a time",
      "POTENTIAL"            : "root, while building W(R) / V(R)",
      "write_exciton_H (potentials)" : "all ranks, while building W(q), V(Q)",
      "write_exciton_H (rows)"       : "all ranks, while building H rows",
      "_elpa_preprocess_ham" : "root only",
      "diagon_BSE"           : "root only" if diagon_method == "lapack" else "all ranks (+ root)",
      "optical_conductivity" : "all ranks",
      "get_exciton_wfn"      : "all ranks",
    }

    if rank == root:
      print_f(f"  Peak memory per rank")
      print_f(f"  spin={spin}, nW={nW}, nk={nk}, nQ={nQ}, nv={nv}, nc={nc}, re={re}, nev={nev}")
      if spin == "polarized":
        print_f(f"  n_up={n_s[0]} (nc={nc_s[0]}, nv={nv_s[0]}), n_dn={n_s[1]} (nc={nc_s[1]}, nv={nv_s[1]})")
      print_f(f"  ranks={size} ({ranks_per_node}/node) | threads={n_threads} | diagon={diagon_method}")
      print_f()
      for fname, mem in funcs.items():
        total = sum(mem.values())
        if total == 0:
          continue
        flag  = " ← exceeds limit" if gb(total) > mem_limit_gb else ""
        print_f(f"  {fname} ({notes[fname]})")
        for name, nb in mem.items():
          if nb > 0:
            print_f(f"    {name:<26} {fmt(nb)}")
        print_f(f"    {'Peak per rank':<26} {fmt(total)}{flag}")
        print_f()
      print_f(f"  Limit: {mem_limit_gb:.0f} GB/rank | node total = peak × {ranks_per_node} ranks")
      print_f()
      return max(sum(m.values()) for m in funcs.values())


  def _read_nwann_from_hr(self, hr_file):
    """
    Number of Wannier functions (orbitals) from the second line
    of a Wannier90-format _hr.dat file.
    """
    with open(hr_file) as f:
      f.readline()                    # comment/date line
      return int(f.readline().split()[0])


  def _read_nwann_from_win(self, win_file):
    """
    Read num_wann from Wannier90 win file — lightweight text read only.
    """
    with open(win_file, "r") as f:
      for line in f:
        l = line.strip().lower()
        if l.startswith("num_wann"):
          return int(l.split("=")[-1].strip())
    if rank == root:
      print_f("WARNING: num_wann not found in win file — skipping memory check.")
    return 0


  def _check_spin_channels_share_geometry(self):
    """
    One potential (W, V) is used for all spin channels, because it depends
    only on orbital positions. That is valid only if every channel has the
    same orbital blocks (same projections, same order) and the same
    orbital positions within a tolerance (Angstrom). Always true for one channel.
    """
    if len(self.wan2bse_spin) < 2:
      return
    wio        = self.config.get("bse", {}).get("wannier_io", {})
    wf_loc     = wio.get("wf_location")
    using_mlwf = wio.get("using_mlwf", False)
    tol        = wio.get("spin_position_tol", 0.1)   # Angstrom
    if not isinstance(wf_loc, str) or wf_loc.strip() == "":
      wf_loc = "atom_centered"     # same default as map_wannier_functions

    ref  = self.wanfuncs           # mapping of the first channel
    dmax = 0.0
    for s, w in enumerate(self.wan2bse_spin[1:], start=1):
      other = w.map_WF(using_mlwf=using_mlwf, mode=wf_loc)
      # Same orbital blocks: rows and (start, end) WF indices must match
      if (other.shape != ref.shape or
          not np.array_equal(other[:, 1:3].astype(int), ref[:, 1:3].astype(int))):
        abort_f(f"ERROR: spin channel {s} has different Wannier-function blocks than channel 0 "
                f"(projections or their order differ). One shared potential cannot be used. Aborting...")
      # Same positions (atoms for atom_centered/nearest_atom, WF centres for wf_centered)
      d = np.linalg.norm(other[:, 3:6].astype(float) - ref[:, 3:6].astype(float), axis=1)
      dmax = max(dmax, float(d.max()))
      if dmax > tol:
        abort_f(f"ERROR: orbital positions differ between spin channels by up to {dmax:.3f} Å "
                f"(> spin_position_tol = {tol} Å) with wf_location: {wf_loc}. "
                f"Use wf_location: nearest_atom or atom_centered (same positions for both spins), "
                f"or raise spin_position_tol if this difference is acceptable. Aborting...")
    if rank == root:
      print_f(f"Spin channels share orbital positions (max difference {dmax:.1e} Å): one potential for all channels.")


  def check_parallel_layout(self, peak_bytes=None):
    """
    Check that the estimated peak memory per rank, times the ranks on a node,
    fits in the node's memory. Ranks and threads are checked by
    pymex_parallel.setup and printed in the banner (P.report).
    """
    try:
      mem_node = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
      mem_node = None
    if rank != root or not (peak_bytes and mem_node):
      return
    ranks_node = P.local_size                      # ranks on root's node
    total      = peak_bytes * ranks_node
    if total > 0.9 * mem_node:
      print_f(f"  WARNING: {ranks_node} ranks x {peak_bytes/1024**3:.1f} GB = {total/1024**3:.0f} GB "
              f"exceeds 90% of node memory ({mem_node/1024**3:.0f} GB). Use at most "
              f"{max(1, int(0.9 * mem_node // peak_bytes))} ranks per node.")
    else:
      print_f(f"  Memory  {ranks_node} ranks x {peak_bytes/1024**3:.2f} GB fits in node memory "
              f"({mem_node/1024**3:.0f} GB)")
    print_f()