import os, sys
import yaml
import numpy as np
from datetime import datetime
from functools import partial
from mpi4py import MPI
print_f = partial(print, flush=True)
from .generic_func import *
import copy

# MPI setup
from .mpi_env import comm, size, rank, root, P

import textwrap
import platform 

# ------------- General --------------------
from . import __version__     # set in pyproject.toml

CITATIONS = [
    "I. Maity, A. A. Mostofi, and J. Lischner, \"Atomistic theory of "
    "twist-angle dependent intralayer and interlayer exciton properties in "
    "twisted bilayer materials\", npj 2D Mater. Appl. 9, 20 (2025). "
    "doi:10.1038/s41699-025-00538-4",
    "I. Maity, A. A. Mostofi, Á. Rubio, and J. Lischner, \"Moiré trapping "
    "of quadrupolar excitons in van der Waals trilayers\", "
    "arXiv:2606.16557 (2026). doi:10.48550/arXiv.2606.16557",
]

# Dependencies (Add stuff as needed)
DEPENDENCIES = [
    ("numpy",      ["numpy"]),
    ("scipy",      ["scipy"]),
    ("sympy",      ["sympy"]),
    ("matplotlib", ["matplotlib"]),
    ("cython",     ["Cython", "cython"]),
    ("mpi4py",     ["mpi4py"]),
    ("h5py",       ["h5py"]),
    ("pyyaml",     ["PyYAML", "pyyaml"]),
    ("threadpoolctl", ["threadpoolctl"]),
    ("elpa",       ["elpa", "pyelpa"]),
]

# Defaults for technical keys. Keys that change the physics are in REQUIRED.
DEFAULTS = {
  "restart": "from_scratch",
  "bse": {
    "tb": {"cb_shift": 0.0, "shift_score_tol": 0.1},
    "wannier_io": {"using_mlwf": False, "spin_position_tol": 0.1},
  },
  "eh_interaction": {
    "real": {"thickness": 2.5},
    "include": {"screen_exchange": False, "updn_exchange": True},
  },
  "diagonalize": {"library": "lapack", "tol": 1e-6, "maxiter": 500},
  "system": "cpu",
  "memory": {"limit_gb": 256.0},
}

# Keys every input must set (paths joined by ".")
REQUIRED = [
  "excitation", "material", "spin",
  "bse.method", "bse.tb.engine", "bse.tb.bands", "bse.tb.kgrid",
  "bse.qpoints.hspoints", "bse.qpoints.num_points",
  "eh_interaction.space",
  "eh_interaction.include.direct", "eh_interaction.include.exchange",
  "absorption.photon_energy",
]


def _pkg_version(names):
  """
  Return the installed version of a package, or None if not installed.
  """
  from importlib.metadata import version, PackageNotFoundError
  for name in names:
    try:
      return version(name)
    except PackageNotFoundError:
      continue
  return None


def _blas_name(module):
  """
  Name of the BLAS that numpy or scipy was built with (e.g. accelerate,
  scipy-openblas, mkl), or "-" if it cannot be read.
  """
  try:
    return module.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
  except Exception:
    return "-"
# -----------------------------------------------------------------------------

def num_if_list(x):
  """
  Returns the first element if x is a list, 
  otherwise returns x itself.
  """
  if isinstance(x, list):
    return x[0]
  return x


def list_if_num(x):
  """
  Ensure that x is a list. If it is a scalar, wrap it in a list.
  """
  if isinstance(x, list):
    return x
  return [x]

def is_filename(s):
  """
  Heuristic to detect if a string is a filename.
  """
  return (
    isinstance(s, str)
    and (
      any(s.endswith(ext) for ext in ['.dat', '.hdf5', 
                                      '.bands', '.win', 
                                      '.wout', '.mat'])
      or '/' in s
      or '\\' in s
      or '.' in os.path.basename(s)
    )
  )

def lowercase_keys_except_filenames(obj, key=""):
  """
  Recursively lowercase all dict keys and string values, except filenames:
  values of keys ending in 'file' and strings that look like paths
  (paths are case-sensitive on Linux).
  """
  if isinstance(obj, dict):
    return {
      k.lower(): lowercase_keys_except_filenames(v, k.lower())
      for k, v in obj.items()
    }
  elif isinstance(obj, list):
    return [lowercase_keys_except_filenames(i, key) for i in obj]
  elif isinstance(obj, str):
    return obj if (key.endswith("file") or is_filename(obj)) else obj.lower()
  else:
    return obj

def merge_defaults(config, defaults):
  """
  Fill keys missing from config with values from defaults (recursively).
  Keys given in the input always win.
  """
  for key, value in defaults.items():
    if config.get(key) is None:
      config[key] = copy.deepcopy(value)
    elif isinstance(value, dict) and isinstance(config[key], dict):
      merge_defaults(config[key], value)
  return config


def require(config, path):
  """
  Abort with a clear message if the key path (e.g. "bse.tb.kgrid") is missing.
  """
  node = config
  for key in path.split("."):
    if not isinstance(node, dict) or node.get(key) is None:
      abort_f(f"ERROR: '{path.replace('.', ': ')}' must be set in the input. Aborting...")
    node = node[key]
  return node


def read_yaml(yaml_file):
  """
  Read a YAML configuration file and return its contents
  with all keys lowercased. Skips lines starting with '#' or '!'.
  """
  try:
    with open(yaml_file, 'r') as file:
      yaml_lines = [
        line for line in file
        if line.strip() and not line.strip().startswith(('#', '!'))
      ]
      cleaned_yaml = ''.join(yaml_lines)        # lines keep their own newline

    config_raw = yaml.safe_load(cleaned_yaml) or {}
    config = lowercase_keys_except_filenames(config_raw)
    return merge_defaults(config, DEFAULTS)

  except FileNotFoundError:
    abort_f(f"ERROR: YAML file '{yaml_file}' not found. Aborting...")

  except yaml.YAMLError as e:
    abort_f(f"ERROR: cannot parse YAML file '{yaml_file}': {e}. Aborting...")


def print_config(config, indent=0):
  spacer = '  ' * indent
  if isinstance(config, dict):
    for key, value in config.items():
      if isinstance(value, dict):
        print_f(f"{spacer}{key}:")
        print_config(value, indent + 1)
      else:
        print_f(f"{spacer}{key}: {value}")
  elif isinstance(config, list):
    for i, item in enumerate(config):
      print_f(f"{spacer}- [{i}]")
      print_config(item, indent + 1)
  else:
    print_f(f"{spacer}{config}")


def print_yaml(yaml_file):
  """
  Print the contents of a YAML file in a formatted way.
  """
  config = read_yaml(yaml_file)
  for path in REQUIRED:
    require(config, path)
    
  width = 74
  if rank == root:
    print_f(f"\n")
    print_f("|"+width*"-"+"|")
    print_f(r"""
                  _______              ____    ____   ________   ____  ____
    _.---._      |_   __ \            |_   \  /   _| |_   __  | |_  _||_  _|
  .' (  h+ '.      | |__) |   _   __    |   \/   |     | |_ \_|   \ \  / /
 |    '-.    |     |  ___/   [ \ [  ]   | |\  /| |     |  _| _     > `' <
  '. e-  ) .'     _| |_       \ '/ /   _| |_\/_| |_   _| |__/ |  _/ /'`\ \_
    '-...-'      |_____|    [\_:  /   |_____||_____| |________| |____||____|
                             \__.'
""")
    print_f("|"+width*" "+"|")
    print_f("|"+ "PyMEX (Python package for Modelling Electronic eXcitations)".center(width)+"|")
    print_f("|"+ f"Version: {__version__}".center(width)+"|")
    date = datetime.now().date().strftime("%d/%m/%Y")
    time = datetime.now().time().strftime("%H:%M:%S")
    print_f("|"+f"{'Date: ' + date} {'Time: '+ time}".center(width)+"|")
    print_f("|"+width*"-"+"|")
    print_f("|"+"If you use PyMEX, please cite:".center(width)+"|")
    print_f("|"+width*" "+"|")
    for i, ref in enumerate(CITATIONS, start=1):
      lines = textwrap.wrap(f"[{i}] {ref}", width=width-4,
                            subsequent_indent="    ")
      for line in lines:
        print_f("|  "+line.ljust(width-4)+"  |")
      print_f("|"+width*" "+"|")
    print_f("|"+"BibTeX entries: see CITATION.bib in the PyMEX repository".center(width)+"|")
    print_f("|"+width*"-"+"|")
    print_f("|"+"DEPENDENCIES (versions)".center(width)+"|")
    print_f("|"+width*"-"+"|")
    print_f("|  "+f"{'python':<13}: {platform.python_version()}".ljust(width-4)+"  |")
    for label, names in DEPENDENCIES:
      ver = _pkg_version(names) or "-"
      print_f("|  "+f"{label:<13}: {ver}".ljust(width-4)+"  |")
    import scipy
    print_f("|  "+f"{'numpy blas':<13}: {_blas_name(np)}".ljust(width-4)+"  |")
    print_f("|  "+f"{'scipy blas':<13}: {_blas_name(scipy)}".ljust(width-4)+"  |")
    print_f("|"+width*"-"+"|")
    print_f("\n")

  P.report(out=print_f)          # ranks, threads, cores and notes (all ranks take part)

  if rank == root:
    print_f("\n")
    print_f("|"+width*"-"+"|")
    print_f("|"+"INPUT PARAMETERS".center(width)+"|")
    print_f("|"+width*"-"+"|")  
    print_config(config)
    print_f("|"+width*"-"+"|")
    print_f(("|"+"End of INPUT PARAMETERS".center(width)+"|"))
    print_f("|"+width*"-"+"|")
  return config


def check_excitation(excitation):
  """
  Check if the excitation type is valid.
  """
  valid_excitations = {'exciton'}
  if excitation not in valid_excitations:
    abort_f(f"ERROR: Invalid excitation type '{excitation}'. Must be one of: {', '.join(valid_excitations)}. Aborting...")


def check_material(material):
  """
  Check if the material dimensionality is valid.
  """
  valid_material = {'3d', '2d', '1d', '0d'}
  if material not in valid_material:
    abort_f(f"ERROR: Invalid material '{material}'. Must be one of: {', '.join(sorted(valid_material))}. Aborting...")


def check_file_exists(filename):
  """
  Check if a file exists and print an error message if it does not.
  """
  if not os.path.exists(filename):
    abort_f(f"ERROR: File not found: {filename}. Aborting...")


def check_tb_io(bse, spin):
  """
  Check if the tight-binding input/output files are specified correctly.
    unpolarized / spinorbit: files directly under wannier_io
    polarized             : files under wannier_io: up: and wannier_io: dn:
  """
  valid_tb = {'wannier90', 'custom_tb'}
  engine = bse["tb"]["engine"]
  if engine not in valid_tb:
    abort_f(f"ERROR: Invalid engine '{engine}'. Must be one of: {valid_tb}. Aborting...")
  elif engine == 'wannier90':
    wannier = bse["wannier_io"]
    labels  = ["up", "dn"] if spin == "polarized" else [None]
    for label in labels:
      if label is None:
        files, where = wannier, "wannier_io"
      elif label not in wannier:
        abort_f(f"ERROR: spin: polarized needs a 'wannier_io: {label}:' block "
                f"with its own files. Aborting...")
      else:
        files, where = wannier[label], f"wannier_io: {label}"

      for key in ("hr_file", "wout_file", "win_file"):
        if key not in files:
          abort_f(f"ERROR: '{key}' missing in {where}. Aborting...")
        check_file_exists(files[key])
      if files.get("wsvec_file") is not None:
        check_file_exists(files["wsvec_file"])

    if "wf_location" not in wannier:
      abort_f("ERROR: 'wf_location' missing in wannier_io. Aborting...")
  elif engine == 'custom_tb':
    custom = bse.get("custom_tb_io")
    if custom is None:
      abort_f("ERROR: engine: custom_tb needs a 'custom_tb_io' block "
              "(hr_file, geometry_file). Aborting...")
    labels = ["up", "dn"] if spin == "polarized" else [None]
    for label in labels:
      files, where = (custom, "custom_tb_io") if label is None else (custom.get(label), f"custom_tb_io: {label}")
      if files is None or "hr_file" not in files:
        abort_f(f"ERROR: 'hr_file' missing in {where}. Aborting...")
      check_file_exists(files["hr_file"])
    if "geometry_file" not in custom:
      abort_f("ERROR: 'geometry_file' missing in custom_tb_io. Aborting...")
    check_file_exists(custom["geometry_file"])
    if "wf_location" not in custom:
      abort_f("ERROR: 'wf_location' missing in custom_tb_io. Aborting...")
  

def check_bse(bse):
  """
  Check if the BSE type is valid (bands are checked by REQUIRED, the engine by check_tb_io).
  Note: Deprecating the 'dft' method in favor of 'tb' (tight-binding) for BSE calculations.
  """
  valid_bse = {'tb'}
  if bse["method"] not in valid_bse:
    abort_f(f'ERROR: Invalid BSE type {bse["method"]}. Must be one of: {", ".join(sorted(valid_bse))}. Aborting...')


def check_eh_interaction(eh_interaction):
  """
  Check if the electron-hole interaction type is valid, and that the
  parameters used by the chosen potentials are set.
  """
  valid_direct   = {'keldysh_monolayer_analytic', 'keldysh_multilayer_numeric',
                    'screened_bulk_analytic'}
  valid_exchange = {'coulomb_layered_analytic', 'coulomb_bulk_analytic'}

  # Parameters each potential uses (see bse.get_potential_in_realspace)
  uses = {
    'keldysh_monolayer_analytic':            ("epsilon_t", "epsilon_b", "rho0", "a0"),
    'keldysh_multilayer_numeric':            ("epsilon_t", "epsilon_b", "rho0", "zav", "a0"),
    'screened_bulk_analytic':                ("epsilon_inf", "a0"),
    'coulomb_layered_analytic':              ("epsilon_t", "epsilon_b", "zav", "a0"),
    'coulomb_bulk_analytic':                 ("a0",),
  }

  def fail(msg):
    abort_f(f"ERROR: {msg} Aborting...")

  if eh_interaction is None:
    fail("'eh_interaction' must be specified.")
  space = eh_interaction["space"]
  if space == 'real':
    real = eh_interaction["real"]
    direct = real.get("direct", f"{real.get('potential')}_{real.get('layer')}_{real.get('type')}")
    exchange = real.get("exchange")
    if direct not in valid_direct:
      fail(f"Invalid direct potential {direct}. Must be one of: {valid_direct}")
    if exchange not in valid_exchange:
      fail(f"Invalid exchange potential {exchange}. Must be one of: {valid_exchange}")
    include = eh_interaction["include"]
    for name, used in ((direct, include["direct"]),
                       (exchange, include["exchange"] and not include.get("screen_exchange", False))):
      if not used:
        continue
      for key in uses[name]:
        if real.get(key) is None:
          fail(f"'eh_interaction: real: {key}' must be set for {name}.")
  elif space == 'reciprocal':
    file = (eh_interaction.get("reciprocal") or {}).get("file")
    if file is None:
      fail("'eh_interaction: reciprocal: file' must be specified for reciprocal space.")
    check_file_exists(file)
  else:
    fail(f"Invalid space {space}. Must be one of: {{'real', 'reciprocal'}}")

  for term in ("direct", "exchange"):
    if not eh_interaction["include"][term]:
      print_f(f"WARNING: {term.capitalize()} interaction is not included!")
  return None


def check_absorption(absorption):
  """
  Check the absorption input (spin is checked by check_spin).
  """
  photon_energy = (absorption or {}).get("photon_energy")
  if photon_energy is None:
    abort_f("ERROR: 'absorption: photon_energy' must be specified. Aborting...")
  missing = [key for key in ("min", "max", "step", "sigma") if key not in photon_energy]
  if missing:
    abort_f(f"ERROR: 'absorption: photon_energy' is missing {missing}. Aborting...")
  if not all(isinstance(photon_energy[key], (int, float)) for key in ("min", "max", "step", "sigma")):
    abort_f("ERROR: 'photon_energy: min, max, step, sigma' must be numbers. Aborting...")
  if photon_energy["step"] <= 0 or photon_energy["sigma"] <= 0:
    abort_f("ERROR: 'photon_energy: step' and 'sigma' must be positive. Aborting...")


def check_system(system):
  """
  Check if the system parameters are valid.
  """
  valid_system = {'cpu', 'gpu'}
  if system not in valid_system:
    abort_f(f"ERROR: Invalid system type '{system}'. Must be one of: {', '.join(sorted(valid_system))}. Aborting...")
  elif system == 'gpu':
    abort_f("ERROR: system: gpu is not implemented yet. Use system: cpu. Aborting...")

def check_diagonalization(diagonalize):
  """
  Check if the diagonalization parameters are valid.
  """
  valid_library = {'lapack', 'elpa', 'lobpcg'}
  library = diagonalize["library"]
  if library not in valid_library:
    abort_f(f"ERROR: Invalid diagonalization library '{library}'. Must be one of: {', '.join(sorted(valid_library))}. Aborting...")
  if library == 'lobpcg' and not diagonalize.get("num_eigs"):
    abort_f("ERROR: diagonalize: library: lobpcg needs num_eigs, the number of lowest excitons to keep. Aborting...")

def check_spin(spin):
  """
  Check if the spin treatment is valid. No default: it must be set.
    unpolarized : one channel (singlet/triplet kernels)
    spinorbit   : one channel of spinor states
    polarized   : two channels (up, dn), each with its own tight-binding files
  """
  valid_spin = {'unpolarized', 'spinorbit', 'polarized'}
  if spin is None:
    abort_f(f"ERROR: 'spin' must be set. Must be one of: {', '.join(sorted(valid_spin))}. Aborting...")
  elif spin not in valid_spin:
    abort_f(f"ERROR: Invalid spin '{spin}'. Must be one of: {', '.join(sorted(valid_spin))}. Aborting...")
