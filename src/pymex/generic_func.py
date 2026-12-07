import time
import numpy as np
import sys
from functools import partial
import sympy as sp
print_f = partial(print, flush=True)
from .mpi_env import comm, rank, root

def abort_f(msg):
  """
  Print an error message and abort all ranks.
  Safe to call on all ranks, only on root, or only on another rank.
  """
  if rank == root:
    print_f(msg)
  else:
    time.sleep(2)                     
    print_f(f"[rank {rank}] {msg}")   
  comm.Abort(1)


def unit2super(m,A):
  """
  Returns the supercell lattice vectors of a 
  ginven unit-cell lattice vectors.
  @input
    m: array of integers (for supercell)
    A: Unit-cell lattice vectors
  """
  S = np.zeros((3,3))
  np.fill_diagonal(S,m)
  return np.matmul(A,S)


def ang2crys(A, pos):
  """
  Converts position(s) of an atom (or series of atoms)
  to crystal coordinates
  @input
    A: Lattice vectors
    pos: positions in ansgtrom
  """
  Ainv = np.linalg.inv(A)
  if len(pos.shape) == 1:
    pos_c = np.dot(pos, Ainv)
    return pos_c
  elif len(pos.shape) == 2:
    pos_c = np.zeros((pos.shape[0], pos.shape[1]))
    for i in range(pos.shape[0]):
      pos_c[i] = np.dot(pos[i], Ainv)
    return pos_c
  else:
    print_f("Unrecongnized data format!")
    print_f("Exiting...")
    sys.exit()


def crys2ang(A, pos_c):
  """
  Converts position(s) of an atom (or series of atoms)
  from crystal coordinates to angstroms.
  @input
    A: Lattice vectors
    pos_c: positions in crystal coordinates
  """
  if len(pos_c.shape) == 1:
    pos = np.dot(pos_c, A)
    return pos
  elif len(pos_c.shape) == 2:
    pos = np.zeros((pos_c.shape[0], pos_c.shape[1]))
    for i in range(pos_c.shape[0]):
      pos[i] = np.dot(pos_c[i], A)
    return pos
  else:
    print_f("Unrecongnized data format!")
    print_f("Exiting...")
    sys.exit()

# line counter
def linecounter(num_l, L):
  """
  Computes the number of lines to that writes/reads L
  elements/points with num_l of elements per line.
  """
  rem = L%num_l
  if rem != 0.0:
    l = L//num_l + 1
  else:
    l = L//num_l
  return l


# Chek unitarity of a matrix
def is_unitary(M):
  """
  Checks if a matrix, M is unitary or not.
  Works for both square and rectangular M.
  @input
   M: Matrix
  @output
    bool-True if the matrix is unitary
  """
  M = np.matrix(M)
  I = M.H * M
  return np.allclose(np.eye(I.shape[0]), I)


def LMatrix(
  chi_sym=None,
  chi_val=None,
  epsilon_b_val=None,
  epsilon_t_val=None,
  q_val=None,
):
  """
  Layer matrix for a 2D material interface.

  L(chi, epsilon_b, epsilon_t) = 1/(2*epsilon_t) *
      [[epsilon_t + epsilon_b - chi*q,  epsilon_t - epsilon_b - chi*q],
       [epsilon_t - epsilon_b + chi*q,  epsilon_t + epsilon_b + chi*q]]

  Parameters
  ----------
  chi_sym       : sympy symbol, optional. Defaults to locally defined `chi`.
  chi_val       : float, optional. Numeric value for chi.
  epsilon_b_val : float, optional. Numeric value for epsilon below.
  epsilon_t_val : float, optional. Numeric value for epsilon above.
  q_val         : float, optional. Numeric value for in-plane wavevector.

  Returns
  -------
  sympy.Matrix : Symbolic or numeric 2x2 layer matrix.
  """
  # Define symbolic variables locally
  q, epsilon_b, epsilon_t = sp.symbols('q epsilon_b epsilon_t', real=True)
  _chi = chi_sym if chi_sym is not None else sp.symbols('chi', real=True)

  # Build symbolic layer matrix
  # See paper for details: XXXXX
  L = sp.Matrix([
    [epsilon_t + epsilon_b - _chi * q,  epsilon_t - epsilon_b - _chi * q],
    [epsilon_t - epsilon_b + _chi * q,  epsilon_t + epsilon_b + _chi * q],
  ]) / (2 * epsilon_t)

  # Build substitution dictionary from provided numeric values
  subs_dict = {
    k: v for k, v in {
      q         : q_val,
      _chi      : chi_val,
      epsilon_b : epsilon_b_val,
      epsilon_t : epsilon_t_val,
    }.items()
    if v is not None
  }

  if not subs_dict:
    return L

  L = L.subs(subs_dict)

  # If any value is a float, evaluate to numeric
  if any(isinstance(v, float) for v in subs_dict.values()):
    L = L.evalf()

  return L


def PMatrix(
  d_sym=None,
  d_val=None,
  q_val=None,
):
  """
  Propagation matrix for distance d.

  P(d) = [[exp(-q*d), 0      ],
          [0,         exp(q*d)]]

  To avoid sympy's tendency to convert exp(-xxx) to
  exp(xxx) while simplifying, we define:

  P(d) = [[f, 0],
          [0,   1/f]]

  where f = exp(-q*d) <= 1 is a symbol substituted only at the end.

  Parameters
  ----------
  d_sym : sympy symbol, optional. Defaults to locally defined `d`.
  d_val : float, optional. Numeric value for distance d.
  q_val : float, optional. Numeric value for in-plane wavevector q.

  Returns
  -------
  sympy.Matrix : Symbolic or numeric 2x2 propagation matrix.
  """
  # Define symbolic variables locally
  q = sp.Symbol('q', real=True)
  _d = d_sym if d_sym is not None else sp.Symbol('d', real=True)

  # Symbol f = exp(-q*d), kept symbolic until the end
  label = str(_d)
  f_sym = sp.Symbol(f'f_{label}')

  # Build symbolic matrix
  P = sp.Matrix([
    [f_sym, 0    ],
    [0,    1/f_sym],
  ])

  # Build substitution dictionary
  # If numeric, substitute f = exp(q*d) directly
  subs_dict = {}
  if q_val is not None:
    subs_dict[q] = q_val
  if d_val is not None:
    subs_dict[_d] = d_val

  if not subs_dict:
    return P

  # Replace f_sym with exp(q*d) only when going numeric
  f_val = sp.exp(subs_dict.get(q, q) * subs_dict.get(_d, _d))
  P = P.subs(f_sym, f_val)

  if any(isinstance(v, (float, int)) for v in subs_dict.values()):
    P = P.evalf()

  return P


def SMatrix(
  e_val=None,
  epsilon_0_val=None,
  epsilon_t_val=None,
  q_val=None,
):
  """
  Source matrix for a point charge at a layer.

  S = e / (2 * epsilon_0 * epsilon_t * q) * [[-1],
                                              [ 1]]

  Parameters
  ----------
  e_val         : float, optional. Numeric value for electron charge.
  epsilon_0_val : float, optional. Numeric value for vacuum permittivity.
  epsilon_t_val : float, optional. Numeric value for epsilon above.
  q_val         : float, optional. Numeric value for in-plane wavevector.

  Returns
  -------
  sympy.Matrix : Symbolic or numeric 2x1 source matrix.
  """
  # Define symbolic variables locally
  q, e, epsilon_0, epsilon_t = sp.symbols('q e epsilon_0 epsilon_t', real=True)

  # Build symbolic matrix
  S = (e / (2 * epsilon_0 * epsilon_t * q)) * sp.Matrix([
    [-1],
    [ 1],
  ])

  # Build substitution dictionary
  subs_dict = {
    k: v for k, v in {
      q         : q_val,
      e         : e_val,
      epsilon_0 : epsilon_0_val,
      epsilon_t : epsilon_t_val,
    }.items()
    if v is not None
  }

  if not subs_dict:
    return S

  S = S.subs(subs_dict)

  if any(isinstance(v, float) for v in subs_dict.values()):
    S = S.evalf()

  return S


# ---------------------------------------------------------------------------
# Exact algebra with polynomials
# Every matrix or vector is a pair (A, s) meaning A / s, where A and s are
# polynomials in q, epsilon_b, epsilon_t, C, chi_i and f_i = exp(-q d_i).
# Products of polynomials are exact and fast; no simplify is needed.
# ---------------------------------------------------------------------------
def _mm(X, Y):
  """(A/a) (B/b) = (A B) / (a b)"""
  (A, a), (B, b) = X, Y
  return ([[A[0][0]*B[0][0] + A[0][1]*B[1][0], A[0][0]*B[0][1] + A[0][1]*B[1][1]],
           [A[1][0]*B[0][0] + A[1][1]*B[1][0], A[1][0]*B[0][1] + A[1][1]*B[1][1]]], a*b)


def _mv(X, v):
  """(A/a) (w/b) = (A w) / (a b)"""
  (A, a), (w, b) = X, v
  return ([A[0][0]*w[0] + A[0][1]*w[1], A[1][0]*w[0] + A[1][1]*w[1]], a*b)


def _vadd(v, u):
  """w/a + x/b = (w b + x a) / (a b)"""
  (w, a), (x, b) = v, u
  return ([w[0]*b + x[0]*a, w[1]*b + x[1]*a], a*b)


def _to_ring(M, scale, R):
  """sympy Matrix M times scale, as a nested list of polynomials in R."""
  return [[R(sp.expand(sp.cancel(M[r, c] * scale))) for c in range(M.shape[1])]
          for r in range(M.shape[0])]


def verify_boundary_condition(M_total, phi_0, S_tilde, layer=1):
  """
  Verify that the boundary condition (A, 0)^T is satisfied:
  the second component of M_total (0, phi_0)^T + S_tilde must vanish exactly.
  Aborts if the check fails.
  """
  top = _vadd(_mv(M_total, ([0 * phi_0[0], phi_0[0]], phi_0[1])), S_tilde)
  if top[0][1] != 0:
    abort_f(f"ERROR: Boundary condition NOT satisfied for source at layer {layer}. Aborting...")
  return None


def to_exp_expr(poly, f_gens, d_syms, q):
  """
  Polynomial in f_i = exp(-q*d_i) -> sympy expression
  sum_m c_m * exp(-q * (m_1 d_1 + m_2 d_2 + ...)), one exp per power of f.
  """
  R = poly.ring
  idx = {R.gens.index(f): k for k, f in enumerate(f_gens)}
  groups = {}
  for m, c in poly.terms():
    fpow = [0] * len(f_gens)
    rest = list(m)
    for g, k in idx.items():
      fpow[k], rest[g] = m[g], 0
    groups.setdefault(tuple(fpow), {})[tuple(rest)] = c
  return sp.Add(*[R(terms).as_expr() * sp.exp(-q * sum(p * d for p, d in zip(fpow, d_syms)))
                  for fpow, terms in groups.items()])


def normalise_exponentials(num, den, f_gens):
  """
  phi = num / den, polynomials in f_i = exp(-q*d_i) <= 1. Divide both by the
  lowest power of each f_i in den. Afterwards:
    - den has a term without any f_i, so den -> nonzero as q*d -> infinity;
    - no f_i has a negative power, so no exp(+q*d) appears anywhere.
  Large terms therefore never cancel. Exact, no numerical tests.
  Aborts if phi cannot be written this way.
  """
  R = num.ring
  idx = [R.gens.index(f) for f in f_gens]
  low = [0] * R.ngens
  for k in idx:
    low[k] = min(m[k] for m in den.monoms())
  if any(m[k] < low[k] for m in num.monoms() for k in idx):
    abort_f("ERROR: exp(+q*d) remains in the numerator of the multilayer potential. Aborting...")
  mono = R({tuple(low): 1})
  num, den = num.exquo(mono), den.exquo(mono)

  # Tidy up: remove the common monomial (e.g. q, eps_t) and the common number
  common = [min(m[k] for m in num.monoms() + den.monoms()) for k in range(R.ngens)]
  mono = R({tuple(common): 1})
  num, den = num.exquo(mono), den.exquo(mono)
  c_num, num = num.primitive()
  c_den, den = den.primitive()
  num = num * (c_num / c_den)
  if not any(all(m[k] == 0 for k in idx) for m in den.monoms()):
    abort_f("ERROR: denominator of the multilayer potential vanishes for large q*d. Aborting...")
  return num, den


def multilayer_potential(n=2):
  """
  Symbolic expression for multilayer potential.
  n: number of layers
  """
  # Generic symbols whose parameters will be passed through
  # pymex_yaml input file.
  q, epsilon_b, epsilon_t, e, epsilon_0 = sp.symbols(
      'q epsilon_b epsilon_t e epsilon_0', real=True
  )
  prefactor = sp.symbols('C', real=True)

  # Depending on number of layers build 
  # polarizabilities and interlayer distances
  # Starts from chi_1, chi_2 for readability (instead of chi_0, chi_1, ...)
  chi_syms = tuple(sp.symbols(f'chi_{i+1}') for i in range(n))
  if n > 1:
    d_names = [f'd_{i+1}{i+2}' for i in range(n-1)]
    d_syms = tuple(sp.symbols(name) for name in d_names)
    f_syms = tuple(sp.Symbol(f'f_{d_names[i]}') for i in range(n-1))
  else:
    d_syms = ()
    f_syms = ()

  # Polynomial ring for exact algebra (see _mm, _mv, _vadd)
  R, *gens = sp.ring([q, epsilon_b, epsilon_t, prefactor, *chi_syms, *f_syms], sp.QQ)
  f_gens = gens[4 + n:]

  # List of 2D Layer matrices (i.e., LMatrices), as (2 eps_t L, 2 eps_t)
  # L_0 --> \chi_1 and always with bottom substrate 
  # L_{n-1} --> \chi_n and always with top substrate
  # This is a specific choice common in 2D materials
  t_list = [epsilon_t if i == n-1 else 1 for i in range(n)]
  L_list = [(_to_ring(LMatrix(chi_sym=chi_syms[i],
                              epsilon_b_val=1 if i>0 else None,
                              epsilon_t_val=1 if i<n-1 else None), 2*t_list[i], R),
             R(2*t_list[i]))
            for i in range(n)]
  
  # List of Propagation matrices (i.e., PMatrices), as (f P, f)
  P_list = [(_to_ring(PMatrix(d_sym=d_syms[i]), f_syms[i], R), R(f_syms[i]))
            for i in range(n-1)]

  # M-matrix (Common structure regardless of source position)
  # M_total = L_n * P_{n-1} * L_{n-1} * ... * P_1 * L_1
  M_total = L_list[-1] 
  for i in reversed(range(len(P_list))):
    M_total = _mm(_mm(M_total, P_list[i]), L_list[i])

  phi_dict = {}
  for i in range(n):

    # Source (e / eps_0 -> C), as (2 eps_t q S, 2 eps_t q)
    S_sym = SMatrix() if i == n-1 else SMatrix(epsilon_t_val=1)
    scale = 2 * t_list[i] * q
    S = ([R(sp.expand(sp.cancel(S_sym[r] * scale)).subs(e/epsilon_0, prefactor)) for r in range(2)],
         R(scale))

    # Build Source-related matrix
    # based on the location of the source layer i.
    N = ([[R.one, R.zero], [R.zero, R.one]], R.one)
    for k in range(n-1, i, -1):
      N = _mm(_mm(N, L_list[k]), P_list[k-1])

    S_tilde = _mv(N, S)

    # Solve for phi_11 from lower equation: 0 = M22*phi_0 + S_tilde2
    # This is computed once for each source layer i.
    phi_0 = (-S_tilde[0][1] * M_total[1], S_tilde[1] * M_total[0][1][1])

    # Verify boundary condition for this source layer
    verify_boundary_condition(M_total, phi_0, S_tilde, layer=i+1)

    # Build the potential, phi_ij
    # i: source layer index, j: target layer index
    for j in range(n):
      psi_j = ([R.zero, phi_0[0]], phi_0[1])
      for layer in range(j+1):
        psi_j = _mv(L_list[layer], _mv(P_list[layer-1], psi_j)
                                   if layer > 0 else psi_j)
        if layer == i:
          psi_j = _vadd(psi_j, S)

      # Only non-negative powers of f = exp(-q d), and a denominator that
      # stays finite for large q*d: no exp(+q d), no cancellation of large terms
      num, den = normalise_exponentials(psi_j[0][0] + psi_j[0][1], psi_j[1], f_gens)

      # Back to sympy expressions with f -> exp(-q d)
      phi_dict[f"phi_{i+1}{j+1}"] = (to_exp_expr(num, f_gens, d_syms, q)
                                     / to_exp_expr(den, f_gens, d_syms, q))

  exp_absorption_success = True            # kept for callers; failures abort above
  return phi_dict, exp_absorption_success