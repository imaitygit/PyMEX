# Option 1: module-level directives (recommended)
# cython: boundscheck=False, wraparound=False
import numpy as np
from . cimport function
import cython
from cython.parallel import prange, parallel, threadid
from scipy.linalg.cython_blas cimport zgemm, dgemm
cdef extern from "math.h" nogil:
  double sqrt(double)
  double log(double)
  double cos(double)
  double sin(double)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef double complex compute_hole_sum(
  double complex[:, :, :] C_nv_k,
  double[:, :] Rvec, double[:, :] kvec,
  long[:, :] ind_wf,
  long v, long vp, long k, long kp
  ):
  """
  Compute the hole contributions for the electron
  density for a specific exciton.
  """

  cdef long nind = ind_wf.shape[0]
  cdef long N = Rvec.shape[0]
  cdef long i, n3, r, n3min, n3max
  cdef double complex[:] tmp_array = np.zeros(nind, dtype=np.complex128)


  cdef double dkx = kvec[k, 0] - kvec[kp, 0]
  cdef double dky = kvec[k, 1] - kvec[kp, 1]
  cdef double dkz = kvec[k, 2] - kvec[kp, 2]

  cdef double dot
  cdef double complex phase, contrib
  cdef double complex hole_sum = 0.0

  # Parallel computation - fully nogil
  with nogil:
    for i in prange(nind, schedule='dynamic'):
      n3min = ind_wf[i, 1]
      n3max = ind_wf[i, 2]
      contrib = 0.0 + 0.0j
      for n3 in range(n3min, n3max):
        for r in range(N):
          dot = (dkx * Rvec[r, 0] + 
                 dky * Rvec[r, 1] + 
                 dkz * Rvec[r, 2])
          phase = function.cexp(-1j * dot)
          contrib = contrib +  (phase * C_nv_k[n3, v, k] * 
                                function.conj(C_nv_k[n3, vp, kp]))
      tmp_array[i] = contrib

  # Serial reduction
  for i in range(nind):
    hole_sum += tmp_array[i]
  return hole_sum


@cython.boundscheck(False)
@cython.wraparound(False)
def opt_electron_for_exciton(double complex[:,:,:] A_Scvk,
                         double[:, :] Rvec, double[:, :] kvec,
                         double complex[:, :, :] C_nc_k,
                         double complex[:, :, :] C_nv_k,
                         long[:, :] ind_wf, double[:, :] map_wf,
                         long i_global):
  """
  Compute electron distribution function for specific exciton, S
  after summing over hole contributions.
  """
  cdef long c, v, k, cp, vp, kp, r, n1
  cdef double complex tmp, hole_sum, phase, tmp2
  cdef double dkx, dky, dkz, dot

  cdef long N = Rvec.shape[0]
  cdef long cmax = C_nc_k.shape[1]
  cdef long vmax = C_nv_k.shape[1]
  cdef long kmax = C_nc_k.shape[2]

  cdef long n1min = ind_wf[i_global, 1]
  cdef long n1max = ind_wf[i_global, 2]
  cdef double complex[:] tmp_array = np.zeros(N, dtype=np.complex128)


  # [r dimensional array]
  for r in range(N):
    tmp = 0.0 + 0.0j
    for c in range(cmax):
      for v in range(vmax):
        for k in range(kmax):
          for cp in range(cmax):
            for vp in range(vmax):
              for kp in range(kmax):
                hole_sum = compute_hole_sum(C_nv_k, Rvec, kvec,
                                            ind_wf, v, vp, k, kp)
                dkx = kvec[k, 0] - kvec[kp, 0]
                dky = kvec[k, 1] - kvec[kp, 1]
                dkz = kvec[k, 2] - kvec[kp, 2]
                dot = (dkx * Rvec[r, 0] +
                       dky * Rvec[r, 1] +
                       dkz * Rvec[r, 2])
                phase = function.cexp(1j * dot)
                tmp2 = 0.0 + 0.0j
                for n1 in range(n1min, n1max):  
                  tmp2 = tmp2 +\
                    (function.conj(C_nc_k[n1,c,k]) * C_nc_k[n1,cp,kp]) 
                tmp = tmp + (function.conj(A_Scvk[c, v, k]) * A_Scvk[cp, vp, kp] * \
                       hole_sum * phase * tmp2)
    tmp_array[r] = tmp
  return tmp_array
  

@cython.boundscheck(False)
@cython.wraparound(False)
cdef void compute_ew_nogil(
  double[:, :] Rvec,
  double[:] weight_Rvec,
  double x0, double x1, double x2,
  long m2,
  double complex[:] ew,
) noexcept nogil:
  cdef long f
  cdef double dotR
  for f in range(m2):
    dotR = x0*Rvec[f,0] + x1*Rvec[f,1] + x2*Rvec[f,2]
    ew[f] = function.cexp(1j * dotR) * weight_Rvec[f]


# ══════════════════════════════════════════════════════════════════════════════
#  Faster per-row BSE kernel: H_optfull_fast
# ══════════════════════════════════════════════════════════════════════════════
#  Same job as H_optfull_thread (one row (c, v, k), all columns), and write_exciton_H
#  keeps its row distribution. What changes is what is computed per row:
#
#    built ONCE, outside the row loop          per row (H_optfull_fast)
#    ---------------------------------------   -------------------------------------
#    W(q) for the distinct q = k - k'          D, u = D V(Q)              (N_s^2)
#      (compute_W_all, one of each +-q)        for every k' (in parallel):
#    V(Q) per Q            (compute_W_all)       A, B site densities      (N_w)
#    E column densities    (exchange_columns)    g = W(k - k') B          (N_s^2)
#    q lookup              (QIndex)              H = A.g - eta u.E        (N_s)
#
#  The old kernel rebuilt W(k - k') from V(R) for every row and every k'
#  (N_k * N_s^2 * N_R per row); that is the cost removed here.
#  Coefficients are passed in (k, band, orbital) layout, C-contiguous:
#      Cc_kbo = np.ascontiguousarray(C.transpose(2, 1, 0))


class QIndex:
  """
  Bookkeeping for q = k - k' (mod G).
    QIndex(kvec, Bmat, Rvec)
      kvec : (N_k, 3) Cartesian, same units as Bmat
      Bmat : (3, 3) rows = reciprocal vectors (wan2bse.get_reciprocal())
      Rvec : (N_R, 3) lattice vectors used in the Fourier sums
    .q_cart  : (N_q, 3) the q to pass to compute_W_all (one of each pair +-q)
    .row(k)  : (N_k,) int64 code for every k':  >= 0 -> W[code],
               < 0 -> conj(W[-code - 1])        (W(-q) = conj W(q): V(R), w_R real)
  For a uniform (possibly shifted) k-grid, row(k) is O(N_k) and nothing of size
  N_k^2 is stored. Other k sets fall back to a full N_k x N_k table.
  """

  def __init__(self, kvec, Bmat, Rvec, tol=1e-6):
    kvec = np.asarray(kvec, dtype=float); B = np.asarray(Bmat, dtype=float)
    Rvec = np.asarray(Rvec, dtype=float)
    n = B @ Rvec.T / (2.0 * np.pi)
    if not np.allclose(n, np.round(n), atol=1e-6):
      raise ValueError("QIndex: b_i.R / 2pi is not integer for some R; "
                       "Rvec must be lattice vectors and Bmat must include 2pi.")
    self.nk = nk = kvec.shape[0]
    kf = kvec @ np.linalg.inv(B)                         # fractional k
    d0 = kf - kf[0]
    d0 = d0 - np.floor(d0 + tol)                         # -> [0, 1)
    # uniform grid?  number of distinct values per axis gives the grid
    grid = np.array([len(np.unique(np.round(d0[:, a] / tol))) for a in range(3)], dtype=np.int64)
    kint = np.round(d0 * grid).astype(np.int64) % grid
    self.uniform = (int(np.prod(grid)) == nk
                    and np.allclose(d0 * grid, np.round(d0 * grid), atol=1e-6)
                    and len(np.unique(kint, axis=0)) == nk)
    if self.uniform:
      self.grid, self.kint = grid, kint
      n1, n2, n3 = (int(x) for x in grid)
      t = np.arange(nk)
      qint = np.stack([t // (n2 * n3), (t // n3) % n2, t % n3], axis=1)    # all q on the grid
      neg = (((-qint[:, 0]) % n1) * n2 + (-qint[:, 1]) % n2) * n3 + (-qint[:, 2]) % n3
      stored = np.flatnonzero(t <= neg)
      new_idx = np.full(nk, -1, dtype=np.int64); new_idx[stored] = np.arange(len(stored))
      self.code = np.where(t <= neg, new_idx, -(new_idx[neg] + 1)).astype(np.int64)
      self.q_cart = (qint[stored] / grid) @ B
    else:                                                # general k set: full table
      M = int(round(1.0 / tol))
      d = kf[:, None, :] - kf[None, :, :]
      d = (d - np.floor(d + tol)).reshape(-1, 3)
      keys = np.round(d / tol).astype(np.int64) % M
      _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
      uk = keys[first]
      lookup = {tuple(x): i for i, x in enumerate(uk.tolist())}
      partner = np.array([lookup.get(tuple(x), -1) for x in ((-uk) % M).tolist()], dtype=np.int64)
      nu = len(uk); ar = np.arange(nu)
      rep = np.where((partner < 0) | (partner >= ar), ar, partner)
      stored = np.flatnonzero(rep == ar)
      new_idx = np.full(nu, -1, dtype=np.int64); new_idx[stored] = np.arange(len(stored))
      code = np.where(rep == ar, new_idx, -(new_idx[rep] + 1))
      self.table = np.ascontiguousarray(code[inv].reshape(nk, nk), dtype=np.int64)
      self.q_cart = d[first][stored] @ B

  def row(self, k):
    if self.uniform:
      g = self.grid
      dq = (self.kint[k] - self.kint) % g
      return np.ascontiguousarray(self.code[(dq[:, 0] * g[1] + dq[:, 1]) * g[2] + dq[:, 2]])
    return self.table[k]


def compute_W_all(double[:, :, :] V_r, double[:, :] Rvec, double[:] weight_Rvec,
                  double[:, :] qs, double chunk_mb=32.0):
  """
  W[q, I, J] = sum_R w_R V_r[R, I, J] e^{i q.R}  for every row q of qs.
  Phases from compute_ew_nogil; the sum over R is two DGEMMs (V_r is real).
  q is processed in chunks so the temporaries stay below ~chunk_mb; the only
  full-size allocation is the result (N_q * N_s^2 * 16 bytes).
  Uses BLAS threads: call under P.blas().
  """
  cdef long nq = qs.shape[0], m1 = V_r.shape[1], m2 = Rvec.shape[0]
  cdef long iq, f, q0, nb, qb
  cdef int n = <int>(m1 * m1), m, kk = <int>m2
  cdef double one = 1.0, zero = 0.0
  cdef char tN = b'N'
  out = np.empty((nq, m1, m1), dtype=np.complex128)
  if nq == 0 or m1 == 0:
    return out
  outv = out.reshape(nq, m1 * m1)
  qb = max(1, min(nq, <long>(chunk_mb * 1024**2 / (16.0 * (m1 * m1 + m2)))))
  cdef double complex[:] ew = np.empty(m2, dtype=np.complex128)
  cdef double[:, ::1] ph_re = np.empty((qb, m2)), ph_im = np.empty((qb, m2))
  cdef double[:, :, ::1] V = np.ascontiguousarray(V_r)     # no copy if already contiguous
  W_re_np = np.empty((qb, m1 * m1)); W_im_np = np.empty((qb, m1 * m1))
  cdef double[:, ::1] W_re = W_re_np, W_im = W_im_np
  for q0 in range(0, nq, qb):
    nb = min(qb, nq - q0)
    m = <int>nb
    for iq in range(nb):
      compute_ew_nogil(Rvec, weight_Rvec, qs[q0 + iq, 0], qs[q0 + iq, 1], qs[q0 + iq, 2], m2, ew)
      for f in range(m2):
        ph_re[iq, f] = ew[f].real
        ph_im[iq, f] = ew[f].imag
    with nogil:   # row-major W(nb x n) = ph(nb x m2) V(m2 x n)  ->  column-major on W^T
      dgemm(&tN, &tN, &n, &m, &kk, &one, &V[0, 0, 0], &n, &ph_re[0, 0], &kk, &zero, &W_re[0, 0], &n)
      dgemm(&tN, &tN, &n, &m, &kk, &one, &V[0, 0, 0], &n, &ph_im[0, 0], &kk, &zero, &W_im[0, 0], &n)
    outv[q0:q0 + nb].real = W_re_np[:nb]
    outv[q0:q0 + nb].imag = W_im_np[:nb]
  return out


cdef inline void gemm_rm(char ta, char tb, int m, int n, int k, double complex alpha,
                         double complex *A, int lda, double complex *B, int ldb,
                         double complex beta, double complex *C, int ldc) noexcept nogil:
  # Row-major C(m x n) = alpha op(A) op(B) + beta C, via column-major zgemm on C^T
  zgemm(&tb, &ta, &n, &m, &k, &alpha, B, &ldb, A, &lda, &beta, C, &ldc)


cdef inline void gemm_rm_auto(char ta, char tb, int m, int n, int k, double complex alpha,
                              double complex *A, int lda, double complex *B, int ldb,
                              double complex beta, double complex *C, int ldc) noexcept nogil:
  # Same as gemm_rm (ta = 'N' only). Tiny products (m n k <= 128) use plain loops:
  # a zgemm call costs more than their arithmetic, and threads calling BLAS at once
  # block each other inside the library.
  cdef int i, j, l
  cdef double complex s
  if m * n * k > 128:
    zgemm(&tb, &ta, &n, &m, &k, &alpha, B, &ldb, A, &lda, &beta, C, &ldc)
    return
  for i in range(m):
    for j in range(n):
      s = 0.0
      if tb == b'N':
        for l in range(k):
          s = s + A[i * lda + l] * B[l * ldb + j]
      elif tb == b'T':
        for l in range(k):
          s = s + A[i * lda + l] * B[j * ldb + l]
      else:
        for l in range(k):
          s = s + A[i * lda + l] * function.conj(B[j * ldb + l])
      if beta == 0.0:
        C[i * ldc + j] = alpha * s
      else:
        C[i * ldc + j] = alpha * s + beta * C[i * ldc + j]


cdef void site_pair_density(const double complex *X, const double complex *Y,
                            long na, long nb, long n_w, bint conj_x,
                            const long *st, const long *en, long ns,
                            double complex *out) noexcept nogil:
  # out[a, b, I] = sum_{d in I} x(a, d) y(b, d)
  #   conj_x: x = conj(X), y = Y        else: x = X, y = conj(Y)
  # X: (na, n_w), Y: (nb, n_w) row-major, orbital contiguous. Raw pointers, so no
  # memoryview acquisition (atomic refcount) per call inside prange.
  cdef long a, b, I, d
  cdef const double complex *xa
  cdef const double complex *yb
  cdef double complex s
  for a in range(na):
    xa = X + a * n_w
    for b in range(nb):
      yb = Y + b * n_w
      for I in range(ns):
        s = 0.0
        if conj_x:
          for d in range(st[I], en[I]):
            s = s + function.conj(xa[d]) * yb[d]
        else:
          for d in range(st[I], en[I]):
            s = s + xa[d] * function.conj(yb[d])
        out[(a * nb + b) * ns + I] = s


def exchange_columns(double complex[:, :, ::1] Cc_ket, double complex[:, :, ::1] Cv_ket,
                     long[:, :] wanfuncs, int num_threads=1):
  """
  Exchange pair density of every column, once per (Q, spin block):
    E[k', c', v', J] = sum_{d in J} C_c'(k', d) C*_v'(k', d)     (N_k, N_c', N_v', N_s)
  (in H_optfull_thread this was recomputed inside every matrix element).
  """
  cdef long n_k = Cc_ket.shape[0], n_cp = Cc_ket.shape[1], n_w = Cc_ket.shape[2]
  cdef long n_vp = Cv_ket.shape[1], n_s = wanfuncs.shape[0], kp
  cdef long[::1] st = np.ascontiguousarray(np.asarray(wanfuncs)[:, 1], dtype=np.int64)
  cdef long[::1] en = np.ascontiguousarray(np.asarray(wanfuncs)[:, 2], dtype=np.int64)
  E_np = np.empty((n_k, n_cp, n_vp, n_s), dtype=np.complex128)
  cdef double complex[:, :, :, ::1] E = E_np
  for kp in prange(n_k, nogil=True, schedule='static', num_threads=max(1, num_threads)):
    site_pair_density(&Cc_ket[kp, 0, 0], &Cv_ket[kp, 0, 0], n_cp, n_vp, n_w, False,
                      &st[0], &en[0], n_s, &E[kp, 0, 0, 0])
  return E_np


def H_optfull_fast(
  double complex[:, :, ::1] Cc,          # (N_k, N_c, N_w)  bra conduction at k+Q, (k, band, orbital)
  double complex[:, :, ::1] Cv,          # (N_k, N_v, N_w)  bra valence
  double[:, :] E_ckplusQ,
  double[:, :] E_vk,
  long c, long v, long k,
  long[:, :] wanfuncs,
  double complex[:, :, ::1] W_q,         # (N_q, N_s, N_s)  compute_W_all(V_r_keld, ..., qidx.q_cart)
  long[::1] iq_row,                      # (N_k,)           qidx.row(k)
  double complex[:, ::1] VQ,             # (N_s, N_s)       compute_W_all(V_r_coul, ..., Q)[iQ]
  double complex[:, :, :, ::1] E_cols,   # (N_k, N_c', N_v', N_s) exchange_columns(ket channel)
  double eta_x=1.0,
  double complex[:, :, ::1] Cc_ket=None, # (N_k, N_c', N_w)  ket conduction (default: Cc)
  bint diag_block=True,
  int num_threads=1,                     # OpenMP threads (P.threads); call under P.kernel()
):
  """
  Row (c, v, k) of a BSE Hamiltonian block, for all columns (c', v', k'):
  same output as H_optfull_thread, arr[c', v', k'].
    diag_block: True  -> dE + direct + eta_x * exchange (same spin channel)
                False -> eta_x * exchange only (spin-polarised up-dn block)
  Threads split the k' loop when N_k >= threads (one parallel region per row,
  scratch per thread). Otherwise (few k-points, large cells) the k' loop is serial
  and inside it
    A, B      in parallel over sites
    g = W B   in parallel over blocks of sites   (ZGEMM per block)
    H[c', v'] in parallel over blocks of c'      (ZGEMM per block)
  """
  if Cc_ket is None:
    Cc_ket = Cc
  cdef:
    long n_k = Cc.shape[0], n_w = Cc.shape[2]
    long n_cp = E_cols.shape[1], n_vp = E_cols.shape[2]
    long n_s = wanfuncs.shape[0]
    long kp, cp, vp, I, J, d, q, code, blk, I0, I1, c0, c1
    int nt = max(1, num_threads)
    bint split_k = n_k >= nt                                  # enough k' for every thread
    int tid
    long bs_s = max(8, (n_s + 4 * nt - 1) // (4 * nt))     # sites per block
    long bs_c = max(1, (n_cp + 4 * nt - 1) // (4 * nt))    # c' per block
    long nb_s = (n_s + bs_s - 1) // bs_s
    long nb_c = (n_cp + bs_c - 1) // bs_c
    char tb
    double complex s
    double complex one = 1.0, zero = 0.0
    double complex sx = -eta_x / n_k
    double complex inv_nk = 1.0 / n_k
    long[::1] st = np.ascontiguousarray(np.asarray(wanfuncs)[:, 1], dtype=np.int64)
    long[::1] en = np.ascontiguousarray(np.asarray(wanfuncs)[:, 2], dtype=np.int64)

  arr_np = np.zeros((n_cp, n_vp, n_k), dtype=np.complex128)
  cdef double complex[:, :, ::1] arr = arr_np
  cdef double complex[::1] xc = np.empty(n_w, dtype=np.complex128)    # conj C_c(k), this row
  cdef double complex[::1] xv = np.empty(n_w, dtype=np.complex128)    # C_v(k), this row
  cdef double complex[::1] D = np.empty(n_s, dtype=np.complex128)
  cdef double complex[::1] u = np.empty(n_s, dtype=np.complex128)
  cdef double complex[:, ::1] A = np.empty((n_cp, n_s), dtype=np.complex128)
  cdef double complex[:, ::1] B = np.empty((n_vp, n_s), dtype=np.complex128)
  cdef double complex[:, ::1] g = np.empty((n_vp, n_s), dtype=np.complex128)
  cdef double complex[:, ::1] O = np.empty((n_cp, n_vp), dtype=np.complex128)
  # k' split: one scratch block per thread; ps, pv extra rows keep the blocks of two
  # threads >= 128 bytes apart, so they never write to the same cache line
  cdef long n_t = nt if split_k else 0
  cdef long ps = (7 + n_s) // max(1, n_s), pv = (7 + n_vp) // max(1, n_vp)
  cdef double complex[:, :, :] A_t = np.empty((n_t, n_cp + ps, n_s), dtype=np.complex128)[:, :n_cp]
  cdef double complex[:, :, :] B_t = np.empty((n_t, n_vp + ps, n_s), dtype=np.complex128)[:, :n_vp]
  cdef double complex[:, :, :] g_t = np.empty((n_t, n_vp + ps, n_s), dtype=np.complex128)[:, :n_vp]
  cdef double complex[:, :, :] O_t = np.empty((n_t, n_cp + pv, n_vp), dtype=np.complex128)[:, :n_cp]

  # ---- row part, once per row: D_I = sum_{d in I} C*_c C_v,  u_J = sum_I D_I V_IJ ----
  for d in range(n_w):
    xc[d] = function.conj(Cc[k, c, d])
    xv[d] = Cv[k, v, d]
  for I in range(n_s):
    s = 0.0
    for d in range(st[I], en[I]):
      s = s + xc[d] * xv[d]
    D[I] = s
  for blk in prange(nb_s, nogil=True, schedule='static', num_threads=nt):   # over blocks of sites
    I0 = blk * bs_s
    I1 = min(n_s, I0 + bs_s)
    gemm_rm_auto(b'N', b'N', 1, <int>(I1 - I0), <int>n_s, one, &D[0], <int>n_s,
                 &VQ[0, I0], <int>n_s, zero, &u[I0], <int>n_s)

  if split_k:
    # ---- each thread takes whole columns k', with its own scratch ----
    for kp in prange(n_k, nogil=True, schedule='static', num_threads=nt):
      tid = threadid()
      if diag_block:
        code = iq_row[kp]
        if code >= 0:
          q = code
          tb = b'T'
        else:
          q = -code - 1
          tb = b'C'
        for I in range(n_s):
          for cp in range(n_cp):
            s = 0.0
            for d in range(st[I], en[I]):
              s = s + xc[d] * Cc_ket[kp, cp, d]
            A_t[tid, cp, I] = s
          for vp in range(n_vp):
            s = 0.0
            for d in range(st[I], en[I]):
              s = s + xv[d] * function.conj(Cv[kp, vp, d])
            B_t[tid, vp, I] = s
        gemm_rm_auto(b'N', tb, <int>n_vp, <int>n_s, <int>n_s, one, &B_t[tid, 0, 0], <int>n_s,
                     &W_q[q, 0, 0], <int>n_s, zero, &g_t[tid, 0, 0], <int>n_s)
      gemm_rm_auto(b'N', b'N', <int>(n_cp * n_vp), 1, <int>n_s, sx, &E_cols[kp, 0, 0, 0],
                   <int>n_s, &u[0], 1, zero, &O_t[tid, 0, 0], 1)
      if diag_block:
        gemm_rm_auto(b'N', b'T', <int>n_cp, <int>n_vp, <int>n_s, inv_nk, &A_t[tid, 0, 0], <int>n_s,
                     &g_t[tid, 0, 0], <int>n_s, one, &O_t[tid, 0, 0], <int>n_vp)
      for cp in range(n_cp):
        for vp in range(n_vp):
          arr[cp, vp, kp] = O_t[tid, cp, vp]

  else:
    # ---- few k-points: k' loop serial, threads inside ----
    with nogil:
      for kp in range(n_k):
        if diag_block:
          # W(k - k') = W[q], or conj(W[q]) for the -q partner
          code = iq_row[kp]
          if code >= 0:
            q = code
            tb = b'T'
          else:
            q = -code - 1
            tb = b'C'
          # A_I(c') = sum_{d in I} C*_c(k) C_c'(k'),  B_J(v') = sum_{e in J} C_v(k) C*_v'(k')
          for I in prange(n_s, schedule='static', num_threads=nt):          # over sites
            for cp in range(n_cp):
              s = 0.0
              for d in range(st[I], en[I]):
                s = s + xc[d] * Cc_ket[kp, cp, d]
              A[cp, I] = s
            for vp in range(n_vp):
              s = 0.0
              for d in range(st[I], en[I]):
                s = s + xv[d] * function.conj(Cv[kp, vp, d])
              B[vp, I] = s
          # g_I(v') = sum_J W(k - k')_IJ B_J(v'), sites I0..I1 per block    # over sites
          for blk in prange(nb_s, schedule='static', num_threads=nt):
            I0 = blk * bs_s
            I1 = min(n_s, I0 + bs_s)
            gemm_rm_auto(b'N', tb, <int>n_vp, <int>(I1 - I0), <int>n_s, one, &B[0, 0], <int>n_s,
                         &W_q[q, I0, 0], <int>n_s, zero, &g[0, I0], <int>n_s)
        # H[c', v'] = -eta/N_k sum_J u_J E_J(c', v')  +  1/N_k sum_I A_I(c') g_I(v')
        for blk in prange(nb_c, schedule='static', num_threads=nt):          # over elements
          c0 = blk * bs_c
          c1 = min(n_cp, c0 + bs_c)
          gemm_rm_auto(b'N', b'N', <int>((c1 - c0) * n_vp), 1, <int>n_s, sx, &E_cols[kp, c0, 0, 0],
                       <int>n_s, &u[0], 1, zero, &O[c0, 0], 1)
          if diag_block:
            gemm_rm_auto(b'N', b'T', <int>(c1 - c0), <int>n_vp, <int>n_s, inv_nk, &A[c0, 0], <int>n_s,
                         &g[0, 0], <int>n_s, one, &O[c0, 0], <int>n_vp)
          for cp in range(c0, c1):
            for vp in range(n_vp):
              arr[cp, vp, kp] = O[cp, vp]

  if diag_block and c < n_cp and v < n_vp:
    arr[c, v, k] = arr[c, v, k] + (E_ckplusQ[c, k] - E_vk[v, k])
  return arr_np


# ── inline J0 — Abramowitz & Stegun 9.4.1/9.4.3, error < 5e-8 ────────
cdef inline double j0(double x) nogil:
  cdef double ax, z, p, q, xx
  ax = x if x >= 0.0 else -x
  if ax < 8.0:
    z = x * x
    p = (57568490574.0 + z * (-13362590354.0 + z * (651619640.7
          + z * (-11214424.18 + z * (77392.33017 + z * (-184.9052456))))))
    q = (57568490411.0 + z * (1029532985.0 + z * (9494680.718
          + z * (59272.64853 + z * (267.8532712 + z * 1.0)))))
    return p / q
  else:
    z  = 8.0 / ax
    xx = ax - 0.785398164
    p  = 1.0 + z*z*(-0.1098628627e-2 + z*z*(0.2734510407e-4
           + z*z*(-0.2073370639e-5 + z*z*0.2093887211e-6)))
    q  = (-0.1562499995e-1 + z*z*(0.1430488765e-3
           + z*z*(-0.6911147651e-5 + z*z*(0.7621095161e-6
           - z*z*0.934945152e-7))))
    return sqrt(0.636619772 / ax) * (cos(xx) * p - z * sin(xx) * q)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def fill_keldysh_Rvec(
  double[:, :, :] Vr_local,    # (local_Rvec, num_wan, num_wan) — output
  double[:, :] Rvec,           # (num_Rvec, 3)
  double[:, :] pos,            # (num_wan, 3) — wanfuncs[:, 3:6]
  double[:, :] shift_vecs,     # (n_shifts, 3)
  int[:] layer1_arr,           # (num_wan,)
  double[:, :] a_av_mat,       # (n_layers, n_layers)
  int[:, :] phi_key_idx,       # (n_layers, n_layers) — -1 if missing
  double[:, :] phi_q_vals,     # (n_keys, 2*n_gl) — phi(q) on GL nodes
  double[:] gl_q,              # (2*n_gl,) — GL nodes for both segments
  double[:] gl_w,              # (2*n_gl,) — GL weights for both segments
  int n_gl,                    # points per segment
  int r_start,                 # MPI offset
):
  """
  Fill Vr_local for the num_Rvec > num_wan**2 branch.
  prange over local_i — true OpenMP parallelism.
  """
  cdef int local_i, i, n1, n3, s, g, key_idx
  cdef int num_wan    = pos.shape[0]
  cdef int local_Rvec = Vr_local.shape[0]
  cdef int n_shifts   = shift_vecs.shape[0]
  cdef int n_gl_total = 2 * n_gl
  cdef double dx, dy, tx, ty, dist2, best, r, a_av, V
  cdef double two_pi = 6.283185307179586

  for local_i in prange(local_Rvec, nogil=True, schedule='static'):
    i = local_i + r_start
    for n1 in range(num_wan):
      for n3 in range(num_wan):

        # minimum image distance — same logic as get_dist
        dx   = Rvec[i,0] + pos[n3,0] - pos[n1,0]
        dy   = Rvec[i,1] + pos[n3,1] - pos[n1,1]
        best = dx*dx + dy*dy 
        for s in range(n_shifts):
          tx    = dx + shift_vecs[s,0]
          ty    = dy + shift_vecs[s,1]
          dist2 = tx*tx + ty*ty 
          if dist2 < best:
            best = dist2
        r = sqrt(best)

        # phi_key lookup — same logic as find_layers + string lookup
        key_idx = phi_key_idx[layer1_arr[n1], layer1_arr[n3]]
        if key_idx < 0:
          continue

        # r_min = a_av cutoff — same as Hankel_transform effective_r
        a_av = a_av_mat[layer1_arr[n1], layer1_arr[n3]]
        if r < a_av:
          r = a_av

        # 2-segment GL quadrature — replaces scipy.integrate.quad
        V = 0.0
        for g in range(n_gl_total):
          V = V + phi_q_vals[key_idx, g] * j0(gl_q[g] * r) * gl_q[g] * gl_w[g]
        Vr_local[local_i, n1, n3] = V / two_pi


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def fill_keldysh_wan(
  double[:, :, :] Vr_local,    # (num_Rvec, local_wan, num_wan) — output
  double[:, :] Rvec,           # (num_Rvec, 3)
  double[:, :] pos,            # (num_wan, 3)
  double[:, :] shift_vecs,     # (n_shifts, 3)
  int[:] layer1_arr,           # (num_wan,)
  double[:, :] a_av_mat,       # (n_layers, n_layers)
  int[:, :] phi_key_idx,       # (n_layers, n_layers)
  double[:, :] phi_q_vals,     # (n_keys, 2*n_gl)
  double[:] gl_q,              # (2*n_gl,)
  double[:] gl_w,              # (2*n_gl,)
  int n_gl,
  int n1_start,                # MPI offset
):
  """
  Fill Vr_local for the num_wan parallelisation branch.
  prange over i — true OpenMP parallelism.
  """
  cdef int i, local_n1, n1, n3, s, g, key_idx
  cdef int num_Rvec   = Rvec.shape[0]
  cdef int local_wan  = Vr_local.shape[1]
  cdef int num_wan    = pos.shape[0]
  cdef int n_shifts   = shift_vecs.shape[0]
  cdef int n_gl_total = 2 * n_gl
  cdef double dx, dy, tx, ty, dist2, best, r, a_av, V
  cdef double two_pi = 6.283185307179586

  for i in prange(num_Rvec, nogil=True, schedule='static'):
    for local_n1 in range(local_wan):
      n1 = local_n1 + n1_start
      for n3 in range(num_wan):

        # minimum image distance
        dx   = Rvec[i,0] + pos[n3,0] - pos[n1,0]
        dy   = Rvec[i,1] + pos[n3,1] - pos[n1,1]
        best = dx*dx + dy*dy 
        for s in range(n_shifts):
          tx    = dx + shift_vecs[s,0]
          ty    = dy + shift_vecs[s,1]
          dist2 = tx*tx + ty*ty 
          if dist2 < best:
            best = dist2
        r = sqrt(best)

        # phi_key lookup
        key_idx = phi_key_idx[layer1_arr[n1], layer1_arr[n3]]
        if key_idx < 0:
          continue

        # r_min = a_av cutoff
        a_av = a_av_mat[layer1_arr[n1], layer1_arr[n3]]
        if r < a_av:
          r = a_av

        # 2-segment GL quadrature
        V = 0.0
        for g in range(n_gl_total):
          V = V + phi_q_vals[key_idx, g] * j0(gl_q[g] * r) * gl_q[g] * gl_w[g]
        Vr_local[i, local_n1, n3] = V / two_pi