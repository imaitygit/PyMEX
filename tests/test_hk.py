"""
H(k) and grad H(k) from WAN2BSE, checked on the hBN two-band model
(t = 2.7 eV, onsite +-2.25 eV, a = 2.50 A) in tests/data/hbn.
Run with: pytest tests/ -v
"""
from pathlib import Path
import numpy as np
import pytest
from pymex.wan90tobse import WAN2BSE

DATA = Path(__file__).parent / "data" / "hbn"


@pytest.fixture(scope="module")
def hbn():
  f = lambda name: str(DATA / name)
  return WAN2BSE(f("hBN.win"), f("hBN_hr.dat"), f("hBN_wsvec.dat"), f("hBN.wout"))


@pytest.fixture(scope="module")
def kpts(hbn):
  # random k-points off the grid, in 1/Angstrom
  return np.random.default_rng(1).random((20, 3)) @ hbn.get_reciprocal()


def Hk(x, k):
  return x.get_Hk_and_grad_Hk(kpt=np.atleast_2d(k))


def test_hermitian(hbn, kpts):
  H, _ = Hk(hbn, kpts)
  assert np.abs(H - H.conj().transpose(1, 0, 2)).max() < 1e-12


def test_lattice_gauge(hbn, kpts):
  B = hbn.get_reciprocal()
  H, _ = Hk(hbn, kpts)
  H_G, _ = Hk(hbn, kpts + B[0] - 2 * B[1])
  assert np.abs(H_G - H).max() < 1e-10


def test_gradient_finite_difference(hbn, kpts):
  _, dH = Hk(hbn, kpts)
  d = 1e-5
  fd = np.stack([(Hk(hbn, kpts + d * e)[0] - Hk(hbn, kpts - d * e)[0]) / (2 * d)
                 for e in np.eye(3)], axis=-1)
  assert np.abs(dH - fd).max() < 1e-6


@pytest.mark.parametrize("k_crys, gap", [([0, 0, 0], 16.8134),      # Gamma
                                         ([0.5, 0, 0], 7.0292),     # M
                                         ([1/3, 1/3, 0], 4.5000)])  # K
def test_exact_gaps(hbn, k_crys, gap):
  H, _ = Hk(hbn, np.array(k_crys) @ hbn.get_reciprocal())
  E = np.linalg.eigvalsh(H[:, :, 0])
  assert abs((E[1] - E[0]) - gap) < 1e-3
