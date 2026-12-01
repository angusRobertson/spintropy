r"""Parity tests for kernel/grids/shrewd.py against a MATLAB golden.

`shrewd.m` computes `weights=real(H\v)`, and `H` is rectangular whenever
the grid has more points than the harmonic basis has rows. On such a system
MATLAB's backslash returns a **basic** solution, with at most `m` non-zeros for
an `m`-by-`n` matrix (MATLAB's "Systems of Linear Equations" documentation),
where `np.linalg.lstsq` returns the **minimum-norm** solution, which has no
exact zeros: on the 9x12 rank-9 system below, R2025b's backslash gives nine
non-zeros and three exact zeros. `_mldivide` reproduces the basic one.

Those zeros are not incidental. The guard that follows in `shrewd.m` is

    if any(weights==0)
        error('zero weights detected - increase the maximum rank.');
    end

so MATLAB uses them as its signal that the grid and the requested rank are
mismatched. A minimum-norm solution has no exact zeros, so under it the
same guard in `shrewd` could never fire: it would silently return a
different, denser set of weights for a grid MATLAB rejects.

Measured on R2025b (`tests/reference_data/convention_reference.json`), a
9x12 rank-9 system:

| solver | exact zeros | 2-norm of the solution |
|---|---:|---:|
| MATLAB backslash | **3** | 0.376147 |
| `np.linalg.lstsq` | 0 | 0.288970 |
| `scipy.linalg.lstsq(driver='gelsy')` | 0 | 0.288970 |
| `_mldivide` | **3** | 0.376147 |

Note that switching LAPACK driver is NOT enough -- `gelsy` uses column
pivoting but still returns the minimum-norm solution. The basic solution has
to be assembled from the pivoted QR.
"""

from __future__ import annotations

import numpy as np
import pytest

from _reference import load_reference
from spintropy.kernel.grids.shrewd import _mldivide, shrewd


@pytest.fixture(scope='module')
def ref():
    return load_reference('convention_reference')['shrewd']


def _system(case):
    H = np.asarray(case['H_real'], dtype=float) + 1j * np.asarray(case['H_imag'], dtype=float)
    return H, np.asarray(case['v'], dtype=float)


def _angles(case) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.asarray(case['alphas'], dtype=float),
        np.asarray(case['betas'], dtype=float),
        np.asarray(case['gammas'], dtype=float),
    )


class TestTheSolveIsMatlabsBackslash:
    @pytest.mark.parametrize('name', ['square', 'wide'])
    def test_it_reproduces_matlab_to_machine_precision(self, ref, name):
        H, v = _system(ref[name])
        got = np.real(_mldivide(H, v))
        want = np.asarray(ref[name]['backslash'], dtype=float)
        assert np.max(np.abs(got - want)) < 1e-14

    @pytest.mark.parametrize('name', ['square', 'wide'])
    def test_the_exact_zero_count_matches(self, ref, name):
        """The load-bearing property: the guard in shrewd.m tests for exact zeros."""
        H, v = _system(ref[name])
        got = np.real(_mldivide(H, v))
        assert int(np.sum(got == 0)) == ref[name]['n_exact_zeros']

    def test_the_wide_case_really_is_underdetermined(self, ref):
        """Guard on the premise: a square full-rank system cannot show this."""
        assert list(ref['wide']['H_size']) == [9, 12]
        assert ref['wide']['H_rank'] == 9
        assert ref['wide']['n_exact_zeros'] == 3
        assert ref['square']['n_exact_zeros'] == 0

    def test_the_minimum_norm_solution_is_a_different_answer(self, ref):
        """Negative control. `lstsq` solves the same system and leaves the
        same residual -- it just picks a different point, with no exact
        zeros, so shrewd's guard cannot see it."""
        H, v = _system(ref['wide'])
        minimum_norm = np.real(np.linalg.lstsq(H, v, rcond=None)[0])
        want = np.asarray(ref['wide']['backslash'], dtype=float)
        assert int(np.sum(minimum_norm == 0)) == 0
        assert np.max(np.abs(minimum_norm - want)) > 0.1
        assert np.linalg.norm(minimum_norm) < np.linalg.norm(want)
        assert np.linalg.norm(H @ minimum_norm - v) == pytest.approx(np.linalg.norm(H @ want - v), rel=1e-9)

    def test_the_gelsy_driver_is_not_enough_either(self, ref):
        """Pinned because it is the obvious one-line 'fix' and it does not work."""
        import scipy.linalg as sla

        H, v = _system(ref['wide'])
        gelsy = np.real(sla.lstsq(H, v, lapack_driver='gelsy')[0])
        assert int(np.sum(gelsy == 0)) == 0

    @pytest.mark.parametrize('name', ['square', 'wide'])
    def test_it_is_still_a_least_squares_solution(self, ref, name):
        """Basic or not, the normal equations must hold on the columns that
        were actually solved for."""
        H, v = _system(ref[name])
        x = _mldivide(H, v)
        residual = H @ x - v
        support = x != 0
        assert np.max(np.abs((H.conj().T @ residual)[support])) < 1e-12


class TestAListOfAnglesIsTheSameVector:
    """`all(alphas==0)` tests values in the `.m`; on a Python list `==` is a single False."""

    # The tetrahedral grid of the upstream grid oracle, and shrewd.m's answers on it, printed by MATLAB R2025b
    XYZ = np.array([[1.0, 1.0, -1.0, -1.0], [1.0, -1.0, 1.0, -1.0], [1.0, -1.0, -1.0, 1.0]]) / np.sqrt(3.0)
    THETA = np.arccos(XYZ[2, :])
    PHI = np.arctan2(XYZ[1, :], XYZ[0, :])
    ML_TWO_ANGLE = np.array([0.25000000433012715, 0.24999999566987274, 0.24999999566987294, 0.25000000433012715])
    ML_THREE_ANGLE = np.array([0.25000001184087245, 0.24999999740711573, 0.24999998815912772, 0.25000000259288419])

    def test_zero_alphas_in_a_list_take_the_two_angle_branch(self):
        weights = shrewd([0.0, 0.0, 0.0, 0.0], list(self.THETA), list(self.PHI), 1, 1e-8)
        np.testing.assert_allclose(weights, self.ML_TWO_ANGLE, rtol=0, atol=1e-13)

    def test_zero_alphas_in_an_array_take_the_same_branch(self):
        weights = shrewd(np.zeros(4), self.THETA, self.PHI, 1, 1e-8)
        np.testing.assert_allclose(weights, self.ML_TWO_ANGLE, rtol=0, atol=1e-13)

    def test_nonzero_alphas_in_a_list_take_the_three_angle_branch(self):
        """The other arm of the test: a list that is not all zeros still reaches the Wigner functions."""
        weights = shrewd([0.3, 0.3, 0.3, 0.3], list(self.THETA), list(self.PHI), 1, 1e-8)
        np.testing.assert_allclose(weights, self.ML_THREE_ANGLE, rtol=0, atol=1e-13)

    def test_integer_zeros_in_a_list_take_the_two_angle_branch(self):
        """Value equality with zero, not the list's type, picks the branch."""
        weights = shrewd([0, 0, 0, 0], list(self.THETA), list(self.PHI), 1, 1e-8)
        np.testing.assert_allclose(weights, self.ML_TWO_ANGLE, rtol=0, atol=1e-13)

    def test_a_list_raises_the_diagnostic_the_two_angle_branch_raises(self):
        """shrewd(zeros(6,1),...,1,1e-2) printed the zero-weights error, by MATLAB R2025b: six columns, four rows."""
        theta = [0.6, 1.2, 1.9, 2.5, 1.0, 2.1]
        phi = [0.2, 1.5, 2.9, 4.1, 5.2, 3.7]
        with pytest.raises(ValueError, match='zero weights detected'):
            shrewd([0.0] * 6, theta, phi, 1, 1e-2)


class TestAWholeNumberFloatMaxRank:
    """MATLAB has one numeric class, so `max_rank=1.0` is `max_rank=1`; the body sized an array with it."""

    XYZ = TestAListOfAnglesIsTheSameVector.XYZ
    THETA = TestAListOfAnglesIsTheSameVector.THETA
    PHI = TestAListOfAnglesIsTheSameVector.PHI

    def test_the_two_angle_branch_matches_the_integer_rank(self):
        weights = shrewd(np.zeros(4), self.THETA, self.PHI, 1.0, 1e-8)
        np.testing.assert_array_equal(weights, shrewd(np.zeros(4), self.THETA, self.PHI, 1, 1e-8))
        np.testing.assert_allclose(weights, TestAListOfAnglesIsTheSameVector.ML_TWO_ANGLE, rtol=0, atol=1e-13)

    def test_the_three_angle_branch_matches_the_integer_rank(self):
        alphas = np.full(4, 0.3)
        weights = shrewd(alphas, self.THETA, self.PHI, 1.0, 1e-8)
        np.testing.assert_array_equal(weights, shrewd(alphas, self.THETA, self.PHI, 1, 1e-8))
        np.testing.assert_allclose(weights, TestAListOfAnglesIsTheSameVector.ML_THREE_ANGLE, rtol=0, atol=1e-13)

    def test_numpy_integers_and_floats_still_work(self):
        want = shrewd(np.zeros(4), self.THETA, self.PHI, 1, 1e-8)
        for max_rank in (np.int64(1), np.float64(1.0)):
            np.testing.assert_array_equal(shrewd(np.zeros(4), self.THETA, self.PHI, max_rank, 1e-8), want)


class TestTheGuardThatTheZerosFeed:
    """The zero-weights guard of `shrewd.m`, which the exact zeros make reachable."""

    def test_a_rank_deficient_grid_is_refused(self, ref):
        """MATLAB's message, on MATLAB's own inputs."""
        case = ref['wide']
        assert case['error'] == 'zero weights detected - increase the maximum rank.'
        with pytest.raises(ValueError, match='zero weights detected'):
            shrewd(*_angles(case), case['max_rank'], case['max_error'])

    def test_the_square_grid_is_accepted_and_matches_matlab(self, ref):
        """The other half: the exact solve must not make good grids fail."""
        case = ref['square']
        assert case['error'] == ''
        weights = shrewd(*_angles(case), case['max_rank'], case['max_error'])
        want = np.asarray(case['weights'], dtype=float)
        assert weights.shape == want.shape
        assert np.max(np.abs(weights - want)) < 1e-13
        assert weights.sum() == pytest.approx(1.0, rel=1e-12)
