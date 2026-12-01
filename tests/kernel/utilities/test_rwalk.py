"""Tests for kernel/utilities/rwalk.py, the SO(3) random walk.

The load-bearing claim here is this: the ``.m``'s Euler-angle loop is a
``parfor``, ``rwalk()`` runs it through the house ``parfor()`` motif, and
the serial and the parallel path must return **identical** Euler angles --
not merely close ones. Everything else in this module supports that claim:

- ``_rwalk_algorithm`` is the loop body, and it must equal a direct
  ``dcm2euler(DCM[:, :, n])`` call, which is the transliteration of the
  ``.m``'s loop body.
- The body must not write into the broadcast ``DCM``. The parallel path sees
  a fork-time copy and the serial path sees the caller's live array, so a
  write-through would make ``rwalk()`` path-dependent.
- ``rwalk()`` end to end must agree with itself under ``SPINTROPY_SERIAL=1``,
  which is the whole function -- the real ``dcm2euler``, real eigensolve --
  exercised on both paths.

The equivalence tests patch ``dcm2euler`` to a physics-light stand-in where
the physics is not the point: it makes these tests a statement about PROCESS
PLACEMENT and nothing else, and it would still hold if ``dcm2euler`` were
expensive. The stand-in is installed on the ``rwalk`` module before the pool is built,
so ``fork`` carries it into every worker. The end-to-end test uses the real
``dcm2euler`` at a small ``npts``.

Parallel-path tests skip rather than pass silently when the machine cannot
fork a pool: a green tick from a serial fallback would be a lie about the
thing under test.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from conftest import needs_a_pool as _needs_a_pool, worker_cannot_see_a_patch
import scipy.linalg as sla

from spintropy import dcm2euler, euler2dcm, parfor, rwalk
from spintropy.kernel.utilities import rwalk as rwalk_module
from spintropy.kernel.utilities.rwalk import _rwalk_algorithm

# The parallel path needs a real pool, and a serial fallback would pass these tests without exercising
# anything; tests/conftest.py owns the one test of whether parfor() can reach that path here, so it is
# imported rather than restated
needs_a_pool = _needs_a_pool


# --- Helpers, module-level so that `fork` inherits them ---


def _cheap_dcm2euler(dcm):
    """Physics-light stand-in for dcm2euler: no eigensolve, no residual check.

    Shaped exactly like the real answer -- a dense float64 array of three
    elements -- and a deterministic function of every entry of the matrix, so
    that a body which sliced the wrong page would produce a different number.
    """
    return np.array([dcm[0, 0] + 2 * dcm[0, 1], dcm[1, 2] - dcm[2, 0], float(np.sum(dcm))])


def _pid_probe_algorithm(n, DCM):
    """Same signature as the real body, but reports the process it ran in."""
    return os.getpid()


def _dcm_trajectory(npts, seed=20260728):
    """Build a DCM trajectory the way rwalk.m builds one.

    Returns a (3, 3, npts) stack of genuine SO(3) matrices, so that the real
    dcm2euler accepts every page of it.
    """
    rng = np.random.RandomState(seed)
    jump_angles = np.sqrt(1.2e-11 / 6e-9) * rng.randn(npts, 3) / np.sqrt(3)
    DCM = np.zeros((3, 3, npts))
    DCM[:, :, 0] = np.eye(3)
    for n in range(1, npts):
        R = (
            np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 0]], dtype=float) * jump_angles[n, 0]
            + np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], dtype=float) * jump_angles[n, 1]
            + np.array([[0, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float) * jump_angles[n, 2]
        )
        DCM[:, :, n] = sla.expm(R) @ DCM[:, :, n - 1]
    return DCM


@pytest.fixture
def seeded_rng():
    """Protect the legacy global RNG that rwalk draws from."""
    state = np.random.get_state()
    yield
    np.random.set_state(state)


# --- The body is a faithful transliteration of the .m's loop body ---


class TestBodyText:
    """_rwalk_algorithm must be exactly what the .m loop body says."""

    def test_body_equals_a_direct_dcm2euler_call(self):
        """The .m's loop body is [alp,bet,gam]=dcm2euler(DCM(:,:,n))."""
        DCM = _dcm_trajectory(4)
        for n in range(4):
            np.testing.assert_array_equal(_rwalk_algorithm(n, DCM), dcm2euler(DCM[:, :, n]))

    def test_body_slices_the_page_named_by_the_item(self, monkeypatch):
        """The item is the loop index n, and DCM(:,:,n) is the page it names."""
        monkeypatch.setattr(rwalk_module, 'dcm2euler', _cheap_dcm2euler)
        DCM = _dcm_trajectory(5)

        # the stand-in reads every entry of the page it is given, so a body
        # that sliced the wrong page would land on different numbers
        for n in range(5):
            np.testing.assert_array_equal(_rwalk_algorithm(n, DCM), _cheap_dcm2euler(DCM[:, :, n]))

    def test_body_returns_three_finite_angles(self):
        """eulers(n,:) takes three numbers, so the body must return three."""
        DCM = _dcm_trajectory(3)
        angles = _rwalk_algorithm(1, DCM)
        assert isinstance(angles, np.ndarray)
        assert angles.shape == (3,)
        assert np.all(np.isfinite(angles))


# --- The requirement: the two paths agree exactly ---


class TestSerialParallelEquivalence:
    """serial=True and serial=False must return identical results, item by item."""

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_paths_are_identical_with_a_stand_in_body(self, monkeypatch):
        """The whole point of the motif, at the .m's parfor."""
        monkeypatch.setattr(rwalk_module, 'dcm2euler', _cheap_dcm2euler)
        DCM = _dcm_trajectory(24)
        serial = parfor(_rwalk_algorithm, range(24), (DCM,), serial=True)
        concurrent = parfor(_rwalk_algorithm, range(24), (DCM,), serial=False)
        assert len(serial) == 24
        assert len(concurrent) == 24
        for n in range(24):
            np.testing.assert_array_equal(serial[n], concurrent[n])

    @needs_a_pool
    def test_paths_are_identical_with_the_real_body(self):
        """Same claim, unpatched, so the eigensolve itself is on both paths."""
        DCM = _dcm_trajectory(6)
        serial = parfor(_rwalk_algorithm, range(6), (DCM,), serial=True)
        concurrent = parfor(_rwalk_algorithm, range(6), (DCM,), serial=False)
        np.testing.assert_array_equal(np.asarray(serial), np.asarray(concurrent))

    def test_results_arrive_in_item_order(self, monkeypatch):
        """eulers(n,:) is a sliced output: row n must be item n's answer."""
        monkeypatch.setattr(rwalk_module, 'dcm2euler', _cheap_dcm2euler)
        DCM = _dcm_trajectory(7)
        got = parfor(_rwalk_algorithm, range(7), (DCM,), serial=True)
        for n in range(7):
            np.testing.assert_array_equal(got[n], _cheap_dcm2euler(DCM[:, :, n]))

    @needs_a_pool
    def test_the_parallel_path_really_left_this_process(self):
        """Guard against the equivalence test passing via a serial fallback."""
        DCM = _dcm_trajectory(8)
        pids = parfor(_pid_probe_algorithm, range(8), (DCM,), serial=False)
        assert os.getpid() not in pids
        assert set(parfor(_pid_probe_algorithm, range(8), (DCM,), serial=True)) == {os.getpid()}


# --- parfor() contract: the body owns nothing it was handed ---


class TestBroadcastIsNotMutated:
    """A write into DCM would make rwalk() behave differently per path."""

    def test_serial_path_leaves_the_broadcast_alone(self, monkeypatch):
        """The serial path sees the caller's live array, so this is the risk."""
        monkeypatch.setattr(rwalk_module, 'dcm2euler', _cheap_dcm2euler)
        DCM = _dcm_trajectory(9)
        before = DCM.copy()
        parfor(_rwalk_algorithm, range(9), (DCM,), serial=True)
        np.testing.assert_array_equal(DCM, before)

    @needs_a_pool
    def test_parallel_path_leaves_the_broadcast_alone(self, monkeypatch):
        """And the parallel path must agree, or the paths have diverged."""
        monkeypatch.setattr(rwalk_module, 'dcm2euler', _cheap_dcm2euler)
        DCM = _dcm_trajectory(9)
        before = DCM.copy()
        parfor(_rwalk_algorithm, range(9), (DCM,), serial=False)
        np.testing.assert_array_equal(DCM, before)

    def test_the_real_dcm2euler_leaves_its_argument_alone(self):
        """The body's only callee, traced: it reads dcm and never assigns."""
        DCM = _dcm_trajectory(3)
        before = DCM.copy()
        _rwalk_algorithm(2, DCM)
        np.testing.assert_array_equal(DCM, before)


# --- rwalk() end to end ---


class TestRwalk:
    """The public function, both paths, real physics."""

    def test_output_shape_and_dtype(self, seeded_rng):
        """The .m's preallocation fixes the answer at npts x 3 real."""
        np.random.seed(20260728)
        eulers = rwalk(5, 6e-9, 1.2e-11)
        assert eulers.shape == (5, 3)
        assert eulers.dtype == np.float64
        assert np.all(np.isfinite(eulers))

    def test_first_point_is_the_identity_rotation(self, seeded_rng):
        """The .m sets DCM(:,:,1)=eye(3), and its header note says the
        angles are relative to the start of the trajectory."""
        np.random.seed(20260728)
        eulers = rwalk(4, 6e-9, 1.2e-11)
        np.testing.assert_allclose(euler2dcm(*eulers[0, :]), np.eye(3), atol=1e-3)

    @needs_a_pool
    def test_serial_and_parallel_rwalk_agree(self, seeded_rng, monkeypatch):
        """The parfor site, exercised through the public entry point."""
        np.random.seed(20260728)
        concurrent = rwalk(6, 6e-9, 1.2e-11)
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        np.random.seed(20260728)
        serial = rwalk(6, 6e-9, 1.2e-11)
        np.testing.assert_array_equal(serial, concurrent)

    def test_large_dt_is_refused(self, seeded_rng):
        """The .m bombs out when the jump angles are not small."""
        np.random.seed(20260728)
        with pytest.raises(ValueError, match='jump angles must be small'):
            rwalk(50, 1e-12, 1e-9)

    def test_npts_below_one_is_refused(self, seeded_rng):
        """grumble: npts must be a positive real integer."""
        with pytest.raises(ValueError, match='npts must be a positive real integer'):
            rwalk(0, 6e-9, 1.2e-11)

    def test_nonpositive_tau_c_is_refused(self, seeded_rng):
        """grumble: tau_c must be a positive real number."""
        with pytest.raises(ValueError, match='tau_c must be a positive real number'):
            rwalk(5, -1.0, 1.2e-11)

    def test_nonpositive_dt_is_refused(self, seeded_rng):
        """grumble: dt must be a positive real number."""
        with pytest.raises(ValueError, match='dt must be a positive real number'):
            rwalk(5, 6e-9, 0.0)


class TestTheSmallJumpGuard:
    """``rwalk.m``'s ``if mean(abs(jump_angles))>(pi/32)`` on ``npts x 3`` angles: ``mean`` runs down each column,
    giving a 1x3 row, and ``if`` on a vector needs every element true. On a single row ``mean`` runs along it and
    gives a scalar. Measured in MATLAB R2025b: over 30 seeds of ``rwalk(4,1.0,0.046)`` the error fired
    exactly when all three column means were over, in 3 draws, and 15 draws had a grand mean over with no error."""

    @staticmethod
    def _rwalk_with_jumps(monkeypatch, jumps):
        """``rwalk`` with its random draw replaced, at the ``dt/tau_c`` that leaves the draw's scale as it is."""
        monkeypatch.setattr(np.random, 'randn', lambda *shape: np.array(jumps, dtype=float))
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        return rwalk(len(jumps), 1.0, 3.0)

    @staticmethod
    def _column_means(means):
        """Four rows of alternating sign whose mean magnitude in each column is the one asked for."""
        return [[sign * mean for mean in means] for sign in (1, -1, 1, -1)]

    def test_one_column_under_the_limit_is_accepted(self, monkeypatch):
        """The grand mean of 0.10 is over pi/32, so a mean over the flattened jumps would refuse this draw."""
        jumps = self._column_means([0.12, 0.10, 0.08])
        assert np.mean(np.abs(jumps)) > np.pi / 32
        assert self._rwalk_with_jumps(monkeypatch, jumps).shape == (4, 3)

    def test_all_three_columns_over_the_limit_are_refused(self, monkeypatch):
        with pytest.raises(ValueError, match='jump angles must be small'):
            self._rwalk_with_jumps(monkeypatch, self._column_means([0.12, 0.11, 0.10]))

    def test_all_three_columns_under_the_limit_are_accepted(self, monkeypatch):
        assert self._rwalk_with_jumps(monkeypatch, self._column_means([0.05, 0.05, 0.05])).shape == (4, 3)

    def test_a_single_row_is_averaged_along_itself_and_refused(self, monkeypatch):
        """One element of 0.08 is under the limit, but ``mean`` of a 1x3 row is a scalar, 0.10, and it is over."""
        with pytest.raises(ValueError, match='jump angles must be small'):
            self._rwalk_with_jumps(monkeypatch, [[0.12, 0.10, 0.08]])

    def test_a_single_row_under_the_limit_starts_the_trajectory(self, monkeypatch):
        eulers = self._rwalk_with_jumps(monkeypatch, [[0.12, 0.10, 0.02]])
        assert eulers.shape == (1, 3)
        np.testing.assert_allclose(euler2dcm(*eulers[0, :]), np.eye(3), atol=1e-3)
