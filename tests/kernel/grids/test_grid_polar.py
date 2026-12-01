"""Tests for kernel/grids/grid_polar.py, and for its `compute_laplacian` gate.

The `.m` wraps the entire Laplacian construction in `if nargout>2`.
`grid_polar` keeps that gate as `compute_laplacian: bool = True`, so the
branch in the Python is the branch that is in the `.m`. See
`DIV: 7bb51d1354ac71ae8dd439`.

Three things need proving and they are separate questions:

**The arity is fixed.** Both paths return three values; the declined one is
None, never a shorter tuple.

**The enabled path did not move.** The `ncircles=2, rmax=1` grid and its 6x6
Laplacian are pinned entry for entry against the values `grid_polar` returned
*before* the flag existed, so the flag cannot have perturbed the arithmetic
it skips. Those values are Python output and are not a MATLAB golden:
`DIV: 9e53a4550ea022da8d4441` explains why entry-for-entry parity with MATLAB
is unattainable for this function in principle.

**The declined work really is declined.** `Delaunay` is monkeypatched with a
counter, so "no triangulation happened" is asserted rather than timed. A
timing check follows it as a second, independent witness, because the point of
the gate is the cost and a call count alone would not show it.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.grids import grid_polar as grid_polar_module
from spintropy.kernel.grids.grid_polar import grid_polar

# The six-point grid, ncircles=2 and rmax=1: the origin, then one ring of five
# at exactly uniform angular spacing 2*pi/5
# fmt: off
PHI_GOLDEN = np.array([0.0, 0.0, 1.2566370614359172, 2.5132741228718345,
                       3.7699111843077517, 5.026548245743669])
R_GOLDEN = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])

# The dense Laplacian for that grid, as grid_polar returned it before
# compute_laplacian existed. Rows and columns run in grid order.
L_GOLDEN = np.array([
    [ 0.8129575860780993, -0.10161969825976241, -0.20323939651952488,
     -0.20323939651952483, -0.10161969825976241, -0.20323939651952483],
    [-0.10161969825976241,  0.24868510715189399, -0.0735327044460658,
      0.0,                  0.0,                 -0.07353270444606576],
    [-0.20323939651952488, -0.0735327044460658,   0.3503048054116565,
     -0.0735327044460658,   0.0,                  0.0],
    [-0.20323939651952483,  0.0,                 -0.0735327044460658,
      0.35030480541165643, -0.0735327044460658,   0.0],
    [-0.10161969825976241,  0.0,                  0.0,
     -0.0735327044460658,   0.24868510715189399, -0.07353270444606576],
    [-0.20323939651952483, -0.07353270444606576,  0.0,
      0.0,                 -0.07353270444606576,  0.3503048054116564],
])
# fmt: on


class _DelaunayCounter:
    """Stands in for `scipy.spatial.Delaunay` and records every construction."""

    def __init__(self, real):
        self._real = real
        self.calls = 0

    def __call__(self, points):
        self.calls += 1
        return self._real(points)


@pytest.fixture
def delaunay_counter(monkeypatch):
    """`_lazy.py` deliberately does not cache, so patching the module attribute
    is enough and nothing holds a second binding to the real class."""
    counter = _DelaunayCounter(grid_polar_module.Delaunay)
    monkeypatch.setattr(grid_polar_module, 'Delaunay', counter)
    return counter


class TestTheMandatoryOutputs:
    """The grid itself, which no flag can decline."""

    def test_the_point_count_is_the_m_files_preallocation(self):
        for ncircles in (2, 3, 4, 7):
            _, r, _ = grid_polar(ncircles, 2.0, compute_laplacian=False)
            assert r.size == 3 * (ncircles - 1) ** 2 + 2 * (ncircles - 1) + 1

    def test_the_first_point_is_the_origin_and_the_last_ring_reaches_rmax(self):
        _, r, _ = grid_polar(5, 3.0, compute_laplacian=False)
        assert r[0] == 0.0
        assert np.all(r >= 0.0)
        assert np.max(r) == pytest.approx(3.0, abs=1e-15)

    def test_ring_n_carries_six_n_minus_one_points(self):
        """`linspace(0,2*pi,6n)` with the last point deleted, which reads like
        an off-by-one and is exactly uniform."""
        _, r, _ = grid_polar(4, 1.0, compute_laplacian=False)
        radii = np.linspace(0.0, 1.0, 4)
        for n in (1, 2, 3):
            assert int(np.sum(r == radii[n])) == 6 * n - 1

    def test_phi_and_r_match_the_ports_own_prior_output(self):
        phi, r, _ = grid_polar(2, 1.0, compute_laplacian=False)
        np.testing.assert_allclose(phi, PHI_GOLDEN, rtol=1e-15, atol=0.0)
        np.testing.assert_allclose(r, R_GOLDEN, rtol=0.0, atol=0.0)


class TestTheDefaultPath:
    """`compute_laplacian` defaults True: the default follows the callers, and 1/1 want L."""

    def test_the_default_builds_the_laplacian(self):
        phi, r, L = grid_polar(2, 1.0)
        assert L is not None
        assert sps.issparse(L)
        assert L.shape == (r.size, r.size)
        assert phi.shape == r.shape

    def test_the_default_equals_an_explicit_true(self):
        _, _, implicit = grid_polar(3, 1.5)
        _, _, explicit = grid_polar(3, 1.5, compute_laplacian=True)
        assert np.array_equal(implicit.toarray(), explicit.toarray())

    def test_the_laplacian_matches_the_ports_own_prior_output(self):
        """The value the enabled path must not have moved."""
        _, _, L = grid_polar(2, 1.0)
        np.testing.assert_allclose(L.toarray(), L_GOLDEN, rtol=1e-13, atol=1e-16)

    def test_the_laplacian_annihilates_a_constant(self):
        """`test_grid_geometry_suite.m`'s assertion, and it is structural: the
        diagonal is minus the column sums whatever the edge weights are."""
        _, r, L = grid_polar(4, 2.0)
        np.testing.assert_allclose(L @ np.ones((r.size, 1)), np.zeros((r.size, 1)), rtol=0.0, atol=1e-12)

    def test_the_laplacian_is_symmetric_and_unit_spectral_norm(self):
        _, _, L = grid_polar(4, 2.0)
        dense = L.toarray()
        assert np.array_equal(dense, dense.T)
        assert np.linalg.norm(dense, 2) == pytest.approx(1.0, abs=1e-12)


class TestTheDeclinedPath:
    """The `.m`'s `if nargout>2` gate, declined with `compute_laplacian=False`."""

    def test_it_returns_three_values_with_none_in_the_declined_slot(self):
        """Fixed arity on every path, never a shorter tuple."""
        result = grid_polar(3, 1.0, compute_laplacian=False)
        assert isinstance(result, tuple)
        assert len(result) == 3
        phi, r, L = result
        assert isinstance(phi, np.ndarray)
        assert isinstance(r, np.ndarray)
        assert L is None

    def test_the_grid_is_identical_whether_or_not_the_laplacian_is_built(self):
        phi_on, r_on, _ = grid_polar(4, 2.0, compute_laplacian=True)
        phi_off, r_off, _ = grid_polar(4, 2.0, compute_laplacian=False)
        assert np.array_equal(phi_on, phi_off)
        assert np.array_equal(r_on, r_off)

    def test_no_triangulation_happens_when_the_laplacian_is_declined(self, delaunay_counter):
        """The whole point of the gate. Counted, not timed."""
        _, _, L = grid_polar(6, 1.0, compute_laplacian=False)
        assert L is None
        assert delaunay_counter.calls == 0

    def test_exactly_one_triangulation_happens_when_it_is_not(self, delaunay_counter):
        """The counter is a real stand-in, so this also proves the patch bites."""
        _, _, L = grid_polar(6, 1.0, compute_laplacian=True)
        assert L is not None
        assert delaunay_counter.calls == 1

    def test_declining_is_materially_faster(self):
        """A second, independent witness: the gate exists for the cost, and a
        call count alone would not show it. Measured margin at ncircles=12 is
        two orders of magnitude; five is asserted, on a shared box."""

        def best_of_three(compute_laplacian):
            best = float('inf')
            for _ in range(3):
                start = time.perf_counter()
                grid_polar(12, 1.0, compute_laplacian=compute_laplacian)
                best = min(best, time.perf_counter() - start)
            return best

        declined = best_of_three(False)
        built = best_of_three(True)
        assert built > 5.0 * declined


class TestGrumble:
    """The consistency enforcement, which the flag does not touch."""

    @pytest.mark.parametrize('ncircles', [1, 0, -3, 2.5, np.nan, np.inf, 'four', np.array([2, 3])])
    def test_a_bad_circle_count_is_rejected(self, ncircles):
        with pytest.raises(ValueError, match='ncircles'):
            grid_polar(ncircles, 1.0, compute_laplacian=False)

    @pytest.mark.parametrize('rmax', [0, -1.0, 'one', np.array([1.0, 2.0]), complex(1.0, 0.0)])
    def test_a_bad_radius_is_rejected(self, rmax):
        with pytest.raises(ValueError, match='rmax'):
            grid_polar(3, rmax, compute_laplacian=False)

    def test_a_size_one_array_is_a_scalar_as_matlab_reads_isscalar(self):
        _, r, _ = grid_polar(np.array([[4]]), np.array([2.0]), compute_laplacian=False)
        assert r.size == 34

    @pytest.mark.filterwarnings('ignore:invalid value encountered:RuntimeWarning')
    def test_a_non_finite_radius_is_accepted_upstream_and_here(self):
        """`DIV: bcb396d04b2cb13de56e1d`: the .m's rmax grumble has no
        finiteness clause and `Inf<=0` is false, so validation passes and the
        failure happens downstream, as it does in MATLAB."""
        _, r, _ = grid_polar(3, np.inf, compute_laplacian=False)
        assert np.isnan(r).any() or np.isinf(r).any()
