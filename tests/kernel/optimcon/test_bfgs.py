"""Parity tests for kernel/optimcon/bfgs.py.

Ground truth is MATLAB R2025b running ``kernel/optimcon/bfgs.m``. Every
reference matrix below was printed by MATLAB with
``mat2str(...,17)`` on the history beside it.

The correctness here is an ORDERING and a COLUMN INDEX, not just a number:

* the update loop runs ``for k=N:-1:1`` -- earliest pair first, latest pair
  last -- and the BFGS updates do not commute, so a forward loop gives a
  different matrix. ``TestUpdateOrder`` pins both directions with separate
  MATLAB runs and asserts they disagree.
* the curvature filter drops columns, and the initial scaling ``gamma`` is
  taken from column 1 of what SURVIVES, not column 1 of the input. A 1-based
  slip picks the wrong column. ``TestBadPairFiltering`` pins the case where
  the first input pair is the one dropped.

Coverage: SCOPE31-PARTIAL -- pins the upstream regression fixture, the update
order, the curvature filter, the identity fallback and the grumble, including
its row-count and finiteness clauses.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from spintropy import GrapeOutputs, fmaxnewton, optimcon, pauli
from spintropy.kernel.optimcon.bfgs import bfgs

# Three non-orthogonal curvature pairs, and MATLAB's answer for them
# fmt: off
DX_HIST = np.array([[ 1.0,  0.5, -0.2],
                    [ 0.3,  1.0,  0.7],
                    [-0.4,  0.2,  1.0]])
DG_HIST = np.array([[-2.0, -0.7,  0.1],
                    [-0.1, -1.5, -0.9],
                    [ 0.6, -0.3, -2.2]])
GRADIENT = np.array([1.0, 2.0, 3.0])

H_FORWARD = np.array([[ 2.2104788693800925, -0.36586501529103416,   0.2517984119819564 ],
                      [-0.36586501529103416, 1.4997250820217407,   -0.039868726711280209],
                      [ 0.2517984119819564, -0.039868726711280209,  2.0995944849214307 ]])

H_REVERSED = np.array([[ 2.0078008010401467, -0.11688673319387995,  0.38338087344374522],
                       [-0.11688673319387995, 1.453124377328139,   -0.14056441076847315],
                       [ 0.38338087344374522,-0.14056441076847315,  2.3750712622266805 ]])
# fmt: on


class TestUpstreamFixture:
    """tests/kernel/test_dynamic_optimcon_remaining.m asserts exactly this."""

    def test_orthogonal_pairs_give_a_diagonal_hessian(self):
        # MATLAB: bfgs([1 0; 0 1],[-2 0; 0 -3],[2;3]) == diag([2 3])
        dx_hist = np.array([[1.0, 0.0], [0.0, 1.0]])
        dg_hist = np.array([[-2.0, 0.0], [0.0, -3.0]])
        H = bfgs(dx_hist, dg_hist, np.array([2.0, 3.0]))
        assert np.allclose(H, np.diag([2.0, 3.0]), rtol=0, atol=1e-14)

    def test_single_good_pair_sets_the_scale(self):
        # MATLAB: bfgs([1;0],[-2;0],[1;1]) == 2*eye(2). A bare column is a
        # one-pair history in MATLAB, so the 1-D form must be accepted.
        H = bfgs(np.array([1.0, 0.0]), np.array([-2.0, 0.0]), np.array([1.0, 1.0]))
        assert np.allclose(H, 2 * np.eye(2), rtol=0, atol=1e-14)


class TestUpdateOrder:
    """for k=N:-1:1 -- earliest pair first. Forward would give H_REVERSED."""

    def test_matches_matlab(self):
        H = bfgs(DX_HIST, DG_HIST, GRADIENT)
        assert np.max(np.abs(H - H_FORWARD)) < 1e-13

    def test_reversed_history_matches_its_own_matlab_run(self):
        H = bfgs(DX_HIST[:, ::-1].copy(), DG_HIST[:, ::-1].copy(), GRADIENT)
        assert np.max(np.abs(H - H_REVERSED)) < 1e-13

    def test_the_two_orders_really_differ(self):
        # Without this the pair of assertions above could both be satisfied by
        # an implementation that ignores column order entirely.
        assert np.max(np.abs(H_FORWARD - H_REVERSED)) > 0.1

    def test_result_is_symmetric(self):
        H = bfgs(DX_HIST, DG_HIST, GRADIENT)
        assert np.allclose(H, H.T, rtol=0, atol=1e-15)


class TestBadPairFiltering:
    """dgdx must be sufficiently negative, and the survivors are re-indexed."""

    def test_middle_pair_dropped(self):
        # Sign of the middle gradient increment flipped: dgdx > 0 there.
        # fmt: off
        dg_bad = np.array([[-2.0,  0.7,  0.1],
                           [-0.1,  1.5, -0.9],
                           [ 0.6,  0.3, -2.2]])
        reference = np.array([[ 2.2066157555224293, -0.30682303090751484,  0.28642211562543829],
                              [-0.30682303090751484, 1.3941837417276302,   0.028580229026935536],
                              [ 0.28642211562543829, 0.028580229026935536, 2.2374904608337971 ]])
        # fmt: on
        H = bfgs(DX_HIST, dg_bad, GRADIENT)
        assert np.max(np.abs(H - reference)) < 1e-13

    def test_first_pair_dropped_rebases_gamma(self):
        # The FIRST input pair has positive curvature and is removed, so the
        # initial scaling gamma must come from what is now column 0 -- i.e. the
        # second input pair. Reading gamma off the unfiltered history, or off
        # column 1 of the filtered one, gives a different matrix.
        # fmt: off
        dx_hist = np.array([[1.0, 0.5],
                            [0.3, 1.0]])
        dg_hist = np.array([[2.0, -0.7],
                            [0.1, -1.5]])
        reference = np.array([[ 1.4497297297297296, -0.024864864864864944],
                              [-0.024864864864864944, 1.5124324324324323 ]])
        # fmt: on
        H = bfgs(dx_hist, dg_hist, np.array([1.0, 2.0]))
        assert np.max(np.abs(H - reference)) < 1e-13

    def test_non_finite_pair_is_now_refused(self):
        # The grumble refuses a non-finite history before the curvature filter
        # can drop its column; the filter's isfinite() limb stays because the .m
        # keeps it
        # fmt: off
        dx_hist = np.array([[1.0, np.nan],
                            [0.3, 1.0  ]])
        dg_hist = np.array([[-2.0, -0.7],
                            [-0.1, -1.5]])
        # fmt: on
        with pytest.raises(ValueError, match='all vector inputs must be finite'):
            bfgs(dx_hist, dg_hist, np.array([1.0, 2.0]))

    def test_all_pairs_bad_returns_identity(self):
        # MATLAB: bfgs([1;0],[2;0],[1;1]) == eye(2)
        H = bfgs(np.array([1.0, 0.0]), np.array([2.0, 0.0]), np.array([1.0, 1.0]))
        assert np.array_equal(H, np.eye(2))

    def test_identity_is_sized_from_the_gradient(self):
        # numel(g), not the history width -- eye(numel(g)) in the .m.
        H = bfgs(np.array([1.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]))
        assert H.shape == (3, 3)

    def test_empty_history_returns_identity(self):
        H = bfgs(np.empty((2, 0)), np.empty((2, 0)), np.array([1.0, 1.0]))
        assert np.array_equal(H, np.eye(2))

    def test_curvature_tolerance_is_relative(self):
        # dgdx must be below -0.01*sqrt(dgdg*dxdx), not merely below zero: dg=[-0.005,0]
        # gives dgdx=-0.005 against -5e-5, and dg scaled down by 1000 gives -5e-6 against
        # -5e-8, so both survive; the test is scale invariant, an absolute one would not be
        small = bfgs(np.array([1.0, 0.0]), np.array([-0.005, 0.0]), np.array([1.0, 1.0]))
        tiny = bfgs(np.array([1.0, 0.0]), np.array([-5e-6, 0.0]), np.array([1.0, 1.0]))
        assert np.allclose(small, 0.005 * np.eye(2), rtol=1e-12, atol=1e-18)
        assert np.allclose(tiny, 5e-6 * np.eye(2), rtol=1e-12, atol=1e-20)


class TestGrumble:
    """The .m checks conformable widths, row agreement, real and finite inputs."""

    def test_mismatched_history_widths_rejected(self):
        with pytest.raises(ValueError, match='column vector arrays'):
            bfgs(np.zeros((3, 2)), np.zeros((3, 3)), np.array([1.0, 2.0, 3.0]))

    def test_two_dimensional_gradient_rejected(self):
        with pytest.raises(ValueError, match='column vector arrays'):
            bfgs(DX_HIST, DG_HIST, GRADIENT.reshape(-1, 1))

    def test_complex_history_rejected(self):
        with pytest.raises(ValueError, match='must be real'):
            bfgs(DX_HIST.astype(complex), DG_HIST, GRADIENT)

    def test_complex_gradient_rejected(self):
        with pytest.raises(ValueError, match='must be real'):
            bfgs(DX_HIST, DG_HIST, GRADIENT.astype(complex))

    def test_non_array_history_rejected(self):
        with pytest.raises(ValueError, match='column vector arrays'):
            bfgs([[1.0], [0.0]], DG_HIST, GRADIENT)

    def test_mismatched_row_count_rejected(self):
        # Without the row check, two-row histories against a three-element
        # gradient would reach the update products and die on a raw size error
        with pytest.raises(ValueError, match='same number of rows as g_new'):
            bfgs(np.zeros((2, 3)), np.zeros((2, 3)), GRADIENT)

    def test_empty_history_skips_the_row_check(self):
        # The .m guards the row check with ~isempty(dx_hist), and fmaxnewton
        # hands in np.empty((n, 0)) on the first iteration.
        H = bfgs(np.empty((5, 0)), np.empty((5, 0)), GRADIENT)
        assert np.array_equal(H, np.eye(3))

    def test_non_finite_history_rejected(self):
        with pytest.raises(ValueError, match='all vector inputs must be finite'):
            bfgs(np.array([[1.0], [np.inf]]), np.array([[-2.0], [-0.1]]), np.array([1.0, 2.0]))

    def test_non_finite_gradient_rejected(self):
        # g's VALUES are never used by bfgs -- only numel(g) is -- so this
        # clause cannot change a returned matrix. It is pinned because the .m
        # has it.
        with pytest.raises(ValueError, match='all vector inputs must be finite'):
            bfgs(DX_HIST, DG_HIST, np.array([1.0, np.nan, 3.0]))


def _quadratic_objective(target):
    """An anisotropic concave quadratic with its maximum at target, as fmaxnewton asks of a cost function.

    Anisotropic so that one exact line search does not end the run, and small enough that the
    first step overshoots, which is what sends the line search on to sectioning.
    """

    weights = np.array([[1.0, 10.0, 100.0], [0.5, 30.0, 3.0]])

    def cost_function(waveform, _spin_system, n_outputs=GrapeOutputs.FIDELITY):
        gap = waveform - target
        fidelity = -np.sum(weights * gap**2)
        gradient = None
        if n_outputs > 2:
            gradient = np.zeros(waveform.shape + (2,))
            gradient[:, :, 0] = -2.0 * weights * gap
        return {}, np.array([fidelity, 0.0]), gradient, None

    return cost_function


@pytest.fixture(scope='module')
def rbfgs_run():
    """One real fmaxnewton run of the rbfgs branch, and how often each kernel function it reached ran."""

    spin_ops = pauli(2)
    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': []},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14},
        'bas': {'formalism': 'zeeman-hilb'},
        'comp': {'isotopes': ['E']},
    }
    control = {
        'isotopes': ['E'],
        'channels': np.array([1, 1]),
        'operators': [spin_ops['x'], spin_ops['y']],
        'rho_init': [spin_ops['x']],
        'rho_targ': [spin_ops['z']],
        'pwr_levels': 1,
        'pulse_dt': np.array([0.02, 0.03, 0.04]),
        'drifts': [[0.0 * spin_ops['z']]],
        'method': 'rbfgs',
        'max_iter': 40,
        'penalties': ['none'],
        'p_weights': 0,
        'plotting': [],
    }
    spin_system = optimcon(spin_system, control)
    target = 1e-3 * np.array([[3.0, -1.0, 2.0], [0.5, 4.0, -2.0]])

    # The kernel/optimcon files by name: a profile hook sees the call whichever way it was imported
    wanted = ('bfgs', 'hessreg', 'bracketing', 'sectioning', 'alpha_conds', 'cubic_interp')
    calls = dict.fromkeys(wanted, 0)

    def record(frame, event, _arg):
        if event == 'call' and frame.f_code.co_name in calls:
            if frame.f_code.co_filename.endswith('/kernel/optimcon/' + frame.f_code.co_name + '.py'):
                calls[frame.f_code.co_name] += 1

    sys.setprofile(record)
    try:
        answer = fmaxnewton(spin_system, _quadratic_objective(target), np.zeros((2, 3)))
    finally:
        sys.setprofile(None)
    return calls, answer[0], target


@pytest.mark.parametrize('name', ['bfgs', 'hessreg', 'bracketing', 'sectioning', 'alpha_conds', 'cubic_interp'])
def test_an_rbfgs_optimisation_reaches_it(rbfgs_run, name):
    """fmaxnewton's line search and its rbfgs direction reach each of these functions."""

    calls, _, _ = rbfgs_run
    assert calls[name] > 0


def test_hessreg_consumes_every_bfgs_pseudo_hessian(rbfgs_run):
    """The two are exercised as a pair: one regularisation for each pseudo-Hessian."""

    calls, _, _ = rbfgs_run
    assert calls['hessreg'] == calls['bfgs']


def test_the_optimisation_moves_towards_the_maximum(rbfgs_run):
    """The search moves towards the one maximum a concave quadratic has."""

    _, answer, target = rbfgs_run
    assert np.linalg.norm(answer - target) < np.linalg.norm(target)
