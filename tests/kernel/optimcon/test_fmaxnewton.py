"""Tests for `fmaxnewton`: its iteration report, gate, freeze mask, result shape, checkpoint and direction.

`_itrep` is covered here: the gradient-direction-angle column must print a
number where MATLAB prints one, also when roundoff puts the cosine outside
[-1, 1], and the report can be exercised without standing up a whole
optimal-control problem. The optimiser itself is verified by the examples corpus.

The iteration-1 gate is covered too: a stand-in cost function and a sentinel line
search show which objectives it refuses and which it lets through. The gate is
one gradient check for every method, made at the first iteration only: it reads
no fidelity, Newton and Goodwin are checked too, before any Hessian
regularisation, and only the unfrozen coordinates count.

The freeze mask is covered, end to end: a quadratic objective with a known maximum,
optimised under a mask whose flatten order matters, by LBFGS, RBFGS and Newton,
against the same run of fmaxnewton.m on MATLAB R2026a.

The shape of the result is covered: a 1-D guess, which stands for MATLAB's row,
runs exactly as that row and comes back 1-D, and a 2-D guess comes back as it went
in, as the .m returns the shape it was given. Two more checks pin it from outside
fmaxnewton's own reading: with no iterations the .m hands back its guess unchanged,
and magic_pulse_phase's hand-over to polar2cartesian, the call that needs the 1-D
result, runs on the one-spin fixture with real grape_phase iterations.

The checkpoint is covered: the .m saves to and loads from one path, so a rerun of
the same problem picks up where the first run stopped, whatever the file is called.

The search direction is covered, on what a complex value does and on what a real
one must not: the ascent test conjugates and reads the real part, the LBFGS and
RBFGS directions take the assigned value's type, and a real gradient hands on each
branch's own array, bit for bit. The real lbfgs, bfgs, hessreg and line search all
refuse complex input, so the complex cases run on stand-ins for them, as the .m was
run to answer them.

The `_itrep` figures quoted below were read off MATLAB R2025b.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.kernel.optimcon.fmaxnewton import _itrep

# A gradient whose normalised dot product with a power-of-two multiple of
# itself is 1 + 2.22e-16 on every IEEE-754 machine, whatever its BLAS. With
# g = ones(3) and a power-of-two step, every product and partial sum in the
# three dot products is exact, so no summation order and no fused multiply-add
# can move them; only correctly rounded operations are left. The rounded square
# of the rounded sqrt(3) is 3 - 2**-51, and 3 / (3 - 2**-51) rounds to
# 1 + 2**-52.
OVERSHOOTS = np.array([1.0, 1.0, 1.0])


def call_itrep(g, direction):
    """Run the report and give back the one line it emitted."""
    lines = []
    data = {'fx_sep_pen': np.array([0.5, 0.1]), 'count': {'iter': 1, 'fx': 1, 'gfx': 1, 'hfx': 0, 'rfo': 0}}
    _itrep({}, 0.6, g, direction, 1e-3, data, lambda _sys, text: lines.append(text))
    assert len(lines) == 1
    return lines[0]


def test_a_parallel_direction_does_not_print_nan():
    """Roundoff puts the cosine above 1, where a bare `arccos` gives `nan`.

    This is not an edge case reached by an unlucky seed: the first iteration
    takes `direction = 0.01 * g / max(|g|)`, which IS the gradient up to a
    positive scalar, so every optimisation asks `arccos` for the angle between a
    vector and itself. Driven through that same expression, about a quarter of
    random gradients overshoot 1. Which ones do depends on how the BLAS sums the
    dot products, so the gradient here is one whose overshoot is exact.
    """
    g = OVERSHOOTS
    direction = g / 128
    assert np.vdot(g, direction) / (np.linalg.norm(g, 2) * np.linalg.norm(direction, 2)) > 1.0

    line = call_itrep(g, direction)
    assert 'nan' not in line
    assert line.split()[-1] == '0.0'


@pytest.mark.parametrize(
    ('g', 'direction', 'expected'),
    [
        # Orthogonal
        (np.array([1.0, 0.0]), np.array([0.0, 1.0]), 90.0),
        # Antiparallel
        (np.array([1.0, 0.0]), np.array([-1.0, 0.0]), 180.0),
        # Parallel
        (np.array([1.0, 0.0]), np.array([2.0, 0.0]), 0.0),
        # Halfway
        (np.array([1.0, 0.0]), np.array([1.0, 1.0]), 45.0),
    ],
)
def test_the_angle_itself_is_right(g, direction, expected):
    assert float(call_itrep(g, direction).split()[-1]) == pytest.approx(expected, abs=0.05)


def test_the_gradient_is_conjugated_as_matlab_conjugates_it():
    """`g'*dir` in the .m is the CONJUGATE transpose, not `g @ dir`.

    Equivalent for a real gradient and not otherwise. MATLAB R2025b on this pair
    gives 65.062017296758214 for `g'*dir` and 71.042913195363113 for `g.'*dir`,
    so the two spellings are 6 degrees apart and only one of them is the .m.
    """
    g = np.array([1 + 2j, 3 - 1j])
    direction = np.array([2 + 0j, 1 + 1j])
    norms = np.linalg.norm(g, 2) * np.linalg.norm(direction, 2)

    conjugated = abs(np.arccos(complex(np.vdot(g, direction) / norms)) * 180 / np.pi)
    plain = abs(np.arccos(complex((g @ direction) / norms)) * 180 / np.pi)

    assert conjugated == pytest.approx(65.062017296758214, abs=1e-12)
    assert plain == pytest.approx(71.042913195363113, abs=1e-12)
    assert float(call_itrep(g, direction).split()[-1]) == pytest.approx(65.1, abs=0.05)


@pytest.mark.parametrize(
    ('cosine', 'expected'),
    [
        (1 + 2 * np.finfo(float).eps, 1.7075472925031877e-06),
        (-1 - 2 * np.finfo(float).eps, 180.0),
        (1 + 1e-12, 8.103207011310306e-05),
        (1 + 1e-8, 0.008102846814039175),
    ],
)
def test_the_complex_branch_reproduces_acosd(cosine, expected):
    """MATLAB's `acosd` continues into the complex plane; `np.arccos` needs telling.

    `abs(acosd(1+2*eps))` is 1.7075472925031877e-06 in MATLAB and `nan` in numpy
    unless the argument is promoted first. Each figure on the right was read off
    R2025b rather than derived.
    """
    assert abs(np.arccos(complex(cosine)) * 180 / np.pi) == pytest.approx(expected, rel=1e-14, abs=1e-20)

    # Without the promotion it is `nan`, which is why the promotion is there. The
    # warning is expected here and would otherwise be reported against the whole suite.
    with np.errstate(invalid='ignore'):
        assert np.isnan(np.arccos(np.float64(cosine)))


# ---------------------------------------------------------------------------
# The iteration-1 gate
# ---------------------------------------------------------------------------
#
# fmaxnewton.m, at the head of the iteration loop, before the method switch and
# so for every method:
#
#     if ismember(spin_system.control.method,{'newton','goodwin'})
#         [data,fx,g,H]=objeval(x,cost_function,data,spin_system);
#     elseif n==1
#         [data,fx,g]=objeval(x,cost_function,data,spin_system);
#     end
#     if (n==1)&&(norm(g(~frozen),2)<1e-6)
#         error('gradient too small at iter 1, find a better guess.');
#     end
#
# The gate reads no fidelity, because an auxiliary or cooperative objective can
# score zero with a live gradient. The line search is replaced by a sentinel, so
# "the gate let it through" is observed rather than inferred.


class ReachedTheLineSearch(Exception):
    """Raised by the stand-in line search: the iteration-1 gate did not refuse."""


class ReachedTheHessianRegularisation(Exception):
    """Raised by the stand-in hessreg: the iteration-1 gate did not refuse before it."""


GATE_MESSAGE = '^gradient too small at iter 1, find a better guess.$'
METHODS = ['lbfgs', 'rbfgs', 'newton', 'goodwin']


def _control_system(**terms):
    """A one-spin Hilbert-space problem built through optimcon, one iteration allowed."""

    from spintropy import optimcon, pauli

    # The test_dynamic_optimcon_remaining.m Hilbert-space fixture, with max_iter=1
    ops = pauli(2)
    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': []},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14},
        'bas': {'formalism': 'zeeman-hilb'},
        'comp': {'isotopes': ['E']},
    }
    control = {
        'isotopes': ['E'],
        'channels': np.array([1, 1]),
        'operators': [ops['x'], ops['y']],
        'rho_init': [ops['x']],
        'rho_targ': [ops['z']],
        'pwr_levels': 1,
        'pulse_dt': np.array([0.02, 0.03, 0.04]),
        'drifts': [[0.0 * ops['z']]],
        'method': 'lbfgs',
        'max_iter': 1,
        'penalties': ['none'],
        'p_weights': 0,
        'plotting': [],
        **terms,
    }
    return optimcon(spin_system, control)


def _objective(fidelity, grad_scale):
    """A stand-in cost function: a fixed fidelity channel, a uniform gradient, a negative definite Hessian."""

    from spintropy import GrapeOutputs

    def cost_function(waveform, _spin_system, n_outputs=GrapeOutputs.FIDELITY):
        grad = None
        hess = None
        if n_outputs > 2:
            grad = np.zeros(waveform.shape + (2,))
            grad[:, :, 0] = grad_scale
        if n_outputs > 3:
            hess = np.zeros((waveform.size, waveform.size, 2))
            hess[:, :, 0] = -np.eye(waveform.size)
        return {}, np.array([fidelity, 0.0]), grad, hess

    return cost_function


def _column_objective(column):
    """A stand-in cost function whose gradient is nonzero in one waveform column only."""

    from spintropy import GrapeOutputs

    def cost_function(waveform, _spin_system, n_outputs=GrapeOutputs.FIDELITY):
        grad = None
        hess = None
        if n_outputs > 2:
            grad = np.zeros(waveform.shape + (2,))
            grad[:, column, 0] = 1.0
        if n_outputs > 3:
            hess = np.zeros((waveform.size, waveform.size, 2))
            hess[:, :, 0] = -np.eye(waveform.size)
        return {}, np.array([0.5, 0.0]), grad, hess

    return cost_function


@pytest.fixture
def sentinel_line_search(monkeypatch):
    """Replace bracketing on its defining module; fmaxnewton resolves it lazily on every call."""

    from spintropy.kernel.optimcon import bracketing as bracketing_module

    def bracketing(*args, **kwargs):
        raise ReachedTheLineSearch()

    monkeypatch.setattr(bracketing_module, 'bracketing', bracketing)


@pytest.fixture
def sentinel_hessreg(monkeypatch):
    """Replace hessreg on its defining module; fmaxnewton resolves it lazily on every call."""

    from spintropy.kernel.optimcon import hessreg as hessreg_module

    def hessreg(*args, **kwargs):
        raise ReachedTheHessianRegularisation()

    monkeypatch.setattr(hessreg_module, 'hessreg', hessreg)


@pytest.mark.parametrize('method', METHODS)
def test_a_zero_initial_fidelity_is_no_longer_refused(sentinel_line_search, method):
    """The gate has no fidelity operand: a zero plain terminal objective with a live gradient runs."""

    from spintropy import fmaxnewton

    spin_system = _control_system(method=method)
    with pytest.raises(ReachedTheLineSearch):
        fmaxnewton(spin_system, _objective(0.0, 1.0), np.zeros((2, 3)))


@pytest.mark.parametrize('method', METHODS)
def test_every_method_refuses_a_vanishing_initial_gradient(sentinel_line_search, method):
    """One check at the loop head, so Newton and Goodwin are refused as LBFGS and RBFGS are.

    Six entries of 3e-7 have a 2-norm of 7.3e-7, below the threshold, and a 1-norm of
    1.8e-6, above it; six of 5e-7 have a 2-norm of 1.2e-6, above it, and a max-norm of
    5e-7, below it. So the pair tells the 2-norm the .m asks for from the other two.
    """

    from spintropy import fmaxnewton

    spin_system = _control_system(method=method)
    with pytest.raises(ValueError, match=GATE_MESSAGE):
        fmaxnewton(spin_system, _objective(0.5, 3e-7), np.zeros((2, 3)))
    with pytest.raises(ReachedTheLineSearch):
        fmaxnewton(spin_system, _objective(0.5, 5e-7), np.zeros((2, 3)))


@pytest.mark.parametrize('method', ['newton', 'goodwin'])
def test_the_gate_fires_before_any_hessian_regularisation(sentinel_line_search, sentinel_hessreg, method):
    """The Newton and Goodwin check runs before hessreg and the solve, where a stationary guess would be singular."""

    from spintropy import fmaxnewton

    spin_system = _control_system(method=method)
    with pytest.raises(ValueError, match=GATE_MESSAGE):
        fmaxnewton(spin_system, _objective(0.5, 1e-9), np.zeros((2, 3)))

    # Reachability: a healthy gradient does reach hessreg
    with pytest.raises(ReachedTheHessianRegularisation):
        fmaxnewton(spin_system, _objective(0.5, 1.0), np.zeros((2, 3)))


@pytest.mark.parametrize('method', METHODS)
def test_the_gradient_check_reads_only_unfrozen_coordinates(sentinel_line_search, method):
    """FREEZE_MASK freezes column 0: a gradient in that column alone is refused, one in column 1 is not.

    The column-major stretch matters here: a row-major `frozen` would keep one
    column-0 element in `g[~frozen]` and let the first call through.
    """

    from spintropy import fmaxnewton

    spin_system = _control_system(method=method, freeze=FREEZE_MASK)
    with pytest.raises(ValueError, match=GATE_MESSAGE):
        fmaxnewton(spin_system, _column_objective(0), np.zeros((2, 3)))
    with pytest.raises(ReachedTheLineSearch):
        fmaxnewton(spin_system, _column_objective(1), np.zeros((2, 3)))


@pytest.mark.parametrize('method', METHODS)
def test_an_all_frozen_mask_is_refused(sentinel_line_search, method):
    """No unfrozen coordinate leaves an empty gradient, whose 2-norm is zero, as MATLAB's norm([],2) is.

    optimcon refuses an all-true mask itself, so the mask is written onto the live
    control after it, as the oracle test_coop_gradient.m does.
    """

    from spintropy import fmaxnewton

    spin_system = _control_system(method=method)
    spin_system['control']['freeze'] = np.ones((2, 3), dtype=bool)
    with pytest.raises(ValueError, match=GATE_MESSAGE):
        fmaxnewton(spin_system, _objective(0.5, 1.0), np.zeros((2, 3)))


class ReachedTheSecondLineSearch(Exception):
    """Raised by the stand-in line search on its second call: iteration 2 got past the gradient check."""


@pytest.mark.parametrize('method', METHODS)
def test_the_gradient_check_runs_at_the_first_iteration_only(monkeypatch, method):
    """`(n==1)&&` in the .m: a gradient that has become negligible by iteration 2 is not refused.

    optimcon accepts tol_g = tol_x = 0, which keep the termination checks from ending
    the loop, so the gradient check is the only thing that could stop iteration 2 before
    its line search. The first line search hands back a gradient of 1e-8 per element,
    which LBFGS and RBFGS carry into iteration 2, and every objective evaluation after the
    first returns the same, which Newton and Goodwin re-evaluate at iteration 2. A check
    made on every iteration refuses here, naming iteration 1.
    """

    from spintropy import GrapeOutputs, fmaxnewton
    from spintropy.kernel.optimcon import bracketing as bracketing_module

    evaluations: list = []
    line_searches: list[np.ndarray] = []

    def bracketing(_cost_function, _one, _direction, _x, fx, g, data, _spin_system):
        line_searches.append(np.array(g, copy=True))
        if len(line_searches) > 1:
            raise ReachedTheSecondLineSearch()
        return 0.0, 1.0, 1e-3, fx, np.full(np.shape(g), 1e-8), 'done', data

    def cost_function(waveform, _spin_system, n_outputs=GrapeOutputs.FIDELITY):
        evaluations.append(n_outputs)
        grad = None
        hess = None
        if n_outputs > 2:
            grad = np.zeros(waveform.shape + (2,))
            grad[:, :, 0] = 1.0 if len(evaluations) == 1 else 1e-8
        if n_outputs > 3:
            hess = np.zeros((waveform.size, waveform.size, 2))
            hess[:, :, 0] = -np.eye(waveform.size)
        return {}, np.array([0.5, 0.0]), grad, hess

    monkeypatch.setattr(bracketing_module, 'bracketing', bracketing)
    spin_system = _control_system(method=method, max_iter=2, tol_g=0.0, tol_x=0.0)
    with pytest.raises(ReachedTheSecondLineSearch):
        fmaxnewton(spin_system, cost_function, np.zeros((2, 3)))

    # The premise: iteration 1 passed the check, and iteration 2 carried a gradient it would refuse
    assert np.linalg.norm(line_searches[0], 2) >= 1e-6
    assert np.linalg.norm(line_searches[1], 2) < 1e-6


@pytest.mark.parametrize('method', METHODS)
def test_the_gradient_check_reads_the_raw_gradient(sentinel_line_search, method):
    """`norm(g(~frozen),2)` in the .m, before the Newton branch's `g=real(g)`: an imaginary part counts.

    objeval hands a complex gradient on unchanged. One of 1j per element has a 2-norm
    of sqrt(6) over the six coordinates and a real part of zero, so a check made on the
    real part refuses it, where the .m lets it through to the line search.
    """

    from spintropy import GrapeOutputs, fmaxnewton

    def cost_function(waveform, _spin_system, n_outputs=GrapeOutputs.FIDELITY):
        grad = None
        hess = None
        if n_outputs > 2:
            grad = np.zeros(waveform.shape + (2,), dtype=complex)
            grad[:, :, 0] = 1j
        if n_outputs > 3:
            hess = np.zeros((waveform.size, waveform.size, 2))
            hess[:, :, 0] = -np.eye(waveform.size)
        return {}, np.array([0.5, 0.0]), grad, hess

    spin_system = _control_system(method=method)
    with pytest.raises(ReachedTheLineSearch):
        fmaxnewton(spin_system, cost_function, np.zeros((2, 3)))


@pytest.mark.parametrize('method', METHODS)
def test_a_gradient_whose_norm_is_exactly_the_threshold_is_admitted(sentinel_line_search, method):
    """`norm(g(~frozen),2)<1e-6` in the .m is strict: a gradient of 2-norm exactly 1e-6 reaches the line search.

    One coordinate of 1e-6 and five of zero have a 2-norm that is the double 1e-6
    itself, so the strict comparison admits it and a non-strict one would refuse it.
    """

    from spintropy import GrapeOutputs, fmaxnewton

    def cost_function(waveform, _spin_system, n_outputs=GrapeOutputs.FIDELITY):
        grad = None
        hess = None
        if n_outputs > 2:
            grad = np.zeros(waveform.shape + (2,))
            grad[0, 0, 0] = 1e-6
        if n_outputs > 3:
            hess = np.zeros((waveform.size, waveform.size, 2))
            hess[:, :, 0] = -np.eye(waveform.size)
        return {}, np.array([0.5, 0.0]), grad, hess

    # The premise: the norm the check takes is the threshold itself, not a neighbour of it
    boundary = np.zeros((2, 3))
    boundary[0, 0] = 1e-6
    assert np.linalg.norm(boundary.ravel(order='F'), 2) == 1e-6

    spin_system = _control_system(method=method)
    with pytest.raises(ReachedTheLineSearch):
        fmaxnewton(spin_system, cost_function, np.zeros((2, 3)))


@pytest.mark.parametrize('method', METHODS)
def test_zero_iterations_evaluate_only_the_objective(method):
    """max_iter=0 makes one fidelity evaluation and never reaches the gradient check."""

    from spintropy import fmaxnewton

    spin_system = _control_system(method=method, max_iter=0)
    x, data = fmaxnewton(spin_system, _objective(0.0, 0.0), np.zeros((2, 3)))
    assert np.array_equal(x, np.zeros((2, 3)))
    assert data['count'] == {'iter': 0, 'fx': 1, 'gfx': 0, 'hfx': 0, 'rfo': 0}


@pytest.mark.parametrize('terms', ['average', 'traj_pen'])
def test_a_trajectory_objective_with_a_zero_fidelity_reaches_the_line_search(sentinel_line_search, terms):
    """Both fields arrive through optimcon, the way a user sets them."""

    from spintropy import fmaxnewton, pauli

    supplied = {'fid_type': 'average'} if terms == 'average' else {'traj_pen': [pauli(2)['x']]}
    spin_system = _control_system(**supplied)
    with pytest.raises(ReachedTheLineSearch):
        fmaxnewton(spin_system, _objective(0.0, 1.0), np.zeros((2, 3)))


@pytest.mark.parametrize('terms', ['average', 'traj_pen'])
def test_a_trajectory_objective_with_a_vanishing_gradient_is_still_refused(sentinel_line_search, terms):
    """The gradient check does not depend on the objective's form, and its message is `fmaxnewton.m`'s."""

    from spintropy import fmaxnewton, pauli

    supplied = {'fid_type': 'average'} if terms == 'average' else {'traj_pen': [pauli(2)['x']]}
    spin_system = _control_system(**supplied)
    with pytest.raises(ValueError, match=GATE_MESSAGE):
        fmaxnewton(spin_system, _objective(0.5, 1e-9), np.zeros((2, 3)))


def test_a_healthy_plain_objective_passes_the_gate(sentinel_line_search):
    """Mutation guard for the refusal above: it must come from the fidelity, not from the fixture."""

    from spintropy import fmaxnewton

    spin_system = _control_system()
    with pytest.raises(ReachedTheLineSearch):
        fmaxnewton(spin_system, _objective(0.5, 1.0), np.zeros((2, 3)))


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('field', ['fid_type', 'traj_pen'])
def test_the_gate_no_longer_reads_the_trajectory_fields(sentinel_line_search, field, method):
    """The gate reads neither `fid_type` nor `traj_pen`, under every method."""

    from spintropy import fmaxnewton

    spin_system = _control_system(method=method)
    del spin_system['control'][field]
    with pytest.raises(ReachedTheLineSearch):
        fmaxnewton(spin_system, _objective(0.5, 1.0), np.zeros((2, 3)))


# ---------------------------------------------------------------------------
# The freeze mask is stretched column-major, as `x` is
# ---------------------------------------------------------------------------
#
# fmaxnewton.m, where it stretches the guess and the freeze mask:
#
#     data.x_shape=size(guess); x=guess(:);
#     frozen=spin_system.control.freeze(:);
#
# Both are column-major, so the mask goes through `ravel(order='F')` as `x` does.
# For the (2,3) mask below, freezing column 0, MATLAB's `freeze(:)'` is
# [1 1 0 0 0 0], where a C-order ravel is [1 0 0 1 0 0] and would hold (1,1)
# fixed and move (1,0).
#
# The objective is a separable concave quadratic with its maximum at
# FREEZE_TARGET, so the answer is known without running anything: the frozen
# column stays at the guess to the bit, and every free element reaches the
# target. The figures in MATLAB_FREEZE_RUNS are those of fmaxnewton.m itself,
# run on this problem in MATLAB R2026a with a hand-built control structure.

# fmt: off
FREEZE_TARGET = np.array([[ 0.30, -0.20,  0.50],
                          [-0.40,  0.25,  0.10]])
FREEZE_GUESS  = np.array([[ 0.05,  0.10, -0.15],
                          [ 0.20, -0.30,  0.35]])
FREEZE_MASK   = np.array([[True, False, False],
                          [True, False, False]])

# MATLAB R2026a, fmaxnewton.m on the problem above: the final x, printed %.17g, and the counters
MATLAB_FREEZE_RUNS = {
    'lbfgs':  (np.array([[0.050000000000000003, -0.19999999999999993, 0.5],
                         [0.20000000000000001,   0.24999999999999978, 0.10000000000000001]]),
               {'iter': 2, 'fx': 5, 'gfx': 5, 'hfx': 0, 'rfo': 0}),
    'rbfgs':  (np.array([[0.050000000000000003, -0.19999999999999993, 0.5],
                         [0.20000000000000001,   0.24999999999999978, 0.10000000000000001]]),
               {'iter': 2, 'fx': 5, 'gfx': 5, 'hfx': 0, 'rfo': 0}),
    'newton': (np.array([[0.050000000000000003, -0.20000000000000004, 0.5],
                         [0.20000000000000001,   0.25000000000000006, 0.10000000000000001]]),
               {'iter': 1, 'fx': 2, 'gfx': 2, 'hfx': 1, 'rfo': 0}),
}
# fmt: on


def _quadratic_objective(waveform, _spin_system, n_outputs):
    """A separable concave quadratic, maximal at FREEZE_TARGET, with its exact gradient and Hessian."""

    from spintropy import GrapeOutputs

    resid = waveform - FREEZE_TARGET
    fidelity = np.array([1.0 - np.sum(resid**2)])
    grad = hess = None
    if n_outputs >= GrapeOutputs.GRADIENT:
        grad = (-2.0 * resid)[:, :, np.newaxis]
    if n_outputs >= GrapeOutputs.HESSIAN:
        hess = np.diag(np.full(waveform.size, -2.0))[:, :, np.newaxis]
    return {}, fidelity, grad, hess


@pytest.mark.parametrize('method', ['lbfgs', 'rbfgs', 'newton'])
def test_the_frozen_column_is_the_one_that_stays_put(method):
    """A column-0 mask freezes column 0: both of its elements, and nothing else."""

    from spintropy import fmaxnewton

    spin_system = _control_system(method=method, max_iter=50, freeze=FREEZE_MASK)
    x, _ = fmaxnewton(spin_system, _quadratic_objective, FREEZE_GUESS.copy())

    assert np.array_equal(x[:, 0], FREEZE_GUESS[:, 0])
    np.testing.assert_allclose(x[:, 1:], FREEZE_TARGET[:, 1:], rtol=0, atol=1e-12)


@pytest.mark.parametrize('method', sorted(MATLAB_FREEZE_RUNS))
def test_a_frozen_run_matches_matlab(method):
    """Same answer and the same number of evaluations as fmaxnewton.m on R2026a."""

    from spintropy import fmaxnewton

    matlab_x, matlab_count = MATLAB_FREEZE_RUNS[method]
    spin_system = _control_system(method=method, max_iter=50, freeze=FREEZE_MASK)
    x, data = fmaxnewton(spin_system, _quadratic_objective, FREEZE_GUESS.copy())

    np.testing.assert_allclose(x, matlab_x, rtol=0, atol=1e-15)
    assert data['count'] == matlab_count


def test_the_mask_is_one_whose_flatten_order_matters():
    """Mutation guard for the two tests above: a mask C and F order agree on would prove nothing."""

    assert not np.array_equal(FREEZE_MASK.ravel(order='F'), FREEZE_MASK.ravel(order='C'))


# ---------------------------------------------------------------------------
# The result comes back in the shape of the guess
# ---------------------------------------------------------------------------
#
# fmaxnewton.m, at entry and at its single return:
#
#     data.x_shape=size(guess); x=guess(:);
#     x=reshape(x,data.x_shape);
#
# So the result has the shape of the guess. A 1-D guess stands for MATLAB's row:
# fmaxnewton promotes it to (1, N), the shape the cost function and the grumbler
# read, and hands back (N,) to a caller that passed (N,).

ROW_TARGET = np.array([[0.30, -0.20, 0.50]])


def _row_objective(shapes_seen):
    """A separable concave quadratic, maximal at ROW_TARGET, that records the shape of every waveform it is given."""

    from spintropy import GrapeOutputs

    def cost_function(waveform, _spin_system, n_outputs=GrapeOutputs.FIDELITY):
        shapes_seen.append(waveform.shape)
        resid = waveform - ROW_TARGET
        fidelity = np.array([1.0 - np.sum(resid**2)])
        grad = hess = None
        if n_outputs >= GrapeOutputs.GRADIENT:
            grad = (-2.0 * resid)[:, :, np.newaxis]
        if n_outputs >= GrapeOutputs.HESSIAN:
            hess = np.diag(np.full(waveform.size, -2.0))[:, :, np.newaxis]
        return {}, fidelity, grad, hess

    return cost_function


@pytest.mark.parametrize('method', ['lbfgs', 'rbfgs', 'newton'])
def test_a_one_dimensional_guess_comes_back_one_dimensional(method):
    """A (3,) guess runs exactly as the (1, 3) row it stands for, and comes back (3,)."""

    from spintropy import fmaxnewton

    row_shapes: list = []
    flat_shapes: list = []
    row_system = _control_system(method=method, max_iter=50)
    flat_system = _control_system(method=method, max_iter=50)
    row_x, row_data = fmaxnewton(row_system, _row_objective(row_shapes), np.zeros((1, 3)))
    flat_x, flat_data = fmaxnewton(flat_system, _row_objective(flat_shapes), np.zeros(3))

    # Each caller gets its own shape back, holding the same maximum
    assert row_x.shape == (1, 3)
    assert flat_x.shape == (3,)
    assert np.array_equal(flat_x, row_x[0])
    np.testing.assert_allclose(flat_x, ROW_TARGET[0], rtol=0, atol=1e-6)

    # The promotion stays inside: the cost function and data['x_shape'] see the row throughout
    assert flat_data['x_shape'] == (1, 3)
    assert flat_shapes == row_shapes
    assert set(flat_shapes) == {(1, 3)}
    assert flat_data['count'] == row_data['count']


@pytest.mark.parametrize(
    'guess',
    [np.zeros((1, 3)), np.zeros((2, 3)), [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
    ids=['row', 'two_rows', 'list_of_rows'],
)
def test_a_two_dimensional_guess_keeps_its_shape(guess):
    """A 2-D guess comes back in its own shape, and a list of rows comes back as an array."""

    from spintropy import fmaxnewton

    spin_system = _control_system(max_iter=0)
    x, data = fmaxnewton(spin_system, _objective(0.5, 1.0), guess)

    assert isinstance(x, np.ndarray)
    assert x.shape == np.shape(guess)
    assert data['x_shape'] == np.shape(guess)


def test_the_result_pairs_with_a_one_dimensional_amplitude_profile():
    """polar2cartesian(amplitudes, phases) on fmaxnewton's result, with a 1-D profile and a 1-D guess.

    magic_pulse_phase and features_ampl make this call on fmaxnewton's result, and
    the pattern pulse replays make it too. A (1, 3) phase against a (3,) amplitude
    profile raises 'amplitude and phase vectors must have the same dimension.'
    """

    from spintropy import fmaxnewton, polar2cartesian

    spin_system = _control_system(max_iter=0)
    phases, _ = fmaxnewton(spin_system, _objective(0.5, 1.0), (np.pi / 5) * np.ones(3))
    x_part, y_part, *_ = polar2cartesian(np.ones(3), phases)

    assert x_part.shape == y_part.shape == (3,)
    np.testing.assert_allclose(x_part, np.full(3, np.cos(np.pi / 5)), rtol=0, atol=1e-15)
    np.testing.assert_allclose(y_part, np.full(3, np.sin(np.pi / 5)), rtol=0, atol=1e-15)


# ---------------------------------------------------------------------------
# Zero iterations hand back the guess itself
# ---------------------------------------------------------------------------
#
# With max_iter=0 the .m never enters its loop, so nothing touches x between
#
#     data.x_shape=size(guess); x=guess(:);
#
# and
#
#     x=reshape(x,data.x_shape);
#
# and the call is the identity on its guess: the same shape, and the same element
# at every index. That is read off the .m with nothing run, so it holds whatever
# fmaxnewton does inside. The guesses carry distinct values, so a fold-back in the
# wrong order cannot pass for the identity, and the 1-D ones must come back 1-D,
# as MATLAB's row comes back a row. The one evaluation must still see the guess
# as size(guess) holds it, a 1-D guess as its row, because objeval folds x back
# to data.x_shape before every call of the cost function.

# fmt: off
IDENTITY_GUESSES = {
    'one_dimensional': np.array([0.30, -0.20, 0.50]),
    'list':            [0.30, -0.20, 0.50],
    'row':             np.array([[0.30, -0.20, 0.50]]),
    'two_rows':        np.array([[0.05,  0.10, -0.15],
                                 [0.20, -0.30,  0.35]]),
    'list_of_rows':    [[0.05,  0.10, -0.15],
                        [0.20, -0.30,  0.35]],
}
# fmt: on


@pytest.mark.parametrize('name', list(IDENTITY_GUESSES))
def test_zero_iterations_hand_back_the_guess_itself(name):
    """fmaxnewton with max_iter=0 is the identity on its guess, in shape and in every element."""

    from spintropy import GrapeOutputs, fmaxnewton

    guess = IDENTITY_GUESSES[name]
    evaluated: list = []

    def cost_function(waveform, _spin_system, n_outputs=GrapeOutputs.FIDELITY):
        evaluated.append(np.array(waveform, copy=True))
        return {}, np.array([0.5, 0.0]), None, None

    spin_system = _control_system(max_iter=0)
    x, _ = fmaxnewton(spin_system, cost_function, guess)

    # The identity: an array of the guess's own shape, equal to it element by element
    assert isinstance(x, np.ndarray)
    assert x.shape == np.shape(guess)
    assert np.array_equal(x, np.asarray(guess))

    # The one evaluation saw the guess as size(guess) holds it, a 1-D guess as its row
    assert len(evaluated) == 1
    assert evaluated[0].shape == np.atleast_2d(guess).shape
    assert np.array_equal(evaluated[0], np.atleast_2d(guess))


def test_the_identity_guesses_tell_the_fold_back_orders_apart():
    """Mutation guard for the test above: a guess whose C and F fold-backs agree would prove nothing about order."""

    two_rows = IDENTITY_GUESSES['two_rows']
    stretched = two_rows.ravel(order='F')
    assert not np.array_equal(stretched.reshape(two_rows.shape, order='C'), two_rows)


# ---------------------------------------------------------------------------
# The magic_pulse_phase hand-over, on the one-spin fixture
# ---------------------------------------------------------------------------
#
# magic_pulse_phase and features_ampl give optimcon a 1-D amplitude profile and
# fmaxnewton a 1-D phase guess, and pass the optimised phases straight on:
#
#     phi_profile, _ = fmaxnewton(spin_system, grape_phase, guess)
#     amp_profile = np.mean(control['pwr_levels']) * control['amplitudes']
#     CLx, CLy, _, _, _, _, _, _ = polar2cartesian(amp_profile, phi_profile)
#
# The last line needs the phases 1-D, as the profile is. Below is the same
# sequence, reduced to the one-spin fixture and three slices, with real
# grape_phase iterations in place of the stand-in objectives above.

HAND_OVER_AMPLITUDES = np.array([5.0, 6.0, 7.0])


def test_the_magic_pulse_hand_over_runs_on_the_one_spin_fixture():
    """The example's three lines run, the phases pair with the 1-D profile, and the row run agrees."""

    from spintropy import fmaxnewton, grape_phase, polar2cartesian

    # The example's sequence: a 1-D amplitude profile, a 1-D guess and real iterations
    guess = (np.pi / 5) * np.ones(3)
    spin_system = _control_system(max_iter=3, amplitudes=HAND_OVER_AMPLITUDES.copy())
    phi_profile, data = fmaxnewton(spin_system, grape_phase, guess.copy())
    amp_profile = np.mean(spin_system['control']['pwr_levels']) * HAND_OVER_AMPLITUDES
    x_part, y_part, *_ = polar2cartesian(amp_profile, phi_profile)

    # The optimiser moved, so the result is not the guess handed back unchanged
    assert data['count']['iter'] >= 1
    assert not np.array_equal(phi_profile, guess)

    # The phases come back 1-D, and the Cartesian pulse is the polar one
    assert phi_profile.shape == (3,)
    assert x_part.shape == y_part.shape == (3,)
    np.testing.assert_allclose(x_part, amp_profile * np.cos(phi_profile), rtol=0, atol=1e-13)
    np.testing.assert_allclose(y_part, amp_profile * np.sin(phi_profile), rtol=0, atol=1e-13)

    # Started from the row MATLAB would hold, the same problem reaches the same phases, as a row
    row_system = _control_system(max_iter=3, amplitudes=HAND_OVER_AMPLITUDES.copy())
    row_profile, row_data = fmaxnewton(row_system, grape_phase, guess.copy()[np.newaxis, :])
    assert row_profile.shape == (1, 3)
    assert np.array_equal(phi_profile, row_profile[0])
    assert data['count'] == row_data['count']


# ---------------------------------------------------------------------------
# The checkpoint is saved where it is looked for
# ---------------------------------------------------------------------------
#
# fmaxnewton.m saves to and loads from [scratch filesep checkpoint]. np.savez adds
# '.npz' to a name it is given as a string, so a file written that way is not the
# file the load branch looks for.


def _checkpointed_run(scratch, name, max_iter):
    """Run the quadratic problem with a checkpoint file in the given scratch directory."""

    from spintropy import fmaxnewton

    spin_system = _control_system(method='lbfgs', max_iter=max_iter, checkpoint=name)
    spin_system['sys']['scratch'] = str(scratch)
    return fmaxnewton(spin_system, _quadratic_objective, FREEZE_GUESS.copy())


@pytest.mark.parametrize('name', ['restart.mat', 'restart', 'restart.npz'])
def test_the_checkpoint_gets_exactly_the_name_it_was_given(tmp_path, name):
    """One file in the scratch directory, under the configured name and no other."""

    _checkpointed_run(tmp_path, name, max_iter=1)

    assert [entry.name for entry in tmp_path.iterdir()] == [name]


@pytest.mark.parametrize('name', ['restart.mat', 'restart', 'restart.npz'])
def test_a_rerun_resumes_from_the_checkpoint(tmp_path, name):
    """With no iterations a run hands back its starting point, here the first run's result and not the guess."""

    x_first, _ = _checkpointed_run(tmp_path, name, max_iter=1)
    assert not np.array_equal(x_first, FREEZE_GUESS)

    x_resumed, _ = _checkpointed_run(tmp_path, name, max_iter=0)

    assert np.array_equal(x_resumed, x_first)


def test_a_first_run_starts_from_the_guess(tmp_path):
    """No checkpoint file yet, so a run with no iterations hands back the guess itself."""

    x_first, _ = _checkpointed_run(tmp_path, 'restart.mat', max_iter=0)

    assert np.array_equal(x_first, FREEZE_GUESS)


def test_a_checkpoint_of_the_wrong_size_is_refused(tmp_path):
    """The load branch still measures what it read against the guess."""

    with open(tmp_path / 'restart.mat', 'wb') as ckpt_file:
        np.savez(ckpt_file, x=np.zeros(5))

    with pytest.raises(ValueError, match='waveform size mismatch between guess and checkpoint.'):
        _checkpointed_run(tmp_path, 'restart.mat', max_iter=0)


class ReachedTheNamedLineSearch(Exception):
    """Raised by the recording line search at the call it was told to stop at."""


def _recording_line_search(monkeypatch, directions, stop_at):
    """A stand-in bracketing: records each direction, takes a small step, halves the gradient, stops where told."""

    from spintropy.kernel.optimcon import bracketing as bracketing_module

    def bracketing(_cost_function, _one, direction, _x, fx, g, data, _spin_system):
        directions.append(np.array(direction, copy=True))
        if len(directions) == stop_at:
            raise ReachedTheNamedLineSearch()
        return 0.0, 1.0, 1e-3, fx, 0.5 * g, 'done', data

    monkeypatch.setattr(bracketing_module, 'bracketing', bracketing)


def _uniform_imaginary_objective(waveform, _spin_system, n_outputs):
    """A stand-in with a constant fidelity and a gradient of 1j per element."""

    from spintropy import GrapeOutputs

    grad = None
    if n_outputs >= GrapeOutputs.GRADIENT:
        grad = np.full(waveform.shape + (1,), 1j)
    return {}, np.array([0.5]), grad, None


def _standin_lbfgs(monkeypatch, factor):
    """A stand-in for lbfgs, whose own grumble refuses complex input: its direction is `factor` times the gradient."""

    from spintropy.kernel.optimcon import lbfgs as lbfgs_module

    monkeypatch.setattr(lbfgs_module, 'lbfgs', lambda _dx_hist, _dg_hist, g_new: factor * g_new)


def _second_iteration_gradient():
    """What the recording line search leaves for iteration 2 on the frozen quadratic, in column-major order."""
    first_gradient = (-2.0 * (FREEZE_GUESS - FREEZE_TARGET)).ravel(order='F')
    return 0.5 * first_gradient * (~FREEZE_MASK.ravel(order='F'))


def _second_direction(monkeypatch, method):
    """The direction fmaxnewton hands its second line search, on the frozen quadratic."""

    from spintropy import fmaxnewton

    directions: list[np.ndarray] = []
    _recording_line_search(monkeypatch, directions, stop_at=2)
    spin_system = _control_system(method=method, max_iter=2, tol_g=0.0, tol_x=0.0, freeze=FREEZE_MASK)
    with pytest.raises(ReachedTheNamedLineSearch):
        fmaxnewton(spin_system, _quadratic_objective, FREEZE_GUESS.copy())
    return directions[1]


@pytest.mark.parametrize('method', ['lbfgs', 'rbfgs'])
def test_a_complex_gradient_keeps_the_conservative_first_step(monkeypatch, method):
    """`g(~frozen)'*dir(~frozen)<=0`, and MATLAB's `'` conjugates: g=1j and dir=0.01j read +0.06, so the step stands.

    fmaxnewton.m, run on this input with a stand-in bracketing that prints what it is handed, hands it 0.01i per
    element. A plain product reads -0.06 and hands it the steepest-ascent fallback, 1j. The stand-in is what shows
    the difference: the real line search refuses any complex direction, and the .m's does too.
    """

    from spintropy import fmaxnewton

    directions: list[np.ndarray] = []
    _recording_line_search(monkeypatch, directions, stop_at=1)
    spin_system = _control_system(method=method, max_iter=1)
    with pytest.raises(ReachedTheNamedLineSearch):
        fmaxnewton(spin_system, _uniform_imaginary_objective, np.zeros((2, 3)))
    assert np.array_equal(directions[0], np.full(6, 0.01j))


@pytest.mark.parametrize('method', ['lbfgs', 'rbfgs'])
def test_the_real_line_search_refuses_a_complex_direction(method):
    """`dir must be a real column vector.`, from bracketing.m's grumble, is what fmaxnewton.m ends on here."""

    from spintropy import fmaxnewton

    spin_system = _control_system(method=method, max_iter=1)
    with pytest.raises(ValueError, match='^dir must be a real column vector.$'):
        fmaxnewton(spin_system, _uniform_imaginary_objective, np.zeros((2, 3)))


def test_a_complex_lbfgs_direction_keeps_its_imaginary_part(monkeypatch):
    """`dir=zeros(size(frozen)); dir(~frozen)=lbfgs(...)`: MATLAB's assignment promotes the whole array to complex."""
    factor = 1.0 + 1.0j
    _standin_lbfgs(monkeypatch, factor)
    direction = _second_direction(monkeypatch, 'lbfgs')
    assert np.array_equal(direction, factor * _second_iteration_gradient())


def test_a_complex_rbfgs_direction_keeps_its_imaginary_part(monkeypatch):
    """`dir=zeros(size(frozen)); dir(~frozen)=H\\g(~frozen)`, under a stand-in bfgs and hessreg, whose own grumbles
    refuse complex input."""

    from spintropy.kernel.optimcon import bfgs as bfgs_module
    from spintropy.kernel.optimcon import hessreg as hessreg_module

    factor = 1.0 + 1.0j
    monkeypatch.setattr(bfgs_module, 'bfgs', lambda _dx_hist, _dg_hist, g_new: np.eye(g_new.size))
    monkeypatch.setattr(hessreg_module, 'hessreg', lambda _system, H, _g, data: (factor * H, data))
    direction = _second_direction(monkeypatch, 'rbfgs')
    assert np.array_equal(direction, _second_iteration_gradient() / factor)


@pytest.mark.parametrize('factor', [1j, -1.0, 0.0], ids=['zero real part', 'descent', 'orthogonal'])
def test_a_direction_that_does_not_ascend_falls_back(monkeypatch, factor):
    """The test is on the real part, as MATLAB's `<=` is on a complex number: g'*dir of 1j*|g|^2 reads zero, not a
    lexicographic positive, and the .m falls back on it, measured with a stand-in lbfgs."""
    _standin_lbfgs(monkeypatch, factor)
    direction = _second_direction(monkeypatch, 'lbfgs')
    assert direction.dtype == np.float64
    assert np.array_equal(direction, _second_iteration_gradient())


def test_a_real_direction_that_ascends_stands(monkeypatch):
    """A real gradient and a real ascent direction: the direction is the one computed, still in float64."""
    _standin_lbfgs(monkeypatch, 2.0)
    direction = _second_direction(monkeypatch, 'lbfgs')
    assert direction.dtype == np.float64
    assert np.array_equal(direction, 2.0 * _second_iteration_gradient())


@pytest.mark.parametrize('method', ['lbfgs', 'rbfgs'])
def test_a_real_run_hands_on_what_each_branch_computed_to_the_last_bit(monkeypatch, method):
    """The real gradient's pin: the real lbfgs, bfgs and line search, on the frozen quadratic. Every direction is
    float64, its unfrozen part is the very array the branch computed, its frozen part is zero, and the result real."""

    from spintropy import fmaxnewton
    from spintropy.kernel.optimcon import bracketing as bracketing_module
    from spintropy.kernel.optimcon import hessreg as hessreg_module
    from spintropy.kernel.optimcon import lbfgs as lbfgs_module

    real_bracketing = bracketing_module.bracketing
    real_hessreg = hessreg_module.hessreg
    real_lbfgs = lbfgs_module.lbfgs
    computed: list[np.ndarray] = []
    handed: list[np.ndarray] = []

    def recording_lbfgs(*args):
        computed.append(real_lbfgs(*args))
        return computed[-1]

    def recording_hessreg(system, H, g, data):
        H, data = real_hessreg(system, H, g, data)
        computed.append(np.linalg.solve(H, g))
        return H, data

    def recording_bracketing(cost_function, one, direction, *rest):
        handed.append(np.array(direction, copy=True))
        return real_bracketing(cost_function, one, direction, *rest)

    monkeypatch.setattr(lbfgs_module, 'lbfgs', recording_lbfgs)
    monkeypatch.setattr(hessreg_module, 'hessreg', recording_hessreg)
    monkeypatch.setattr(bracketing_module, 'bracketing', recording_bracketing)
    spin_system = _control_system(method=method, max_iter=50, freeze=FREEZE_MASK)
    x, _ = fmaxnewton(spin_system, _quadratic_objective, FREEZE_GUESS.copy())

    frozen = FREEZE_MASK.ravel(order='F')
    assert x.dtype == np.float64
    assert len(computed) >= 1
    assert all(direction.dtype == np.float64 for direction in handed)
    for branch_answer, direction in zip(computed, handed[1:]):
        assert np.array_equal(direction[~frozen], branch_answer)
        assert np.array_equal(direction[frozen], np.zeros(np.count_nonzero(frozen)))


def test_the_iteration_row_pads_every_field_as_the_m_does():
    """fmaxnewton.m pads the trimmed numbers: 6, 5, 5, 5, 5, then 11 + 3 spaces, twice, then 11, 9, 12 and 10."""
    g = np.array([3.0, 4.0])
    line = call_itrep(g, g / 100)
    assert line == (
        '1     1    1    0    0    '
        '+0.500000  ' + '   '
        '+0.100000  ' + '   '
        '+0.600000  ' + '   '
        '1e-03    '
        '5.00e+00    '
        '0.0       '
    )


def test_an_iteration_row_with_fields_past_their_widths_reads_as_matlab_printed_it():
    """A field longer than its pad width runs on with no space, as pad() leaves it; the row is R2025b's, measured."""
    lines = []
    angle = np.deg2rad(179.96)
    gradient = np.array([1.5e-7, 0.0])
    direction = np.array([np.cos(angle), np.sin(angle)])
    data = {
        'fx_sep_pen': np.array([-12.5, -0.25]),
        'count': {'iter': 123, 'fx': 45678, 'gfx': 1, 'hfx': 0, 'rfo': 0},
    }
    _itrep({}, -1234.5, gradient, direction, 1e10, data, lambda _sys, text: lines.append(text))
    assert lines == [
        '123   456781    0    0    -12.500000    -0.250000     -1234.500000   1e+10    1.50e-07    180.0     '
    ]
