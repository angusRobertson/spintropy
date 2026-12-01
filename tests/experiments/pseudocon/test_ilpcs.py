"""Tests for experiments/pseudocon/ilpcs.py, and for its statistics gate.

In `ilpcs.m`, `if nargout>4` wraps the whole statistics block: `jacobianest`,
the Studentized residual `sdr`, the standard-deviation vector `sp`, and the
three outputs assembled from it -- `s_mxyz`, `s_chi`, `s_Ilm`. `ilpcs` gates
the same block on `compute_stats: bool = False`, so a caller that does not want
the statistics does not pay for a Romberg-extrapolated numerical Jacobian. See
`DIV: 5da934a465ab08398358a6`.

Four separate questions are asked here:

**The arity is fixed at seven.** It stays seven on both paths. The declined
outputs are None, never a shorter tuple.

**The gated slots are None by default**, and by default only. `compute_stats`
defaults to False because five of the six call sites under `src/spintropy/`
discard the statistics, and all five of *their* `.m` originals ask for four
outputs.

**The ungated outputs did not move.** `mxyz`, `chi`, `Ilm` and `pred_pcs` are
compared entry for entry between a flag-off and a flag-on call on the same
input, so the gate cannot have perturbed the arithmetic that precedes it.
This is a self-comparison, not a MATLAB golden: nothing here has been run
against MATLAB.

**The declined work really is declined.** `jacobianest` is monkeypatched with
a counter, so "no Jacobian was estimated" is asserted rather than timed.

A fifth question is about the fit itself. `ilpcs.m` calls `fminunc` with
`optimset('Display','iter','MaxIter',inf,'UseParallel',true,'MaxFunEvals',inf,'FinDiffType','central')`,
so it runs quasi-Newton BFGS on a central-difference gradient with no
iteration or evaluation cap, and stops on fminunc's default tolerances.
`ilpcs` runs SciPy's BFGS under that contract, as far as SciPy can express it
(`DIV: 219f7d08af97d614a3c4ac`). **Does `minimize` receive the contract, and
is the gradient a central difference with fminunc's step?** A recorder wraps
`minimize`, and a spy on `lpcs` records every point the objective is
evaluated at inside it. **Does the fit find the model its data came from?**
The synthetic data have an exact optimum, so the fit must end there.

**Does the fit start as MATLAB's starts, and stop on the same test?** The
`FMINUNC_*` constants were captured from MATLAB R2025b: `fminunc` was called
on this module's data, with `RANKS`, from the two guesses of `ORACLE_GUESSES`,
with `ilpcs.m`'s options and objective and Spinach's own `lpcs.m` and
`multipack.m`; `UseParallel` was false so that a wrapper could record every
evaluation in one process. They are MATLAB's answers, not a reading of the
`.m`. Recorded the same way here, `minimize` must evaluate the objective at the
same two points per coordinate around the guess, get the same gradient from
them, and set `gtol` from that gradient's infinity norm. Against that capture
`eps^(1/3)` was the same double as numpy's, all sixteen points were bit for bit
the ones `ilpcs` evaluates, and the objective values agreed with `ilpcs`'s to
8.2e-16 relative and the gradients to 1.1e-9. The optimality test is relative:
from the origin `fminunc` stopped, with exit flag 1, at iteration 40, the first
whose first-order optimality (0.0254) was below 0.0905, 1e-6 times the
gradient's infinity norm at the guess (90544.23) to three figures, and no
iterate came below 1e-6; from the second guess it stopped at iteration 73
(0.112 against 0.355). So `ilpcs` must also end both fits on its optimality
test.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import lpcs, multipack
from spintropy.experiments.pseudocon import ilpcs as ilpcs_module
from spintropy.experiments.pseudocon.ilpcs import ilpcs

# Twelve nuclei scattered around the origin, in Angstroms. Twelve is above the
# eight fitted parameters that rank 0 alone implies, so the residual's degrees
# of freedom, numel(expt_pcs) - n_mvars - 8, is 4 and sdr is finite.
# fmt: off
NXYZ = np.array([[ 5.0,  0.0,  0.0],
                 [ 0.0,  6.0,  0.0],
                 [ 0.0,  0.0,  7.0],
                 [ 4.0,  4.0,  0.0],
                 [ 0.0,  4.0,  4.0],
                 [ 4.0,  0.0,  4.0],
                 [-5.0,  1.0,  2.0],
                 [ 2.0, -6.0,  1.0],
                 [ 1.0,  2.0, -7.0],
                 [-3.0, -3.0,  3.0],
                 [ 6.0, -2.0,  1.0],
                 [-2.0,  5.0, -3.0]])
# fmt: on

# Rank 0 only, so n_mvars is zero and the fit has the eight geometric and
# susceptibility parameters and nothing else. That keeps the BFGS run short.
RANKS = [0]

# The centre and the five independent susceptibility elements the synthetic
# data are generated from
MXYZ_TRUE = np.array([0.3, -0.2, 0.1])
CHI_TRUE = np.array([0.05, 0.01, -0.02, 0.04, 0.03])

# The traceless 3x3 tensor the five elements stand for
CHI_TRUE_3X3 = np.array([[0.05, 0.01, -0.02], [0.01, 0.04, 0.03], [-0.02, 0.03, -0.09]])

# Guess handed to the fit
MGUESS = np.array([0.0, 0.0, 0.0])

# fminunc's defaults for TolFun and TolX, and its central-difference step
TOL_FUN = 1e-6
TOL_X = 1e-6
CENTRAL_REL_STEP = np.finfo(float).eps ** (1 / 3)

# The guesses MATLAB's fminunc was run from: the origin, and a point whose
# coordinates exceed 1 in size, with both signs, where the step scales with
# abs(x)
ORACLE_GUESSES = {'origin': np.array([0.0, 0.0, 0.0]), 'scaled': np.array([1.5, -2.0, 0.4])}

# For each guess, per coordinate of the starting point, the two values
# fminunc gave that coordinate, all others at the starting point, to take
# the gradient there; and the gradient it computed from them. MATLAB R2025b,
# ilpcs.m's options and objective with RANKS
# fmt: off
FMINUNC_GRADIENT_POINTS = {
    'origin': [(-6.0554544523933429e-06, 6.0554544523933429e-06)] * 3
              + [(0.099993944545547608, 0.1000060554544524)] * 5,
    'scaled': [(1.4999909168183214, 1.5000090831816786),
               (-2.0000121109089046, -1.9999878890910952),
               (0.39999394454554765, 0.40000605545445239)]
              + [(0.099993944545547608, 0.1000060554544524)] * 5,
}
FMINUNC_GRADIENT = {
    'origin': np.array([273.29083144549901, -274.08179935164253, -5478.5655266462427, 55988.570689052773,
                        39560.704713733772, 90544.233768069578, 45810.271394228876, 58731.308245089684]),
    'scaled': np.array([50775.951051290911, -556.21386833447002, -14754.439402270062, 354871.46841869818,
                        343636.63571642054, 126742.72825489042, 142125.62939265481, 30492.837224667204]),
}
# fmt: on


@pytest.fixture(scope='module')
def expt_pcs() -> np.ndarray:
    """Synthetic PCS generated by lpcs itself, so the fit has an exact optimum."""
    ilm = multipack(RANKS, np.array([0.5 / np.sqrt(np.pi)]))
    return lpcs(NXYZ, MXYZ_TRUE, RANKS, ilm, CHI_TRUE)


@pytest.fixture(scope='module')
def declined(expt_pcs: np.ndarray) -> tuple:
    """The default call: compute_stats is False and nothing is asked for."""
    return ilpcs(NXYZ, expt_pcs, RANKS, MGUESS)


@pytest.fixture(scope='module')
def requested(expt_pcs: np.ndarray) -> tuple:
    """The same call with the statistics asked for explicitly."""
    return ilpcs(NXYZ, expt_pcs, RANKS, MGUESS, compute_stats=True)


@pytest.fixture(scope='module')
def recorded(expt_pcs: np.ndarray) -> dict:
    """One fit with minimize and lpcs wrapped.

    Holds what minimize was called with, and every parameter vector the
    objective was evaluated at while minimize ran. With rank 0 alone the
    parameter vector is the centre and the five susceptibility elements, the
    second and fifth arguments of lpcs.
    """
    record: dict = {'calls': [], 'points': [], 'inside_minimize': False}
    real_minimize = ilpcs_module.minimize
    real_lpcs = ilpcs_module.lpcs

    def recording_minimize(fun, x0, *args, **kwargs):
        record['calls'].append({'fun': fun, 'x0': np.array(x0, dtype=float), 'args': args, 'kwargs': kwargs})
        record['inside_minimize'] = True
        try:
            return real_minimize(fun, x0, *args, **kwargs)
        finally:
            record['inside_minimize'] = False

    def recording_lpcs(nxyz, mxyz, ranks, ilm, chi):
        if record['inside_minimize']:
            record['points'].append(np.concatenate([np.ravel(mxyz), np.ravel(chi)]))
        return real_lpcs(nxyz, mxyz, ranks, ilm, chi)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ilpcs_module, 'minimize', recording_minimize)
        patch.setattr(ilpcs_module, 'lpcs', recording_lpcs)
        ilpcs(NXYZ, expt_pcs, RANKS, MGUESS)
    return record


@pytest.fixture(scope='module', params=sorted(ORACLE_GUESSES))
def recorded_against_fminunc(request: pytest.FixtureRequest, expt_pcs: np.ndarray) -> dict:
    """One fit from an oracle guess, with every objective evaluation inside minimize recorded.

    The wrapper sits between minimize and the objective ilpcs hands it, so it
    sees exactly the points SciPy evaluates and the values it gets back.
    """
    record: dict = {'guess': request.param, 'calls': [], 'evaluations': [], 'result': None}
    real_minimize = ilpcs_module.minimize

    def recording_minimize(fun, x0, *args, **kwargs):
        def recorded_fun(x, *fun_args):
            value = fun(x, *fun_args)
            record['evaluations'].append((np.array(x, dtype=float), float(value)))
            return value

        record['calls'].append({'x0': np.array(x0, dtype=float), 'kwargs': kwargs})
        record['result'] = real_minimize(recorded_fun, x0, *args, **kwargs)
        return record['result']

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ilpcs_module, 'minimize', recording_minimize)
        ilpcs(NXYZ, expt_pcs, RANKS, ORACLE_GUESSES[request.param])
    return record


def reference_gradient(fun, x0: np.ndarray) -> np.ndarray:
    """Central differences with a step 16.5 times fminunc's, as an independent estimate."""
    step = 1e-4 * np.maximum(np.abs(x0), 1.0)
    shift = np.diag(step)
    return np.array([fun(x0 + shift[k]) - fun(x0 - shift[k]) for k in range(x0.size)]) / (2 * step)


def first_gradient_points(record: dict) -> dict[int, list[tuple[float, float]]]:
    """Per coordinate, the (coordinate, objective) pairs of the evaluations that move only it off x0.

    Only the first 1 + 2n evaluations are read: x0 itself, then the two points
    per coordinate that a central difference takes there.
    """
    x0 = record['calls'][0]['x0']
    pairs: dict[int, list[tuple[float, float]]] = {k: [] for k in range(x0.size)}
    for point, value in record['evaluations'][: 1 + 2 * x0.size]:
        moved = np.flatnonzero(point != x0)
        if moved.size == 1:
            pairs[int(moved[0])].append((float(point[moved[0]]), value))
    return {k: sorted(pair) for k, pair in pairs.items()}


def test_arity_is_seven_on_every_path(declined: tuple, requested: tuple) -> None:
    """Fixed arity: the tuple is seven long whichever way the flag is set."""
    assert isinstance(declined, tuple)
    assert isinstance(requested, tuple)
    assert len(declined) == 7
    assert len(requested) == 7


def test_gated_slots_are_none_by_default(declined: tuple) -> None:
    """s_mxyz, s_chi and s_Ilm are the three the .m's nargout>4 gate covers."""
    s_mxyz, s_chi, s_Ilm = declined[4:]
    assert s_mxyz is None
    assert s_chi is None
    assert s_Ilm is None


def test_ungated_slots_are_never_none(declined: tuple, requested: tuple) -> None:
    """The first four outputs are unconditional in the .m and here."""
    for out in (declined, requested):
        mxyz, chi, Ilm, pred_pcs = out[:4]
        assert isinstance(mxyz, np.ndarray) and mxyz.shape == (3,)
        assert isinstance(chi, np.ndarray) and chi.shape == (3, 3)
        assert isinstance(Ilm, list) and len(Ilm) == len(RANKS)
        assert isinstance(pred_pcs, np.ndarray) and pred_pcs.shape == (NXYZ.shape[0],)


def test_ungated_outputs_are_identical_with_and_without_the_flag(declined: tuple, requested: tuple) -> None:
    """Entry for entry, not merely close: the gate must not touch the fit."""
    assert np.array_equal(declined[0], requested[0])
    assert np.array_equal(declined[1], requested[1])
    assert len(declined[2]) == len(requested[2])
    for a, b in zip(declined[2], requested[2]):
        assert np.array_equal(a, b)
    assert np.array_equal(declined[3], requested[3])


def test_gated_outputs_have_the_shapes_the_m_assembles(requested: tuple) -> None:
    """sp(1:3), the 3x3 built from sp(4:8), and multipack of sp(9:end)."""
    _, _, Ilm, _, s_mxyz, s_chi, s_Ilm = requested
    assert s_mxyz.shape == (3,)
    assert s_chi.shape == (3, 3)
    assert isinstance(s_Ilm, list)
    assert [a.shape for a in s_Ilm] == [a.shape for a in Ilm]

    # The .m writes sp(5) into both (1,2) and (2,1), sp(6) into (1,3) and
    # (3,1), sp(8) into (2,3) and (3,2), so the matrix is symmetric
    assert np.array_equal(s_chi, s_chi.T)

    # and the corner is sqrt(sp(4)^2+sp(7)^2), not -sp(4)-sp(7)
    assert s_chi[2, 2] == np.sqrt(s_chi[0, 0] ** 2 + s_chi[1, 1] ** 2)

    assert np.all(np.isfinite(s_mxyz))
    assert np.all(np.isfinite(s_chi))


def test_the_flag_decides_whether_the_jacobian_is_estimated(
    expt_pcs: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate is about the computation, so count the computation."""
    calls = []
    real = ilpcs_module.jacobianest

    def counting_jacobianest(fun, x0):
        calls.append(x0)
        return real(fun, x0)

    monkeypatch.setattr(ilpcs_module, 'jacobianest', counting_jacobianest)

    ilpcs(NXYZ, expt_pcs, RANKS, MGUESS)
    assert calls == []

    ilpcs(NXYZ, expt_pcs, RANKS, MGUESS, compute_stats=True)
    assert len(calls) == 1


def test_the_gate_shields_callers_from_a_zero_dof_statistics_block() -> None:
    """Eight nuclei against eight fitted parameters: sdr's divisor is zero.

    `sdr = sqrt(sum_res_sq(p) / (numel(expt_pcs) - n_mvars - 8))` divides a
    Python float by a Python int, so a zero divisor raises rather than giving
    MATLAB's Inf. The five call sites that discard the statistics must never
    meet it, and with the gate restored they cannot.
    """
    nxyz = NXYZ[:8]
    ilm = multipack(RANKS, np.array([0.5 / np.sqrt(np.pi)]))
    pcs = lpcs(nxyz, MXYZ_TRUE, RANKS, ilm, CHI_TRUE)

    assert pcs.size - 0 - 8 == 0

    # The default path returns cleanly and declines all three slots
    assert ilpcs(nxyz, pcs, RANKS, MGUESS)[4:] == (None, None, None)

    # Asking for them walks into the division
    with pytest.raises(ZeroDivisionError):
        ilpcs(nxyz, pcs, RANKS, MGUESS, compute_stats=True)


def test_grumble_rejects_a_coordinate_array_that_is_not_nx3(expt_pcs: np.ndarray) -> None:
    """_grumble runs before the flag is looked at, on either path."""
    bad = NXYZ[:, :2]
    for flag in (False, True):
        with pytest.raises(ValueError, match='Nx3 array of atomic coordinates'):
            ilpcs(bad, expt_pcs, RANKS, MGUESS, compute_stats=flag)


def test_minimize_is_called_once_from_the_guess_the_m_builds(recorded: dict) -> None:
    """fminunc is called once, from [mguess 0.1 0.1 0.1 0.1 0.1 zeros(1,n_mvars)]."""
    assert len(recorded['calls']) == 1
    assert np.array_equal(recorded['calls'][0]['x0'], np.array([0.0, 0.0, 0.0, 0.1, 0.1, 0.1, 0.1, 0.1]))


def test_minimize_runs_bfgs_on_a_central_difference_gradient(recorded: dict) -> None:
    """No gradient is supplied, so fminunc runs quasi-Newton BFGS, here with FinDiffType central."""
    kwargs = recorded['calls'][0]['kwargs']
    assert kwargs.get('method') == 'BFGS'
    assert kwargs.get('jac') == '3-point'


def test_minimize_has_no_iteration_cap(recorded: dict) -> None:
    """MaxIter is inf in the .m; SciPy's BFGS has no evaluation cap to set for MaxFunEvals."""
    options = recorded['calls'][0]['kwargs']['options']
    assert options.get('maxiter') == np.inf


def test_minimize_stops_on_fminuncs_two_tolerances(recorded: dict) -> None:
    """TolFun, which ilpcs scales by 1 + the gradient's infinity norm at the guess, and TolX on the step."""
    call = recorded['calls'][0]
    options = call['kwargs']['options']
    guess_gradient_norm = np.linalg.norm(reference_gradient(call['fun'], call['x0']), np.inf)

    # The relative factor is what makes the tolerance this problem's: the
    # gradient at the guess is far from unit size here
    assert guess_gradient_norm > 10
    assert options.get('gtol') == pytest.approx(TOL_FUN * (1 + guess_gradient_norm), rel=1e-6)
    assert options.get('norm') == np.inf
    assert options.get('xrtol') == TOL_X


def test_the_first_gradient_is_a_central_difference_with_fminuncs_step(recorded: dict) -> None:
    """At the guess, each coordinate is stepped both ways by eps^(1/3)*max(|x0|,1)."""
    x0 = recorded['calls'][0]['x0']
    offsets: dict[int, list[float]] = {k: [] for k in range(x0.size)}
    for point in recorded['points']:
        moved = np.flatnonzero(point != x0)
        if moved.size == 1:
            offsets[int(moved[0])].append(point[moved[0]] - x0[moved[0]])

    for k in range(x0.size):
        step = CENTRAL_REL_STEP * max(abs(x0[k]), 1.0)
        assert sorted(offsets[k]) == pytest.approx([-step, step], rel=1e-9)


def test_the_fit_recovers_the_model_its_data_came_from(declined: tuple, expt_pcs: np.ndarray) -> None:
    """Zero residual at the truth, so the fit must end there: the forward model is its own oracle."""
    mxyz, chi, _, pred_pcs = declined[:4]
    assert mxyz == pytest.approx(MXYZ_TRUE, abs=1e-4)
    assert chi == pytest.approx(CHI_TRUE_3X3, abs=1e-5)
    assert pred_pcs == pytest.approx(expt_pcs, abs=1e-3)


def test_the_first_gradient_is_taken_where_fminunc_takes_it(recorded_against_fminunc: dict) -> None:
    """Two evaluations per coordinate, at the values MATLAB's fminunc gave it, from either guess.

    Measured equal bit for bit with numpy 2.3.2 and scipy 1.16.1; a
    few ulps are allowed for a libm that rounds eps^(1/3) differently.
    """
    guess = ORACLE_GUESSES[recorded_against_fminunc['guess']]
    assert np.array_equal(recorded_against_fminunc['calls'][0]['x0'], np.concatenate([guess, 0.1 * np.ones(5)]))

    pairs = first_gradient_points(recorded_against_fminunc)
    expected = FMINUNC_GRADIENT_POINTS[recorded_against_fminunc['guess']]
    for k, matlab_points in enumerate(expected):
        assert [coordinate for coordinate, _ in pairs[k]] == pytest.approx(list(matlab_points), rel=1e-14, abs=0)


def test_the_first_gradient_is_the_one_fminunc_computes(recorded_against_fminunc: dict) -> None:
    """The central difference of the objective values at those points is MATLAB's gradient at the guess."""
    pairs = first_gradient_points(recorded_against_fminunc)
    expected = FMINUNC_GRADIENT[recorded_against_fminunc['guess']]
    assert all(len(pairs[k]) == 2 for k in range(expected.size))
    gradient = np.array(
        [(pairs[k][1][1] - pairs[k][0][1]) / (pairs[k][1][0] - pairs[k][0][0]) for k in range(expected.size)]
    )
    assert gradient == pytest.approx(expected, rel=1e-7)


def test_the_optimality_tolerance_is_fminuncs_at_either_guess(recorded_against_fminunc: dict) -> None:
    """gtol is TolFun times 1 + the infinity norm of the gradient MATLAB's fminunc took at the guess."""
    options = recorded_against_fminunc['calls'][0]['kwargs']['options']
    matlab_gradient_norm = np.linalg.norm(FMINUNC_GRADIENT[recorded_against_fminunc['guess']], np.inf)
    assert options.get('norm') == np.inf
    assert options.get('gtol') == pytest.approx(TOL_FUN * (1 + matlab_gradient_norm), rel=1e-9)


def test_the_fit_ends_on_the_optimality_test_as_fminunc_does(recorded_against_fminunc: dict) -> None:
    """fminunc ended both oracle fits with exit flag 1; ilpcs must end them on gtol too, not on its step test."""
    result = recorded_against_fminunc['result']
    matlab_gradient_norm = np.linalg.norm(FMINUNC_GRADIENT[recorded_against_fminunc['guess']], np.inf)
    assert result.status == 0
    assert np.linalg.norm(result.jac, np.inf) <= TOL_FUN * (1 + matlab_gradient_norm)
