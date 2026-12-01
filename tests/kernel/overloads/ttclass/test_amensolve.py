"""Tests for kernel/overloads/ttclass/amensolve.py's two interface reductions.

`reduce_matrix` and `reduce_vector` in the `.m` each end

    if (nargout>1)
        nrm = norm(interface,'fro');
        interface = interface/nrm;
    end

and the Python helpers carry both gates behind `compute_nrm`, returning
`tuple[np.ndarray, float | None]`.

The declined slot returns **None**, not `1.0`.
`test_declined_norm_is_none_not_one` pins that: a caller
handed `1.0` can divide by a number the `.m` never computed and get an answer
that is wrong by a factor nothing in the program records, which is the silent
failure the project forbids.

The contraction each helper performs is checked against an independent
`np.einsum` written from the `.m`'s own one-line description of it, so the
reshape-and-transpose chain is verified rather than merely re-run.

The grumbler's two checks on `tol` and `opts.sv_floor` refuse input that a
grumble without them accepts. Those are pinned below, including the
ordering that puts them ahead of the `ttclass` check and the wiring that carries
`opts['sv_floor']` from the caller into them.

The `bicgstab` fallback's return rule is pinned against MATLAB's own iterates: a
local solve that does not converge returns the iterate of smallest residual.

Coverage: SCOPE31-PARTIAL -- the two interface reductions, the grumbler's
two tolerance checks and the `bicgstab` fallback's return rule. The solver's
sweep, its direct local solves, its SVD truncation and its enrichment are still
not exercised here, and neither is the rest of `_grumble`. The mirror slot is
deliberately not graded WRITTEN on that basis.
"""

from __future__ import annotations

import inspect
import re

import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator, aslinearoperator, bicgstab

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass import amensolve as amensolve_module
from spintropy.kernel.overloads.ttclass.amensolve import _grumble, _reduce_matrix, _reduce_vector, amensolve

# Deliberately unequal extents in every slot, so a transposed or swapped
# reshape cannot pass by symmetry
RA1, N, M, RA2 = 2, 2, 3, 2
RX1, RX2 = 4, 2
RW1, RW2 = 3, 2


def _blocks() -> tuple[np.ndarray, ...]:
    """Deterministic complex cores and a right interface to fold into them."""
    rng = np.random.default_rng(20260819)

    def draw(shape: tuple[int, ...]) -> np.ndarray:
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    A = draw((RA1, N, M, RA2))
    x = draw((RX1, M, 1, RX2))
    w = draw((RW1, N, 1, RW2))
    interface = draw((RA2, RW2, RX2))
    xv = draw((RX1, N, 1, RX2))
    interface_v = draw((RX2, RW2))
    return A, x, w, interface, xv, interface_v


def test_the_defaults_are_false() -> None:
    """The default follows the callers: 1 of 2 call sites each, 50%.

    Both helpers are module-private and both are called exactly twice, from
    `amensolve` itself: once for the X reduction, which uses the norm, and
    once for the Z reduction, which does not. 50% is below the 66% threshold,
    so the lazy default is the right one and the X site names the flag.
    """
    assert inspect.signature(_reduce_matrix).parameters['compute_nrm'].default is False
    assert inspect.signature(_reduce_vector).parameters['compute_nrm'].default is False


def test_arity_is_fixed_on_both_paths() -> None:
    """Two values on every path, from both helpers."""
    A, x, w, interface, xv, interface_v = _blocks()

    for result in (
        _reduce_matrix(interface, w, A, x),
        _reduce_matrix(interface, w, A, x, compute_nrm=True),
        _reduce_vector(interface_v, w, xv),
        _reduce_vector(interface_v, w, xv, compute_nrm=True),
    ):
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], np.ndarray)


def test_declined_norm_is_none_not_one() -> None:
    """The ungated path returns None, so a caller cannot divide by a stand-in."""
    A, x, w, interface, xv, interface_v = _blocks()

    _, nrm = _reduce_matrix(interface, w, A, x)
    assert nrm is None

    _, nrm = _reduce_vector(interface_v, w, xv)
    assert nrm is None


def test_matrix_reduction_normalises_by_its_own_frobenius_norm() -> None:
    """compute_nrm=True rescales the interface and hands back the divisor."""
    A, x, w, interface, _, _ = _blocks()

    raw, _ = _reduce_matrix(interface, w, A, x)
    scaled, nrm = _reduce_matrix(interface, w, A, x, compute_nrm=True)

    assert raw.shape == (RA1, RW1, RX1)
    assert scaled.shape == raw.shape
    assert nrm == pytest.approx(np.linalg.norm(raw.reshape(RA1, RW1 * RX1), 'fro'))
    assert np.allclose(scaled * nrm, raw)


def test_vector_reduction_normalises_by_its_own_frobenius_norm() -> None:
    """The same contract, for the right-hand-side reduction."""
    _, _, w, _, xv, interface_v = _blocks()

    raw, _ = _reduce_vector(interface_v, w, xv)
    scaled, nrm = _reduce_vector(interface_v, w, xv, compute_nrm=True)

    assert raw.shape == (RX1, RW1)
    assert nrm == pytest.approx(np.linalg.norm(raw, 'fro'))
    assert np.allclose(scaled * nrm, raw)


def test_matrix_reduction_is_the_contraction_the_m_file_describes() -> None:
    """`reduce_matrix` accumulates W{k:d}' * A{k:d} * X{k:d}, as its comment says."""
    A, x, w, interface, _, _ = _blocks()

    raw, _ = _reduce_matrix(interface, w, A, x)
    expected = np.einsum('bnc,anmd,pmq,dcq->abp', w[:, :, 0, :].conj(), A, x[:, :, 0, :], interface)
    assert np.allclose(raw, expected)


def test_vector_reduction_is_the_contraction_the_m_file_describes() -> None:
    """`reduce_vector` accumulates W{k:d}' * X{k:d}, as its comment says."""
    _, _, w, _, xv, interface_v = _blocks()

    raw, _ = _reduce_vector(interface_v, w, xv)
    expected = np.einsum('bnc,pnq,qc->pb', w[:, :, 0, :].conj(), xv[:, :, 0, :], interface_v)
    assert np.allclose(raw, expected)


# The grumbler checks tol and opts.sv_floor before it checks anything else, so
# these reach the new code with placeholders in the ttclass slots


@pytest.mark.parametrize(
    'bad_tol',
    [-1.0, -1e-30, np.nan, np.inf, -np.inf, 1j, True, np.array([1e-6, 1e-6]), '1e-6', None],
)
def test_grumble_rejects_a_bad_tolerance(bad_tol: object) -> None:
    """tol must be a non-negative, real, finite scalar."""
    with pytest.raises(ValueError, match='tol must be a non-negative real scalar'):
        _grumble(None, None, None, bad_tol, 1e-10)


@pytest.mark.parametrize(
    'bad_floor',
    [-1.0, np.nan, np.inf, 1j, True, np.array([1e-10, 1e-10]), '1e-10', None],
)
def test_grumble_rejects_a_bad_sv_floor(bad_floor: object) -> None:
    """The same contract for opts.sv_floor."""
    with pytest.raises(ValueError, match=r'opts\.sv_floor must be a non-negative real scalar'):
        _grumble(None, None, None, 1e-6, bad_floor)


@pytest.mark.parametrize('good', [0, 0.0, 1e-10, 1, np.float64(1e-6), np.int64(2)])
def test_grumble_accepts_non_negative_real_scalars_and_moves_on(good: object) -> None:
    """Zero is allowed on both, and a valid pair falls through to the ttclass check."""
    with pytest.raises(ValueError, match='should be ttclass'):
        _grumble(None, None, None, good, good)


def test_the_sv_floor_option_reaches_the_grumbler() -> None:
    """opts['sv_floor'] is wired from the caller through to the validation."""
    with pytest.raises(ValueError, match=r'opts\.sv_floor must be a non-negative real scalar'):
        amensolve(None, None, 1e-6, {'sv_floor': -1.0}, x0=object())


# The local solve that did not converge. MATLAB's bicgstab returned these on R2025b, for the system below,
# with tol=1e-14 and a zero starting point: the true residual of what came back, and its first entries
# fmt: off
MATLAB_BICGSTAB = [
    (8,  1,  9.4141659871154513,  [1.8314980690814082, 1.0664924253796826, 1.5297595599975335], 1e-9),
    (8,  2,  9.4141659871154513,  [1.8314980690814082, 1.0664924253796826, 1.5297595599975335], 1e-9),
    (8,  4,  9.4141659871154513,  [1.8314980690814082, 1.0664924253796826, 1.5297595599975335], 1e-9),
    (8,  6,  6.2644216034262517,  [-3.1019744308719894, -4.4886183797406449, 1.9279808071337015], 1e-9),
    (16, 6,  19.084461425420141,  [2.6060174404745098, 1.0701361560677978, 1.529754808406085], 1e-9),
    (16, 10, 17.735356041533048,  [5.1378453815432685, -14.548106058715014, 7.341790095514023], 1e-3),
]
# fmt: on


def _nonnormal_system(n: int) -> tuple[LinearOperator, np.ndarray, np.ndarray]:
    """A small system whose BiCGSTAB residual rises and falls: the same formula as the MATLAB run."""

    matrix = np.diag(np.linspace(0.2, 1.5, n)) + np.diag(1.5 * np.ones(n - 1), 1) + np.diag(-0.7 * np.ones(n - 2), -2)
    matrix[0, n - 1] = 2.0
    return aslinearoperator(matrix), np.arange(1.0, n + 1.0), matrix


@pytest.mark.parametrize(('n', 'maxiter', 'residual', 'head', 'tolerance'), MATLAB_BICGSTAB)
def test_a_local_solve_that_does_not_converge_returns_matlabs_iterate(n, maxiter, residual, head, tolerance) -> None:
    """The first iterate of smallest residual, which is mostly not the last one.

    Round-off grows along this iteration, by about 1e-11 at the fourth step and 4e-6 at the eighth on the larger
    system, so a late iterate is the same one only to the tolerance in the table.
    """
    operator, rhs, matrix = _nonnormal_system(n)

    x, info = amensolve_module._local_bicgstab(operator, rhs, np.zeros(n), 1e-14, maxiter)

    assert info != 0
    assert np.linalg.norm(rhs - matrix @ x, 2) == pytest.approx(residual, rel=tolerance)
    np.testing.assert_allclose(x[:3], head, rtol=tolerance)


def test_the_last_iterate_is_the_worse_one_in_that_fixture() -> None:
    """Mutation guard for the test above: where the last iterate is the best, the test would prove nothing."""
    operator, rhs, matrix = _nonnormal_system(8)

    last, info = bicgstab(operator, rhs, x0=np.zeros(8), rtol=1e-14, maxiter=4)

    assert info != 0
    assert np.linalg.norm(rhs - matrix @ last, 2) > 100.0


def test_a_local_solve_that_converges_returns_the_solver_answer() -> None:
    """Convergence is untouched: the answer is scipy's, and it solves the system."""
    operator, rhs, matrix = _nonnormal_system(8)

    x, info = amensolve_module._local_bicgstab(operator, rhs, np.zeros(8), 1e-10, 200)

    expected, _ = bicgstab(operator, rhs, x0=np.zeros(8), rtol=1e-10, maxiter=200)
    assert info == 0
    np.testing.assert_array_equal(x, expected)
    assert np.linalg.norm(rhs - matrix @ x, 2) <= 1e-10 * np.linalg.norm(rhs, 2)


def test_a_starting_point_no_iterate_beats_comes_back() -> None:
    """The starting point is a candidate too, so a run that only makes things worse changes nothing."""
    operator, rhs, matrix = _nonnormal_system(8)
    start, _ = bicgstab(operator, rhs, x0=np.zeros(8), rtol=1e-14, maxiter=1)
    worse, _ = bicgstab(operator, rhs, x0=start, rtol=1e-14, maxiter=1)
    assert np.linalg.norm(rhs - matrix @ worse, 2) > np.linalg.norm(rhs - matrix @ start, 2)

    x, info = amensolve_module._local_bicgstab(operator, rhs, start, 1e-14, 1)

    assert info != 0
    np.testing.assert_array_equal(x, start)


@pytest.mark.parametrize('maxiter', [1, 2, 3, 4])
def test_matlab_counts_the_starting_point_as_a_candidate(maxiter) -> None:
    """R2025b returned the starting point itself, `isequal(x,x0)` true and iter=0, at residual 9.4141659871154513."""
    operator, rhs, matrix = _nonnormal_system(8)
    start, _ = bicgstab(operator, rhs, x0=np.zeros(8), rtol=1e-14, maxiter=1)

    x, info = amensolve_module._local_bicgstab(operator, rhs, start, 1e-14, maxiter)

    assert info != 0
    np.testing.assert_array_equal(x, start)
    assert np.linalg.norm(rhs - matrix @ x, 2) == pytest.approx(9.4141659871154513, rel=1e-12)


@pytest.mark.parametrize(('maxiter', 'residual'), [(1, 1.4263227255734082e-06), (2, 1.2328629496951782e-06)])
def test_a_start_near_the_solution_is_improved_on(maxiter, residual) -> None:
    """R2025b, start at the solution plus 1e-6 in every entry, residual 5.78e-6: the last iterate wins here."""
    operator, rhs, matrix = _nonnormal_system(8)
    near = np.linalg.solve(matrix, rhs) + 1e-6

    x, info = amensolve_module._local_bicgstab(operator, rhs, near, 1e-30, maxiter)

    assert info != 0
    assert not np.array_equal(x, near)
    assert np.linalg.norm(rhs - matrix @ x, 2) == pytest.approx(residual, rel=1e-6)


def test_a_block_at_max_full_size_goes_through_the_local_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    """The sweep reaches the helper: a smallest system, with the direct solve ruled out by max_full_size."""
    real_solver = amensolve_module._local_bicgstab
    calls = []

    def recording_solver(*arguments):
        calls.append(arguments)
        return real_solver(*arguments)

    monkeypatch.setattr(amensolve_module, '_local_bicgstab', recording_solver)
    lhs = TtClass([2.0], [[np.array([[1.0]])]], [0.0])
    rhs = TtClass([6.0], [[np.array([[1.0]])]], [0.0])
    init = TtClass([1.0], [[np.array([[1.0]])]], [0.0])
    opts = {'nswp': 2, 'verb': 0, 'enrichment_rank': 0, 'max_full_size': 1, 'local_iters': 5}

    solution = amensolve(lhs, rhs, 1e-12, opts, init)

    assert len(calls) > 0
    np.testing.assert_allclose(solution.full(), [[3.0]], rtol=1e-10)


def _one_core_system():
    """Return the 1x1 system 2 x = 6, with the initial guess 1."""
    lhs = TtClass([2.0], [[np.array([[1.0]])]], [0.0])
    rhs = TtClass([6.0], [[np.array([[1.0]])]], [0.0])
    init = TtClass([1.0], [[np.array([[1.0]])]], [0.0])
    return lhs, rhs, init


def test_the_verbose_bicgstab_line_reports_iterations_and_residual(capsys: pytest.CaptureFixture) -> None:
    """The verb>1 line names the iteration count and residual, and counts cores from 1."""
    lhs, rhs, init = _one_core_system()
    opts = {'nswp': 1, 'verb': 2, 'enrichment_rank': 0, 'max_full_size': 1, 'local_iters': 5}
    amensolve(lhs, rhs, 1e-12, opts, init)
    printed = capsys.readouterr().out
    assert re.search(r'amen_solve: iter=\d+, i=1\. Bicgstab: \d+ iters, residual \d\.\d{3}e[+-]\d{2}\. ', printed)
    assert 'info=' not in printed


def test_the_verbose_backslash_line_counts_cores_from_one(capsys: pytest.CaptureFixture) -> None:
    """The direct-solve line prints i=1 for the only core, as MATLAB's loop does."""
    lhs, rhs, init = _one_core_system()
    opts = {'nswp': 1, 'verb': 2, 'enrichment_rank': 0, 'max_full_size': 100}
    amensolve(lhs, rhs, 1e-12, opts, init)
    assert 'i=1. Backslash. ' in capsys.readouterr().out


def test_two_cores_print_their_matlab_numbers_and_a_real_iteration_count(capsys: pytest.CaptureFixture) -> None:
    """Core numbers run over 1 and 2, never 0, and a system with four distinct eigenvalues takes iterations to solve."""
    lhs = TtClass([1.0], [[np.diag([1.0, 3.0])], [np.diag([1.0, 7.0])]], [0.0])
    rhs = TtClass([1.0], [[np.array([[1.0], [2.0]])], [np.array([[1.0], [-3.0]])]], [0.0])
    init = TtClass([1.0], [[np.array([[1.0], [1.0]])], [np.array([[1.0], [1.0]])]], [0.0])
    opts = {'nswp': 2, 'verb': 2, 'enrichment_rank': 2, 'max_full_size': 1, 'local_iters': 50}
    amensolve(lhs, rhs, 1e-10, opts, init)
    reports = re.findall(r'i=(\d+)\. Bicgstab: (\d+) iters, residual (\S+)\. ', capsys.readouterr().out)
    assert {core for core, _, _ in reports} == {'1', '2'}
    assert max(int(iterations) for _, iterations, _ in reports) >= 1
    assert all(float(residual) < 1.0 for _, _, residual in reports)


def test_no_initial_guess_on_a_one_core_system_returns_the_solution() -> None:
    """`amensolve(lhs,rhs,1e-6)` with no `x0` on the one-core system 2 x = 6 returns 3, as R2025b does."""
    lhs, rhs, _ = _one_core_system()
    solution = amensolve(lhs, rhs, 1e-6)
    np.testing.assert_allclose(solution.full(), [[3.0]], rtol=1e-5)


def test_no_initial_guess_takes_two_sweeps_and_solves_by_hand_whatever_the_guess(
    capsys: pytest.CaptureFixture,
) -> None:
    """4 x = 2 is x = 1/2 by hand: two sweep lines, the last at zero error, whichever guess `rand` draws."""
    lhs = TtClass([4.0], [[np.array([[1.0]])]], [0.0])
    rhs = TtClass([2.0], [[np.array([[1.0]])]], [0.0])
    random_state = np.random.get_state()
    try:
        # Each seed draws a different default guess, and the second sweep corrects it exactly
        for seed in (0, 1, 2):
            np.random.seed(seed)
            solution = amensolve(lhs, rhs, 1e-6)
            sweeps = re.findall(r'amen_solve: iter=(\d+), err=(\S+),', capsys.readouterr().out)
            assert [iteration for iteration, _ in sweeps] == ['1', '2']
            assert float(sweeps[0][1]) > 1e-6
            assert float(sweeps[1][1]) == 0.0
            np.testing.assert_allclose(solution.full(), [[0.5]], rtol=1e-14)
    finally:
        np.random.set_state(random_state)
