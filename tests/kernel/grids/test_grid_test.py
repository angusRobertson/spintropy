"""Serial-vs-parallel equivalence for the grid_test grid-point loop.

Target: src/spintropy/kernel/grids/grid_test.py

The `.m`'s grid-point loop is a bare `parfor n=1:numel(alphas)` nested inside
its serial rank loop. Its body accumulates a reduction variable,
`D=D+weights(n)*wigner(ranks(k),alphas(n),betas(n),gammas(n))`, into the
`D=zeros(2*ranks(k)+1,'like',1i)` preallocated for each rank. `grid_test` runs
it through the house `parfor()` motif with one module-level body,
`_grid_test_algorithm`, and that body is what most of these tests exercise
directly.

The claims pinned here:

- **The two paths give bit-identical answers.** The same body object runs
  serially and on the pool, so anything else would mean the motif has leaked
  state. Asserted with `np.array_equal`, not `allclose`: `parfor()` folds
  client-side in item order on both paths, so exact equality is the honest bar.
- **The fold equals the hand-rolled serial sum, in item order.** The
  `test_the_fold_follows_item_order` case first proves its own operands
  discriminate -- forward and reverse folds of the very same per-item values
  differ in the last bits -- and only then asserts that both paths match the
  forward fold. Without that first assertion the order claim would be vacuous.
- **The `initial` matrix is not mutated.** `grid_test()` hands the `D`
  preallocation it rebuilds on every rank straight in as `initial`; a fold that
  wrote through it would corrupt the rank that follows.
- **The body writes through to nothing.** `rank`, `alphas`, `betas`, `gammas`
  and `weights` all ride the broadcast tuple. The serial path hands the body the
  live objects, so a write-through would be invisible on the parallel path and
  destructive on the serial one -- the exact class of bug the motif abolishes.
- **The parallel path really forks, and really runs this module's code.** A
  stand-in for `wigner` -- a module attribute the body calls -- reports the
  process id, so a silent serial fallback cannot pass as a green tick, and the
  fact that the stand-in reaches the workers exercises fork inheritance rather
  than assuming it.
- **`grid_test()` itself, not just its body, is path-independent.** Two runs of
  the whole function over a real spherical harmonic grid, one with
  `SPINTROPY_SERIAL=1` and one on the pool, are compared element by element.
  This is the only test here that runs the real `wigner()`.
- **The `Y_lm` and `Y_l0` branches read row `rank`, zero-based.**
  The `.m`'s two branches index `D(ranks(k)+1,...)` one-based, and dropping
  or keeping that `+1` in Python is a silent one-row error. Pinned with a
  stand-in `wigner` that makes every row of `D` distinguishable.

Every claim above that needs the parallel path to have been taken carries
`needs_a_pool` from `tests/conftest.py`: where `parfor()` cannot fork it runs
the serial path silently, and an unguarded two-path comparison would then run
the serial path twice and pass green. The cases left unguarded are the ones
whose answer is the same either way -- the empty grid (`n_workers` is 0), the
`serial=True` cases, and the row-index claims of `TestTheRowIndexIsZeroBased`.

The expensive inner call, `wigner()`, is monkeypatched on the module with a
deterministic angle-dependent stand-in everywhere except the two cases that say
otherwise in their names; the fold arithmetic and the `parfor()` plumbing are
real throughout.

Coverage: the `parfor` loop, plus the row index of the two `Y_*` branches,
plus the plot's axis labels: the `.m`'s text, drawn by `kxlabel` and `kylabel`,
which set the text sizes of the axes. `grid_test()`'s physics, its `_grumble`
and the rest of its plotting are unverified here; the corpus examples
`fundamentals/quadratures/grid_quality.py` and
`fundamentals/quadratures/grid_leb_vs_etc.py` are the only callers, and both
take the profile back, so neither draws this plot.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

# The parallel path needs a real pool. Under `taskset -c 0`, with
# SPINTROPY_SERIAL exported, or where fork is unsafe, it cannot run, and a
# serial fallback would make these tests pass without exercising anything.
# The guard lives in tests/conftest.py so there is one definition in the tree.
from conftest import needs_a_pool, worker_cannot_see_a_patch  # noqa: E402
from spintropy import kxlabel, kylabel, parfor, poolsize  # noqa: E402
from spintropy.kernel.grids import grid_test as grid_test_module  # noqa: E402
from spintropy.kernel.grids.grid_test import _grid_test_algorithm, grid_test  # noqa: E402

# Smallest operand set that still exercises the loop: nine grid points at
# spherical rank three, so D is 7x7 and every row index is distinguishable
NGRID = 9
RANK = 3
DIM = 2 * RANK + 1

# Weights spanning sixteen decades, so that folding them in a different order
# lands on a different double. Used only by the summation-order test, which
# asserts the discrimination before relying on it.
ORDER_SENSITIVE_WEIGHTS = np.array([1e16, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])


def _grid(npoints: int = NGRID) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A deterministic stand-in for a loaded spherical grid file."""
    alphas = np.linspace(0.0, 2.0 * np.pi, npoints, endpoint=False)
    betas = np.linspace(0.1, np.pi - 0.1, npoints)
    gammas = np.linspace(0.0, np.pi, npoints, endpoint=False)
    weights = np.linspace(0.05, 0.35, npoints)
    return alphas, betas, gammas, weights


def _operands(npoints: int = NGRID, weights: np.ndarray | None = None, rank: int = RANK) -> tuple:
    """The broadcast tuple, in the order grid_test() passes it."""
    alphas, betas, gammas, default_weights = _grid(npoints)
    if weights is None:
        weights = default_weights
    return (rank, alphas, betas, gammas, weights)


def _initial(rank: int = RANK) -> np.ndarray:
    """The .m preallocation for each rank: zeros(2*rank+1,'like',1i)."""
    dim = 2 * rank + 1
    return np.zeros((dim, dim), dtype=complex)


def _fake_wigner(l, alp, bet, gam):  # noqa: E741 - matches the wigner() signature
    """Physics-light stand-in for wigner(): a dense, angle-dependent D matrix.

    Module-level, and installed on `grid_test` before the fork, so the workers
    inherit the patched module dictionary along with the address space. Every
    row differs from every other, which is what the row-index tests need, and
    the whole matrix moves when any of the three Euler angles moves.
    """
    dim = int(2 * l + 1)
    index = np.arange(dim, dtype=float)
    rows = 1.0 + index[:, None]
    return rows * np.exp(1j * (alp * index[:, None] - bet * index[None, :] + gam)) + np.diag(index + np.cos(bet))


def _pid_reporting_wigner(l, alp, bet, gam):  # noqa: E741 - matches the wigner() signature
    """Stand-in for grid_test.wigner that reports which process ran the body."""
    dim = int(2 * l + 1)
    return np.full((dim, dim), complex(os.getpid()))


def _serial_fold(broadcast: tuple, npoints: int = NGRID, rank: int = RANK) -> np.ndarray:
    """The serial loop, hand-rolled: D = D + body(n), in item order."""
    total = _initial(rank)
    for n in range(npoints):
        total = total + _grid_test_algorithm(n, *broadcast)
    return total


def _add(a, b):
    """The reduction operator, spelled out, so the tests read like the call site."""
    return a + b


class TestTheTwoPathsAgree:
    """The same body object, folded either way, gives the same answer."""

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_serial_and_parallel_folds_are_identical(self, monkeypatch):
        monkeypatch.setattr(grid_test_module, 'wigner', _fake_wigner)
        broadcast = _operands()
        serial = parfor(_grid_test_algorithm, range(NGRID), broadcast, serial=True, reduction=_add, initial=_initial())
        concurrent = parfor(
            _grid_test_algorithm, range(NGRID), broadcast, serial=False, reduction=_add, initial=_initial()
        )
        assert serial.shape == (DIM, DIM)
        assert serial.dtype == np.dtype(complex)
        assert np.array_equal(serial, concurrent)

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_the_fold_equals_the_hand_rolled_serial_fold(self, monkeypatch):
        monkeypatch.setattr(grid_test_module, 'wigner', _fake_wigner)
        broadcast = _operands()
        expected = _serial_fold(broadcast)
        for serial in (True, False):
            result = parfor(
                _grid_test_algorithm, range(NGRID), broadcast, serial=serial, reduction=_add, initial=_initial()
            )
            assert np.array_equal(result, expected)

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_the_fold_follows_item_order(self, monkeypatch):
        """Item order fixes the summation, and these operands can tell the difference."""
        monkeypatch.setattr(grid_test_module, 'wigner', _fake_wigner)
        broadcast = _operands(weights=ORDER_SENSITIVE_WEIGHTS)
        per_item = [_grid_test_algorithm(n, *broadcast) for n in range(NGRID)]

        forward = _initial()
        for value in per_item:
            forward = forward + value
        backward = _initial()
        for value in reversed(per_item):
            backward = backward + value

        # Without this, the order claim below would be vacuous
        assert not np.array_equal(forward, backward)

        for serial in (True, False):
            result = parfor(
                _grid_test_algorithm, range(NGRID), broadcast, serial=serial, reduction=_add, initial=_initial()
            )
            assert np.array_equal(result, forward)

    def test_every_grid_point_gives_a_different_answer(self, monkeypatch):
        """Guard the equivalence tests above: identical terms would pass them trivially."""
        monkeypatch.setattr(grid_test_module, 'wigner', _fake_wigner)
        broadcast = _operands()
        terms = parfor(_grid_test_algorithm, range(NGRID), broadcast, serial=True)
        assert len(terms) == NGRID
        for n in range(1, NGRID):
            assert not np.array_equal(terms[0], terms[n])

    def test_an_empty_grid_returns_the_preallocation(self, monkeypatch):
        """numel(alphas)==0: MATLAB leaves D at zeros, and so must this."""
        monkeypatch.setattr(grid_test_module, 'wigner', _fake_wigner)
        broadcast = _operands(npoints=0)
        for serial in (True, False):
            result = parfor(
                _grid_test_algorithm, range(0), broadcast, serial=serial, reduction=_add, initial=_initial()
            )
            assert np.array_equal(result, np.zeros((DIM, DIM), dtype=complex))

    @worker_cannot_see_a_patch
    @needs_a_pool
    @pytest.mark.parametrize('rank', [0, 1, 2, 3])
    def test_the_low_ranks_agree_too(self, monkeypatch, rank):
        """Ranks 0, 1 and 2 are the cheap closed-form branches of the real wigner()."""
        monkeypatch.setattr(grid_test_module, 'wigner', _fake_wigner)
        broadcast = _operands(rank=rank)
        serial = parfor(
            _grid_test_algorithm, range(NGRID), broadcast, serial=True, reduction=_add, initial=_initial(rank)
        )
        concurrent = parfor(
            _grid_test_algorithm, range(NGRID), broadcast, serial=False, reduction=_add, initial=_initial(rank)
        )
        assert serial.shape == (2 * rank + 1, 2 * rank + 1)
        assert np.array_equal(serial, concurrent)


class TestTheInitialIsNotMutated:
    """grid_test() hands the D it preallocates for this rank straight to `initial`."""

    @needs_a_pool
    @pytest.mark.parametrize('serial', [True, False])
    def test_the_initial_matrix_survives_the_fold(self, monkeypatch, serial):
        monkeypatch.setattr(grid_test_module, 'wigner', _fake_wigner)
        broadcast = _operands()
        D = _initial()
        result = parfor(_grid_test_algorithm, range(NGRID), broadcast, serial=serial, reduction=_add, initial=D)
        assert np.array_equal(D, np.zeros((DIM, DIM), dtype=complex))
        assert result is not D


class TestTheParallelPathReallyForks:
    """A serial fallback must not be able to pass as a green tick."""

    @needs_a_pool
    def test_the_body_runs_in_other_processes(self, monkeypatch):
        monkeypatch.setattr(grid_test_module, 'wigner', _pid_reporting_wigner)
        broadcast = _operands(weights=np.ones(NGRID))
        terms = parfor(_grid_test_algorithm, range(NGRID), broadcast, serial=False)
        pids = {int(round(element.real)) for term in terms for element in term.ravel()}
        assert os.getpid() not in pids
        assert 0 < len(pids) <= min(poolsize(), NGRID)

    def test_gate_false_runs_the_body_here(self, monkeypatch):
        monkeypatch.setattr(grid_test_module, 'wigner', _pid_reporting_wigner)
        broadcast = _operands(weights=np.ones(NGRID))
        terms = parfor(_grid_test_algorithm, range(NGRID), broadcast, serial=True)
        pids = {int(round(element.real)) for term in terms for element in term.ravel()}
        assert pids == {os.getpid()}


class TestTheBodyDoesNotWriteThrough:
    """Broadcast operands survive the call unchanged, on both paths."""

    @needs_a_pool
    @pytest.mark.parametrize('serial', [True, False])
    def test_broadcast_operands_are_unchanged(self, monkeypatch, serial):
        monkeypatch.setattr(grid_test_module, 'wigner', _fake_wigner)
        broadcast = _operands()
        rank, alphas, betas, gammas, weights = broadcast

        # Snapshot everything the body can reach before the call
        before = [alphas.copy(), betas.copy(), gammas.copy(), weights.copy()]

        parfor(_grid_test_algorithm, range(NGRID), broadcast, serial=serial, reduction=_add, initial=_initial())

        # Nothing the caller owns may have moved
        for after, snapshot in zip([alphas, betas, gammas, weights], before):
            assert np.array_equal(after, snapshot)
        assert rank == RANK


class TestGridTestItselfIsPathIndependent:
    """The whole function, real wigner() included, over a real grid."""

    @needs_a_pool
    def test_the_profile_is_identical_on_both_paths(self, monkeypatch):
        alphas, betas, gammas, weights = _spherical_harmonic_grid()
        ranks = np.arange(0, 5)

        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        serial = grid_test(alphas, betas, gammas, weights, ranks, 'Y_lm')
        monkeypatch.delenv('SPINTROPY_SERIAL')
        concurrent = grid_test(alphas, betas, gammas, weights, ranks, 'Y_lm')

        assert serial.shape == (len(ranks),)
        assert np.array_equal(serial, concurrent)

    @needs_a_pool
    @pytest.mark.parametrize('sfun', ['D_lmn', 'Y_lm', 'Y_l0'])
    def test_every_sfun_branch_is_path_independent(self, monkeypatch, sfun):
        alphas, betas, gammas, weights = _spherical_harmonic_grid()
        ranks = np.arange(0, 4)

        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        serial = grid_test(alphas, betas, gammas, weights, ranks, sfun)
        monkeypatch.delenv('SPINTROPY_SERIAL')
        concurrent = grid_test(alphas, betas, gammas, weights, ranks, sfun)

        assert np.array_equal(serial, concurrent)


class TestTheRowIndexIsZeroBased:
    """The .m's Y_lm and Y_l0 branches index D(ranks(k)+1,...), one-based."""

    @worker_cannot_see_a_patch
    def test_y_lm_takes_the_row_numbered_rank(self, monkeypatch):
        """Row `rank` of D, not row `rank+1` and not row 0."""
        monkeypatch.setattr(grid_test_module, 'wigner', _fake_wigner)
        alphas, betas, gammas, weights = _grid()
        ranks = np.array([RANK])

        profile = grid_test(alphas, betas, gammas, weights, ranks, 'Y_lm')

        D = _serial_fold(_operands())
        assert profile[0] == np.linalg.norm(D[RANK, :], 2)

        # The claim is only worth anything if the neighbouring rows differ
        assert not np.isclose(np.linalg.norm(D[RANK, :], 2), np.linalg.norm(D[RANK - 1, :], 2))
        assert not np.isclose(np.linalg.norm(D[RANK, :], 2), np.linalg.norm(D[RANK + 1, :], 2))

    @worker_cannot_see_a_patch
    def test_y_l0_takes_the_element_on_the_diagonal_at_rank(self, monkeypatch):
        """MATLAB norm() of a scalar is its absolute value, hence np.abs here."""
        monkeypatch.setattr(grid_test_module, 'wigner', _fake_wigner)
        alphas, betas, gammas, weights = _grid()
        ranks = np.array([RANK])

        profile = grid_test(alphas, betas, gammas, weights, ranks, 'Y_l0')

        D = _serial_fold(_operands())
        assert profile[0] == np.abs(D[RANK, RANK])
        assert not np.isclose(np.abs(D[RANK, RANK]), np.abs(D[RANK - 1, RANK - 1]))

    @worker_cannot_see_a_patch
    def test_rank_zero_subtracts_the_kronecker_delta(self, monkeypatch):
        """krondelta(0,ranks(k)) is subtracted at all three branches of the .m."""
        monkeypatch.setattr(grid_test_module, 'wigner', _fake_wigner)
        alphas, betas, gammas, weights = _grid()

        profile = grid_test(alphas, betas, gammas, weights, np.array([0]), 'Y_lm')

        D = _serial_fold(_operands(rank=0), rank=0)
        assert profile[0] == np.linalg.norm(D[0, :], 2) - 1.0


def _spherical_harmonic_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A small two-angle grid: a Gauss-Legendre product rule, exact to low rank.

    Not loaded from `kernel/grids/*.mat`, so the test carries no data dependency;
    the point here is that both paths see the same numbers, not that the grid is
    any good.
    """
    n_beta, n_gamma = 6, 12
    nodes, beta_weights = np.polynomial.legendre.leggauss(n_beta)
    betas = np.repeat(np.arccos(nodes), n_gamma)
    gammas = np.tile(np.linspace(0.0, 2.0 * np.pi, n_gamma, endpoint=False), n_beta)
    alphas = np.zeros_like(betas)
    weights = np.repeat(beta_weights, n_gamma) / (2.0 * n_gamma)
    return alphas, betas, gammas, weights


class TestTheResidualIsPrintedAsNum2strPrintsIt:
    """grid_test.m prints num2str(grid_profile(k)), five significant digits for a residual below ten."""

    def test_the_residual_has_five_significant_digits(self, monkeypatch, capsys):
        alphas, betas, gammas, weights = _spherical_harmonic_grid()
        ranks = np.arange(0, 4)

        # The serial path, so the real wigner runs in this process
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        profile = grid_test(alphas, betas, gammas, weights, ranks, 'Y_lm')

        printed = capsys.readouterr().out.strip().splitlines()
        assert len(printed) == len(ranks)
        for rank, line, residual in zip(ranks, printed, profile):
            assert line == f'Spherical rank {rank}, residual Y_lm norm: {residual:.5g}'

        # The claim is worth something only if the full text of some residual is longer
        assert any(len(repr(float(residual))) > len(f'{residual:.5g}') for residual in profile)


# matplotlib's own text sizes, whatever an earlier test left in rcParams
MATPLOTLIB_TEXT_SIZES = {
    'font.size': 10.0,
    'xtick.labelsize': 'medium',
    'ytick.labelsize': 'medium',
    'axes.labelsize': 'medium',
}


def _text_sizes(axes):
    """The sizes, in points, of a drawn axes' x tick labels, its y tick labels and its two axis labels."""

    axes.figure.canvas.draw()
    return (
        {label.get_fontsize() for label in axes.get_xticklabels()},
        {label.get_fontsize() for label in axes.get_yticklabels()},
        axes.xaxis.label.get_fontsize(),
        axes.yaxis.label.get_fontsize(),
    )


def _labelled_reference(by_the_helpers):
    """The text sizes of a fresh axes holding one line, labelled by kxlabel and kylabel or by matplotlib."""

    # One line on a fresh axes
    figure = plt.figure()
    axes = figure.add_subplot()
    axes.plot([0.0, 1.0], [0.0, 1.0])

    # Its labels, through the helpers or through matplotlib's own setters
    if by_the_helpers:
        kxlabel('x', ax=axes)
        kylabel('y', ax=axes)
    else:
        axes.set_xlabel('x')
        axes.set_ylabel('y')

    # The sizes once drawn
    sizes = _text_sizes(axes)
    plt.close(figure)
    return sizes


class TestThePlotIsLabelledByKxlabelAndKylabel:
    """grid_test.m draws its profile when no output is asked for, labelled with kxlabel and kylabel."""

    def test_the_axes_carry_the_m_text_at_the_sizes_the_helpers_set(self, monkeypatch):
        alphas, betas, gammas, weights = _spherical_harmonic_grid()

        # The serial path, so the real wigner runs in this process
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')

        # The two ways of labelling, and the profile's figure, all from matplotlib's own sizes
        try:
            with matplotlib.rc_context(MATPLOTLIB_TEXT_SIZES):
                by_the_helpers = _labelled_reference(True)
                by_matplotlib = _labelled_reference(False)
                before = set(plt.get_fignums())
                grid_test(alphas, betas, gammas, weights, np.arange(0, 4), 'Y_lm', plot=True)
                new_numbers = set(plt.get_fignums()) - before
                assert len(new_numbers) == 1
                axes = plt.figure(new_numbers.pop()).axes[0]
                drawn = _text_sizes(axes)
                labels = (axes.get_xlabel(), axes.get_ylabel())
        finally:
            plt.close('all')

        # The helpers set sizes of their own, so the two ways of labelling can be told apart
        assert by_the_helpers != by_matplotlib

        # The .m's text, drawn as the helpers label an axes
        assert labels == ('spherical rank', 'integration residual')
        assert drawn == by_the_helpers
