"""Tests for kernel/overloads/ttclass/amensum.py.

In the CP-to-TT sweep the freshly solved core `ynew` is written back inside the
update block's `if k<d`, and its `else` stores the core solved at the last
position of every half-sweep:

    else
        % Save the untruncated last core
        y.cores{k,1}=reshape(ynew,[ry(k),sz(k,1),sz(k,2),ry(k+1)]);

Without it, nothing else ever revisits that core of a single-core train, so
amensum would return the random initial guess scaled by `nrm` instead of the
sum. For a multi-core train the loss is masked -- the next half-sweep solves the
same core again from the other end -- but it costs a sweep, and a run capped at
one sweep would return a wrong last core.

`amensum` draws its initial guess and enrichment from the global numpy RNG
through `rand()`. These tests never seed it: each case is one whose answer does
not depend on the guess, and was run over 200 random guesses before being
written down. Test data come from a local `default_rng`. MATLAB R2026a was run
on the single-core and rank-one cases with the same literals, and on the
three-term sum's exact data, exported from `_three_term_sum()` with `%.17g`.
It meets the same bounds and takes the same numbers of sweeps. Its initial
guesses are its own random draws, so no answer that depends on the guess is
compared element by element.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.amensum import amensum

# The probe of Spinach commit 3c52c6a9: one 2x2 core, coefficients 3 and 5
PROBE_CORES = [np.array([[1.0, 0.0], [0.0, 2.0]]), np.array([[0.0, 1.0], [1.0, 0.0]])]
PROBE_SUM = np.array([[3.0, 5.0], [5.0, 6.0]])


def _probe_train() -> TtClass:
    """One core, two buffered terms."""
    return TtClass([3.0, 5.0], [PROBE_CORES], [0.0, 0.0])


def _count_sweeps(output: str) -> int:
    """Lines of verbose output that report a sweep."""
    return sum('iter=' in line for line in output.splitlines())


def _relative_error(y: TtClass, reference: np.ndarray) -> float:
    """Relative Frobenius distance of the compressed train from the dense sum."""
    return float(np.linalg.norm(y.full() - reference) / np.linalg.norm(reference))


def _unfold(F: np.ndarray) -> np.ndarray:
    """A 6x6 operator on 2x2 (x) 3x3 as 4x9, rows (i0 j0) and columns (i1 j1): kron(A, B) is vec(A) vec(B)^T."""
    return F.reshape(2, 3, 2, 3).transpose(0, 2, 1, 3).reshape(4, 9)


def _three_term_sum() -> tuple[TtClass, np.ndarray]:
    """sum_n c_n kron(A_n, B_n) with 2x2 then 3x3 cores, so the sizes are not a palindrome."""
    rng = np.random.default_rng(20260921)

    def draw(shape: tuple[int, ...]) -> np.ndarray:
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    coeff = draw((3,))
    As = [draw((2, 2)) for _ in range(3)]
    Bs = [draw((3, 3)) for _ in range(3)]
    reference = sum(coeff[n] * np.kron(As[n], Bs[n]) for n in range(3))
    return TtClass(coeff, [As, Bs], np.zeros(3)), reference


@pytest.mark.parametrize('enrichment_rank', [0, 4])
def test_a_single_core_train_returns_the_sum(enrichment_rank):
    """Spinach's probe: the sum is [3 5;5 6].

    This is the reachability demonstration for the `else` branch: with d=1 the
    `else` is the only place the solved core is ever stored. Catches: no
    `else`, which returns noise, and a store placed only in the `k == d-1`
    enrichment branch (which passes for 4 and fails for 0).
    """
    y = amensum(_probe_train(), 1e-10, {'enrichment_rank': enrichment_rank})
    np.testing.assert_allclose(y.full(), PROBE_SUM, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('enrichment_rank', [0, 4])
def test_a_single_core_sum_stops_after_two_sweeps(enrichment_rank, capsys):
    """Sweep 1 moves from the random guess; sweep 2 re-solves the same core exactly, so the step is 0.

    MATLAB R2026a prints two `iter=` lines on this train. Catches: no `else`
    (100 sweeps, the cap), and storing `ynew * nrm[k]`, which never converges.
    """
    amensum(_probe_train(), 1e-10, {'enrichment_rank': enrichment_rank, 'verb': 1})
    assert _count_sweeps(capsys.readouterr().out) == 2


def test_a_single_core_non_square_sum():
    """A 2x3 core with a negative coefficient; the stored core must keep its row and column sizes apart.

    Catches: the two `sz_curr` columns swapped in the `else` line (a 3x2 store),
    and a ravel-and-refold in mismatched orders (scrambled values).
    """
    M1 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    M2 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, -1.0]])
    y = amensum(TtClass([3.0, -5.0], [[M1, M2]], [0.0, 0.0]), 1e-10, {'enrichment_rank': 0})
    np.testing.assert_allclose(y.full(), 3 * M1 - 5 * M2, rtol=1e-12, atol=1e-12)


def test_a_rank_one_two_core_train_is_exact_after_one_sweep():
    """With one sweep, the last core of c*kron(A,B) is whatever that sweep stored.

    The first core is solved and orthogonalised to A's direction, and the last
    core is then solved exactly against it, so the result is c*kron(A,B) for
    any initial guess -- three guesses are drawn here. Without the store, the
    last core is the random guess pushed through V. Catches: no `else`
    (measured up to 1.28 relative error), and an `else` taken only when `d == 1`.
    """
    A = np.array([[1.0, 2j], [-1.0, 3.0]])
    B = np.array([[2.0, 0.0, 1.0], [1j, 1.0, 0.0], [0.0, -1.0, 4.0]])
    c = 1.5 - 0.5j
    x = TtClass([c], [[A], [B]], [0.0])
    for _ in range(3):
        y = amensum(x, 1e-12, {'max_swp': 1, 'enrichment_rank': 0})
        assert _relative_error(y, c * np.kron(A, B)) <= 1e-13


@pytest.mark.parametrize(
    'opts',
    [{'init_guess_rank': 3, 'enrichment_rank': 0}, {'enrichment_rank': 4}],
    ids=['rank-3-guess', 'enriched'],
)
def test_a_three_term_two_core_sum_converges_in_two_sweeps(opts, capsys):
    """A generic three-term sum of 2x2 (x) 3x3 terms, with enough rank to hold it.

    `init_guess_rank` 2 with no enrichment cannot: the rank only shrinks, and
    the sum has Schmidt rank 3. Both runs here meet the header's
    `|x-y| < tol*|x|`, and both take two sweeps, as MATLAB R2026a does on the
    same data. Catches: no `else` (three sweeps -- the sum still
    converges, one sweep later), `sz` for `sz_curr` in the `else` line (the
    flipped second sweep reshapes a 2x2 core into 3x3 and raises), and a store
    into `y.cores[0]` instead of `y.cores[k]`.
    """
    x, reference = _three_term_sum()
    tol = 1e-12
    y = amensum(x, tol, dict(opts, verb=1))
    assert _count_sweeps(capsys.readouterr().out) == 2
    assert _relative_error(y, reference) <= tol


def test_a_flipped_half_sweep_stores_its_last_core():
    """With `max_swp` 2 the last core solved is the ORIGINAL first core, at the end of the flipped half-sweep.

    A rank-2 guess cannot hold the rank-3 sum, so sweep 2 has not converged,
    and a core it solves but does not store differs from the solve. Stored, the
    first core is the least-squares fit of the sum with the second core held
    fixed, so the unfolded result is `X_u pinv(C1) C1`. `C1` is the returned
    second core, unfolded (r, 9). The same residual measured as
    `X_u pinv(Y_u) Y_u` gives the same numbers, but it relies on numpy's
    default `pinv` cutoff to drop the roundoff tail of a rank-2 `Y_u`. `C1` has
    condition number 1, so this form has no rank to decide.

    amensum is within 1.7e-15 over 200 random guesses, and MATLAB R2026a is
    within 1.2e-15 on the same data. Catches: a store made only on unflipped
    half-sweeps (`elif not flipped`), and no `else` at all. Both are at least
    0.072 away. Every other multi-core case here either stops after the
    unflipped sweep 1 or has converged exactly by sweep 2, so none of them can
    see the flipped half.
    """
    x, reference = _three_term_sum()
    y = amensum(x, 1e-12, {'init_guess_rank': 2, 'enrichment_rank': 0, 'max_swp': 2})
    C1 = y.cores[1][0]
    C1 = C1.reshape(C1.shape[0], -1)
    Y = _unfold(y.full())
    fitted = _unfold(reference) @ np.linalg.pinv(C1) @ C1
    assert np.linalg.norm(Y - fitted) / np.linalg.norm(Y) <= 1e-12
