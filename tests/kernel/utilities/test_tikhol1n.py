"""Tests for kernel/utilities/tikhol1n.py.

Ground truth is MATLAB R2026a running `kernel/utilities/tikhol1n.m`, with no
Spintropy code involved, captured by probes that call `normest` and
`tikhol1n` and nothing that builds a spin system.

The load-bearing claim is about the `.m`'s Lipschitz constant, which it takes
from `normest(A,1e-3)`, a power iteration that stops short of the largest
singular value when the top two nearly coincide. An exact value, from `svds`
or `norm(A,2)`, gives a different answer. FISTA's fixed point minimises
`||Ax-y||^2 + (thr*L)*||x||_1`, and the bracket midpoints stop depending on `L`
after the first raise of `thr_lower`. From then on the two choices of `L`
minimise different functionals, so x, err and reg differ, by 15% in x(1) on
the diagonal case. Before that, both minimise the same functional, but FISTA's
step `1/L` differs. The iterate paths therefore differ, and when the relative
step falls below 1e-6 each stops at a different point near the common
minimiser.

- `diag([1 .99 .98])`: normest returns 0.990571617288362 after 2 iterations,
  against a true 1. The bisection raises `thr_lower`, and the exact `L` gives
  x(1) = 0.186 against MATLAB's 0.219.
- a complex 4x3 matrix: normest returns 1.12111338 against a true 1.12276893.
  The first run meets the target, so no bracket moves. With the exact `L` both
  stop at iteration 19, and x is 1.3e-7 relative off MATLAB's, so only a
  tight tolerance sees it.
- `eye(3)`: normest is exact, which is why the oracle suite's own call cannot
  tell the two apart. It is kept as the control.

The first bracket update prints `thr_lower = 1/L`. The transcript test
therefore reads L straight off the terminal, as MATLAB printed it.

Two tests pin MATLAB's behaviour on inputs where the two choices of `L` agree,
because normest is exact on both:

- an all-zero `A`. normest returns 0, so `thr = 1/L` is Inf and FISTA iterates
  on NaN without ever returning. MATLAB was stopped at its third printed line,
  and so is `tikhol1n`.
- a one-column `A`, the shape on which `svds` raises. normest is exact on any
  rank-1 matrix, so the exact `L` gives MATLAB's answer here too. This pins the
  shape, not the Lipschitz constant.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from spintropy import tikhol1n

# fmt: off
_COMPLEX_A = np.array([[1, 0.2j, 0], [0, 0.99, 0.1], [0.05, 0, 0.98], [0, 0.1j, 0.3]])
_COMPLEX_Y = np.array([[2], [1.9j], [1.8], [0.5]])
# fmt: on


def test_tikhol1n_matches_matlab_when_the_top_singular_values_nearly_coincide():
    """diag([1 .99 .98]): normest stops at 0.99057, so L and every later bracket differ from svds."""
    x, err, reg = tikhol1n(np.diag([1, 0.99, 0.98]), np.array([[2], [1.9], [1.8]]), 1)
    np.testing.assert_allclose(x, [0.21862677594338686, 0.1016494417883079, 0.0], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(err, 166.02391591025406, rtol=1e-9, atol=0)
    np.testing.assert_allclose(reg, 0.32027621773169479, rtol=1e-9, atol=0)


def test_tikhol1n_matches_matlab_on_complex_data():
    """A complex A and y, where normest is 1.5e-3 low and the solution differs at 1e-7 without it."""
    x, err, reg = tikhol1n(_COMPLEX_A, _COMPLEX_Y, 2)
    # fmt: off
    x_matlab = (np.array([1.7788097587560008, -0.093247036243881309, 1.2965737446900596])
                + 1j * np.array([0.012811249707922516, 1.2838739112342465, 0.045003313558413728]))
    # fmt: on
    np.testing.assert_allclose(x, x_matlab, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(err, 0.13423580277534336, rtol=1e-9, atol=0)
    np.testing.assert_allclose(reg, 4.3634661184082209, rtol=1e-9, atol=0)


def test_tikhol1n_matches_matlab_on_the_identity():
    """The control: normest is exact on eye(3) and the first run already meets the target."""
    x, err, reg = tikhol1n(np.eye(3), np.array([[2.0], [0.0], [0.0]]), 1)
    np.testing.assert_allclose(x, [1.4999997789373336, 0.0, 0.0], rtol=1e-12, atol=0)
    np.testing.assert_allclose(err, 0.11111058747291697, rtol=1e-12, atol=0)
    np.testing.assert_allclose(reg, 1.4999997789373336, rtol=1e-12, atol=0)


def test_tikhol1n_prints_the_transcript_matlab_prints(capsys):
    """Line for line what tikhol1n.m printed; 'lower 0.50905' is 1/L, where svds gives 0.4995."""
    tikhol1n(np.diag([1, 0.99, 0.98]), np.array([[2], [1.9], [1.8]]), 1)
    assert capsys.readouterr().out.splitlines() == [
        'FISTA called with target nnz = 1',
        'zero threshold brackets updated: lower 0.50905, upper 2',
        'zero threshold brackets updated: lower 1.2545, upper 2',
        'zero threshold brackets updated: lower 1.6273, upper 2',
        'FISTA iter 26, nnz 2, rel. sq. err. 166.0239, 1-norm 0.32028, rel. step 9.0601e-07, zero thr. 1.8136',
    ]


def test_tikhol1n_matches_matlab_on_a_one_column_matrix(capsys):
    """MATLAB's answer on the shape on which svds raises.

    normest is exact on it, so this pins the shape, not the Lipschitz constant.
    """
    x, err, reg = tikhol1n(np.array([[1.0], [2.0], [2.0]]), np.array([[1.0], [2.0], [2.1]]), 1)
    assert x.shape == (1,)
    np.testing.assert_allclose(x, [0.9666665242040593], rtol=1e-12, atol=0)
    np.testing.assert_allclose(err, 0.035670966421208795, rtol=1e-12, atol=0)
    np.testing.assert_allclose(reg, 0.9666665242040593, rtol=1e-12, atol=0)
    assert capsys.readouterr().out.splitlines() == [
        'FISTA called with target nnz = 1',
        'FISTA iter 4, nnz 1, rel. sq. err. 0.035671, 1-norm 0.96667, rel. step 2.7908e-07, zero thr. 0.0555',
    ]


def test_tikhol1n_iterates_on_nan_for_ever_on_an_all_zero_matrix(monkeypatch):
    """normest(zeros(3)) is 0, so thr=1/L is Inf and FISTA never returns; MATLAB printed these lines first."""
    module = importlib.import_module('spintropy.kernel.utilities.tikhol1n')
    printed = []

    class _Stopped(Exception):
        pass

    def _print(line):
        printed.append(line)
        if len(printed) == 3:
            raise _Stopped

    monkeypatch.setattr(module, 'print', _print, raising=False)
    with pytest.raises(_Stopped):
        tikhol1n(np.zeros((3, 3)), np.ones((3, 1)), 1)
    assert printed == [
        'FISTA called with target nnz = 1',
        'FISTA iter 1000, nnz 3, rel. sq. err. NaN, 1-norm NaN, rel. step NaN, zero thr. Inf',
        'FISTA iter 2000, nnz 3, rel. sq. err. NaN, 1-norm NaN, rel. step NaN, zero thr. Inf',
    ]


def test_tikhol1n_refuses_an_unreachable_target():
    """Four tied components give nnz 0 or 4, never 1 or 2; MATLAB bisected 19 times and then raised."""
    with pytest.raises(ValueError, match='nnz target unreachable'):
        tikhol1n(np.eye(4), np.ones((4, 1)), 1)


@pytest.mark.parametrize(
    'A, y, nnzt, message',
    [
        (np.ones(3), np.ones((3, 1)), 1, 'A must be a numeric matrix'),
        (np.eye(3), np.ones((3, 2)), 1, 'y must be a numeric column vector'),
        (np.eye(3), [1.0, 1.0, 1.0], 1, 'y must be a numeric column vector'),
        (np.eye(3), np.ones((4, 1)), 1, 'the number of rows in A must match'),
        (np.eye(3), np.ones((3, 1)), 0, 'nnzt must be a positive integer'),
        (np.eye(3), np.ones((3, 1)), 1.5, 'nnzt must be a positive integer'),
        (np.eye(3), np.ones((3, 1)), 4, 'nnzt cannot exceed the number of columns in A'),
    ],
    ids=['A-not-a-matrix', 'y-two-columns', 'y-a-list', 'rows-mismatch', 'nnzt-zero', 'nnzt-fraction', 'nnzt-too-big'],
)
def test_tikhol1n_grumble_refusals(A, y, nnzt, message):
    """Each grumble check in tikhol1n.m fires, and for its own reason."""
    with pytest.raises(ValueError, match=message):
        tikhol1n(A, y, nnzt)
