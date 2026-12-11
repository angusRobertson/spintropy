"""Tests for kernel/utilities/clean_up.py.

Target: src/spintropy/kernel/utilities/clean_up.py

`clean_up.m` returns an opium unchanged, before it reads the tolerance, and runs
over a polyadic's prefixes, suffixes and cores. `clean_up()` has both arms, and
its grumble accepts a number, which a polyadic can hold as a core (`plus.m`'s `P+2`).
MATLAB R2025b, in three probes, with `H=[1 1e-12;1e-12 2]`, `W=kron(H,H)`,
`small_matrix=200` and `dense_matrix=0.25`:

    clean_up(ss,opium(3,1),1e-10)                       -> opium(3,1)
    clean_up(ss,opium(3,1),-1)                          -> opium(3,1)
    clean_up(ss,polyadic({{opium(2,1),H}}),1e-10)       -> core 1 opium, core 2 [1 0;0 2]
    clean_up(ss,suffix(prefix(W,q),W),1e-10)            -> prefix, suffix and cores all cleaned, the caller's kept
    clean_up(ss,polyadic({{q2,H}}),1e-10)               -> the nested polyadic cleaned, still a polyadic
    clean_up(ss,polyadic({{H,H}})-(3+1e-12),1e-10)      -> second term -3
    clean_up(ss,3+1e-12,1e-10)                          -> 3
    clean_up(ss,true,1e-10)                             -> error 'A must be numeric.'
    clean_up(ss,polyadic({{opium(2,1),opium(3,1)}}),-1) -> the polyadic, no error
    clean_up(ss,polyadic({{opium(2,1),H}}),-1)          -> error 'nonzero_tol parameter must be a positive real number.'
    clean_up(ss,{opium(3,1),polyadic({{opium(2,1),H}})},1e-10) -> each element as above
    with 'clean-up' disabled, or a tolerance of 0       -> the noise stays
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.prefix import prefix
from spintropy.kernel.overloads.polyadic.suffix import suffix
from spintropy.kernel.utilities.clean_up import clean_up

TOL = 1e-10
NOISY = np.array([[1.0, 1e-12], [1e-12, 2.0]])
CLEAN = np.array([[1.0, 0.0], [0.0, 2.0]])
WIDE = np.kron(NOISY, NOISY)
WIDE_CLEAN = np.kron(CLEAN, CLEAN)


def _system(*disable):
    """The two tolerances and the disable list that `clean_up` reads."""

    return {'sys': {'disable': list(disable)}, 'tols': {'small_matrix': 200, 'dense_matrix': 0.25}}


@pytest.mark.parametrize('tolerance', [TOL, 0, -1, np.nan])
def test_an_opium_comes_back_before_the_tolerance_is_read(tolerance):
    """The `isa(A,'opium')` line comes first, so even a tolerance that a matrix would be refused for passes."""

    operand = Opium(3, 1)
    assert clean_up(_system(), operand, tolerance) is operand


def test_a_polyadic_has_its_core_cleaned():
    """`polyadic({{opium(2,1),H}})`: the opium stays and the matrix is rounded to the grid."""

    answer = clean_up(_system(), Polyadic([[Opium(2, 1), NOISY]]), TOL)
    assert isinstance(answer, Polyadic)
    assert isinstance(answer.cores[0][0], Opium)
    assert np.array_equal(answer.cores[0][1], CLEAN)


def _affixed():
    """A two-term polyadic with a prefix and a suffix."""

    return suffix(
        prefix(WIDE.copy(), Polyadic([[NOISY.copy(), NOISY.copy()], [NOISY.copy(), NOISY.copy()]])), WIDE.copy()
    )


def test_prefix_suffix_and_every_core_are_cleaned():
    """All three loops of the arm run, over every element."""

    answer = clean_up(_system(), _affixed(), TOL)
    assert isinstance(answer, Polyadic)
    assert np.array_equal(answer.prefix[0], WIDE_CLEAN)
    assert np.array_equal(answer.suffix[0], WIDE_CLEAN)
    for term in answer.cores:
        for core in term:
            assert np.array_equal(core, CLEAN)


def test_the_callers_polyadic_is_left_as_it_was():
    """`polyadic` is a value class: MATLAB printed the caller's noise unchanged."""

    operand = _affixed()
    clean_up(_system(), operand, TOL)
    assert np.array_equal(operand.prefix[0], WIDE)
    assert np.array_equal(operand.suffix[0], WIDE)
    assert np.array_equal(operand.cores[1][1], NOISY)


def test_a_nested_polyadic_is_cleaned_through_its_own_call():
    """A polyadic core recurses, and stays a polyadic."""

    answer = clean_up(_system(), Polyadic([[_affixed(), NOISY]]), TOL)
    inner = answer.cores[0][0]
    assert isinstance(inner, Polyadic)
    assert np.array_equal(inner.prefix[0], WIDE_CLEAN)
    assert np.array_equal(answer.cores[0][1], CLEAN)


def test_a_number_as_a_core_is_cleaned():
    """`polyadic({{H,-(3+1e-12)}})`, whose second core is a number."""

    answer = clean_up(_system(), Polyadic([[NOISY, -(3 + 1e-12)]]), TOL)
    assert isinstance(answer, Polyadic)
    assert len(answer.cores[0]) == 2
    assert answer.cores[0][1] == pytest.approx(-3.0, abs=1e-15)
    assert np.array_equal(answer.cores[0][0], CLEAN)


@pytest.mark.parametrize(
    'number, expected',
    [
        (3 + 1e-12, 3.0),
        (np.float64(3 + 1e-12), 3.0),
        (3, 3.0),
        ((3 + 1e-12) + 1e-12j, 3.0),
        (np.complex128(1e-12), 0.0),
    ],
    ids=['float', 'numpy float', 'int', 'complex', 'numpy complex'],
)
def test_a_number_on_its_own_is_cleaned(number, expected):
    """`clean_up(ss,3+1e-12,1e-10)` is 3."""

    assert clean_up(_system(), number, TOL) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize('logical', [True, np.bool_(True)], ids=['python', 'numpy'])
def test_a_logical_is_still_refused(logical):
    """`isnumeric(true)` is false, and MATLAB refuses it."""

    with pytest.raises(ValueError, match='A must be numeric'):
        clean_up(_system(), logical, TOL)


def test_what_is_not_numeric_is_still_refused():
    """A string."""

    with pytest.raises(ValueError, match='A must be numeric'):
        clean_up(_system(), 'A', TOL)


def test_a_negative_tolerance_is_refused_only_when_a_matrix_is_reached():
    """The polyadic arm does not grumble: its elements do, and an opium does not."""

    answer = clean_up(_system(), Polyadic([[Opium(2, 1), Opium(3, 1)]]), -1)
    assert isinstance(answer, Polyadic)
    with pytest.raises(ValueError, match='nonzero_tol parameter must be a positive real number'):
        clean_up(_system(), Polyadic([[Opium(2, 1), NOISY]]), -1)


def test_a_list_reaches_both_new_arms():
    """`{opium(3,1),polyadic({{opium(2,1),H}})}`: the list arm calls back in."""

    answer = clean_up(_system(), [Opium(3, 1), Polyadic([[Opium(2, 1), NOISY]])], TOL)
    assert isinstance(answer[0], Opium)
    assert isinstance(answer[1], Polyadic)
    assert np.array_equal(answer[1].cores[0][1], CLEAN)


@pytest.mark.parametrize('system, tolerance', [(('clean-up',), TOL), ((), 0)], ids=['disabled', 'zero tolerance'])
def test_a_polyadic_is_not_cleaned_when_cleaning_is_off(system, tolerance):
    """The noise stays when `clean-up` is disabled or the tolerance is 0."""

    answer = clean_up(_system(*system), Polyadic([[Opium(2, 1), NOISY]]), tolerance)
    assert isinstance(answer, Polyadic)
    assert np.array_equal(answer.cores[0][1], NOISY)


def test_a_matrix_is_what_it_was():
    """Working inputs: rounding, the small sparse matrix that goes full, and a list that is edited in place."""

    answer = clean_up(_system(), NOISY, TOL)
    assert np.array_equal(answer, CLEAN)

    answer = clean_up(_system(), sps.csc_matrix(NOISY), TOL)
    assert not sps.issparse(answer)
    assert np.array_equal(answer, CLEAN)

    operand = [NOISY]
    answer = clean_up(_system(), operand, TOL)
    assert answer is operand
    assert np.array_equal(answer[0], CLEAN)


def test_a_big_sparse_matrix_stays_sparse():
    """A working input past `small_matrix`, under the density limit."""

    operand = sps.eye(300, format='csc')
    answer = clean_up(_system(), operand, TOL)
    assert sps.issparse(answer)
    assert answer.nnz == 300


def _implicit_core():
    """An implicit core that applies NOISY."""
    return {'action': lambda x: NOISY @ x, 'adjoint': lambda x: NOISY.T @ x, 'dims': [2, 2]}


def test_an_implicit_core_is_left_alone_and_its_neighbours_are_cleaned():
    """`clean_up(spin_system,polyadic({{core,H}}),tol)`: MATLAB's first core is still the function handle."""

    polyadic = Polyadic([[_implicit_core(), NOISY]])
    action = polyadic.cores[0][0]

    answer = clean_up(_system(), polyadic, TOL)

    assert answer.cores[0][0] is action
    assert answer.core_dims == [[[2, 2], None]]
    assert np.array_equal(answer.cores[0][1], CLEAN)
    assert np.array_equal(answer @ np.ones((4, 1)), np.kron(NOISY, CLEAN) @ np.ones((4, 1)))


def test_a_polyadic_of_one_implicit_core_comes_back_whole():
    """Nothing in it can be cleaned, and nothing is refused."""

    answer = clean_up(_system(), Polyadic([[_implicit_core()]]), TOL)

    assert isinstance(answer, Polyadic)
    assert callable(answer.cores[0][0])


def test_a_callable_on_its_own_is_refused():
    """`clean_up(spin_system,@sin,-1)`, as MATLAB refused it: 'A must be numeric.'"""

    with pytest.raises(ValueError, match='A must be numeric'):
        clean_up(_system(), np.sin, -1)
