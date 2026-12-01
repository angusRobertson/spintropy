"""Tests for kernel/conventions/transforms/ias2mat.py.

ias2mat.m requires d to be 3x1, and so does ias2mat: a column, the one shape the
.m takes, builds the antisymmetric matrix, and a row, which the .m refuses, gets
the .m's message. A _grumble that took any three elements and indexed d along its
first axis would fail on both.

Ground truth, measured with ias2mat.m on R2025b:

    ias2mat(1,[1;2;3],eye(3))  = [2 3 -2; -3 2 1; 2 -1 2]
    ias2mat(1,[1 2 3],eye(3))  refused: 'd must be a real 3x1 vector.'

The identity in the header holds whatever the code under test does, so it is checked as well:
a*(u'*v) + d'*cross(u,v) + u'*A*v = u'*C*v.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from spintropy.kernel.conventions.transforms.ias2mat import ias2mat

_COLUMN = np.array([[1.0], [2.0], [3.0]])
_MATLAB_ANSWER = np.array([[2.0, 3.0, -2.0], [-3.0, 2.0, 1.0], [2.0, -1.0, 2.0]])


def test_a_column_gives_the_answer_matlab_gave():
    """The one shape the .m takes, and its measured answer."""

    np.testing.assert_array_equal(ias2mat(1.0, _COLUMN, np.eye(3)), _MATLAB_ANSWER)


@pytest.mark.parametrize(
    'column',
    [_COLUMN, _COLUMN.reshape(3, 1, 1), _COLUMN.astype(np.float32), np.array([[1], [2], [3]])],
    ids=['3x1', '3x1x1', 'float32', 'integer'],
)
def test_a_column_and_the_flat_array_are_the_same_vector(column):
    """A flat array stands for the column, and always worked: the two give one answer."""

    flat = column.reshape(3)
    A = np.array([[1.0, 0.5, 0.0], [0.5, 2.0, -1.0], [0.0, -1.0, 3.0]])
    np.testing.assert_array_equal(ias2mat(1.5, column, A), ias2mat(1.5, flat, A))


def test_the_bilinear_form_of_the_header():
    """a*(u'*v) + d'*cross(u,v) + u'*A*v = u'*C*v, an identity independent of the code under test."""

    generator = np.random.default_rng(20261105)
    A = generator.normal(size=(3, 3))
    A = A + A.T
    d = generator.normal(size=(3, 1))
    C = ias2mat(0.7, d, A)
    for _ in range(5):
        u = generator.normal(size=3)
        v = generator.normal(size=3)
        expected = 0.7 * (u @ v) + d.ravel() @ np.cross(u, v) + u @ A @ v
        assert u @ C @ v == pytest.approx(expected, rel=1e-13)


def test_the_arguments_are_left_as_they_were():
    """MATLAB passes arrays by value."""

    column = _COLUMN.copy()
    A = np.eye(3)
    ias2mat(1.0, column, A)
    np.testing.assert_array_equal(column, _COLUMN)
    np.testing.assert_array_equal(A, np.eye(3))


@pytest.mark.parametrize(
    'bad_d',
    [
        np.array([[1.0, 2.0, 3.0]]),
        np.array([[[1.0, 2.0, 3.0]]]),
        np.array([1.0, 2.0]),
        np.ones((3, 2)),
        np.array(1.0),
        np.array([1.0, 2.0, 3.0], dtype=complex),
        [1.0, 2.0, 3.0],
    ],
    ids=['row', '1x1x3', 'two', '3x2', '0d', 'complex', 'list'],
)
def test_grumble_refuses_a_d_that_is_not_a_real_column(bad_d: Any):
    """A row is refused by the .m with this message, as measured."""

    with pytest.raises(ValueError) as caught:
        ias2mat(1.0, bad_d, np.eye(3))
    assert str(caught.value) == 'd must be a real 3x1 vector.'


@pytest.mark.parametrize('bad_a', ['one', 1j, None], ids=['string', 'complex', 'none'])
def test_grumble_refuses_an_a_that_is_not_a_real_scalar(bad_a: Any):
    """The first clause of the .m's check."""

    with pytest.raises(ValueError) as caught:
        ias2mat(bad_a, _COLUMN, np.eye(3))
    assert str(caught.value) == 'a must be a real scalar.'


@pytest.mark.parametrize(
    'bad_A',
    [np.eye(2), np.eye(3) + 1j, np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), [[1.0]]],
    ids=['two-by-two', 'complex', 'asymmetric', 'list'],
)
def test_grumble_refuses_an_A_that_is_not_real_symmetric(bad_A: Any):
    """The last clause of the .m's check."""

    with pytest.raises(ValueError) as caught:
        ias2mat(1.0, _COLUMN, bad_A)
    assert str(caught.value) == 'A must be a real symmetric 3x3 matrix.'


@pytest.mark.parametrize(
    ('arguments', 'message'),
    [
        ((True, _COLUMN, np.eye(3)), 'a must be a real scalar.'),
        ((1.0, _COLUMN != 0, np.eye(3)), 'd must be a real 3x1 vector.'),
        ((1.0, _COLUMN, np.eye(3, dtype=bool)), 'A must be a real symmetric 3x3 matrix.'),
    ],
)
def test_a_logical_is_refused_with_the_message_of_the_m(arguments: tuple, message: str) -> None:
    with pytest.raises(ValueError) as caught:
        ias2mat(*arguments)
    assert str(caught.value) == message


def test_an_integer_gives_what_the_same_double_gives() -> None:
    with_integers = ias2mat(1, np.array([[1], [2], [3]]), np.eye(3, dtype=int))
    with_doubles = ias2mat(1.0, np.array([[1.0], [2.0], [3.0]]), np.eye(3))
    assert np.array_equal(with_integers, with_doubles)
