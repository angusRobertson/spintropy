"""Tests for src/spintropy/kernel/utilities/eig.py.

The function exists because numpy's answer depends on numpy's version, so each test says what
holds on every numpy the package supports. There is no eig.m in Spinach to mirror: MATLAB's eig
is a builtin.

Coverage: FULL for the branches this module implements.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import spintropy
from spintropy import eig

#: A non-normal real matrix with three distinct real eigenvalues.
_REAL_EIGENVALUES = np.array([[100.0, 0.02, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 80.0]])

#: A real rotation, whose eigenvalues are plus and minus i.
_ROTATION = np.array([[0.0, -1.0], [1.0, 0.0]])


def _holds_the_eigenvalue_equation(matrix, values, vectors) -> bool:
    return np.allclose(matrix @ vectors, vectors @ np.diag(values), rtol=0, atol=1e-10)


def test_a_real_matrix_with_real_eigenvalues_gives_real_outputs():
    """The case numpy 2.5 turned complex."""

    values, vectors = eig(_REAL_EIGENVALUES)
    assert values.dtype == np.float64
    assert vectors.dtype == np.float64
    assert _holds_the_eigenvalue_equation(_REAL_EIGENVALUES, values, vectors)


def test_a_numpy_that_answers_in_complex_numbers_is_narrowed(monkeypatch):
    """numpy 2.5's behaviour on whichever numpy runs this, so that every stack pins the branch."""

    numpy_eig = np.linalg.eig

    def complex_eig(matrix):
        values, vectors = numpy_eig(matrix)
        return values.astype(np.complex128), vectors.astype(np.complex128)

    monkeypatch.setattr(np.linalg, 'eig', complex_eig)
    values, vectors = eig(_REAL_EIGENVALUES)
    assert values.dtype == np.float64
    assert vectors.dtype == np.float64
    assert _holds_the_eigenvalue_equation(_REAL_EIGENVALUES, values, vectors)


def test_the_outputs_are_numpy_s_with_their_zero_imaginary_parts_gone():
    """Nothing but the type changes: the numbers are numpy's, in numpy's order."""

    values, vectors = eig(_REAL_EIGENVALUES)
    numpy_values, numpy_vectors = np.linalg.eig(_REAL_EIGENVALUES)
    np.testing.assert_array_equal(values, np.real(numpy_values))
    np.testing.assert_array_equal(vectors, np.real(numpy_vectors))
    np.testing.assert_array_equal(np.imag(numpy_values), 0)
    np.testing.assert_array_equal(np.imag(numpy_vectors), 0)


def test_a_real_matrix_with_complex_eigenvalues_stays_complex():
    values, vectors = eig(_ROTATION)
    assert np.iscomplexobj(values)
    assert np.iscomplexobj(vectors)
    np.testing.assert_allclose(np.sort(values.imag), [-1.0, 1.0], rtol=0, atol=1e-14)
    assert _holds_the_eigenvalue_equation(_ROTATION, values, vectors)


def test_one_complex_pair_keeps_every_eigenvalue_complex():
    """One real eigenvalue among them does not narrow the rest, which `any` in place of `all` would."""

    matrix = np.zeros((3, 3))
    matrix[:2, :2] = _ROTATION
    matrix[2, 2] = 2.0
    values, _ = eig(matrix)
    assert np.iscomplexobj(values)
    np.testing.assert_allclose(np.sort(values.imag), [-1.0, 0.0, 1.0], rtol=0, atol=1e-14)


def test_a_complex_matrix_stays_complex_though_its_eigenvalues_are_real():
    """A Hermitian matrix through the general solver: numpy never narrowed a complex input."""

    values, vectors = eig(np.array([[2.0, 1j], [-1j, 2.0]]))
    assert np.iscomplexobj(values)
    assert np.iscomplexobj(vectors)
    np.testing.assert_allclose(np.sort(values.real), [1.0, 3.0], rtol=0, atol=1e-14)


def test_an_integer_matrix_gives_real_outputs():
    values, vectors = eig(np.array([[2, 0], [0, 3]]))
    assert values.dtype == np.float64
    assert vectors.dtype == np.float64


@pytest.mark.parametrize(
    'matrix, message',
    [
        ([[1.0, 0.0], [0.0, 1.0]], '^matrix must be a square two-dimensional array.$'),
        (np.zeros(3), '^matrix must be a square two-dimensional array.$'),
        (np.zeros((2, 3)), '^matrix must be a square two-dimensional array.$'),
        (np.array([['a', 'b'], ['c', 'd']]), '^matrix must be numeric.$'),
    ],
    ids=['a list', 'a vector', 'not square', 'text'],
)
def test_the_grumble_refuses_what_is_not_a_square_numeric_array(matrix, message):
    with pytest.raises(ValueError, match=message):
        eig(matrix)


def test_no_module_of_the_package_calls_numpy_s_eig_directly():
    """Its answer depends on numpy's version, so the package goes through this function."""

    package = Path(spintropy.__file__).parent
    this_function = package / 'kernel' / 'utilities' / 'eig.py'
    callers = [
        str(path.relative_to(package))
        for path in package.rglob('*.py')
        if path != this_function and 'linalg.eig(' in path.read_text(encoding='utf-8')
    ]
    assert callers == []
