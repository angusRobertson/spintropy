"""Tests for kernel/grids/sphtrsubd.py.

Target: src/spintropy/kernel/grids/sphtrsubd.py

The midpoint of the arc between two orthogonal unit vectors on the axes is
their sum over the square root of two, which holds without MATLAB.

The input check must look at each vertex as it was passed. A complex array cast
to float first has its imaginary part dropped, and the check for a real vector
then has nothing left to find.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy import sphtrsubd

MESSAGE = 'three-element real vectors'
ROOT_HALF = 1 / np.sqrt(2)

X_AXIS = np.array([1.0, 0.0, 0.0])
Y_AXIS = np.array([0.0, 1.0, 0.0])
Z_AXIS = np.array([0.0, 0.0, 1.0])


def test_the_octant_midpoints_are_the_normalised_sums():
    r12, r23, r31 = sphtrsubd(X_AXIS, Y_AXIS, Z_AXIS)
    assert np.max(np.abs(r12 - [ROOT_HALF, ROOT_HALF, 0])) < 1e-15
    assert np.max(np.abs(r23 - [0, ROOT_HALF, ROOT_HALF])) < 1e-15
    assert np.max(np.abs(r31 - [ROOT_HALF, 0, ROOT_HALF])) < 1e-15


def test_a_complex_vertex_is_refused_instead_of_truncated():
    """A cast to float would make it [1, 0, 0] and give the midpoints of the real parts."""

    complex_vertex = np.array([1.0, 1e-3j, 0.0])
    with pytest.raises(ValueError, match=MESSAGE):
        sphtrsubd(complex_vertex, Y_AXIS, Z_AXIS)


@pytest.mark.parametrize('position', [0, 1, 2])
def test_a_complex_vertex_is_refused_in_every_position(position):
    vertices = [X_AXIS.copy(), Y_AXIS.copy(), Z_AXIS.copy()]
    vertices[position] = vertices[position].astype(complex)
    vertices[position][position] = 1.0 + 1e-3j
    with pytest.raises(ValueError, match=MESSAGE):
        sphtrsubd(*vertices)


def test_a_complex_dtype_with_a_zero_imaginary_part_still_gives_the_real_answer():
    """MATLAB narrows a complex result with no imaginary part, so this input gives the real answer."""

    complex_vertices = [vertex.astype(complex) for vertex in (X_AXIS, Y_AXIS, Z_AXIS)]
    for got, want in zip(sphtrsubd(*complex_vertices), sphtrsubd(X_AXIS, Y_AXIS, Z_AXIS)):
        assert np.array_equal(got, want)


def test_a_boolean_vertex_is_refused_as_it_is_not_numeric_to_matlab():
    with pytest.raises(ValueError, match=MESSAGE):
        sphtrsubd(np.array([True, False, False]), Y_AXIS, Z_AXIS)


def test_a_vertex_of_the_wrong_length_is_still_refused():
    with pytest.raises(ValueError, match=MESSAGE):
        sphtrsubd(np.array([1.0, 0.0]), Y_AXIS, Z_AXIS)


@pytest.mark.parametrize('imaginary_part', [1e-300, complex(0, np.nan).imag])
def test_any_imaginary_part_is_refused_however_small(imaginary_part):
    """MATLAB's isreal has no tolerance, and a NaN imaginary part is still one."""

    vertex = Z_AXIS.astype(complex)
    vertex[0] = complex(0, imaginary_part)
    with pytest.raises(ValueError, match=MESSAGE):
        sphtrsubd(X_AXIS, Y_AXIS, vertex)


@pytest.mark.parametrize('position', [0, 1, 2])
def test_a_zero_imaginary_part_reaches_no_cast_that_would_discard_one(position):
    """The check and the body take the real part before their casts, so numpy has nothing to warn about."""

    vertices = [X_AXIS, Y_AXIS, Z_AXIS]
    vertices[position] = vertices[position].astype(complex)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*[Cc]asting complex.*')
        answer = sphtrsubd(*vertices)
    for got, want in zip(answer, sphtrsubd(X_AXIS, Y_AXIS, Z_AXIS)):
        assert np.array_equal(got, want)


def test_the_midpoints_of_any_small_triangle_bisect_its_arcs():
    """A midpoint is a unit vector at equal arcs from both ends, whatever the triangle."""

    rng = np.random.default_rng(20261106)
    vectors = rng.normal(size=(3, 3)) * 0.1 + 1.0
    r1, r2, r3 = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    r12, r23, r31 = sphtrsubd(r1, r2.tolist(), r3)
    for midpoint, end_a, end_b in ((r12, r1, r2), (r23, r2, r3), (r31, r3, r1)):
        assert np.linalg.norm(midpoint) == pytest.approx(1.0, rel=1e-14)
        assert midpoint @ end_a == pytest.approx(midpoint @ end_b, rel=1e-14)
