"""Tests for kernel/grids/sphtarea.py.

Target: src/spintropy/kernel/grids/sphtarea.py

The area of the octant of the unit sphere is half of pi, since eight of them
tile the sphere's 4*pi. That identity holds without MATLAB and is the value
every working call below is compared with.

The input check must look at each vertex as it was passed. A complex array cast
to float first has its imaginary part dropped, and the check for a real vector
then has nothing left to find.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy import sphtarea

OCTANT_AREA = np.pi / 2
MESSAGE = 'three-element real vectors'

X_AXIS = np.array([1.0, 0.0, 0.0])
Y_AXIS = np.array([0.0, 1.0, 0.0])
Z_AXIS = np.array([0.0, 0.0, 1.0])


def test_the_octant_has_an_area_of_half_of_pi():
    assert sphtarea(X_AXIS, Y_AXIS, Z_AXIS) == pytest.approx(OCTANT_AREA, rel=1e-14)


@pytest.mark.parametrize('imaginary_part', [1e-300, complex(0, np.nan).imag])
def test_any_imaginary_part_is_refused_however_small(imaginary_part):
    """MATLAB's isreal has no tolerance, and a NaN imaginary part is still one."""

    vertex = X_AXIS.astype(complex)
    vertex[1] = complex(0, imaginary_part)
    with pytest.raises(ValueError, match=MESSAGE):
        sphtarea(vertex, Y_AXIS, Z_AXIS)


@pytest.mark.parametrize('position', [0, 1, 2])
def test_a_zero_imaginary_part_reaches_no_cast_that_would_discard_one(position):
    """The body takes the real part before its cast, so numpy has nothing to warn about."""

    vertices = [X_AXIS, Y_AXIS, Z_AXIS]
    vertices[position] = vertices[position].astype(complex)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*[Cc]asting complex.*')
        assert sphtarea(*vertices) == sphtarea(X_AXIS, Y_AXIS, Z_AXIS)


def test_an_odd_orientation_gives_a_negative_signed_area():
    assert sphtarea(Y_AXIS, X_AXIS, Z_AXIS, 'signed') == pytest.approx(-OCTANT_AREA, rel=1e-14)


def test_a_complex_vertex_is_refused_instead_of_truncated():
    """A cast to float would make it [1, 0, 0] and give the area of the real parts."""

    complex_vertex = np.array([1.0, 1e-3j, 0.0])
    with pytest.raises(ValueError, match=MESSAGE):
        sphtarea(complex_vertex, Y_AXIS, Z_AXIS)


@pytest.mark.parametrize('position', [0, 1, 2])
def test_a_complex_vertex_is_refused_in_every_position(position):
    vertices = [X_AXIS.copy(), Y_AXIS.copy(), Z_AXIS.copy()]
    vertices[position] = vertices[position].astype(complex)
    vertices[position][position] = 1.0 + 1e-3j
    with pytest.raises(ValueError, match=MESSAGE):
        sphtarea(*vertices)


def test_a_list_holding_a_complex_number_is_refused_with_the_same_message():
    with pytest.raises(ValueError, match=MESSAGE):
        sphtarea([1.0, 1e-3j, 0.0], Y_AXIS, Z_AXIS)


def test_a_complex_dtype_with_a_zero_imaginary_part_still_gives_the_real_answer():
    """MATLAB narrows a complex result with no imaginary part, so this input gives the real answer."""

    complex_vertices = [vertex.astype(complex) for vertex in (X_AXIS, Y_AXIS, Z_AXIS)]
    assert sphtarea(*complex_vertices) == sphtarea(X_AXIS, Y_AXIS, Z_AXIS)


def test_a_boolean_vertex_is_refused_as_it_is_not_numeric_to_matlab():
    with pytest.raises(ValueError, match=MESSAGE):
        sphtarea(np.array([True, False, False]), Y_AXIS, Z_AXIS)


def test_a_vertex_of_the_wrong_length_is_still_refused():
    with pytest.raises(ValueError, match=MESSAGE):
        sphtarea(np.array([1.0, 0.0]), Y_AXIS, Z_AXIS)


def test_a_list_of_whole_numbers_still_works():
    assert sphtarea([1, 0, 0], [0, 1, 0], [0, 0, 1]) == sphtarea(X_AXIS, Y_AXIS, Z_AXIS)
