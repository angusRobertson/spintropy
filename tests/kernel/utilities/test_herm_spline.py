"""Tests for kernel/utilities/herm_spline.py.

Target: src/spintropy/kernel/utilities/herm_spline.py

`herm_spline.m` reads its arguments by linear index, `df0(n)` and `x(n)`, and
asks `isscalar` of them, so MATLAB's 1x1 array is a scalar wherever it stands.
The references marked as MATLAB's come from a run of `herm_spline.m` on the same
input. The rest are identities of the cubic Hermite spline.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import herm_spline

SCALAR_SHAPES = [
    pytest.param(lambda value: value, id='python'),
    pytest.param(lambda value: np.float64(value), id='numpy-scalar'),
    pytest.param(lambda value: np.array(value, dtype=float), id='0-d'),
    pytest.param(lambda value: np.array([value], dtype=float), id='size-1'),
    pytest.param(lambda value: np.array([[value]], dtype=float), id='1x1'),
]


def test_a_scalar_query_point_gives_matlabs_value():
    """`herm_spline(0,1,1,0,0.5)` in MATLAB is 0.625, of size 1x1."""
    spline_value = herm_spline(0, 1, 1, 0, 0.5)
    assert np.shape(spline_value) == ()
    assert spline_value == 0.625


def test_a_row_of_query_points_gives_matlabs_values():
    """`herm_spline(0,1,1,0,[0.25 0.5])` in MATLAB is `[0.296875 0.625]`."""
    assert np.array_equal(herm_spline(0, 1, 1, 0, np.array([0.25, 0.5])), np.array([0.296875, 0.625]))


@pytest.mark.parametrize('shape_x', SCALAR_SHAPES)
@pytest.mark.parametrize('shape_edge', SCALAR_SHAPES)
def test_every_spelling_of_a_scalar_gives_the_same_value(shape_edge, shape_x):
    """MATLAB's `isscalar` takes each of these; the output takes the shape of x."""
    spline_value = herm_spline(shape_edge(0.0), shape_edge(1.0), shape_edge(1.0), shape_edge(0.0), shape_x(0.5))
    assert np.shape(spline_value) == np.shape(shape_x(0.5))
    assert np.ravel(spline_value)[0] == 0.625


def test_one_edge_of_size_one_beside_scalars_gives_the_same_value():
    """Every edge value is 1x1 in MATLAB, so a single size-1 array among them changes nothing."""
    spline_value = herm_spline(0, np.array([1.0]), 1, 0, np.array([0.5]))
    assert np.array_equal(spline_value, np.array([0.625]))


@pytest.mark.parametrize(
    'edge', [np.array([0.0]), np.array([[0.0]]), np.array(0.0), 0.0], ids=['size-1', '1x1', '0-d', 'python']
)
def test_a_size_one_edge_serves_every_query_point(edge):
    """`isscalar` is what selects the broadcast in the `.m`, whatever the array's dimension."""
    query_points = np.array([[0.25, 0.5], [0.75, 1.0]])
    assert np.array_equal(herm_spline(edge, 1, 1, 0, query_points), herm_spline(0, 1, 1, 0, query_points))


def test_scalar_edges_keep_the_shape_of_the_query_points():
    """`y=zeros(size(x))`, for a row, a column and a matrix."""
    grid = np.array([0.0, 0.25, 0.5, 1.0])
    for query_points in (grid, grid.reshape(1, -1), grid.reshape(-1, 1), grid.reshape(2, 2)):
        spline_values = herm_spline(0, 0, 1, 2, query_points)
        assert spline_values.shape == query_points.shape
        assert np.array_equal(spline_values, query_points**2)


def test_arrays_of_edges_evaluate_one_spline_at_each_query_point():
    """Each entry is its own spline: a matrix of them equals the same calls made one by one."""
    query_points = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    f0 = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    df0 = f0 + 1.0
    f1 = f0 - 2.0
    df1 = 2.0 * f0
    spline_values = herm_spline(f0, df0, f1, df1, query_points)
    for index in np.ndindex(query_points.shape):
        assert spline_values[index] == herm_spline(f0[index], df0[index], f1[index], df1[index], query_points[index])


@pytest.mark.parametrize(('f0', 'df0', 'f1', 'df1'), [(0.0, 1.0, 1.0, 0.0), (2.0, -3.0, 5.0, 7.0)])
def test_the_spline_meets_its_edge_values_and_derivatives(f0, df0, f1, df1):
    """The definition of a cubic Hermite spline, the derivatives by a central difference."""
    assert herm_spline(f0, df0, f1, df1, 0.0) == f0
    assert np.isclose(herm_spline(f0, df0, f1, df1, 1.0), f1, rtol=0.0, atol=1e-14)
    step = 1e-6
    forward = (herm_spline(f0, df0, f1, df1, 2 * step) - herm_spline(f0, df0, f1, df1, 0.0)) / (2 * step)
    backward = (herm_spline(f0, df0, f1, df1, 1.0) - herm_spline(f0, df0, f1, df1, 1.0 - 2 * step)) / (2 * step)
    assert np.isclose(forward, df0, rtol=0.0, atol=1e-4)
    assert np.isclose(backward, df1, rtol=0.0, atol=1e-4)


def test_a_scalar_edge_beside_an_array_edge_stops_at_its_second_element():
    """`herm_spline(0,[1 1],1,0,[0.25 0.5])` in MATLAB: 'Index exceeds the number of array elements'."""
    with pytest.raises(IndexError):
        herm_spline(0.0, np.array([1.0, 1.0]), 1.0, 0.0, np.array([0.25, 0.5]))


@pytest.mark.parametrize(
    'bad',
    ['0.5', np.array([1j]), np.inf, np.array([np.nan])],
    ids=['text', 'complex', 'infinite', 'nan'],
)
def test_grumble_refuses_what_is_not_real_and_finite(bad):
    with pytest.raises(ValueError, match='all inputs must be numeric, real, and finite.'):
        herm_spline(bad, 1, 1, 0, 0.5)
    with pytest.raises(ValueError, match='all inputs must be numeric, real, and finite.'):
        herm_spline(0, 1, 1, 0, bad)


@pytest.mark.parametrize(
    ('edge', 'query_points'),
    [
        (np.array([0.0, 1.0]), 0.5),
        (np.array([0.0, 1.0]), np.array([0.1, 0.2, 0.3])),
        (np.array([[0.0], [1.0]]), np.array([0.1, 0.2])),
    ],
    ids=['two-beside-scalar', 'wrong-length', 'column-beside-flat'],
)
def test_grumble_refuses_an_array_edge_of_another_size(edge, query_points):
    with pytest.raises(ValueError, match='must either be scalars, or have the same size as x.'):
        herm_spline(edge, 1, 1, 0, query_points)
