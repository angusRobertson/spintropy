"""Tests for experiments/pseudocon/points2mult.py: ranks of any shape.

`points2mult.m` loops over `numel(L)` and reads `L(n)` by linear indexing, and its grumble
asks only that `L` be real. So a scalar, a zero-dimensional array included, is a
one-element list, and a matrix is read column by column. The reference numbers below
come from running the `.m` under MATLAB R2025b.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.experiments.pseudocon.points2mult import points2mult

POINTS = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
ORIGIN = [0, 0, 0]
DENSITY = [0.5, 0.5]

# What the .m returns for these points at L=2, 0, 1 and 3, in that order of L
MATLAB_RANK_TWO = np.array(
    [-2.3652473255044862e-17, 2.3652473255044862e-17, -0.31539156525251999, -2.3652473255044862e-17, 0.0]
)
MATLAB_RANK_ZERO = np.array([0.28209479177387814])
MATLAB_RANK_ONE = np.array([0.17274707473566778, 2.9918275112863369e-17, -0.17274707473566778])
MATLAB_RANK_THREE = np.array(
    [
        -0.20861191181639202,
        -3.8318317900478867e-33,
        -0.16159009205707534,
        -6.8551380183604957e-17,
        0.16159009205707534,
        0.0,
        -0.20861191181639199,
    ]
)


class TestRanksOfAnyShape:
    @pytest.mark.parametrize(
        'rank',
        [2, np.int64(2), np.asarray(2), 2.0, np.array([[2]])],
        ids=['int', 'numpy', '0-d', 'float', '1x1'],
    )
    def test_a_single_rank_gives_what_the_m_gives(self, rank):
        moments = points2mult(POINTS, ORIGIN, DENSITY, rank, 'points')
        assert len(moments) == 1
        assert moments[0].shape == (5,)
        np.testing.assert_allclose(moments[0], MATLAB_RANK_TWO, rtol=0, atol=1e-15)

    def test_a_scalar_equals_the_one_element_list_exactly(self):
        by_scalar = points2mult(POINTS, ORIGIN, DENSITY, 2, 'points')
        assert np.array_equal(by_scalar[0], points2mult(POINTS, ORIGIN, DENSITY, [2], 'points')[0])

    def test_a_matrix_is_read_column_by_column(self):
        """L=[0 1; 2 3] is the ranks 0, 2, 1, 3, in that order, as the .m's L(n) reads them."""
        moments = points2mult(POINTS, ORIGIN, DENSITY, np.array([[0, 1], [2, 3]]), 'points')
        assert [entry.size for entry in moments] == [1, 5, 3, 7]
        for entry, reference in zip(moments, [MATLAB_RANK_ZERO, MATLAB_RANK_TWO, MATLAB_RANK_ONE, MATLAB_RANK_THREE]):
            np.testing.assert_allclose(entry, reference, rtol=0, atol=1e-15)

    @pytest.mark.parametrize('shape', [(1, 2), (2, 1)], ids=['row', 'column'])
    def test_a_row_and_a_column_are_the_vector(self, shape):
        by_shape = points2mult(POINTS, ORIGIN, DENSITY, np.array([0, 2]).reshape(shape), 'points')
        by_vector = points2mult(POINTS, ORIGIN, DENSITY, [0, 2], 'points')
        assert all(np.array_equal(left, right) for left, right in zip(by_shape, by_vector))


class TestWhatWorkedBefore:
    def test_a_vector_of_ranks_gives_what_the_m_gives(self):
        moments = points2mult(POINTS, ORIGIN, DENSITY, [0, 1], 'points')
        assert [entry.size for entry in moments] == [1, 3]
        np.testing.assert_allclose(moments[0], MATLAB_RANK_ZERO, rtol=0, atol=1e-15)
        np.testing.assert_allclose(moments[1], MATLAB_RANK_ONE, rtol=0, atol=1e-15)

    def test_the_grid_method_applies_the_volume_element_to_a_scalar_rank(self):
        """On a unit cube of points the volume element is one, so the two methods agree."""
        corners = np.array([[x, y, z] for x in (1.0, 2.0) for y in (1.0, 2.0) for z in (1.0, 2.0)])
        density = np.full(8, 0.125)
        on_grid = points2mult(corners, ORIGIN, density, 1, 'grid')
        at_points = points2mult(corners, ORIGIN, density, [1], 'points')
        assert np.array_equal(on_grid[0], at_points[0])

    def test_complex_ranks_are_refused(self):
        with pytest.raises(ValueError, match='real vector'):
            points2mult(POINTS, ORIGIN, DENSITY, 2 + 1j, 'points')


def test_the_grid_method_scales_each_rank_by_the_volume_element():
    """`Ilm=Ilm*dx*dy*dz` goes through Spinach's @cell/mtimes, entry by entry. The numbers are the .m's, in R2025b."""

    grid = np.array(
        [[0, 0, 0], [2, 0, 0], [0, 3, 0], [2, 3, 0], [0, 0, 5], [2, 0, 5], [0, 3, 5], [2, 3, 5]], dtype=float
    )
    scaled = points2mult(grid, ORIGIN, np.ones(8) / 8, [0, 1, 2], 'grid')
    matlab = [
        [8.4628437532163439],
        [15.547236726210102, 36.645188392718993, -10.364824484140062],
        [-34.764678182087046, 86.911695455217654, 175.04231871514861, -57.941130303478417, -28.97056515173923],
    ]
    assert len(scaled) == 3
    for by_port, by_matlab in zip(scaled, matlab):
        np.testing.assert_allclose(by_port, by_matlab, rtol=1e-14, atol=0)


@pytest.mark.parametrize('ranks', [2.5, [2.5], np.array([2.5]), [1, 2.5]], ids=['scalar', 'list', 'array', 'second'])
def test_a_fractional_rank_is_refused_as_matlab_refuses_it(ranks):
    """Casting to int would answer for rank 2 with no error, where MATLAB raises this message."""
    with pytest.raises(ValueError, match='l must be a non-negative real integer'):
        points2mult(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), [0, 0, 0], np.array([0.5, 0.5]), ranks, 'points')
