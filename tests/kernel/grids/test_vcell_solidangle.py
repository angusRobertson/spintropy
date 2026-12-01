"""Tests for kernel/grids/vcell_solidangle.py: a vertex index cell is read as MATLAB's `P(:,k)` reads it.

The validation mirrors `mod(K{n}(:),1)~=0`, so it accepts a cell of whole-number floats and a cell shaped as a row or
a column. MATLAB's `P(:,k)` takes any of them and returns a 3 x numel(k) block. numpy's `P[:, k]` refuses a float
index array, and gives a 3-D block for a 2-D one, so a compute path that indexed with the cell as passed would fail on
a cell its own validation accepts.

Coverage: SCOPE31-PARTIAL - this pins the index forms of a cell, with and without knot points.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import vcell_solidangle, voronoisphere

# The three vertices of one octant of the sphere subtend a solid angle of pi/2
OCTANT = np.eye(3)
OCTANT_ANGLE = np.pi / 2.0
CENTRE = np.ones((3, 1)) / np.sqrt(3.0)


class TestIndexCellsOfEveryForm:
    """Each form below indexes the same three vertices, so each gives the octant's pi/2."""

    @pytest.mark.parametrize(
        'cell',
        [
            np.array([0, 1, 2]),
            np.array([0.0, 1.0, 2.0]),
            np.array([[0], [1], [2]]),
            np.array([[0.0], [1.0], [2.0]]),
            np.array([[0, 1, 2]]),
            np.array([[0.0, 1.0, 2.0]]),
            np.array([0, 1, 2], dtype=np.uint8),
            [0, 1, 2],
            [0.0, 1.0, 2.0],
        ],
        ids=['int', 'float', 'int-column', 'float-column', 'int-row', 'float-row', 'uint8', 'list', 'float-list'],
    )
    def test_a_cell_without_knots(self, cell):
        solid_angles = vcell_solidangle(OCTANT, [cell])
        assert solid_angles.shape == (1,)
        assert solid_angles[0] == pytest.approx(OCTANT_ANGLE, rel=1e-14)

    @pytest.mark.parametrize(
        'cell',
        [np.array([0.0, 1.0, 2.0]), np.array([[0], [1], [2]]), np.array([[0.0, 1.0, 2.0]])],
        ids=['float', 'int-column', 'float-row'],
    )
    def test_a_cell_with_a_knot(self, cell):
        solid_angles = vcell_solidangle(OCTANT, [cell], CENTRE)
        assert solid_angles[0] == pytest.approx(OCTANT_ANGLE, rel=1e-14)

    def test_every_form_gives_the_same_bits_as_the_integer_cell(self):
        want = vcell_solidangle(OCTANT, [np.array([0, 1, 2])], CENTRE)
        got = vcell_solidangle(OCTANT, [np.array([[0.0], [1.0], [2.0]])], CENTRE)
        np.testing.assert_array_equal(got, want)

    def test_a_single_vertex_cell_has_no_area(self):
        """MATLAB's `vcell_solidangle(eye(3),{2})` returns 0, measured on R2025b."""
        assert vcell_solidangle(OCTANT, [np.array([1.0])])[0] == 0.0
        assert vcell_solidangle(OCTANT, [np.array(1)])[0] == 0.0


class TestWorkingInputIsUnchanged:
    """A ragged list of integer cells, as `voronoisphere` hands it: the octant in both senses, and the same bits
    from its float form."""

    def test_several_cells_of_different_sizes(self):
        vertices = np.array(
            [
                [1.0, 0.0, 0.0, -1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, -1.0],
            ]
        )
        cells = [np.array([0, 1, 2]), np.array([0, 2, 1]), np.array([0, 1, 5, 4])]
        solid_angles = vcell_solidangle(vertices, cells)
        assert solid_angles.shape == (3,)
        # The octant, and the same three vertices in the opposite sense
        assert solid_angles[0] == pytest.approx(OCTANT_ANGLE, rel=1e-14)
        assert solid_angles[1] == pytest.approx(-OCTANT_ANGLE, rel=1e-14)
        float_cells = [cell.astype(float) for cell in cells]
        np.testing.assert_array_equal(vcell_solidangle(vertices, float_cells), solid_angles)

    def test_the_callers_list_and_arrays_are_not_rewritten(self):
        cell = np.array([0.0, 1.0, 2.0])
        cells = [cell]
        vcell_solidangle(OCTANT, cells)
        assert cells[0] is cell
        assert cell.dtype == np.float64
        np.testing.assert_array_equal(cell, [0.0, 1.0, 2.0])

    def test_the_validation_still_refuses_a_fractional_index(self):
        with pytest.raises(ValueError, match='finite positive real integer indices'):
            vcell_solidangle(OCTANT, [np.array([0.5, 1.0, 2.0])])


def test_a_matrix_cell_is_read_column_by_column():
    """MATLAB's P(:,[1 3;2 4]) is P(:,[1 2 3 4]): its answer, measured in R2025b, and not the answer for [1 3 2 4]."""
    theta = 0.5
    phi = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2]) + np.array([0.0, 0.1, 0.2, 0.3])
    vertices = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta) * np.ones(4)])
    from_the_matrix = vcell_solidangle(vertices, [np.array([[0, 2], [1, 3]])])
    from_the_row = vcell_solidangle(vertices, [np.array([0, 1, 2, 3])])
    np.testing.assert_allclose(from_the_matrix, 0.51330560882318543, rtol=1e-13, atol=0)
    np.testing.assert_array_equal(from_the_matrix, from_the_row)


def _fibonacci_sphere(npoints):
    """Unit vectors on a golden spiral, as a (3, npoints) array."""
    heights = 1.0 - (2.0 * np.arange(npoints) + 1.0) / npoints
    longitudes = np.pi * (3.0 - np.sqrt(5.0)) * np.arange(npoints)
    radii = np.sqrt(1.0 - heights**2)
    return np.vstack([radii * np.cos(longitudes), radii * np.sin(longitudes), heights])


class TestATessellationOfTheSphere:
    """Identities of a Voronoi tessellation, on twelve points of a Fibonacci sphere."""

    def test_the_cells_cover_the_sphere_once_with_no_negative_cell(self):
        """Identity: the cells partition the sphere, so their solid angles are positive and sum to 4*pi."""
        points = _fibonacci_sphere(12)
        vertices, indices, _, _ = voronoisphere(points)
        solid_angles = vcell_solidangle(vertices, indices, points)
        assert np.all(solid_angles > 0.0)
        assert np.sum(solid_angles) == pytest.approx(4.0 * np.pi, rel=1e-12)

    def test_the_knotless_form_gives_the_same_cells(self):
        """A convex cell has one area, whether the fan starts from a knot or from its first vertex."""
        points = _fibonacci_sphere(12)
        vertices, indices, _, _ = voronoisphere(points)
        np.testing.assert_allclose(
            vcell_solidangle(vertices, indices), vcell_solidangle(vertices, indices, points), rtol=1e-12
        )

    def test_each_cell_lists_zero_based_triangle_ids(self):
        """Identity: a vertex is a triangle of the hull, with three corners, so each id 0..n-1 is in three cells."""
        vertices, indices, _, _ = voronoisphere(_fibonacci_sphere(12))
        listed = np.concatenate([np.asarray(cell) for cell in indices])
        assert np.array_equal(np.bincount(listed), np.full(vertices.shape[1], 3))
