"""Tests for kernel/grids/grid_plot.py: what it draws, from which camera, and its argument checks.

`grid_plot.m` draws the grid points with `plot3(x,y,z,'k.')`, one `patch` per
Voronoi cell, sets the limits to +-1.1, `axis square`, no ticks, and puts the
camera on the z axis with `campos([0 0 10])`. A MATLAB axes is orthographic
unless its `Projection` is set, and the figure MATLAB draws from that camera
has +x to the right and +y up.

MATLAB's depth buffer shows a dot wherever no cell lies in front of it: every
dot on the hemisphere facing the camera, and a dot on the far side only where
it lies outside the outline of the tessellation. matplotlib has no depth
buffer, so the tests below read which dots are marked, and read the pixels of
a drawn figure.
"""

from __future__ import annotations

from collections.abc import Iterator

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from spintropy import grid_plot, voronoisphere


def _octahedron(equator_height: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Six unit vectors: +x, -x, +y, -y on a ring at the given height, then +z and -z."""

    # Ring of four, then the two poles, each normalised onto the unit sphere
    # fmt: off
    points = np.array([[1, -1, 0,  0, 0,  0],
                       [0,  0, 1, -1, 0,  0],
                       [0,  0, 0,  0, 1, -1]], dtype=float)
    # fmt: on
    points[2, :4] = equator_height
    points = points / np.linalg.norm(points, axis=0)
    return points[0], points[1], points[2]


@pytest.fixture
def drawn_octahedron() -> Iterator[tuple[Figure, object]]:
    """A 2 x 2 inch figure at 300 dpi holding grid_plot's drawing of the octahedral grid, drawn once."""

    # One 3-D axes, drawn so that the dots' screen positions are final; at 300 dpi a 1.5 point dot is 6 pixels wide
    figure = plt.figure(figsize=(2, 2), dpi=300)
    ax = figure.add_subplot(projection='3d')
    x, y, z = _octahedron()
    grid_plot(x, y, z, ax=ax)
    figure.canvas.draw()
    yield figure, ax
    plt.close(figure)


def test_the_axes_holds_one_dots_line_and_one_white_patch_per_cell(drawn_octahedron):
    """plot3 gives one line holding every point; patch gives one white face per Voronoi cell."""
    _, ax = drawn_octahedron
    assert len(ax.lines) == 1
    np.testing.assert_allclose(np.array(ax.lines[0].get_data_3d()), np.array(_octahedron()), rtol=0, atol=0)
    faces = [obj for obj in ax.collections if isinstance(obj, Poly3DCollection)]
    assert len(faces) == 6
    for face in faces:
        np.testing.assert_allclose(face.get_facecolor()[0], [1.0, 1.0, 1.0, 1.0], rtol=0, atol=0)


def test_limits_box_and_ticks_are_the_residual_cosmetics(drawn_octahedron):
    """xlim, ylim, zlim [-1.1 +1.1]; axis square; xticks([]), yticks([]), zticks([])."""
    _, ax = drawn_octahedron
    for limits in (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()):
        np.testing.assert_allclose(limits, (-1.1, 1.1), rtol=0, atol=1e-15)
    box_aspect = ax.get_box_aspect()
    np.testing.assert_allclose(box_aspect / box_aspect[0], [1.0, 1.0, 1.0], rtol=1e-12, atol=0)
    assert len(ax.get_xticks()) == len(ax.get_yticks()) == len(ax.get_zticks()) == 0


def test_the_camera_has_x_to_the_right_and_y_up(drawn_octahedron):
    """campos([0 0 10]) looks down the z axis; MATLAB's figure from it has +x to the right and +y up."""
    _, ax = drawn_octahedron
    projected_x, projected_y, _ = proj3d.proj_transform(
        np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0]), ax.get_proj()
    )
    assert projected_x[1] - projected_x[0] > 0, '+x must point to the right of the screen'
    assert abs(projected_y[1] - projected_y[0]) < 1e-12, '+x must not move up or down'
    assert projected_y[2] - projected_y[0] > 0, '+y must point to the top of the screen'
    assert abs(projected_x[2] - projected_x[0]) < 1e-12, '+y must not move left or right'


def test_the_projection_is_orthographic(drawn_octahedron):
    """A MATLAB axes is orthographic unless set otherwise: two points one above the other coincide on screen."""
    _, ax = drawn_octahedron
    projected_x, projected_y, _ = proj3d.proj_transform(
        np.array([0.5, 0.5]), np.array([0.5, 0.5]), np.array([0.9, -0.9]), ax.get_proj()
    )
    assert abs(projected_x[0] - projected_x[1]) < 1e-12
    assert abs(projected_y[0] - projected_y[1]) < 1e-12


def test_the_dot_at_the_centre_of_the_near_cell_is_drawn_over_it(drawn_octahedron):
    """The +z dot sits in front of its own white cell, so its pixel is black, not the cell's white."""
    figure, ax = drawn_octahedron
    dots = ax.lines[0]
    screen = ax.transData.transform(np.column_stack([dots.get_xdata(), dots.get_ydata()]))
    pixels = np.asarray(figure.canvas.buffer_rgba())
    column = int(np.floor(screen[4, 0]))
    row = pixels.shape[0] - 1 - int(np.floor(screen[4, 1]))
    assert np.all(pixels[row, column, :3] < 64), f'pixel {pixels[row, column]} at the +z dot is not black'


def test_the_marked_dots_are_the_near_hemisphere(drawn_octahedron):
    """The four dots on the rim and the +z dot are marked; the -z dot, hidden behind the sphere, is not."""
    _, ax = drawn_octahedron
    marked = np.asarray(ax.lines[0].get_markevery(), dtype=bool)
    np.testing.assert_array_equal(marked, [True, True, True, True, True, False])


def test_a_far_side_dot_outside_the_outline_of_the_tessellation_is_marked():
    """Below the equator but outside the outline of the cells, a dot has no cell in front of it."""

    # Ring lowered below the equator: the cells' outline from the camera is a square of half-side
    # under 0.62, and the ring's dots lie near radius 1 on the axes, outside it
    x, y, z = _octahedron(equator_height=-0.05)
    _, _, vorn, _ = voronoisphere(np.vstack([x, y, z]), compute_sangles=False)
    vertices = np.hstack(vorn)
    assert np.max(np.abs(vertices[:2, :])) < 0.62
    assert np.all(z[:4] < 0)

    # Draw it and read which dots are marked
    figure = plt.figure()
    ax = figure.add_subplot(projection='3d')
    grid_plot(x, y, z, vorn, ax=ax)
    marked = np.asarray(ax.lines[0].get_markevery(), dtype=bool)
    plt.close(figure)
    np.testing.assert_array_equal(marked, [True, True, True, True, True, False])


def test_no_dots_are_drawn_when_options_say_so():
    """options.dots=false: the cells are drawn, the dots line is not."""
    figure = plt.figure()
    ax = figure.add_subplot(projection='3d')
    x, y, z = _octahedron()
    grid_plot(x, y, z, options={'dots': False}, ax=ax)
    assert len(ax.lines) == 0
    assert len(ax.collections) == 6
    plt.close(figure)


def test_without_an_axes_it_draws_into_the_current_figure():
    """The .m draws into the current axes: a bare figure gains one 3-D axes, and a second call reuses it."""
    figure = plt.figure()
    x, y, z = _octahedron()
    grid_plot(x, y, z)
    grid_plot(x, y, z)
    assert len(figure.axes) == 1
    assert figure.axes[0].name == '3d'
    assert len(figure.axes[0].collections) == 12
    plt.close(figure)


def test_non_finite_coordinates_are_refused():
    """grumble: all elements of x, y, z must be numeric, real and finite."""
    x, y, z = _octahedron()
    x[0] = np.nan
    with pytest.raises(ValueError, match='must be numeric, real, and finite'):
        grid_plot(x, y, z, vorn=[np.zeros((3, 3))])


def test_coordinates_of_different_sizes_are_refused():
    """grumble: x, y, z must be vectors of the same size."""
    x, y, z = _octahedron()
    with pytest.raises(ValueError, match='same size'):
        grid_plot(x, y, z[:5], vorn=[np.zeros((3, 3))])


def test_tessera_not_in_a_list_are_refused():
    """grumble: vorn must be a list of Voronoi tessera, as the .m's must be a cell array."""
    x, y, z = _octahedron()
    with pytest.raises(ValueError, match='vorn must be a list'):
        grid_plot(x, y, z, vorn=(np.zeros((3, 3)),))
