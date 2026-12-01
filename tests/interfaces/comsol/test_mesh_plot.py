"""Tests for mesh_plot: the velocity arrows are MATLAB's autoscaled arrows stretched by qscale,
and on a three-dimensional axes the x and y limits fit what is drawn.

Target: src/spintropy/interfaces/comsol/mesh_plot.py

Measured on MATLAB R2025b: for quiver(x,y,u,v,s) the longest arrow is s times
sqrt((range(x)^2+range(y)^2)/N) long in data units, N being the number of points,
whatever the size of the vectors; the other arrows are in proportion. On a 4 by 3 grid
of spacing 2 (ranges 6 and 4) the longest arrow measured 2.08 for s=1 and 4.16 for s=2.

Measured on MATLAB R2025b: after mesh_plot draws on a three-dimensional axes, every
axis reads the tight limit method, and XLim and YLim are the extents of the drawn mesh
with no margin: on the chip mesh of the microfluidics examples, 286.902870371962 to
287.402870371962 mm and 576.011141309535 to 578.99647976785 mm. On such an axes the
port sets the x and y limits to the extents of what it has drawn, with no margin,
before it makes the aspect equal.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.quiver import Quiver

from spintropy import comsol_import, mesh_plot
from spintropy.demodata import demodata_path

# MATLAB R2025b, XLim and YLim after mesh_plot on the chip mesh of the microfluidics examples
MATLAB_CHIP_XLIM = (286.902870371962, 287.402870371962)
MATLAB_CHIP_YLIM = (576.011141309535, 578.99647976785)


def _spin_system(velocity_scale: float) -> dict:
    """A 4 by 3 grid of spacing 2, with one vector of the given length and the rest at half of it."""
    grid_x, grid_y = np.meshgrid(2.0 * np.arange(1, 5), 2.0 * np.arange(1, 4))
    x = grid_x.ravel()
    y = grid_y.ravel()
    u = np.full(x.size, 0.5 * velocity_scale)
    u[0] = velocity_scale
    line = np.array([0.0, 1.0])
    plot = {name: line for name in ('tri_a', 'tri_b', 'rec_a', 'rec_b', 'vor_a', 'vor_b')}
    return {'mesh': {'x': x, 'y': y, 'u': u, 'v': np.zeros(x.size), 'plot': plot}}


def _arrow_lengths(quiver_scale: float, velocity_scale: float) -> np.ndarray:
    """Draw the mesh and return each arrow's length in data units."""
    plt.close('all')
    spin_system = _spin_system(velocity_scale)
    axes = mesh_plot(spin_system, quiver_scale, False)
    quiver = [artist for artist in axes.collections if isinstance(artist, Quiver)][0]
    assert quiver.scale_units == 'xy'
    lengths = np.hypot(quiver.U, quiver.V) / quiver.scale
    plt.close('all')
    return lengths


@pytest.mark.parametrize(('quiver_scale', 'measured'), [(1.0, 2.08), (2.0, 4.16)])
def test_the_longest_arrow_is_qscale_times_the_matlab_autoscale(quiver_scale, measured):
    """The longest arrow matches what quiver drew on R2025b, to the pixel."""
    lengths = _arrow_lengths(quiver_scale, 1e-3)
    assert lengths.max() == pytest.approx(quiver_scale * np.sqrt(52.0 / 12.0), rel=1e-12)
    assert lengths.max() == pytest.approx(measured, rel=5e-3)


def test_the_arrows_do_not_depend_on_the_size_of_the_vectors():
    """Autoscale divides by the longest vector, so a thousandfold faster flow draws the same arrows."""
    assert _arrow_lengths(2.0, 1e-3) == pytest.approx(_arrow_lengths(2.0, 1.0), rel=1e-12)


def test_the_other_arrows_are_in_proportion():
    """The half-length vectors draw half-length arrows."""
    lengths = _arrow_lengths(1.0, 1e-3)
    assert lengths[1:] == pytest.approx(0.5 * lengths[0], rel=1e-12)


def _drawn_extent(x, y, u, v, quiver_scale, x_limits, y_limits, tail) -> tuple[float, float]:
    """Render the mesh on 1500 by 1500 pixels and return the extent, in data units, of the arrow leaving the tail."""
    from scipy import ndimage

    # Fill the figure with the axes, so that a pixel has a known length in data units
    plt.close('all')
    figure = plt.figure(figsize=(15, 15), dpi=100)
    axes = figure.add_axes([0, 0, 1, 1])
    line = np.array([0.0, 0.0])
    plot = {name: line for name in ('tri_a', 'tri_b', 'rec_a', 'rec_b', 'vor_a', 'vor_b')}
    mesh = {'x': np.array(x, dtype=float), 'y': np.array(y, dtype=float), 'plot': plot}
    mesh['u'] = np.array(u, dtype=float)
    mesh['v'] = np.array(v, dtype=float)
    mesh_plot({'mesh': mesh}, quiver_scale, False, ax=axes)
    axes.set_aspect('auto')
    axes.set_xlim(x_limits)
    axes.set_ylim(y_limits)
    axes.set_axis_off()
    figure.canvas.draw()
    pixels = np.asarray(figure.canvas.buffer_rgba())
    plt.close('all')

    # The pixels of the arrow colour, and the connected piece that holds the tail
    arrow_colour = np.array([0, 0.4470, 0.7410]) * 255
    is_arrow = np.max(np.abs(pixels[:, :, :3].astype(float) - arrow_colour), axis=2) < 60
    labels, _ = ndimage.label(is_arrow, structure=np.ones((3, 3)))
    x_per_pixel = (x_limits[1] - x_limits[0]) / 1500
    y_per_pixel = (y_limits[1] - y_limits[0]) / 1500
    tail_column = int((tail[0] - x_limits[0]) / x_per_pixel)
    tail_row = 1499 - int((tail[1] - y_limits[0]) / y_per_pixel)
    rows, columns = np.nonzero(labels == labels[tail_row, tail_column])
    return (np.ptp(columns) + 1) * x_per_pixel, (np.ptp(rows) + 1) * y_per_pixel


@pytest.mark.parametrize(('quiver_scale', 'measured'), [(1.0, 1.47), (2.0, 2.94)])
def test_a_drawn_horizontal_arrow_is_as_long_as_matlab_drew_it(quiver_scale, measured):
    """Six by two points, ranges 5 and 1: quiver's blue pixels measured these lengths on R2025b."""
    grid_x, grid_y = np.meshgrid(np.arange(1.0, 7.0), np.arange(1.0, 3.0))
    x = grid_x.ravel()
    y = grid_y.ravel()
    u = np.zeros(x.size)
    u[0] = 1.0
    x_limits = (x.min() - 3, x.max() + 7)
    y_limits = (y.min() - 3, y.max() + 7)
    length, _ = _drawn_extent(x, y, u, np.zeros(x.size), quiver_scale, x_limits, y_limits, (x[0] + 0.05, y[0]))
    assert length == pytest.approx(measured, rel=0.03)


@pytest.mark.parametrize(('quiver_scale', 'measured'), [(1.0, 3.1867), (2.0, 6.3467)])
def test_a_drawn_diagonal_arrow_is_as_long_as_matlab_drew_it(quiver_scale, measured):
    """The length of a vector is its hypotenuse: quiver drew u = v = 1 with these extents along both axes on R2025b."""
    x = [1.0, 5.0, 1.0, 5.0]
    y = [1.0, 1.0, 9.0, 9.0]
    u = [1.0, 0.0, 0.0, 0.0]
    extents = _drawn_extent(x, y, u, u, quiver_scale, (-5.0, 15.0), (-5.0, 15.0), (1.05, 1.05))
    assert extents[0] == pytest.approx(measured, rel=0.03)
    assert extents[1] == pytest.approx(measured, rel=0.03)


@pytest.mark.parametrize(('quiver_scale', 'measured'), [(1.0, 2.24), (2.0, 4.4667)])
def test_a_drawn_arrow_of_half_the_vector_is_half_as_long_as_matlab_drew_it(quiver_scale, measured):
    """A vector half the longest draws half the arrow: quiver's pixels measured these lengths on R2025b."""
    x = [1.0, 5.0, 1.0, 5.0]
    y = [1.0, 1.0, 9.0, 9.0]
    u = [1.0, 0.0, 0.5, 0.0]
    length, _ = _drawn_extent(x, y, u, [0.0] * 4, quiver_scale, (-5.0, 15.0), (-5.0, 15.0), (1.05, 9.0))
    assert length == pytest.approx(measured, rel=0.03)


def test_on_a_3d_axes_the_x_and_y_limits_are_the_extents_of_what_is_drawn():
    """No margin: the triangles, rectangles and cells reach the edges of the box, as they do in MATLAB's."""
    nan = np.nan
    plot = {
        'tri_a': np.array([1.0, 2.0, 1.5, 1.0, nan]),
        'tri_b': np.array([5.0, 5.0, 6.0, 5.0, nan]),
        'rec_a': np.array([0.5, 3.0, 3.0, 0.5, 0.5, nan]),
        'rec_b': np.array([4.0, 4.0, 4.5, 4.5, 4.0, nan]),
        'vor_a': np.array([1.2, 1.8, 1.5, 1.2, nan]),
        'vor_b': np.array([5.2, 5.2, 7.5, 5.2, nan]),
    }
    mesh = {'x': np.array([1.0, 2.0]), 'y': np.array([5.0, 6.0]), 'plot': plot}
    plt.close('all')
    figure = plt.figure()
    try:
        axes = figure.add_subplot(111, projection='3d')
        mesh_plot({'mesh': mesh}, 0, 0, ax=axes)
        x_limits = axes.get_xlim()
        y_limits = axes.get_ylim()
    finally:
        plt.close(figure)
    assert x_limits == (0.5, 3.0)
    assert y_limits == (4.0, 7.5)


def test_the_chip_mesh_takes_the_limits_matlab_gave_it():
    """The microfluidics examples' mesh, cropped and inactivated as they do it, against MATLAB R2025b's limits."""
    comsol = {'mesh_file': demodata_path('txt', 'chip_mesh.txt'), 'velo_file': demodata_path('txt', 'chip_velo.txt')}
    comsol['crop'] = [[286.8, 287.5], [576.0, 579.0]]
    # fmt: off
    comsol['inactivate'] = np.array([
        9, 10, 19, 30, 20, 25, 14, 13,
        3372, 3373, 3380, 3381, 3382,
        3386, 3169, 3185, 3201, 3054,
        3077, 3055, 3053, 3078, 3186,
        3168, 875, 899, 897, 877, 876,
        860, 858, 885, 859, 883]) - 1
    # fmt: on
    spin_system = {'mesh': comsol_import(comsol)}
    plt.close('all')
    figure = plt.figure()
    try:
        axes = figure.add_subplot(111, projection='3d')
        mesh_plot(spin_system, 0, 0, ax=axes)
        x_limits = axes.get_xlim()
        y_limits = axes.get_ylim()
    finally:
        plt.close(figure)
    assert x_limits == pytest.approx(MATLAB_CHIP_XLIM, rel=1e-14)
    assert y_limits == pytest.approx(MATLAB_CHIP_YLIM, rel=1e-14)


def _tick_label_sizes(axes) -> list[float]:
    """The size of the first major tick label on the x and on the y axis."""
    return [axis.get_major_ticks()[0].label1.get_fontsize() for axis in (axes.xaxis, axes.yaxis)]


def test_the_axis_labels_are_drawn_as_kxlabel_and_kylabel_draw_them():
    """mesh_plot.m labels its axes with kxlabel and kylabel, which also size the tick labels."""
    from spintropy import kxlabel, kylabel

    line = np.array([0.0, 1.0])
    plot = {name: line for name in ('tri_a', 'tri_b', 'rec_a', 'rec_b', 'vor_a', 'vor_b')}
    mesh = {'x': line, 'y': line, 'plot': plot}
    plt.close('all')
    figure = plt.figure()
    try:
        axes, labelled, plain = figure.subplots(1, 3)
        mesh_plot({'mesh': mesh}, 0, 0, ax=axes)
        kxlabel('X position, mm', ax=labelled)
        kylabel('Y position, mm', ax=labelled)
        plain.set_xlabel('X position, mm')
        plain.set_ylabel('Y position, mm')
        labels = (axes.get_xlabel(), axes.get_ylabel())
        sizes = _tick_label_sizes(axes)
        labelled_sizes = _tick_label_sizes(labelled)
        plain_sizes = _tick_label_sizes(plain)
    finally:
        plt.close(figure)
    assert labels == ('X position, mm', 'Y position, mm')
    assert sizes == labelled_sizes
    assert labelled_sizes != plain_sizes
