"""Tests for kernel/plotting/mri_2d_plot.py: the image extents and the axis limits it draws.

The phase-encode axis of the ``'k-space'`` plot spans
``[-max_freq_1, +max_freq_1]/(2*pi)``, not ``[-max_freq_1/2, +max_freq_1/2]/(2*pi)``.

The identity behind it comes from the ``'image'`` branch of the same function.
There the field of view is ``N1*pi/max_freq_1`` along the phase-encode
dimension and ``N2*2*pi/max_freq_2`` along the readout one. The full k-space
widths are ``max_freq_1/pi`` and ``max_freq_2/(2*pi)``, so the field of view
times the k-space width is the point count in BOTH dimensions. The half-width
phase-encode axis would give half the point count.

The .m ends with ``axis equal; xlim tight; ylim tight``: the limits are the
image's edges, y runs downwards as imagesc leaves it, and the axes box, not the
limits, gives way to keep the data units equal. It calls no layout function, so
each box is fitted into the subplot cell the figure gives it.

Coverage: SCOPE31-PARTIAL -- the image extents of all three branches, the axis
limits and direction, the aspect, the absence of a colourbar, the figure's
layout, which the helper leaves alone, and the axis labels: the .m's text,
drawn by kxlabel and kylabel, which set the text sizes of the axes. The colour
map and the grumbler are not covered here.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy import kfigure, kxlabel, kylabel, mri_2d_plot, scale_figure, spin

PARAMETERS = {
    'spins': ['1H'],
    'pe_grad_amp': 0.01,
    'pe_grad_dur': 1e-3,
    'ro_grad_amp': 0.02,
    'ro_grad_dur': 1e-3,
}

# A non-square image, so that a transposed axis cannot hide
N1, N2 = 4, 6


@pytest.fixture(autouse=True)
def _close_figures():
    """Close every figure after each test."""
    yield
    plt.close('all')


def _raw_extent(data, method):
    """Plot on a fresh axes and return the image extent (left, right, bottom, top), pixel edges."""
    plt.figure()
    mri_2d_plot(data, dict(PARAMETERS), method)
    return plt.gca().images[0].get_extent()


def _extent(data, method):
    """Return the coordinates of the CENTRES of the corner pixels, which imagesc's axis arguments name."""
    left, right, bottom, top = _raw_extent(data, method)
    half_x = (right - left) / data.shape[1] / 2
    half_y = (bottom - top) / data.shape[0] / 2
    return left + half_x, right - half_x, bottom - half_y, top + half_y


def test_mri_2d_plot_kspace_k1_spans_full_max_freq():
    """The phase-encode k axis runs from -max_freq_1 to +max_freq_1, over 2*pi."""
    _, gamma, _ = spin('1H')
    max_freq_1 = gamma * PARAMETERS['pe_grad_dur'] * PARAMETERS['pe_grad_amp']
    max_freq_2 = gamma * PARAMETERS['ro_grad_dur'] * PARAMETERS['ro_grad_amp']

    rng = np.random.default_rng(3)
    kspace = rng.standard_normal((N1, N2)) + 1j * rng.standard_normal((N1, N2))
    left, right, bottom, top = _extent(kspace, 'k-space')

    # imshow extent is [k2 low, k2 high, k1 high, k1 low]
    assert top == pytest.approx(-max_freq_1 / (2 * np.pi), rel=1e-14)
    assert bottom == pytest.approx(+max_freq_1 / (2 * np.pi), rel=1e-14)
    assert left == pytest.approx(-max_freq_2 / 2 / (2 * np.pi), rel=1e-14)
    assert right == pytest.approx(+max_freq_2 / 2 / (2 * np.pi), rel=1e-14)


def test_mri_2d_plot_fov_times_k_width_is_npts():
    """Field of view times k-space width is the point count along each dimension."""
    image = np.random.default_rng(5).standard_normal((N1, N2))

    fov2_lo, fov2_hi, fov1_hi, fov1_lo = _extent(image, 'image')
    k2_lo, k2_hi, k1_hi, k1_lo = _extent(image, 'k-space')

    assert abs(fov1_hi - fov1_lo) * abs(k1_hi - k1_lo) == pytest.approx(N1, rel=1e-12)
    assert abs(fov2_hi - fov2_lo) * abs(k2_hi - k2_lo) == pytest.approx(N2, rel=1e-12)


def test_the_phantom_pixel_centres_sit_at_the_ends_of_the_axis():
    """imagesc puts the first and last pixel centres at the two given limits: rows at -2, -2/3, 2/3, 2."""
    phantom = np.arange(16.0).reshape(4, 4)
    plt.figure()
    mri_2d_plot(phantom, {'dims': [4, 4]}, 'phantom')
    left, right, bottom, top = plt.gca().images[0].get_extent()
    pitch = (right - left) / 4
    np.testing.assert_allclose(pitch, 4 / 3)
    np.testing.assert_allclose([left, right], [-2 - 2 / 3, 2 + 2 / 3])
    np.testing.assert_allclose([top, bottom], [-2 - 2 / 3, 2 + 2 / 3])
    np.testing.assert_allclose(top + (bottom - top) / 4 / 2, -2)


def test_a_single_pixel_axis_keeps_its_given_ends():
    """With one pixel there is no pitch to pad by, so the extent is the given limits."""
    plt.figure()
    mri_2d_plot(np.ones((1, 1)), {'dims': [4, 4]}, 'phantom')
    np.testing.assert_allclose(plt.gca().images[0].get_extent(), [-2, 2, 2, -2])


def _corner_centres(rows, columns, method, parameters):
    """Draw a rows x columns image and return the x and y of the centres of its first and last pixels."""
    plt.figure()
    mri_2d_plot(np.arange(float(rows * columns)).reshape(rows, columns), parameters, method)
    left, right, bottom, top = plt.gca().images[0].get_extent()
    half_x = (right - left) / columns / 2
    half_y = (bottom - top) / rows / 2
    return [left + half_x, right - half_x], [top + half_y, bottom - half_y]


def test_each_axis_of_a_non_square_phantom_has_its_own_pitch():
    """A 5 x 3 image of dims [4, 8] has its corner pixel centres at +-4 across and +-2 down, first row on top."""
    x_centres, y_centres = _corner_centres(5, 3, 'phantom', {'dims': [4, 8]})
    np.testing.assert_allclose(x_centres, [-4, 4])
    np.testing.assert_allclose(y_centres, [-2, 2])


def test_the_image_branch_puts_its_corner_pixel_centres_at_the_field_of_view():
    """mri_2d_plot.m's fov1 is rows*pi/max_freq and fov2 columns*2*pi/max_freq; imagesc centres the corners there."""
    rows, columns = 5, 3
    _, gamma, _ = spin('1H')
    fov1 = rows * np.pi / (gamma * PARAMETERS['pe_grad_dur'] * PARAMETERS['pe_grad_amp'])
    fov2 = columns * 2 * np.pi / (gamma * PARAMETERS['ro_grad_dur'] * PARAMETERS['ro_grad_amp'])
    x_centres, y_centres = _corner_centres(rows, columns, 'image', dict(PARAMETERS))
    np.testing.assert_allclose(x_centres, [-fov2 / 2, fov2 / 2])
    np.testing.assert_allclose(y_centres, [-fov1 / 2, fov1 / 2])


def test_the_k_space_branch_puts_its_corner_pixel_centres_at_the_k_limits():
    """mri_2d_plot.m's k1 runs over +-max_freq_1/(2*pi) and its k2 over +-max_freq_2/(4*pi)."""
    _, gamma, _ = spin('1H')
    max_freq_1 = gamma * PARAMETERS['pe_grad_dur'] * PARAMETERS['pe_grad_amp']
    max_freq_2 = gamma * PARAMETERS['ro_grad_dur'] * PARAMETERS['ro_grad_amp']
    x_centres, y_centres = _corner_centres(5, 3, 'k-space', dict(PARAMETERS))
    np.testing.assert_allclose(x_centres, [-max_freq_2 / (4 * np.pi), max_freq_2 / (4 * np.pi)])
    np.testing.assert_allclose(y_centres, [-max_freq_1 / (2 * np.pi), max_freq_1 / (2 * np.pi)])


# A wide image, far from the default axes box's 4:3, so that limits widened to fill the box would show
WIDE_ROWS, WIDE_COLUMNS = 3, 12
WIDE_PARAMETERS = dict(PARAMETERS, dims=[0.1, 0.4])


def _drawn_axes(data, parameters, method):
    """Draw on a fresh figure, render it once, as a saved figure is, and return the axes and the image extent."""
    figure = plt.figure()
    mri_2d_plot(data, parameters, method)
    figure.canvas.draw()
    axes = plt.gca()
    return axes, axes.images[0].get_extent()


@pytest.mark.parametrize('method', ['image', 'phantom', 'k-space'])
def test_the_axis_limits_are_the_image_edges_with_the_first_row_on_top(method):
    """axis equal, then xlim tight and ylim tight: the limits stay on the image's edges, and y runs downwards."""
    axes, (left, right, bottom, top) = _drawn_axes(np.ones((WIDE_ROWS, WIDE_COLUMNS)), WIDE_PARAMETERS, method)
    np.testing.assert_allclose(axes.get_xlim(), [left, right], rtol=1e-12)
    np.testing.assert_allclose(axes.get_ylim(), [bottom, top], rtol=1e-12)
    assert not axes.xaxis_inverted()
    assert axes.yaxis_inverted()


@pytest.mark.parametrize('method', ['image', 'phantom', 'k-space'])
def test_the_box_shrinks_to_give_equal_data_units(method):
    """With both limits pinned, axis equal is kept by the axes box: one data unit spans as many pixels on x as on y."""
    axes, _ = _drawn_axes(np.ones((WIDE_ROWS, WIDE_COLUMNS)), WIDE_PARAMETERS, method)
    assert axes.get_aspect() == 1.0
    assert axes.get_adjustable() == 'box'
    box = axes.get_window_extent()
    pixels_per_unit_x = box.width / abs(np.diff(axes.get_xlim())[0])
    pixels_per_unit_y = box.height / abs(np.diff(axes.get_ylim())[0])
    assert pixels_per_unit_x == pytest.approx(pixels_per_unit_y, rel=1e-9)


def test_a_negative_readout_gradient_flips_the_image_and_not_the_axis():
    """A reversed x coordinate pair flips imagesc's image; the x axis still runs left to right, y still downwards."""
    parameters = dict(WIDE_PARAMETERS, ro_grad_amp=-0.02)
    axes, (left, right, bottom, top) = _drawn_axes(np.ones((WIDE_ROWS, WIDE_COLUMNS)), parameters, 'image')
    assert left > right
    np.testing.assert_allclose(axes.get_xlim(), [right, left], rtol=1e-12)
    assert not axes.xaxis_inverted()
    assert axes.yaxis_inverted()


def test_no_colourbar_is_drawn():
    """The .m draws no colourbar, so the figure holds the image's axes alone."""
    figure = plt.figure()
    mri_2d_plot(np.ones((WIDE_ROWS, WIDE_COLUMNS)), WIDE_PARAMETERS, 'phantom')
    assert len(figure.axes) == 1


# matplotlib's own text sizes, whatever an earlier test left in rcParams
MATPLOTLIB_TEXT_SIZES = {
    'font.size': 10.0,
    'xtick.labelsize': 'medium',
    'ytick.labelsize': 'medium',
    'axes.labelsize': 'medium',
}

# The text of the .m's kxlabel and kylabel calls, method by method
AXIS_LABELS = {
    'image': ('FOV2, m', 'FOV1, m'),
    'phantom': ('FOV2, m', 'FOV1, m'),
    'k-space': ('$k_2$, rad/m', '$k_1$, rad/m'),
}


def _text_sizes(axes):
    """The sizes, in points, of a drawn axes' x tick labels, its y tick labels and its two axis labels."""
    axes.figure.canvas.draw()
    return (
        {label.get_fontsize() for label in axes.get_xticklabels()},
        {label.get_fontsize() for label in axes.get_yticklabels()},
        axes.xaxis.label.get_fontsize(),
        axes.yaxis.label.get_fontsize(),
    )


def _labelled_reference(by_the_helpers):
    """The text sizes of a fresh axes holding one line, labelled by kxlabel and kylabel or by matplotlib."""

    # One line on a fresh axes
    figure = plt.figure()
    axes = figure.add_subplot()
    axes.plot([0.0, 1.0], [0.0, 1.0])

    # Its labels, through the helpers or through matplotlib's own setters
    if by_the_helpers:
        kxlabel('x', ax=axes)
        kylabel('y', ax=axes)
    else:
        axes.set_xlabel('x')
        axes.set_ylabel('y')

    # The sizes once drawn
    sizes = _text_sizes(axes)
    plt.close(figure)
    return sizes


@pytest.mark.parametrize('method', ['image', 'phantom', 'k-space'])
def test_the_axes_are_labelled_by_kxlabel_and_kylabel(method):
    """mri_2d_plot.m labels the axes with kxlabel and kylabel: the .m's text, at the sizes the helpers set."""
    with matplotlib.rc_context(MATPLOTLIB_TEXT_SIZES):
        by_the_helpers = _labelled_reference(True)
        by_matplotlib = _labelled_reference(False)
        axes, _ = _drawn_axes(np.ones((WIDE_ROWS, WIDE_COLUMNS)), WIDE_PARAMETERS, method)
        drawn = _text_sizes(axes)

    # The helpers set sizes of their own, so the two ways of labelling can be told apart
    assert by_the_helpers != by_matplotlib

    # The .m's text, drawn as the helpers label an axes
    assert (axes.get_xlabel(), axes.get_ylabel()) == AXIS_LABELS[method]
    assert drawn == by_the_helpers


# The subplot parameters, in the order Figure.subplots_adjust takes them
SUBPLOT_PARAMETERS = ('left', 'bottom', 'right', 'top', 'wspace', 'hspace')

# A square phantom beside two taller ones, as a recorded image sits beside its phantoms
SQUARE_DIMS, TALL_DIMS = [1.0, 1.0], [1.2, 1.0]


def _three_panels(figure):
    """Draw a square phantom and two taller ones into subplot(1, 3, k) of the figure, and render it once."""
    for index, dims in enumerate([SQUARE_DIMS, TALL_DIMS, TALL_DIMS], start=1):
        plt.subplot(1, 3, index)
        mri_2d_plot(np.ones((6, 6)), {'dims': dims}, 'phantom')
    figure.canvas.draw()
    return figure.axes


def test_the_subplot_parameters_are_left_as_the_figure_had_them():
    """The .m calls no layout function, so a figure without a layout engine keeps its own subplot parameters."""
    figure = plt.figure(figsize=(15, 5))
    before = {name: getattr(figure.subplotpars, name) for name in SUBPLOT_PARAMETERS}
    _three_panels(figure)
    after = {name: getattr(figure.subplotpars, name) for name in SUBPLOT_PARAMETERS}
    assert after == before
    assert figure.get_layout_engine() is None


def test_a_kfigure_keeps_its_layout_engine():
    """A figure opened with kfigure() is laid out by its own engine when it is drawn, after every panel is in."""
    figure = kfigure()
    scale_figure(np.array([2.5, 1.0]))
    engine = figure.get_layout_engine()
    _three_panels(figure)
    assert figure.get_layout_engine() is engine


def test_each_box_is_fitted_into_its_own_subplot_cell():
    """In subplot(1, 3, k) cells taller than wide, a square image fills its cell's width and is shorter than a tall one.

    The default cells of a 15 x 5 inch figure are about 1.13 times as tall as they are wide. The square image is
    then limited by its cell's width, the 1.2 : 1 images by their cells' height, so the square box is the shorter.
    """
    figure = plt.figure(figsize=(15, 5))
    square, tall, _ = _three_panels(figure)
    width, height = figure.get_size_inches()
    square_cell, square_box = square.get_position(original=True), square.get_position()
    tall_cell, tall_box = tall.get_position(original=True), tall.get_position()
    assert square_cell.height * height > 1.1 * square_cell.width * width
    assert square_box.width == pytest.approx(square_cell.width, rel=1e-9)
    assert square_box.height * height == pytest.approx(square_box.width * width, rel=1e-9)
    assert tall_box.height == pytest.approx(tall_cell.height, rel=1e-9)
    assert square_box.height < 0.95 * tall_box.height
