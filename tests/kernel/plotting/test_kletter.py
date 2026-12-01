"""Contract tests for src/spintropy/kernel/plotting/kletter.py.

`kletter.m` keeps the panel letter at the SAME ABSOLUTE offset -- 10 points --
from the left and the top edge of the rendered plot box, whatever the proportions of the
figure or of the axes. That is the claim these tests pin, and they pin it in
display units against the axes box, never against the fractions the function
itself computed, so that a wrong fraction cannot confirm itself.

Two measurements of the vertical offset are made. The first follows matplotlib's
own transform chain to the cap line. The second renders the figure with Agg and
finds the first row of ink of a capital `H`, which knows nothing about how
kletter reached its answer; it is allowed one pixel for antialiasing.

The label's gid is `kletter` -- the counterpart of `'Tag','kletter'` -- because
`fig2tiles` finds the letters by it after retiling. The cap line is reached
through a baseline anchor and an absolute shift rather than through a vertical
alignment keyword.
"""

from __future__ import annotations

import io
import pickle

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.textpath import text_to_path  # noqa: E402

from spintropy import kletter  # noqa: E402

# kletter.m: edge_offset=10, in points
EDGE_OFFSET_POINTS = 10

# Figure proportions and resolutions under which the offset must not move
FIGURE_GEOMETRIES = [
    pytest.param((8.0, 3.0), 100, id='wide-8x3in-100dpi'),
    pytest.param((3.0, 8.0), 100, id='tall-3x8in-100dpi'),
    pytest.param((5.0, 5.0), 200, id='square-5x5in-200dpi'),
]


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def _cap_height_pixels(fig: Figure) -> float:
    """Cap height of the bold 16 point label font, in display pixels."""
    _, glyph_height, glyph_descent = text_to_path.get_text_width_height_descent(
        'H', FontProperties(weight='bold', size=16), ismath=False
    )
    return (glyph_height - glyph_descent) * fig.dpi / 72


def _kletter_texts(fig: Figure) -> list[Text]:
    """Every text artist in the figure carrying the kletter tag."""
    return [artist for artist in fig.findobj(Text) if isinstance(artist, Text) and artist.get_gid() == 'kletter']


def _bare_axes(figsize: tuple[float, float], dpi: int) -> tuple[Figure, Axes]:
    """A figure with one axes that draws nothing but a white plot box."""
    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot()
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig, ax


def test_label_exists_in_house_style():
    """One bold 16 point text object holding the letter, on the current axes."""
    fig, ax = _bare_axes((6.4, 4.8), 100)
    kletter('a')
    assert len(ax.texts) == 1
    label = ax.texts[0]
    assert label.get_text() == 'a'
    assert label.get_fontweight() == 'bold'
    assert label.get_fontsize() == 16
    assert label.get_horizontalalignment() == 'left'


def test_label_carries_the_kletter_tag():
    """'Tag','kletter' survives as a gid that a figure-wide search finds."""
    fig, ax = _bare_axes((6.4, 4.8), 100)
    ax.text(0.5, 0.5, 'untagged')
    kletter('b')
    found = _kletter_texts(fig)
    assert len(found) == 1
    assert found[0].get_text() == 'b'
    assert found[0].axes is ax


@pytest.mark.parametrize(('figsize', 'dpi'), FIGURE_GEOMETRIES)
def test_left_edge_is_ten_points_from_the_box(figsize, dpi):
    """The text box's left edge sits 10 pt right of the plot box, at any proportions."""
    fig, ax = _bare_axes(figsize, dpi)
    kletter('a')
    fig.canvas.draw()
    extent = ax.texts[0].get_window_extent()
    offset_points = (extent.x0 - ax.bbox.x0) * 72 / fig.dpi
    assert offset_points == pytest.approx(EDGE_OFFSET_POINTS, abs=1e-9)


@pytest.mark.parametrize(('figsize', 'dpi'), FIGURE_GEOMETRIES)
def test_cap_line_is_ten_points_below_the_box_top(figsize, dpi):
    """Baseline plus cap height lands 10 pt below the plot box top, at any proportions."""
    fig, ax = _bare_axes(figsize, dpi)
    kletter('a')
    fig.canvas.draw()
    label = ax.texts[0]
    _, baseline_y = label.get_transform().transform(label.get_position())
    cap_line_y = baseline_y + _cap_height_pixels(fig)
    offset_points = (ax.bbox.y1 - cap_line_y) * 72 / fig.dpi
    assert offset_points == pytest.approx(EDGE_OFFSET_POINTS, abs=1e-9)


@pytest.mark.parametrize(('figsize', 'dpi'), FIGURE_GEOMETRIES)
def test_rendered_capital_starts_ten_points_below_the_box_top(figsize, dpi):
    """The first row of rendered ink of a capital letter is at the 10 pt cap line."""
    fig, ax = _bare_axes(figsize, dpi)
    kletter('H')
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    ink_rows = np.nonzero((pixels[:, :, 0] < 128).any(axis=1))[0]
    box_top_row = pixels.shape[0] - ax.bbox.y1
    expected_row = box_top_row + EDGE_OFFSET_POINTS * fig.dpi / 72
    assert ink_rows.size > 0
    assert abs(ink_rows.min() - expected_row) <= 1.0


def test_offset_is_measured_from_the_rendered_box_of_an_aspect_locked_axes():
    """tightPosition reads the box as drawn, which aspect='equal' shrinks."""
    fig, ax = _bare_axes((8.0, 3.0), 100)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    kletter('a')
    fig.canvas.draw()
    original_width = ax.get_position(original=True).width * fig.get_figwidth() * fig.dpi
    assert ax.bbox.width < 0.5 * original_width
    extent = ax.texts[0].get_window_extent()
    assert (extent.x0 - ax.bbox.x0) * 72 / fig.dpi == pytest.approx(EDGE_OFFSET_POINTS, abs=1e-9)


def test_offset_is_measured_in_the_parent_subfigure_of_the_axes():
    """An axes in a SubFigure: its position is a fraction of the subfigure, not of the figure.

    The subfigure covers 3/4 of the width and 2/3 of the height of the figure, so
    a box read through the root figure's transform instead of the subfigure's
    comes out too large in both directions and both offsets fall short of 10 pt.
    """
    fig = plt.figure(figsize=(8.0, 3.0), dpi=100)
    subfigs = fig.subfigures(2, 2, width_ratios=[1, 3], height_ratios=[1, 2])
    ax = subfigs[1, 1].add_subplot()
    ax.set_xticks([])
    ax.set_yticks([])
    kletter('a', ax=ax)
    fig.canvas.draw()
    label = ax.texts[0]
    extent = label.get_window_extent()
    _, baseline_y = label.get_transform().transform(label.get_position())
    left_offset_points = (extent.x0 - ax.bbox.x0) * 72 / fig.dpi
    top_offset_points = (ax.bbox.y1 - (baseline_y + _cap_height_pixels(fig))) * 72 / fig.dpi
    assert ax.get_figure(root=False) is not fig
    assert left_offset_points == pytest.approx(EDGE_OFFSET_POINTS, abs=1e-9)
    assert top_offset_points == pytest.approx(EDGE_OFFSET_POINTS, abs=1e-9)


def test_label_is_stored_as_a_fraction_of_the_plot_box():
    """The anchor is the .m's normalised position: 10/width and 1-10/height, in points."""
    fig, ax = _bare_axes((7.0, 2.5), 120)
    kletter('a')
    label = ax.texts[0]
    box_width_points = ax.bbox.width * 72 / fig.dpi
    box_height_points = ax.bbox.height * 72 / fig.dpi
    label_x, label_y = label.get_position()
    assert label_x == pytest.approx(EDGE_OFFSET_POINTS / box_width_points, rel=1e-12)
    assert label_y == pytest.approx(1 - EDGE_OFFSET_POINTS / box_height_points, rel=1e-12)


def test_label_follows_the_axes_when_the_figure_is_resized():
    """After a resize the letter keeps its fraction of the box, not its offset."""
    fig, ax = _bare_axes((6.0, 3.0), 100)
    kletter('a')
    label = ax.texts[0]
    fraction_before = label.get_position()
    fig.set_size_inches(12.0, 6.0)
    fig.canvas.draw()
    extent = label.get_window_extent()
    assert label.get_position() == fraction_before
    assert (extent.x0 - ax.bbox.x0) / ax.bbox.width == pytest.approx(fraction_before[0], rel=1e-9)


def test_default_is_the_current_axes():
    """gca in the .m: the letter goes on the axes made current last."""
    fig = plt.figure()
    left = fig.add_subplot(1, 2, 1)
    right = fig.add_subplot(1, 2, 2)
    plt.sca(left)
    kletter('a')
    assert len(left.texts) == 1
    assert len(right.texts) == 0


def test_explicit_axes_overrides_the_current_axes():
    """The optional ax argument draws on the axes named, not on gca."""
    fig = plt.figure()
    left = fig.add_subplot(1, 2, 1)
    right = fig.add_subplot(1, 2, 2)
    plt.sca(right)
    kletter('a', ax=left)
    assert len(left.texts) == 1
    assert len(right.texts) == 0


def test_tag_and_letter_survive_pickling():
    """fig2tiles reads pickled figures, so the tag must survive a round trip."""
    fig, ax = _bare_axes((6.4, 4.8), 100)
    kletter('c')
    buffer = io.BytesIO()
    pickle.dump(fig, buffer)
    buffer.seek(0)
    restored = pickle.load(buffer)
    found = _kletter_texts(restored)
    assert [label.get_text() for label in found] == ['c']


@pytest.mark.parametrize(
    'letter_label',
    [
        pytest.param('ab', id='two-characters'),
        pytest.param('', id='empty-string'),
        pytest.param(1, id='integer'),
        pytest.param(None, id='none'),
        pytest.param(['a'], id='list'),
        pytest.param(b'a', id='bytes'),
    ],
)
def test_grumble_refuses_anything_but_one_character(letter_label):
    """ischar and isscalar: a one-element character string, nothing else."""
    with pytest.raises(ValueError, match=r'^letter_label must be a one-element character string\.$'):
        kletter(letter_label)


def test_grumble_runs_before_any_axes_is_created():
    """grumble precedes gca in the .m, so a refused call opens no figure and adds no axes.

    Every figure is closed first, and the figure checked second is one this test
    opened with no axes, so a gca moved ahead of the grumble is caught whatever
    earlier tests left open: an open figure that already has an axes would absorb
    the gca without changing any count.
    """
    plt.close('all')
    with pytest.raises(ValueError):
        kletter('ab')
    assert plt.get_fignums() == []
    fig = plt.figure()
    with pytest.raises(ValueError):
        kletter('ab')
    assert plt.get_fignums() == [fig.number]
    assert fig.axes == []
