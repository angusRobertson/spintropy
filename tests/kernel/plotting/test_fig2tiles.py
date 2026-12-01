"""Panel-letter and move tests for src/spintropy/kernel/plotting/fig2tiles.py.

`fig2tiles.m` finds every text object tagged `kletter` in the merged figure,
deletes it, and draws it again with `kletter` on the axes it belonged to -- so
a lettered source figure keeps its letters, and the letters sit 10 points from
the corner of the RETILED plot box rather than at whatever fraction of the
source figure's box they were computed for.

`fig2tiles` finds the letters by gid, which is how `kletter.py` carries
`'Tag','kletter'`. Each of the four branches in which `fig2tiles` classifies a
source figure is exercised: one root gridspec, several root gridspecs stacked
into one tile, axes placed side by side by raw position, and overlaid axes. In
every one the offset assertion is made in display pixels against the axes box
the letter ended up on.

A letter on an inset (child) axes is exercised separately. `Artist.findobj`
reaches it, but that axes is not in the figure's axes stack, so it cannot be
made current; the letter is redrawn on it through `kletter`'s `ax` argument.

Source figures are pickled into a fresh directory under the repository's
`tmp/`, never through `tmp_path`, which can resolve under `/tmp`.

The last tests pin what a moved axes keeps: its limits, its data limits, and
transforms that measure the merged figure, in each of the same four branches.

Coverage: SCOPE31-PARTIAL -- this pins the panel-letter re-application and
the move of an axes between figures, and nothing else. It is not
full coverage of src/spintropy/kernel/plotting/fig2tiles.py.
"""

from __future__ import annotations

import pickle
import shutil
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.textpath import text_to_path  # noqa: E402

from spintropy import fig2tiles, kletter  # noqa: E402

# kletter.m: edge_offset=10, in points
EDGE_OFFSET_POINTS = 10

# Repository scratch tier; the project keeps scratch files out of /tmp
SCRATCH_ROOT = Path(__file__).resolve().parents[3] / 'tmp'


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


@pytest.fixture
def scratch_dir() -> Iterator[Path]:
    """A fresh directory under the repository tmp/ for pickled source figures."""
    SCRATCH_ROOT.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='fig2tiles-', dir=SCRATCH_ROOT))
    yield scratch
    shutil.rmtree(scratch, ignore_errors=True)


def _kletter_texts(fig: Figure) -> list[Text]:
    """Every text artist in the figure carrying the kletter tag."""
    return [artist for artist in fig.findobj(Text) if isinstance(artist, Text) and artist.get_gid() == 'kletter']


def _cap_height_pixels(fig: Figure) -> float:
    """Cap height of the bold 16 point label font, in display pixels."""
    _, glyph_height, glyph_descent = text_to_path.get_text_width_height_descent(
        'H', FontProperties(weight='bold', size=16), ismath=False
    )
    return (glyph_height - glyph_descent) * fig.dpi / 72


def _gridspec_panels(fig: Figure, letters: str) -> None:
    """Axes placed by add_subplot, one per letter, in a single row."""
    for n, letter in enumerate(letters):
        ax = fig.add_subplot(1, len(letters), n + 1)
        ax.plot([0, 1], [0, 1])
        kletter(letter, ax=ax)


def _two_gridspec_panels(fig: Figure, letters: str) -> None:
    """Axes placed by add_subplot under two grid geometries, so two root gridspecs."""
    geometries = [(1, 2, 1), (2, 2, 4)]
    for letter, geometry in zip(letters, geometries, strict=True):
        ax = fig.add_subplot(*geometry)
        ax.plot([0, 1], [0, 1])
        kletter(letter, ax=ax)


def _positioned_panels(fig: Figure, letters: str) -> None:
    """Axes placed side by side by raw figure position, one per letter."""
    width = 0.8 / len(letters)
    for n, letter in enumerate(letters):
        ax = fig.add_axes((0.1 + n * width + 0.05 * width, 0.15, 0.9 * width, 0.7))
        ax.plot([0, 1], [1, 0])
        kletter(letter, ax=ax)


def _overlaid_panels(fig: Figure, letters: str) -> None:
    """Axes placed by raw position so that every one overlaps the first."""
    for n, letter in enumerate(letters):
        ax = fig.add_axes((0.15 + 0.1 * n, 0.15 + 0.1 * n, 0.6, 0.6))
        ax.plot([0, 1], [0, 1])
        kletter(letter, ax=ax)


def _write_source_figure(path: Path, builder: Callable[[Figure, str], None], letters: str) -> str:
    """Builds, pickles and closes one source figure; returns its file name."""
    fig = plt.figure(figsize=(4.0, 3.0), dpi=100)
    builder(fig, letters)
    with open(path, 'wb') as fig_file:
        pickle.dump(fig, fig_file)
    plt.close(fig)
    return str(path)


LAYOUTS = [
    pytest.param(_gridspec_panels, id='gridspec-layout'),
    pytest.param(_two_gridspec_panels, id='two-gridspec-layouts'),
    pytest.param(_positioned_panels, id='side-by-side-positions'),
    pytest.param(_overlaid_panels, id='overlaid-positions'),
]


@pytest.mark.parametrize('builder', LAYOUTS)
def test_lettered_figures_keep_their_letters_after_retiling(scratch_dir, builder):
    """Every source letter reappears exactly once, on its own retiled axes."""
    fig_files = [
        _write_source_figure(scratch_dir / 'left.fig', builder, 'ab'),
        _write_source_figure(scratch_dir / 'right.fig', builder, 'cd'),
    ]
    fig_obj, _ = fig2tiles(fig_files, [1000, 400])
    labels = _kletter_texts(fig_obj)
    assert sorted(label.get_text() for label in labels) == ['a', 'b', 'c', 'd']
    for label in labels:
        assert label.axes in fig_obj.axes
        assert label.get_figure(root=True) is fig_obj
    assert len({id(label.axes) for label in labels}) == 4
    for ax in fig_obj.axes:
        assert sum(label.axes is ax for label in labels) <= 1


@pytest.mark.parametrize('builder', LAYOUTS)
def test_retiled_letters_sit_ten_points_from_the_retiled_box(scratch_dir, builder):
    """kletter's offsets hold against the merged figure's boxes, not the source's."""
    fig_files = [
        _write_source_figure(scratch_dir / 'left.fig', builder, 'ab'),
        _write_source_figure(scratch_dir / 'right.fig', builder, 'cd'),
    ]
    fig_obj, _ = fig2tiles(fig_files, [1000, 400])
    fig_obj.canvas.draw()
    cap_height = _cap_height_pixels(fig_obj)
    labels = _kletter_texts(fig_obj)
    assert len(labels) == 4
    for label in labels:
        box = label.axes.bbox
        extent = label.get_window_extent()
        _, baseline_y = label.get_transform().transform(label.get_position())
        left_offset_points = (extent.x0 - box.x0) * 72 / fig_obj.dpi
        top_offset_points = (box.y1 - (baseline_y + cap_height)) * 72 / fig_obj.dpi
        assert left_offset_points == pytest.approx(EDGE_OFFSET_POINTS, abs=1e-9)
        assert top_offset_points == pytest.approx(EDGE_OFFSET_POINTS, abs=1e-9)


def test_unlettered_figures_gain_no_letters(scratch_dir):
    """The re-application only redraws letters that were already there."""
    fig_files = []
    for name in ('left', 'right'):
        fig = plt.figure(figsize=(4.0, 3.0), dpi=100)
        fig.add_subplot().plot([0, 1], [0, 1])
        fig_path = scratch_dir / f'{name}.fig'
        with open(fig_path, 'wb') as fig_file:
            pickle.dump(fig, fig_file)
        plt.close(fig)
        fig_files.append(str(fig_path))
    fig_obj, _ = fig2tiles(fig_files, [800, 300])
    assert _kletter_texts(fig_obj) == []


def test_merged_figure_is_current_on_return(scratch_dir):
    """fig2tiles returns with the merged figure current, as the .m leaves it.

    This does not isolate `plt.figure(fig_obj)`, the counterpart of
    set(groot,'CurrentFigure',fig_obj): kfigure already made the merged figure
    current, and closing each unpickled source figure hands pyplot's focus back
    to it, so the assertion holds with that line removed too.
    """
    fig_files = [
        _write_source_figure(scratch_dir / 'left.fig', _gridspec_panels, 'a'),
        _write_source_figure(scratch_dir / 'right.fig', _gridspec_panels, 'b'),
    ]
    fig_obj, _ = fig2tiles(fig_files, [800, 300])
    assert plt.gcf() is fig_obj


def _first_panel_lettered(fig: Figure, letters: str) -> None:
    """Two axes placed by add_subplot, with a letter on the first one only."""
    for n in range(2):
        ax = fig.add_subplot(1, 2, n + 1)
        ax.plot([0, 1], [0, 1])
    kletter(letters, ax=fig.axes[0])


def test_current_axes_is_the_last_relettered_axes(scratch_dir):
    """fig2tiles' re-application loop leaves the axes of the last letter it visits current.

    This pins fig2tiles' own loop, not MATLAB parity. Which letter is visited last
    depends on the order the letters are found in: here that is matplotlib's
    `findobj` order, depth-first over the figure's children. The order of MATLAB's
    `findobj` results was not compared, so which axes R2026a leaves current after
    set(fig_obj,'CurrentAxes',ancestor(...)) is not known.

    The last axes moved into the merged figure carries no letter, so it is the
    current axes unless the re-application loop makes another one current.
    """
    fig_files = [
        _write_source_figure(scratch_dir / 'left.fig', _first_panel_lettered, 'a'),
        _write_source_figure(scratch_dir / 'right.fig', _first_panel_lettered, 'b'),
    ]
    fig_obj, _ = fig2tiles(fig_files, [1000, 400])
    labels = _kletter_texts(fig_obj)
    assert [label.get_text() for label in labels] == ['a', 'b']
    assert fig_obj.axes[-1] is not labels[-1].axes
    assert fig_obj.gca() is labels[-1].axes


def _inset_lettered_panel(fig: Figure, letters: str) -> None:
    """One axes placed by add_subplot, with the letter on an inset axes inside it."""
    ax = fig.add_subplot()
    ax.plot([0, 1], [0, 1])
    inset_ax = ax.inset_axes((0.5, 0.1, 0.4, 0.4))
    inset_ax.plot([0, 1], [1, 0])
    kletter(letters, ax=inset_ax)


def test_letters_on_inset_axes_are_reapplied_to_the_inset(scratch_dir):
    """A letter on a child axes is redrawn on that axes, and the merge does not raise.

    `Figure.sca` refuses an axes that is not in the figure's axes stack, which an
    inset axes is not. The letter's figure is the merged one, as its inset's is.
    """
    fig_files = [
        _write_source_figure(scratch_dir / 'left.fig', _inset_lettered_panel, 'a'),
        _write_source_figure(scratch_dir / 'right.fig', _inset_lettered_panel, 'b'),
    ]
    fig_obj, _ = fig2tiles(fig_files, [1000, 400])
    labels = _kletter_texts(fig_obj)
    assert sorted(label.get_text() for label in labels) == ['a', 'b']
    inset_axes = [child for ax in fig_obj.axes for child in ax.child_axes]
    assert len(inset_axes) == 2
    for label in labels:
        assert label.axes not in fig_obj.axes
        assert any(label.axes is child for child in inset_axes)
        assert len(label.axes.texts) == 1
        assert label.get_figure(root=True) is fig_obj


# What a moved axes must keep: the view of its data, and the transforms its
# artists were created with, now measuring the merged figure. Each layout below
# plots one line per axes over limits that matplotlib would not pick by itself.
_LINE_X = [2.0, 10.0]
_LINE_Y = [5.0, 25.0]
_LINE_XLIM = (0.0, 20.0)
_LINE_YLIM = (-10.0, 30.0)


def _plain_axes_content(ax) -> None:
    """One line, one text in axes fractions and fixed limits."""
    ax.plot(_LINE_X, _LINE_Y)
    ax.text(0.25, 0.75, 'marker', transform=ax.transAxes)
    ax.set_xlim(_LINE_XLIM)
    ax.set_ylim(_LINE_YLIM)


def _one_gridspec(fig: Figure) -> None:
    """Two axes placed by add_subplot, for the single-root-gridspec branch."""
    for n in range(2):
        _plain_axes_content(fig.add_subplot(1, 2, n + 1))


def _two_gridspecs(fig: Figure) -> None:
    """Two axes under two grid geometries, for the several-root-gridspecs branch."""
    for geometry in [(1, 2, 1), (2, 2, 4)]:
        _plain_axes_content(fig.add_subplot(*geometry))


def _side_by_side(fig: Figure) -> None:
    """Two axes placed by raw position, for the geometric branch."""
    for n in range(2):
        _plain_axes_content(fig.add_axes((0.1 + 0.45 * n, 0.15, 0.35, 0.7)))


def _overlaid(fig: Figure) -> None:
    """Two axes placed by raw position that overlap, for the overlay branch."""
    for n in range(2):
        _plain_axes_content(fig.add_axes((0.15 + 0.1 * n, 0.15 + 0.1 * n, 0.6, 0.6)))


MOVE_LAYOUTS = [
    pytest.param(_one_gridspec, id='gridspec-layout'),
    pytest.param(_two_gridspecs, id='two-gridspec-layouts'),
    pytest.param(_side_by_side, id='side-by-side-positions'),
    pytest.param(_overlaid, id='overlaid-positions'),
]


def _merge(scratch_dir: Path, builder: Callable[[Figure], None], source_dpi: float = 100) -> Figure:
    """Merges two source figures from one builder at [1000, 400] and draws the result once."""
    fig_files = []
    for name in ('left', 'right'):
        fig = plt.figure(figsize=(4.0, 3.0), dpi=source_dpi)
        builder(fig)
        fig_path = scratch_dir / f'{name}.fig'
        with open(fig_path, 'wb') as fig_file:
            pickle.dump(fig, fig_file)
        plt.close(fig)
        fig_files.append(str(fig_path))
    fig_obj, _ = fig2tiles(fig_files, [1000, 400])
    fig_obj.canvas.draw()
    return fig_obj


def _moved_axes(fig_obj: Figure) -> list:
    """The four panels moved in; the overlay branch leaves its invisible outer tiles beside them."""
    panels = [ax for ax in fig_obj.axes if ax.get_visible()]
    assert len(panels) == 4
    return panels


@pytest.mark.parametrize('builder', MOVE_LAYOUTS)
def test_a_moved_axes_keeps_its_limits(scratch_dir, builder):
    """copyobj keeps a copied axes' limits; the move reset them to (-0.055, 0.055) once."""
    fig_obj = _merge(scratch_dir, builder)
    for ax in _moved_axes(fig_obj):
        assert ax.get_xlim() == _LINE_XLIM
        assert ax.get_ylim() == _LINE_YLIM


@pytest.mark.parametrize('builder', MOVE_LAYOUTS)
def test_a_moved_axes_keeps_its_data_limits(scratch_dir, builder):
    """A later autoscale sees the data, because the data limits move with the axes."""
    fig_obj = _merge(scratch_dir, builder)
    for ax in _moved_axes(fig_obj):
        np.testing.assert_array_equal(ax.dataLim.get_points(), [[_LINE_X[0], _LINE_Y[0]], [_LINE_X[1], _LINE_Y[1]]])


@pytest.mark.parametrize('builder', MOVE_LAYOUTS)
def test_moved_artists_are_drawn_where_the_retiled_box_says(scratch_dir, builder):
    """In display pixels: a line's points and a text's anchor, from the box and limits alone."""
    fig_obj = _merge(scratch_dir, builder)
    for ax in _moved_axes(fig_obj):
        box = ax.get_position().transformed(fig_obj.transFigure)
        assert (box.width, box.height) == pytest.approx((ax.bbox.width, ax.bbox.height), abs=1e-9)

        # The line's own transform, against the linear map of the limits onto the box
        expected_x = box.x0 + box.width * (np.array(_LINE_X) - _LINE_XLIM[0]) / (_LINE_XLIM[1] - _LINE_XLIM[0])
        expected_y = box.y0 + box.height * (np.array(_LINE_Y) - _LINE_YLIM[0]) / (_LINE_YLIM[1] - _LINE_YLIM[0])
        line = ax.lines[0]
        points = line.get_transform().transform(np.column_stack((_LINE_X, _LINE_Y)))
        np.testing.assert_allclose(points, np.column_stack((expected_x, expected_y)), rtol=0.0, atol=1e-9)

        # The text's own transform, against the same box
        anchor = ax.texts[0].get_transform().transform((0.25, 0.75))
        np.testing.assert_allclose(anchor, (box.x0 + 0.25 * box.width, box.y0 + 0.75 * box.height), rtol=0.0, atol=1e-9)


@pytest.mark.parametrize('builder', MOVE_LAYOUTS)
def test_every_artist_of_a_moved_axes_belongs_to_the_merged_figure(scratch_dir, builder):
    """Lines, texts, ticks, spines and the rest report the merged figure, and a moved axes reports itself."""
    fig_obj = _merge(scratch_dir, builder)
    for ax in fig_obj.axes:
        assert ax.axes is ax
        for artist in ax.findobj():
            assert artist.get_figure(root=False) is fig_obj


def test_the_merged_figure_renders_as_one_built_directly(scratch_dir):
    """A moved panel gives the pixels of an axes built on the merged figure at that position.

    No transform that fig2tiles sets is read for the pixels, so this holds whichever
    way the artists were moved.
    """
    fig_obj = _merge(scratch_dir, _side_by_side)
    fig_obj.canvas.draw()
    merged_pixels = np.asarray(fig_obj.canvas.buffer_rgba()).copy()

    # The same axes at the same positions, on a figure of the same size
    direct_fig = plt.figure(figsize=fig_obj.get_size_inches(), dpi=fig_obj.dpi)
    for ax in fig_obj.axes:
        _plain_axes_content(direct_fig.add_axes(ax.get_position().bounds))
    direct_fig.canvas.draw()
    direct_pixels = np.asarray(direct_fig.canvas.buffer_rgba())
    assert merged_pixels.shape == direct_pixels.shape
    assert np.array_equal(merged_pixels, direct_pixels)


def test_an_inset_follows_its_parent_into_the_merged_figure(scratch_dir):
    """An inset's box is its fraction of the retiled parent's box, and its line is drawn inside it."""

    def inset_panel(fig: Figure) -> None:
        # One axes with one inset, the inset holding a line over fixed limits
        ax = fig.add_subplot()
        ax.plot([0, 1], [0, 1])
        inset_ax = ax.inset_axes((0.5, 0.1, 0.4, 0.4))
        inset_ax.plot(_LINE_X, _LINE_Y)
        inset_ax.set_xlim(_LINE_XLIM)
        inset_ax.set_ylim(_LINE_YLIM)

    fig_obj = _merge(scratch_dir, inset_panel)
    inset_count = 0
    for ax in fig_obj.axes:
        for inset_ax in ax.child_axes:
            inset_count += 1
            assert inset_ax.get_figure(root=True) is fig_obj
            parent = ax.bbox
            np.testing.assert_allclose(
                inset_ax.bbox.bounds,
                (
                    parent.x0 + 0.5 * parent.width,
                    parent.y0 + 0.1 * parent.height,
                    0.4 * parent.width,
                    0.4 * parent.height,
                ),
                rtol=0.0,
                atol=1e-9,
            )
            assert inset_ax.get_xlim() == _LINE_XLIM
            point = inset_ax.lines[0].get_transform().transform((_LINE_XLIM[0], _LINE_YLIM[0]))
            np.testing.assert_allclose(point, (inset_ax.bbox.x0, inset_ax.bbox.y0), rtol=0.0, atol=1e-9)
    assert inset_count == 2


def test_fixed_point_offsets_follow_the_merged_figures_dpi(scratch_dir):
    """A title's offset of six points is in the merged figure's pixels, at a different dpi and after a dpi change."""
    fig_obj = _merge(scratch_dir, _side_by_side, source_dpi=50)
    ax = fig_obj.axes[0]
    assert fig_obj.dpi != 50
    for dpi in (fig_obj.dpi, 2 * fig_obj.dpi):
        fig_obj.set_dpi(dpi)
        offset = ax.titleOffsetTrans.transform((0.0, 0.0))
        np.testing.assert_allclose(offset, (0.0, 6.0 * dpi / 72.0), rtol=0.0, atol=1e-9)


def test_a_save_at_another_dpi_scales_the_merged_figure_as_a_whole(scratch_dir):
    """A dpi change moves the merged boxes and the data transforms together."""
    fig_obj = _merge(scratch_dir, _side_by_side)
    ax = fig_obj.axes[0]
    before = ax.lines[0].get_transform().transform((_LINE_X[0], _LINE_Y[0]))
    fig_obj.set_dpi(2 * fig_obj.dpi)
    after = ax.lines[0].get_transform().transform((_LINE_X[0], _LINE_Y[0]))
    np.testing.assert_allclose(after, 2 * before, rtol=0.0, atol=1e-9)


def test_a_loaded_transform_holds_its_parents_under_their_present_ids(scratch_dir):
    """A pickle keeps the ids parents had when saved, and a new node on such an address takes that parent's place."""
    fig_obj = _merge(scratch_dir, _side_by_side)
    ax = fig_obj.axes[0]
    pending = [
        ax.transAxes,
        ax.transLimits,
        ax.transScale,
        ax.bbox,
        ax.viewLim,
        ax.titleOffsetTrans,
        ax.lines[0].get_transform(),
    ]
    seen = {}
    while pending:
        node = pending.pop()
        if id(node) not in seen:
            seen[id(node)] = node
            for key, parent_ref in node._parents.items():
                parent = parent_ref()
                if parent is not None:
                    assert key == id(parent)
                    pending.append(parent)
    assert len(seen) > 10


def _rich_panel(ax) -> None:
    """Artists of every kind whose placement rests on a different transform: data, axes, points, pixels."""
    x_values = np.array([1.0, 3.0, 7.0, 9.0])
    y_values = np.array([2.0, -4.0, 8.0, 5.0])
    ax.plot(x_values, y_values, 'o-', label='line')
    ax.scatter(x_values, y_values + 1.0, s=40.0, label='dots')
    ax.errorbar(x_values, y_values - 1.0, yerr=0.5, label='bars')
    ax.fill_between(x_values, y_values, y_values + 0.5, alpha=0.3)
    ax.annotate(
        'note', xy=(3.0, -4.0), xytext=(12.0, 12.0), textcoords='offset points', arrowprops={'arrowstyle': '->'}
    )
    ax.text(0.2, 0.8, 'fraction', transform=ax.transAxes)
    ax.set_title('title')
    ax.set_xlabel('x label')
    ax.set_ylabel('y label')
    ax.grid(True)
    ax.legend(loc='lower right')
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(-8.0, 12.0)


RICH_PLACEMENTS = [
    pytest.param(lambda fig: [fig.add_subplot(1, 2, n) for n in (1, 2)], id='gridspec-layout'),
    pytest.param(lambda fig: [fig.add_subplot(*spot) for spot in [(1, 2, 1), (2, 2, 4)]], id='two-gridspec-layouts'),
    pytest.param(lambda fig: [fig.add_axes((0.1 + 0.45 * n, 0.15, 0.35, 0.7)) for n in range(2)], id='side-by-side'),
    pytest.param(
        lambda fig: [fig.add_axes((0.15 + 0.1 * n, 0.15 + 0.1 * n, 0.6, 0.6)) for n in range(2)], id='overlaid'
    ),
]


@pytest.mark.parametrize('placement', RICH_PLACEMENTS)
def test_rich_panels_from_a_coarser_figure_render_as_panels_built_directly(scratch_dir, placement):
    """Pixels, in every branch, from a source at a dpi not the merged figure's, before and after a change of dpi."""

    def rich_builder(fig: Figure) -> None:
        # The same content on each axes of this placement
        for ax in placement(fig):
            _rich_panel(ax)

    fig_obj = _merge(scratch_dir, rich_builder, source_dpi=50)
    assert fig_obj.dpi != 50
    panels = _moved_axes(fig_obj)
    for dpi in (fig_obj.dpi, 2 * fig_obj.dpi):
        # The merged figure at this dpi
        fig_obj.set_dpi(dpi)
        fig_obj.canvas.draw()
        merged_pixels = np.asarray(fig_obj.canvas.buffer_rgba()).copy()

        # The same panels built on a new figure at the positions the merge gave them
        direct_fig = plt.figure(figsize=fig_obj.get_size_inches(), dpi=dpi)
        for ax in panels:
            _rich_panel(direct_fig.add_axes(ax.get_position().bounds))
        direct_fig.canvas.draw()
        direct_pixels = np.asarray(direct_fig.canvas.buffer_rgba()).copy()
        plt.close(direct_fig)
        assert np.array_equal(merged_pixels, direct_pixels)
