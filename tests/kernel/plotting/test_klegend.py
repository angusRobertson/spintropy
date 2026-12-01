"""Contract tests for src/spintropy/kernel/plotting/klegend.py.

`klegend.m` narrows the legend's icon column with `'IconColumnWidth',10`, in
points. Matplotlib's analogue, `handlelength`, is in multiples of the legend's
font size, so klegend converts. The tests below pin the converted quantity --
the icon column in points -- rather than the keyword, because a body that
passed `handlelength=10` straight through would set a 100-point column at the
default font and still look like a translation.

The unit slopes both conversions rely on were measured.

`klegend.m` sets no font size, and MATLAB R2025b draws such a legend at 0.9
times its axes' FontSize: 9 points on fresh axes, 2-D or 3-D, 10.8 once
kxlabel, kylabel or kzlabel has set the axes' FontSize to 12, and 18 at a
FontSize of 20, while a size the caller gives is kept, 14 beside a later
kxlabel. Those are the numbers MATLAB reported for a legend made as klegend.m
makes it, measured on 2026-11-16. The axes' font size is read off the tick
labels of the x axis, as ktitle reads it.

MATLAB reported 10.8 points in either order of klegend and the label helper:
a legend made first is resized when the helper sets the axes' FontSize. A
matplotlib legend lays its boxes out once, at its font size, so the port's
label helpers make a legend klegend sized from the axes' font again, from
the call that made it, with the same entries. The tests compare that legend
with one made after the helper, entry by entry and box by box.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.legend import Legend  # noqa: E402

from spintropy import klegend, kxlabel, kylabel, kzlabel  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def two_line_axes():
    """An axes with two labelled lines, as the examples draw them."""
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [1, 2, 3])
    ax.plot([1, 2, 3], [3, 2, 1])
    return fig, ax


def icon_column_points(leg_obj):
    """The icon column's width in points: handlelength is in font sizes."""
    return leg_obj.handlelength * leg_obj.prop.get_size_in_points()


def legend_width_points(fig, leg_obj):
    """The drawn legend's width in points."""
    fig.canvas.draw()
    return leg_obj.get_window_extent(fig.canvas.get_renderer()).width * 72 / fig.dpi


def test_returns_a_legend_on_the_current_axes():
    """With no ax=, the legend goes on plt.gca(), as MATLAB's goes on gca."""
    _, ax = two_line_axes()
    leg_obj = klegend(['a', 'b'])
    assert isinstance(leg_obj, Legend)
    assert ax.get_legend() is leg_obj


def test_ax_selects_the_axes():
    """An explicit ax= receives the legend even when it is not current."""
    fig, (left, right) = plt.subplots(1, 2)
    left.plot([1, 2])
    right.plot([2, 1])
    plt.sca(right)
    leg_obj = klegend(['a'], ax=left)
    assert left.get_legend() is leg_obj
    assert right.get_legend() is None


def test_other_keywords_pass_through():
    """A location the caller names is kept."""
    two_line_axes()
    leg_obj = klegend(['a', 'b'], loc='lower left')
    assert leg_obj._loc == Legend.codes['lower left']


def test_a_callers_best_is_kept():
    """'Location','Best' from the caller stays matplotlib's 'best'."""
    two_line_axes()
    leg_obj = klegend(['a', 'b'], loc='best')
    assert leg_obj._loc == Legend.codes['best']


@pytest.mark.parametrize('loc_kwargs', [{}, {'loc': None}])
def test_no_location_is_the_upper_right(loc_kwargs):
    """On a 2-D axes MATLAB's legend sits at 'northeast' unless told otherwise, and klegend.m names no location."""
    two_line_axes()
    leg_obj = klegend(['a', 'b'], **loc_kwargs)
    assert leg_obj._loc == Legend.codes['upper right']


def test_no_location_is_drawn_in_the_upper_right_corner_where_best_would_not_be():
    """Lines along the top and down the right of the axes: 'best' moves the legend, the upper right keeps it.

    The drawn legend box, not the stored code: its top right corner sits at the
    axes' top right corner, inset by the border padding.
    """
    fig, ax = plt.subplots()
    ax.plot([0, 10], [10, 10])
    ax.plot([10, 10], [0, 10])
    ax.plot([0, 10], [0, 10])
    leg_obj = klegend(['top', 'right', 'diagonal'], ax=ax)
    fig.canvas.draw()
    legend_box = leg_obj.get_window_extent()
    pad_pixels = leg_obj.borderaxespad * leg_obj.prop.get_size_in_points() * fig.dpi / 72
    assert legend_box.x1 == pytest.approx(ax.bbox.x1 - pad_pixels, abs=1.0)
    assert legend_box.y1 == pytest.approx(ax.bbox.y1 - pad_pixels, abs=1.0)


@pytest.mark.parametrize('loc_kwargs', [{}, {'loc': None}])
def test_no_location_on_a_3d_axes_is_outside_the_upper_right_corner(loc_kwargs):
    """MATLAB's default on a 3-D axes is 'northeastoutside': right of the axes, level with its top.

    The drawn legend box: its top left corner sits at the axes' top right
    corner, moved out to the right and down by the border padding.
    """
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot([0, 1], [0, 1], [0, 1])
    leg_obj = klegend(['trace'], ax=ax, **loc_kwargs)
    fig.canvas.draw()
    legend_box = leg_obj.get_window_extent()
    pad_pixels = leg_obj.borderaxespad * leg_obj.prop.get_size_in_points() * fig.dpi / 72
    assert legend_box.x0 == pytest.approx(ax.bbox.x1 + pad_pixels, abs=1.0)
    assert legend_box.y1 == pytest.approx(ax.bbox.y1 - pad_pixels, abs=1.0)


def test_a_named_location_on_a_3d_axes_stays_inside():
    """A location the caller names is kept on a 3-D axes too, with no anchor added."""
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot([0, 1], [0, 1], [0, 1])
    leg_obj = klegend(['trace'], ax=ax, loc='lower left')
    fig.canvas.draw()
    assert leg_obj._loc == Legend.codes['lower left']
    assert leg_obj.get_bbox_to_anchor().bounds == pytest.approx(ax.bbox.bounds)


@pytest.mark.parametrize('fontsize', [None, 8, 20, 'large'])
def test_icon_column_is_ten_points_at_any_font_size(fontsize):
    """'IconColumnWidth',10 is in points, so the column must not scale with the font."""
    two_line_axes()
    kwargs = {} if fontsize is None else {'fontsize': fontsize}
    leg_obj = klegend(['a', 'b'], **kwargs)
    assert icon_column_points(leg_obj) == pytest.approx(10.0)


def test_icon_column_narrows_the_drawn_legend_by_ten_points():
    """Against matplotlib's default 20-point column, the drawn legend is 10 points narrower.

    In MATLAB R2026a, the icon column's change from its default 30 to 10 narrows
    the legend by 20 points, one for one; this is the same measurement taken on
    the drawn matplotlib legend, so it fails if the keyword is set but not in the
    unit that is drawn. Both legends are drawn at matplotlib's default 10-point
    font, which klegend is given here by hand and keeps, so that the icon column
    is the only difference between them.
    """
    fig, ax = two_line_axes()
    default_legend = ax.legend(['a', 'b'])
    assert icon_column_points(default_legend) == pytest.approx(20.0)
    assert default_legend.prop.get_size_in_points() == pytest.approx(10.0)
    default_width = legend_width_points(fig, default_legend)
    klegend_width = legend_width_points(fig, klegend(['a', 'b'], ax=ax, fontsize=10))
    assert default_width - klegend_width == pytest.approx(10.0, abs=1e-6)


def legend_font_sizes(leg_obj):
    """The legend's own font size and the size of each of its texts, in points."""
    return [leg_obj.prop.get_size_in_points()] + [text.get_fontsize() for text in leg_obj.get_texts()]


def test_a_legend_on_untouched_axes_is_drawn_at_nine_points():
    """MATLAB's legend on fresh axes, whose FontSize is 10, is 9 points: 0.9 times the axes' font size."""
    _, ax = two_line_axes()
    leg_obj = klegend(['a', 'b'], ax=ax)
    assert legend_font_sizes(leg_obj) == pytest.approx([9.0, 9.0, 9.0])


def test_a_legend_on_untouched_3d_axes_is_drawn_at_nine_points():
    """MATLAB's legend on fresh 3-D axes is 9 points as well."""
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot([0, 1], [0, 1], [0, 1])
    ax.plot([0, 1], [1, 0], [0, 1])
    leg_obj = klegend(['a', 'b'], ax=ax)
    assert legend_font_sizes(leg_obj) == pytest.approx([9.0, 9.0, 9.0])


@pytest.mark.parametrize(('projection', 'label_helper'), [(None, kxlabel), (None, kylabel), ('3d', kzlabel)])
def test_a_legend_after_a_label_helper_is_drawn_at_10_8_points(projection, label_helper):
    """The label helpers give the axes a 12-point font, and MATLAB's legend beside them is 0.9 times that."""
    fig = plt.figure()
    ax = fig.add_subplot(projection=projection)
    if projection == '3d':
        ax.plot([0, 1], [0, 1], [0, 1])
        ax.plot([0, 1], [1, 0], [0, 1])
    else:
        ax.plot([1, 2, 3], [1, 2, 3])
        ax.plot([1, 2, 3], [3, 2, 1])
    label_helper('label', ax=ax)
    leg_obj = klegend(['a', 'b'], ax=ax)
    assert legend_font_sizes(leg_obj) == pytest.approx([10.8, 10.8, 10.8])


def test_a_legend_follows_the_font_size_of_the_tick_labels():
    """set(gca,'FontSize',20) before the legend gave MATLAB an 18-point legend; the tick labels carry the size."""
    _, ax = two_line_axes()
    ax.tick_params(labelsize=20)
    leg_obj = klegend(['a', 'b'], ax=ax)
    assert legend_font_sizes(leg_obj) == pytest.approx([18.0, 18.0, 18.0])


@pytest.mark.parametrize('size_kwargs', [{'fontsize': 14}, {'prop': {'size': 14}}])
def test_a_font_size_the_caller_gives_is_kept(size_kwargs):
    """klegend(...,'FontSize',14) stayed at 14 points in MATLAB, a kxlabel after it notwithstanding."""
    _, ax = two_line_axes()
    leg_obj = klegend(['a', 'b'], ax=ax, **size_kwargs)
    kxlabel('time, s', ax=ax)
    assert legend_font_sizes(leg_obj) == pytest.approx([14.0, 14.0, 14.0])


def _axes_with_two_lines(projection):
    """A figure and an axes, 2-D or 3-D, holding two lines labelled 'a' and 'b'."""
    fig = plt.figure()
    ax = fig.add_subplot(projection=projection)
    if projection == '3d':
        ax.plot([0, 1], [0, 1], [0, 1], label='a')
        ax.plot([0, 1], [1, 0], [0, 1], label='b')
    else:
        ax.plot([1, 2, 3], [1, 2, 3], label='a')
        ax.plot([1, 2, 3], [3, 2, 1], label='b')
    return fig, ax


def _klegend_call(ax, form):
    """klegend in one of its three call forms: no arguments, the labels, or the handles and the labels."""
    if form == 'no arguments':
        return klegend(ax=ax)
    if form == 'labels':
        return klegend(['first', 'second'], ax=ax)
    return klegend(ax.get_lines()[::-1], ['second', 'first'], ax=ax)


HELPERS = [(None, kxlabel), (None, kylabel), ('3d', kzlabel)]
CALL_FORMS = ['no arguments', 'labels', 'handles and labels']


@pytest.mark.parametrize('form', CALL_FORMS)
@pytest.mark.parametrize(('projection', 'label_helper'), HELPERS)
def test_a_legend_made_before_a_label_helper_is_drawn_at_10_8_points(projection, label_helper, form):
    """klegend then the helper: MATLAB resized the legend to 0.9 times the new FontSize, 10.8 points."""
    _, ax = _axes_with_two_lines(projection)
    _klegend_call(ax, form)
    label_helper('label', ax=ax)
    assert legend_font_sizes(ax.get_legend()) == pytest.approx([10.8, 10.8, 10.8])


@pytest.mark.parametrize('form', CALL_FORMS)
@pytest.mark.parametrize(('projection', 'label_helper'), HELPERS)
def test_a_legend_made_before_a_label_helper_matches_one_made_after_it(projection, label_helper, form):
    """The same entries, handles, location, icon column and box, whichever order the two calls come in."""
    fig_before, ax_before = _axes_with_two_lines(projection)
    _klegend_call(ax_before, form)
    label_helper('label', ax=ax_before)
    fig_after, ax_after = _axes_with_two_lines(projection)
    label_helper('label', ax=ax_after)
    _klegend_call(ax_after, form)
    before, after = ax_before.get_legend(), ax_after.get_legend()
    assert [text.get_text() for text in before.get_texts()] == [text.get_text() for text in after.get_texts()]
    assert [handle.get_color() for handle in before.legend_handles] == [
        handle.get_color() for handle in after.legend_handles
    ]
    assert before._loc == after._loc
    assert icon_column_points(before) == pytest.approx(10.0)
    fig_before.canvas.draw()
    fig_after.canvas.draw()
    box_before = before.get_window_extent(fig_before.canvas.get_renderer())
    box_after = after.get_window_extent(fig_after.canvas.get_renderer())
    assert (box_before.width, box_before.height) == pytest.approx((box_after.width, box_after.height))


def test_a_resized_legend_keeps_its_location_frame_and_visibility():
    """A named corner, the translucent frame and a hidden legend survive the helper."""
    _, ax = _axes_with_two_lines(None)
    klegend(['a', 'b'], ax=ax, loc='lower left').set_visible(False)
    kxlabel('time, s', ax=ax)
    legend = ax.get_legend()
    assert legend_font_sizes(legend) == pytest.approx([10.8, 10.8, 10.8])
    assert legend._loc == 3
    assert legend.get_frame().get_facecolor() == pytest.approx((0.784, 0.784, 0.784, 0.25))
    assert legend.get_visible() is False


def test_a_legend_already_at_the_axes_size_is_left_as_it_is():
    """A legend made after the helper is not made again by a later helper: the object stays the axes' legend."""
    _, ax = _axes_with_two_lines(None)
    kxlabel('time, s', ax=ax)
    leg_obj = klegend(['a', 'b'], ax=ax)
    kylabel('signal', ax=ax)
    assert ax.get_legend() is leg_obj


def test_the_icon_column_stays_ten_points_at_the_axes_font_size():
    """At 10.8 points, beside a label helper, the icon column is still 10 points wide."""
    _, ax = two_line_axes()
    kxlabel('time, s', ax=ax)
    leg_obj = klegend(['a', 'b'], ax=ax)
    assert icon_column_points(leg_obj) == pytest.approx(10.0)


def test_an_object_without_a_legend_method_is_refused():
    """ax must be an axes."""
    with pytest.raises(ValueError, match='ax must be a matplotlib Axes object.'):
        klegend(['a'], ax=object())


def test_the_function_overrides_a_callers_handlelength():
    """MATLAB R2026a's legend takes the last of a repeated name-value pair, and klegend.m's comes last."""
    two_line_axes()
    leg_obj = klegend(['a', 'b'], handlelength=5.0)
    assert icon_column_points(leg_obj) == pytest.approx(10.0)


def test_frame_is_translucent_grey_on_face_and_edge():
    """uint8([200 200 200 64]) is (200/255, 200/255, 200/255, 64/255) to three figures.

    The alpha is the part that fails: legend() puts legend.framealpha (0.8) on
    the patch, and a patch alpha replaces the colour's own fourth component.
    """
    two_line_axes()
    frame = klegend(['a', 'b']).get_frame()
    expected = (0.784, 0.784, 0.784, 0.25)
    assert frame.get_facecolor() == pytest.approx(expected)
    assert frame.get_edgecolor() == pytest.approx(expected)


def test_frame_draws_at_a_quarter_opacity():
    """The drawn pixel, not the stored colour: 0.784 at alpha 0.25 over white is 0.946."""
    fig, ax = plt.subplots()
    ax.set_axis_off()
    leg_obj = klegend(['a'], ax=ax, loc='center')
    fig.canvas.draw()
    box = leg_obj.get_window_extent()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    row, col = int(pixels.shape[0] - (box.y0 + box.y1) / 2), int(box.x1 - 3)
    assert pixels[row, col, :3] / 255 == pytest.approx([0.784 * 0.25 + 0.75] * 3, abs=2 / 255)
