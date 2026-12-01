"""Tests for kernel/utilities/overwound.py.

overwound.m reshapes the Fokker-Planck state vector with the dimensions it was
given, which are doubles there. `overwound`'s validation accepts integer-valued
floats for spc_dim and spn_dim, and the body must then draw the same figures
as it does for the integers.

The plotted spectra are compared, so the test does not depend on how the
dimensions were written. The figure routine is replaced by plain matplotlib,
except in the label test, which draws the figures through kfigure as
overwound does.

Coverage: integer-valued float spc_dim (list and array) and spn_dim, the
unchanged integer call, the input lists left as the caller wrote them, the
too-few-points refusal, and the axis labels of all three figures: the .m's
text, drawn by kxlabel and kylabel, which set the text sizes of the axes.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from spintropy import kxlabel, kylabel  # noqa: E402
from spintropy.kernel.utilities import overwound as module  # noqa: E402

# The state vectors: two spin states on a 10 by 12 by 1 grid, three of them stacked
SPC_DIM = [10, 12, 1]
SPN_DIM = 2


def _stack():
    """A reproducible state stack with the rows spn_dim * prod(spc_dim) that the dimensions imply."""
    rng = np.random.default_rng(5)
    return rng.standard_normal((SPN_DIM * int(np.prod(SPC_DIM)), 3))


def _plotted(monkeypatch, rho, spc_dim, spn_dim):
    """Run overwound() and return the y data of the line on each figure it drew."""
    plt.close('all')
    monkeypatch.setattr(module, 'kfigure', plt.figure)
    module.overwound(rho, spc_dim, spn_dim)
    curves = [plt.figure(number).axes[0].lines[0].get_ydata().copy() for number in plt.get_fignums()]
    plt.close('all')
    return curves


@pytest.mark.parametrize(
    'spc_dim, spn_dim',
    [
        ([10.0, 12.0, 1.0], 2),
        (np.array([10.0, 12.0, 1.0]), 2),
        (SPC_DIM, 2.0),
        (SPC_DIM, np.float64(2.0)),
        (np.array([10.0, 12.0, 1.0]), 2.0),
    ],
)
def test_integer_valued_float_dimensions_draw_the_integer_figures(monkeypatch, spc_dim, spn_dim):
    """Float dimensions give the same two figures, point for point, as the integers."""
    rho = _stack()
    expected = _plotted(monkeypatch, rho, SPC_DIM, SPN_DIM)
    drawn = _plotted(monkeypatch, rho, spc_dim, spn_dim)
    assert len(expected) == 2
    assert len(drawn) == len(expected)
    for curve, expected_curve in zip(drawn, expected):
        assert np.array_equal(curve, expected_curve)


def test_the_integer_call_is_unchanged_and_the_caller_keeps_its_list(monkeypatch):
    """Integers, numpy integers and a list the caller holds all behave as before."""
    rho = _stack()
    spc_dim = [10.0, 12.0, 1.0]
    expected = _plotted(monkeypatch, rho, SPC_DIM, SPN_DIM)
    drawn = _plotted(monkeypatch, rho, np.array(SPC_DIM, dtype=np.int64), np.int64(SPN_DIM))
    assert all(np.array_equal(a, b) for a, b in zip(drawn, expected))
    _plotted(monkeypatch, rho, spc_dim, 2.0)
    assert spc_dim == [10.0, 12.0, 1.0] and all(isinstance(extent, float) for extent in spc_dim)


def test_too_few_points_are_still_refused_for_a_float_dimension(monkeypatch):
    """A float X extent below ten raises the point-count error, as the integer does."""
    monkeypatch.setattr(module, 'kfigure', plt.figure)
    with pytest.raises(ValueError, match='you must increase point count in X dimension.'):
        module.overwound(np.zeros((5, 1)), [5.0, 1.0, 1.0], 1.0)
    plt.close('all')


# matplotlib's own text sizes, whatever an earlier test left in rcParams
MATPLOTLIB_TEXT_SIZES = {
    'font.size': 10.0,
    'xtick.labelsize': 'medium',
    'ytick.labelsize': 'medium',
    'axes.labelsize': 'medium',
}

# A grid of more than one point along all three dimensions, so that all three figures are drawn
THREE_DIMENSIONAL_GRID = [10, 11, 12]

# The text of the .m's kxlabel and kylabel calls, figure by figure
AXIS_LABELS = [
    ('X spatial freq. relative to Nyquist limit', 'population density, a.u.'),
    ('Y spatial freq. relative to Nyquist limit', 'population density, a.u.'),
    ('Z spatial freq. relative to Nyquist limit', 'population density, a.u.'),
]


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


def test_each_figure_is_labelled_by_kxlabel_and_kylabel():
    """overwound.m labels each of its figures with kxlabel and kylabel: the .m's text, at the sizes the helpers set."""

    # One spin state on a grid of more than one point along every dimension
    rho = np.random.default_rng(7).standard_normal((int(np.prod(THREE_DIMENSIONAL_GRID)), 1))

    # The two ways of labelling, and the three figures, all from matplotlib's own sizes
    plt.close('all')
    try:
        with matplotlib.rc_context(MATPLOTLIB_TEXT_SIZES):
            by_the_helpers = _labelled_reference(True)
            by_matplotlib = _labelled_reference(False)
            module.overwound(rho, THREE_DIMENSIONAL_GRID, 1)
            panels = [plt.figure(number).axes[0] for number in plt.get_fignums()]
            drawn = [_text_sizes(axes) for axes in panels]
    finally:
        plt.close('all')

    # The helpers set sizes of their own, so the two ways of labelling can be told apart
    assert by_the_helpers != by_matplotlib

    # The .m's text in figure order, each figure labelled as the helpers label an axes
    assert [(axes.get_xlabel(), axes.get_ylabel()) for axes in panels] == AXIS_LABELS
    assert drawn == [by_the_helpers] * 3
