"""Contract tests for src/spintropy/kernel/plotting/kytickfix.py.

kytickfix.m sets the Y ruler's Exponent to a multiple of three,
3*floor(log10(max(abs(ticks)))/3), over the finite non-zero ticks, and
leaves the labels unscaled when that is zero. MATLAB writes the exponent
once at the top of the axis as a times sign and a raised power of ten,
x10^3, at the tick labels' size. The port pins the same exponent on the
axis' scalar formatter, and the formatter writes it in that form: a times
sign and a raised power in mathtext, the text kfigure's own exponent
writes. matplotlib's plain form would be '1e3'.

Every test reads the axes after a draw, on a plain matplotlib figure and on
a kfigure figure, whose axes carry their own exponent formatter.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from spintropy import kfigure, kytickfix  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def _figure(kind):
    """A new figure, plain or opened by kfigure."""
    if kind == 'kfigure':
        return kfigure()
    return plt.figure()


def _as_matlab_writes_it(exponent):
    """The exponent as kfigure writes it: a times sign and a raised power of ten, in mathtext."""
    return r'$\times\mathdefault{10^{%s}}$' % str(exponent).replace('-', '\N{MINUS SIGN}')


def _offset(axis):
    """The axis' exponent text after a draw, without the empty additive part matplotlib appends."""
    axis.axes.get_figure(root=True).canvas.draw()
    return axis.get_offset_text().get_text().replace(r'\mathdefault{}', '')


@pytest.mark.parametrize('kind', ['plain', 'kfigure'])
@pytest.mark.parametrize(('upper', 'exponent'), [(0.0016, -3), (5.0e3, 3), (2.0e-5, -6), (40.0e6, 6)])
def test_an_engineering_exponent_is_written_as_matlab_writes_it(kind, upper, exponent):
    """Exponent 3*floor(log10(max|tick|)/3), written x10^n, never 1en."""
    figure = _figure(kind)
    axes = figure.add_subplot()
    axes.plot(np.linspace(-1.0, 1.0, 20), np.linspace(0.0, upper, 20))
    kytickfix(axes)
    assert _offset(axes.yaxis) == _as_matlab_writes_it(exponent)


@pytest.mark.parametrize('kind', ['plain', 'kfigure'])
def test_an_exponent_of_zero_writes_no_factor(kind):
    """Ticks between 1 and 999 take the exponent 0: unscaled labels and no factor."""
    figure = _figure(kind)
    axes = figure.add_subplot()
    axes.plot(np.linspace(-1.0, 1.0, 20), np.linspace(0.0, 250.0, 20))
    kytickfix(axes)
    assert _offset(axes.yaxis) == ''


def test_the_current_axes_is_the_default():
    """kytickfix.m acts on gca; the port's default is plt.gca(), and the other axes is left alone."""
    figure = plt.figure()
    first_axes = figure.add_subplot(1, 2, 1)
    second_axes = figure.add_subplot(1, 2, 2)
    for axes in (first_axes, second_axes):
        axes.plot(np.linspace(-1.0, 1.0, 20), np.linspace(0.0, 5.0e3, 20))
    kytickfix()
    assert _offset(second_axes.yaxis) == _as_matlab_writes_it(3)
    assert _offset(first_axes.yaxis) != _as_matlab_writes_it(3)


def test_the_exponent_follows_a_change_of_limits():
    """The limit-change callback recomputes the exponent: 1e-3 limits, then 1e3."""
    figure = plt.figure()
    axes = figure.add_subplot()
    axes.plot(np.linspace(-1.0, 1.0, 20), np.linspace(0.0, 0.0016, 20))
    kytickfix(axes)
    assert _offset(axes.yaxis) == _as_matlab_writes_it(-3)
    axes.set_ylim(0.0, 5.0e3)
    assert _offset(axes.yaxis) == _as_matlab_writes_it(3)
