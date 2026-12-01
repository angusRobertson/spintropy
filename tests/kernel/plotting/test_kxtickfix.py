"""Contract tests for src/spintropy/kernel/plotting/kxtickfix.py.

kxtickfix.m sets the X ruler's Exponent to a multiple of three,
3*floor(log10(max(abs(ticks)))/3), over the finite non-zero ticks, and
leaves the labels unscaled when that is zero. MATLAB writes the exponent
once at the end of the axis as a times sign and a raised power of ten,
x10^-3, at the tick labels' size. The port pins the same exponent on the
axis' scalar formatter, and the formatter writes it in that form: a times
sign and a raised power in mathtext, the text kfigure's own exponent
writes. matplotlib's plain form would be '1e-3'.

Every test reads the axes after a draw, on a plain matplotlib figure and on
a kfigure figure, whose axes carry their own exponent formatter.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from spintropy import kfigure, kxtickfix  # noqa: E402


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


def _label_value(label):
    """The number a mathtext tick label writes."""
    return float(label.strip('$').replace(r'\mathdefault{', '').rstrip('}').replace('\N{MINUS SIGN}', '-'))


@pytest.mark.parametrize('kind', ['plain', 'kfigure'])
@pytest.mark.parametrize(('upper', 'exponent'), [(0.0016, -3), (5.0e3, 3), (2.0e-5, -6), (40.0e6, 6)])
def test_an_engineering_exponent_is_written_as_matlab_writes_it(kind, upper, exponent):
    """Exponent 3*floor(log10(max|tick|)/3), written x10^n, never 1en."""
    figure = _figure(kind)
    axes = figure.add_subplot()
    axes.plot(np.linspace(0.0, upper, 20), np.linspace(-1.0, 1.0, 20))
    kxtickfix()
    assert _offset(axes.xaxis) == _as_matlab_writes_it(exponent)


@pytest.mark.parametrize('kind', ['plain', 'kfigure'])
def test_an_exponent_of_zero_writes_no_factor(kind):
    """Ticks between 1 and 999 take the exponent 0: unscaled labels and no factor."""
    figure = _figure(kind)
    axes = figure.add_subplot()
    axes.plot(np.linspace(0.0, 250.0, 20), np.linspace(-1.0, 1.0, 20))
    kxtickfix()
    assert _offset(axes.xaxis) == ''


def test_the_tick_labels_are_the_values_over_the_factor():
    """x10^-3 on ticks at 0.5e-3 steps: the labels read 0.0, 0.5, 1.0, 1.5."""
    figure = plt.figure()
    axes = figure.add_subplot()
    axes.plot(np.linspace(0.0, 0.0015, 20), np.linspace(-1.0, 1.0, 20))
    axes.set_xlim(0.0, 0.0015)
    axes.set_xticks([0.0, 0.0005, 0.001, 0.0015])
    kxtickfix()
    figure.canvas.draw()
    labels = [label.get_text() for label in axes.get_xticklabels()]
    assert [_label_value(label) for label in labels] == [0.0, 0.5, 1.0, 1.5]


def test_the_exponent_follows_a_change_of_limits():
    """The limit-change callback recomputes the exponent: 1e-3 limits, then 1e3."""
    figure = plt.figure()
    axes = figure.add_subplot()
    axes.plot(np.linspace(0.0, 0.0016, 20), np.linspace(-1.0, 1.0, 20))
    kxtickfix()
    assert _offset(axes.xaxis) == _as_matlab_writes_it(-3)
    axes.set_xlim(0.0, 5.0e3)
    assert _offset(axes.xaxis) == _as_matlab_writes_it(3)
