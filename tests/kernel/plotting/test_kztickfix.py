"""Contract tests for src/spintropy/kernel/plotting/kztickfix.py.

kztickfix.m sets the Z ruler's Exponent to a multiple of three,
3*floor(log10(max(abs(ticks)))/3), over the finite non-zero ticks, and
leaves the labels unscaled when that is zero. MATLAB writes the exponent
once beside the axis as a times sign and a raised power of ten, x10^-3, at
the tick labels' size. The port pins the same exponent on the z axis'
scalar formatter, and the formatter writes it in that form: a times sign
and a raised power in mathtext, the text kfigure's own exponent writes.
matplotlib's plain form would be '1e-3'.

Every test reads a 3-D axes after a draw.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from spintropy import kfigure, kztickfix  # noqa: E402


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
@pytest.mark.parametrize(('upper', 'exponent'), [(0.0016, -3), (5.0e3, 3)])
def test_an_engineering_exponent_is_written_as_matlab_writes_it(kind, upper, exponent):
    """Exponent 3*floor(log10(max|tick|)/3), written x10^n, never 1en."""
    figure = _figure(kind)
    axes = figure.add_subplot(projection='3d')
    line = np.linspace(-1.0, 1.0, 20)
    axes.plot(line, line, np.linspace(0.0, upper, 20))
    kztickfix(axes)
    assert _offset(axes.zaxis) == _as_matlab_writes_it(exponent)


def test_an_exponent_of_zero_writes_no_factor():
    """Ticks between 1 and 999 take the exponent 0: unscaled labels and no factor."""
    figure = plt.figure()
    axes = figure.add_subplot(projection='3d')
    line = np.linspace(-1.0, 1.0, 20)
    axes.plot(line, line, np.linspace(0.0, 250.0, 20))
    kztickfix(axes)
    assert _offset(axes.zaxis) == ''


def test_a_2d_axes_is_refused():
    """A 2-D axes has no z ruler, and kztickfix says so instead of failing on a missing attribute."""
    figure = plt.figure()
    axes = figure.add_subplot()
    with pytest.raises(ValueError):
        kztickfix(axes)
