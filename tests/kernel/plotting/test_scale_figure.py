"""Contract tests for src/spintropy/kernel/plotting/scale_figure.py.

`scale_figure(by)` sets the current figure's size to the default figure size
multiplied by `by`, width first. The default is the figure kfigure.m sets,
560 by 420 pixels, which MATLAB R2025b, measured on the virtual display the
captures run on, gives as 5.6566 by 4.2424 inches at 99 pixels per inch. So a
scaled figure here has the size of the scaled MATLAB figure, whatever the
rcParams' default size is, and MATLAB's exports of [2 1] and [0.75 1.5] at 150
dots per inch, padded to the whole figure, are 1697 by 637 and 637 by 955
pixels.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from spintropy import kfigure, scale_figure  # noqa: E402

# MATLAB's default figure size in pixels, which kfigure.m restores, and the pixels per inch MATLAB reports
MATLAB_DEFAULT_SIZE = (560.0, 420.0)
MATLAB_PIXELS_PER_INCH = 99.0

# MATLAB's default figure in inches
MATLAB_DEFAULT_INCHES = (
    MATLAB_DEFAULT_SIZE[0] / MATLAB_PIXELS_PER_INCH,
    MATLAB_DEFAULT_SIZE[1] / MATLAB_PIXELS_PER_INCH,
)


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def test_scales_the_default_size():
    """The width and the height are MATLAB's default ones times the two factors."""
    kfigure()
    scale_figure(np.array([2.0, 0.75]))
    np.testing.assert_allclose(
        plt.gcf().get_size_inches(), (2.0 * MATLAB_DEFAULT_INCHES[0], 0.75 * MATLAB_DEFAULT_INCHES[1]), rtol=1e-12
    )


def test_scales_from_the_default_not_from_the_current_size():
    """A figure made at another size, or scaled before, is scaled from the default."""
    kfigure(figsize=(3.0, 3.0))
    scale_figure(np.array([1.5, 1.0]))
    scale_figure(np.array([1.5, 1.0]))
    np.testing.assert_allclose(
        plt.gcf().get_size_inches(), (1.5 * MATLAB_DEFAULT_INCHES[0], MATLAB_DEFAULT_INCHES[1]), rtol=1e-12
    )


def test_scales_the_current_figure_only():
    """Only the current figure changes size."""
    first = kfigure()
    second = kfigure()
    scale_figure(np.array([2.0, 1.0]))
    np.testing.assert_allclose(first.get_size_inches(), MATLAB_DEFAULT_INCHES, rtol=1e-12)
    np.testing.assert_allclose(
        second.get_size_inches(), (2.0 * MATLAB_DEFAULT_INCHES[0], MATLAB_DEFAULT_INCHES[1]), rtol=1e-12
    )


@pytest.mark.parametrize(
    ('by', 'matlab_pixels'),
    [pytest.param((2.0, 1.0), (1697, 637), id='2x1'), pytest.param((0.75, 1.5), (637, 955), id='0.75x1.5')],
)
def test_the_scaled_figure_exports_at_matlabs_size(by, matlab_pixels):
    """At 150 dots per inch the scaled figure is within a pixel of MATLAB's export of it, each way."""
    kfigure()
    scale_figure(np.array(by))
    figure = plt.gcf()
    figure.set_dpi(150)
    figure.canvas.draw()
    width, height = figure.canvas.get_width_height()
    assert abs(width - matlab_pixels[0]) <= 1
    assert abs(height - matlab_pixels[1]) <= 1


def test_rcparams_do_not_set_the_default():
    """The default is MATLAB's figure, whatever rcParams' default figure size is."""
    with matplotlib.rc_context({'figure.figsize': (10.0, 2.0)}):
        kfigure()
        scale_figure(np.array([0.75, 1.5]))
        width, height = plt.gcf().get_size_inches()
    assert (width, height) == pytest.approx(
        (0.75 * MATLAB_DEFAULT_INCHES[0], 1.5 * MATLAB_DEFAULT_INCHES[1]), rel=1e-12
    )


def test_a_list_is_accepted():
    """A plain list of two numbers is the same as an array."""
    kfigure()
    scale_figure([2, 1])
    np.testing.assert_allclose(
        plt.gcf().get_size_inches(), (2.0 * MATLAB_DEFAULT_INCHES[0], MATLAB_DEFAULT_INCHES[1]), rtol=1e-12
    )


@pytest.mark.parametrize(
    'bad',
    [
        pytest.param(np.array(['a', 'b']), id='not-numeric'),
        pytest.param(np.array([True, True]), id='logical'),
        pytest.param(np.array([1.0 + 1.0j, 1.0]), id='complex'),
        pytest.param(np.array([[1.0], [1.0]]), id='column'),
        pytest.param(np.array([1.0, 1.0, 1.0]), id='three-elements'),
        pytest.param(np.array([1.0, 0.0]), id='zero'),
        pytest.param(np.array([-1.0, 1.0]), id='negative'),
    ],
)
def test_rejects_what_the_matlab_grumble_rejects(bad):
    """Each argument that scale_figure.m's grumble refuses is refused here."""
    kfigure()
    with pytest.raises(ValueError, match='two positive real elements'):
        scale_figure(bad)
