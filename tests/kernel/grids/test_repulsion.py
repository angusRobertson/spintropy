"""Tests for kernel/grids/repulsion.py, and for its `ndims == 4` branch.

That branch feeds a `qter` struct to Spinach's own `qter2euler`
(`repulsion.m`, inside `case 4`), with `R(1,:)` as the scalar part.

Nothing in either tree calls this branch: `grid_leb_vs_etc`,
`grid_diagrams` and `test_grid_geometry_suite` all pass `ndims=3`, which
is why these tests exist.

`repulsion` seeds itself from the legacy global RNG, so the tests set
`np.random.seed` to make the point set reproducible.

The `.m` draws a three-dimensional grid when it is called with no outputs,
which the port does when `plot=True`. Those tests read the drawn axes: the
`.m`'s `axis square` and `axis tight`, and the view a MATLAB `plot3` takes
when no `view` is set, azimuth -37.5 and elevation 30, seen
orthographically. matplotlib measures the azimuth from the positive x axis
where MATLAB measures it from the negative y axis, so it is -127.5 there.
"""

from __future__ import annotations

from collections.abc import Iterator

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from spintropy import repulsion


def test_four_dimensional_branch_returns_usable_euler_angles():
    """Shapes, finiteness, the `beta` range and the uniform weights."""
    np.random.seed(0)
    alphas, betas, gammas, weights = repulsion(60, 4, 1)
    assert alphas.shape == betas.shape == gammas.shape == weights.shape == (60,)
    assert np.all(np.isfinite(alphas)) and np.all(np.isfinite(betas)) and np.all(np.isfinite(gammas))
    assert np.all(betas >= 0.0) and np.all(betas <= np.pi)
    assert np.allclose(weights, 1.0 / 60)
    assert np.isclose(np.sum(weights), 1.0, rtol=0.0, atol=1e-14)


def test_four_dimensional_branch_uses_the_unfolded_native_extraction():
    """`qter2euler`, not a folding extraction such as `Rotation.as_euler`.

    `qter2euler` builds `alpha` and `gamma` as half-sums of two `atan2`
    values, each in `(-2*pi, 2*pi]`, and does not fold. Every folding
    routine confines both to `[-pi, pi]`, so an angle outside that range
    is proof of which one ran. Measured at this seed: 13 of 60 alphas
    and 14 of 60 gammas fall outside it.
    """
    np.random.seed(0)
    alphas, _, gammas, _ = repulsion(60, 4, 1)
    assert np.sum(np.abs(alphas) > np.pi) >= 1, 'alpha must not be folded into [-pi, pi]'
    assert np.sum(np.abs(gammas) > np.pi) >= 1, 'gamma must not be folded into [-pi, pi]'


def test_three_dimensional_branch_is_untouched():
    """The 3-D branch returns a two-angle grid with `gamma` in `[-pi, pi]`."""
    np.random.seed(0)
    alphas, betas, gammas, weights = repulsion(20, 3, 1)
    assert np.all(alphas == 0.0), 'the 3-D branch returns a two-angle grid'
    assert np.all(betas >= 0.0) and np.all(betas <= np.pi)
    assert np.all(np.abs(gammas) <= np.pi)
    assert np.isclose(np.sum(weights), 1.0, rtol=0.0, atol=1e-14)


def test_ndims_is_validated():
    """`repulsion.m`'s grumble accepts 2, 3 and 4 only."""
    for bad in (1, 5):
        try:
            repulsion(10, bad, 1)
        except ValueError as err:
            assert str(err) == 'ndims must be 2, 3 or 4.'
        else:
            raise AssertionError('ndims must be rejected outside 2, 3, 4')


def test_the_displacement_is_printed_with_five_significant_digits(capsys):
    """repulsion.m prints num2str(max_diff), which keeps five significant digits for a value below ten."""
    np.random.seed(0)
    repulsion(20, 3, 2)
    lines = [line for line in capsys.readouterr().out.splitlines() if 'maximum point displacement' in line]
    assert len(lines) == 2
    for line in lines:
        mantissa = line.rsplit(': ', 1)[1].split('e')[0]
        assert len(mantissa.replace('.', '').replace('-', '').lstrip('0')) <= 5


def test_some_displacement_keeps_all_five_significant_digits(capsys):
    """Five digits are kept, not fewer: num2str(0.0123456789) reads 0.012346 on R2025b."""
    np.random.seed(0)
    repulsion(20, 3, 3)
    lines = [line for line in capsys.readouterr().out.splitlines() if 'maximum point displacement' in line]
    digit_counts = [len(line.rsplit(': ', 1)[1].split('e')[0].replace('.', '').lstrip('0')) for line in lines]
    assert max(digit_counts) == 5


@pytest.fixture
def drawn_grid() -> Iterator[tuple[Figure, np.ndarray]]:
    """The figure a seeded 20-point 3-D grid draws, and the Cartesian points it returned, one row per axis."""

    # The one new figure the call opens, drawn once so that its limits and projection are final
    np.random.seed(0)
    before = set(plt.get_fignums())
    _, betas, gammas, _ = repulsion(20, 3, 1, plot=True)
    new_numbers = set(plt.get_fignums()) - before
    assert len(new_numbers) == 1
    figure = plt.figure(new_numbers.pop())
    figure.canvas.draw()

    # The points on the unit sphere, as the .m's plot3 call computes them
    points = np.array([np.cos(gammas) * np.sin(betas), np.sin(gammas) * np.sin(betas), np.cos(betas)])
    yield figure, points
    plt.close('all')


def test_the_grid_is_drawn_as_one_three_dimensional_panel_of_points(drawn_grid):
    """kfigure(); plot3(...,'r.'): one 3-D axes holding the 20 points and nothing else."""
    figure, _ = drawn_grid
    assert len(figure.axes) == 1
    ax = figure.axes[0]
    assert ax.name == '3d'
    assert len(ax.collections) == 1
    assert ax.collections[0].get_offsets().shape == (20, 2)
    assert len(ax.lines) == 0


def test_axis_tight_ends_each_axis_on_the_points(drawn_grid):
    """`axis tight`: each axis runs from the smallest to the largest coordinate, with no margin."""
    figure, points = drawn_grid
    ax = figure.axes[0]
    for limits, coordinates in zip((ax.get_xlim(), ax.get_ylim(), ax.get_zlim()), points, strict=True):
        np.testing.assert_allclose(limits, (np.min(coordinates), np.max(coordinates)), rtol=0, atol=1e-12)


def test_axis_square_gives_axes_of_equal_length(drawn_grid):
    """`axis square` on a 3-D axes draws the three axes at one length."""
    figure, _ = drawn_grid
    box_aspect = figure.axes[0].get_box_aspect()
    np.testing.assert_allclose(box_aspect / box_aspect[0], [1.0, 1.0, 1.0], rtol=1e-12, atol=0)


def test_the_view_is_matlabs_default_three_dimensional_view(drawn_grid):
    """No `view` call: MATLAB's azimuth -37.5 from the negative y axis is -127.5 from the positive x axis."""
    figure, _ = drawn_grid
    ax = figure.axes[0]
    assert ax.elev == pytest.approx(30.0)
    assert ax.azim == pytest.approx(-127.5)


def test_the_projection_is_orthographic(drawn_grid):
    """A MATLAB axes is orthographic unless set otherwise: a point's depth does not enter the w row."""
    figure, _ = drawn_grid
    assert np.max(np.abs(figure.axes[0].get_proj()[3, :3])) < 1e-12
