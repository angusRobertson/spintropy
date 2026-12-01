"""Tests for examples/relaxation_theory/from_md/rwalk_plot.py.

rwalk_plot.m reseeds MATLAB's generator from the clock with rng('shuffle') and
then draws a 5000-step random walk on the sphere, so every run draws a walk of
its own and the two languages never draw the same one. The parity comparison
therefore does not compare this example, and an example it does not compare
declares no outputs, so the example calls no spinach_capture().

The example reseeds NumPy's global generator from the operating system's
entropy with np.random.seed(None), the spelling create() uses for Spinach's
rng('shuffle'), so a seed set before the example does not decide its walk
either. Without it, a process that had seeded the generator would draw the
same walk on every call.

The walk, the trajectory and the plot are the real functions', with the walk's
parfor run serially; only plt.show() is replaced. The example runs with capture
switched on, into an empty buffer of its own that nothing is armed to write
out, so the buffer holds whatever the example declared.

The .m's plot3 sets no view, so MATLAB draws the box from its default
three-dimensional view, azimuth -37.5 and elevation 30, orthographically (a
MATLAB axes' default projection). The view is checked on the box's corners as
drawn, not on how the example spells it, with the walk replaced by one that
stays put.

Coverage: SCOPE31-PARTIAL -- that the example records no capture, that it
reseeds the generator before the walk, and the view the box is drawn from. The
plotted path is not checked.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from mpl_toolkits.mplot3d import proj3d

import spintropy.kernel.utilities.spinach_capture as capture_module
from _paths import ROOT
from spintropy.examples.relaxation_theory.from_md import rwalk_plot as module


@pytest.fixture
def run_example(monkeypatch):
    """A runner of rwalk_plot() with capture on; each call returns the walk it drew and what it captured."""
    real_rwalk = module.rwalk
    walks: list[np.ndarray] = []

    def recording_rwalk(npts, tau_c, dt):
        eulers = real_rwalk(npts, tau_c, dt)
        walks.append(np.array(eulers))
        return eulers

    # The walk recorded, its parfor serial, and no window shown
    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    monkeypatch.setattr(module, 'rwalk', recording_rwalk)
    monkeypatch.setattr(module.plt, 'show', lambda *args, **kwargs: None)

    # Capture switched on, with no exit hook armed to write it
    monkeypatch.setattr(capture_module, '_REGISTERED', True)
    monkeypatch.setenv('SPINTROPY_CAPTURE', str(ROOT / 'tmp' / 'rwalk_plot-capture-never-written.npz'))

    def run():
        captured: dict = {}
        monkeypatch.setattr(capture_module, '_BUFFER', captured)
        plt.close('all')
        try:
            module.rwalk_plot()
        finally:
            plt.close('all')
        return walks[-1], captured

    return run


def test_the_example_records_no_capture(run_example):
    """The example declares no outputs: run with capture switched on, it records nothing."""
    walk, captured = run_example()

    assert walk.shape == (5000, 3), 'the example never drew its walk'
    assert captured == {}, f'the example captured {sorted(captured)}'


def test_a_seed_set_before_the_example_does_not_decide_its_walk(run_example):
    """rng('shuffle') before rwalk(): the same seed set before two runs gives two different walks."""
    np.random.seed(1)
    first, _ = run_example()
    np.random.seed(1)
    second, _ = run_example()

    assert first.shape == second.shape == (5000, 3)
    assert not np.array_equal(first, second), 'a seed set before the example decided its walk'


def test_the_generator_is_reseeded_before_rwalk_draws(monkeypatch):
    """rng('shuffle') comes before eulers=rwalk(...): the state rwalk() starts from is not the one seeded before.

    Independent of the walk itself: the generator's state is read at the moment
    rwalk() is entered and compared with the state a seed of 1 produces. A
    reseed placed after the walk, or none at all, leaves the two equal.
    """
    entry_states: list[np.ndarray] = []

    def state_recording_rwalk(npts, tau_c, dt):
        entry_states.append(np.array(np.random.get_state()[1]))
        return np.zeros((npts, 3))

    # The walk replaced by a recorder of the generator's state, and no window shown
    monkeypatch.setattr(module, 'rwalk', state_recording_rwalk)
    monkeypatch.setattr(module.plt, 'show', lambda *args, **kwargs: None)

    # The state a seed of 1 gives, then the example run after that seed
    seeded_state = np.array(np.random.RandomState(1).get_state()[1])
    np.random.seed(1)
    plt.close('all')
    try:
        module.rwalk_plot()
    finally:
        plt.close('all')

    assert len(entry_states) == 1, 'the example did not call rwalk() exactly once'
    assert not np.array_equal(entry_states[0], seeded_state), 'rwalk() drew from the seed set before the example'


def test_the_box_is_drawn_from_matlabs_default_view_orthographically(monkeypatch):
    """plot3 with no view(): azimuth -37.5, elevation 30, orthographic, read off the box's corners as drawn.

    In MATLAB's figure the corner at the low ends of x and y is nearest the
    viewer and lowest on the screen, the x edge from it rises to the right and
    the y edge to the left, and the upright edges are drawn the same length. Seen
    orthographically from azimuth -37.5, the x edge spans cot(37.5 deg) times
    the y edge across the screen, and the two edges' slopes multiply to
    sin(elevation)**2 whatever the azimuth.
    """
    drawn_corners: list[np.ndarray] = []

    # The cube's corners: the one at ix + 2*iy + 4*iz lies at the high end of each axis whose index is 1
    box_corners = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], dtype=float)

    def record_the_drawn_box(*args, **kwargs):
        figure = plt.gcf()
        figure.canvas.draw()
        axes = figure.axes[0]
        projected_x, projected_y, _ = proj3d.proj_transform(
            box_corners[:, 0], box_corners[:, 1], box_corners[:, 2], axes.get_proj()
        )
        drawn_corners.append(axes.transData.transform(np.column_stack([projected_x, projected_y])))

    # A walk that stays put, since only the box is read, and the corners recorded where the window would show
    monkeypatch.setattr(module, 'rwalk', lambda npts, tau_c, dt: np.zeros((npts, 3)))
    monkeypatch.setattr(module.plt, 'show', record_the_drawn_box)
    plt.close('all')
    try:
        module.rwalk_plot()
    finally:
        plt.close('all')

    assert len(drawn_corners) == 1, 'the example did not show its figure exactly once'
    corners = drawn_corners[0]
    near_corner = corners[0]
    x_edge = corners[1] - near_corner
    y_edge = corners[2] - near_corner

    # The near corner is the lowest on the screen; x rises to the right and y to the left
    assert near_corner[1] == corners[:, 1].min(), 'the corner at the low ends of x and y is not the lowest drawn'
    assert x_edge[0] > 0 and x_edge[1] > 0, f'the x edge runs {x_edge}, not up to the right'
    assert y_edge[0] < 0 and y_edge[1] > 0, f'the y edge runs {y_edge}, not up to the left'

    # Azimuth: the two floor edges' widths on the screen
    assert x_edge[0] / -y_edge[0] == pytest.approx(1 / np.tan(np.radians(37.5)), rel=1e-3)

    # Elevation: the product of the two floor edges' slopes
    slope_product = (x_edge[1] / x_edge[0]) * (y_edge[1] / -y_edge[0])
    assert slope_product == pytest.approx(np.sin(np.radians(30)) ** 2, rel=1e-3)

    # Orthographic: the four upright edges, at four depths, are drawn the same length
    upright_lengths = np.linalg.norm(corners[4:] - corners[:4], axis=1)
    np.testing.assert_allclose(upright_lengths, upright_lengths[0], rtol=1e-9)
