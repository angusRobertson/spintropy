"""Tests for examples/imaging/diffusion_weighted_2d.py: the figure.

The `.m` opens a figure twice the default width at the default height and
puts the simulated image and the diffusion pattern side by side in it. The
simulation is replaced by a stand-in that returns a known image, and the
figure drawn is read.

Coverage: PARTIAL -- the figure's panels, proportions, titles and images.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.io as sio

import spintropy.examples.imaging.diffusion_weighted_2d as module
from spintropy.demodata import demodata_path
from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES

# The example's own image size
IMAGE_SIZE = (101, 105)

# A known image for the stand-in simulation to return
KNOWN_IMAGE = np.linspace(0.0, 1.0, IMAGE_SIZE[0] * IMAGE_SIZE[1]).reshape(IMAGE_SIZE)


@pytest.fixture
def figure(monkeypatch):
    """Run the example on stand-ins; return the figure it draws, drawn once."""
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'state', lambda *args: np.ones((1, 1)))
    monkeypatch.setattr(module, 'imaging', lambda spin_system, pulse_sequence, parameters: KNOWN_IMAGE.copy())
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.diffusion_weighted_2d()
    fig = plt.gcf()
    fig.canvas.draw()
    yield fig
    plt.close('all')


def test_one_figure_is_drawn(figure):
    assert plt.get_fignums() == [figure.number]


def test_two_panels_sit_side_by_side(figure):
    assert len(figure.axes) == 2
    for k, axes in enumerate(figure.axes):
        spec = axes.get_subplotspec()
        assert spec.get_geometry()[:2] == (1, 2)
        assert spec.num1 == k


def test_the_figure_is_twice_as_wide(figure):
    default_size = np.asarray(_MATLAB_FIGURE_INCHES, dtype=float)
    np.testing.assert_allclose(figure.get_size_inches(), default_size * np.array([2.0, 1.0]))


def test_the_titles_are_those_of_the_m(figure):
    titles = [axes.get_title() for axes in figure.axes]
    assert titles == ['diff.-weighted image', 'diff. coeff. distribution']


def test_the_image_then_the_pattern_is_shown(figure):
    pattern = sio.loadmat(demodata_path('phantoms', 'pattern.mat'))['pattern']
    shown = [np.asarray(axes.images[0].get_array()) for axes in figure.axes]
    assert [len(axes.images) for axes in figure.axes] == [1, 1]
    np.testing.assert_array_equal(shown[0], KNOWN_IMAGE)
    np.testing.assert_array_equal(shown[1], pattern)
