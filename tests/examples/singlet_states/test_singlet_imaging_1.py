"""Tests for examples/singlet_states/singlet_imaging_1.py: the orientation of the movie frames.

`fpl2phan` gives 150-by-15 phantoms, and the .m draws them with `imagesc(real(A))`,
rows down and columns across, so the flow dimension is vertical and the 15-point
cross-section, labelled 'mm', is horizontal. The simulation is replaced by
stand-ins and the image the movie leaves in each panel is read.

Coverage: PARTIAL -- the orientation of the two panels.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.examples.singlet_states.singlet_imaging_1 as module

# The example's own phantom shape: 150 flow points by 15 cross-section points
PHANTOM_SHAPE = (150, 15)


@pytest.fixture
def images(monkeypatch):
    """Run the example on stand-ins; return the array drawn in each panel at the last frame."""
    phantom = np.arange(PHANTOM_SHAPE[0] * PHANTOM_SHAPE[1], dtype=float).reshape(PHANTOM_SHAPE)
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'relaxation', lambda spin_system: 0)
    monkeypatch.setattr(module, 'state', lambda *args: 0)
    monkeypatch.setattr(module, 'singlet', lambda *args: 0)
    monkeypatch.setattr(module, 'imaging', lambda *args: [np.zeros((1, 100)), np.zeros((1, 100))])
    monkeypatch.setattr(module, 'fpl2phan', lambda *args: phantom)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'pause', lambda *args, **kwargs: None)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.singlet_imaging_1()
    figure = plt.gcf()
    yield [np.asarray(axes.images[0].get_array()) for axes in figure.axes[:2]]
    plt.close('all')


def test_the_singlet_panel_is_tall(images):
    assert images[0].shape == PHANTOM_SHAPE


def test_the_magnetisation_panel_is_tall(images):
    assert images[1].shape == PHANTOM_SHAPE


def test_the_real_fpl2phan_gives_each_panel_its_flow_points_down_the_rows(monkeypatch):
    # The trajectory counts up its 2250 Fokker-Planck points, so real fpl2phan's column-major
    # phantom holds row + 150 * column, and MATLAB's imagesc draws that row downwards unchanged,
    # with pixel centres counted from one
    points = PHANTOM_SHAPE[0] * PHANTOM_SHAPE[1]
    trajectory = np.tile(np.arange(points, dtype=float).reshape(points, 1), (1, 100))
    unit_coil = sps.csc_matrix(np.ones((1, 1)))
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'relaxation', lambda spin_system: 0)
    monkeypatch.setattr(module, 'state', lambda *args: unit_coil)
    monkeypatch.setattr(module, 'singlet', lambda *args: unit_coil)
    monkeypatch.setattr(module, 'imaging', lambda *args: [trajectory, trajectory])
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'pause', lambda *args, **kwargs: None)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.singlet_imaging_1()
    figure = plt.gcf()
    drawn = [(np.asarray(axes.images[0].get_array()), axes.images[0].get_extent()) for axes in figure.axes[:2]]
    plt.close('all')
    for image, extent in drawn:
        assert image[3, 2] == 3 + 150 * 2
        assert list(extent) == [0.5, 15.5, 150.5, 0.5]
