"""Tests for examples/nmr_paramag/dft_density.py: the three figures.

The .m opens a figure of its own with `kfigure()` before `volplot`, so it keeps
three figures: HFC against distributed, point against distributed, and the
three-dimensional field. `volplot` clears the current figure, so without the
third `kfigure()` the second scatter is destroyed. The field solver and the plot
helpers are replaced by stand-ins, `volplot` by one that clears the current
figure as the real one does.

Coverage: PARTIAL -- the number and content of the figures.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.nmr_paramag.dft_density as module


@pytest.fixture
def figures(monkeypatch):
    """Run the example on stand-ins; return the figures that exist at the end."""

    def clearing_volplot(cube, ext, ax=None):
        plt.gcf().clf()
        plt.gcf().add_subplot(111, projection='3d')

    real_xyz = module.sio.loadmat(module.demodata_path('spindens', 'tetra_py_probden.mat'))['xyz']
    monkeypatch.setattr(module, 'kpcs', lambda *args: (np.zeros(len(real_xyz)), np.ones((2, 2, 2))))
    monkeypatch.setattr(module, 'volplot', clearing_volplot)
    monkeypatch.setattr(module, 'molplot', lambda *args: None)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.dft_density()
    yield [plt.figure(number) for number in plt.get_fignums()]
    plt.close('all')


def test_three_figures_are_kept(figures):
    assert len(figures) == 3


def test_the_point_against_distributed_scatter_survives_the_volume_plot(figures):
    assert len(figures[1].axes[0].lines) == 2


def test_the_volume_is_drawn_on_the_third_figure(figures):
    assert figures[2].axes[0].name == '3d'


def test_the_real_volplot_and_molplot_keep_the_scatter_of_the_second_figure(monkeypatch):
    # The real plotting functions on a small field: two 2-D scatter figures, then one 3-D figure
    real_xyz = module.sio.loadmat(module.demodata_path('spindens', 'tetra_py_probden.mat'))['xyz']
    monkeypatch.setattr(module, 'kpcs', lambda *args: (np.zeros(len(real_xyz)), np.ones((3, 3, 3))))
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.dft_density()
    shape = [(figure.axes[0].name, len(figure.axes[0].lines)) for figure in map(plt.figure, plt.get_fignums())]
    plt.close('all')
    assert shape[:2] == [('rectilinear', 2), ('rectilinear', 2)]
    assert len(shape) == 3
    assert shape[2][0] == '3d'
