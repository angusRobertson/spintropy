"""Tests for examples/nmr_paramag/point_vs_distr.py: the nuclei over the density.

The .m calls `volplot(rho,ext); hold on; plot3(x,y,z,'b.')`, so the nuclei are
drawn into the axes `volplot` made. `volplot` clears the current figure, which
removes any axes made before it, so the nuclei have to go into the axes it
leaves current. `volplot` is replaced by one that clears the figure as the real
one does, and the example is stopped at the first solver call.

Coverage: PARTIAL -- the nuclei overlay on the density figure.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.nmr_paramag.point_vs_distr as module


class _ReachedTheSolver(Exception):
    """Raised by the recording solver: nothing after the plot is needed here."""


@pytest.fixture
def density_axes(monkeypatch):
    """Run the example up to its first solver call; return the axes volplot left current."""

    def clearing_volplot(cube, ext, ax=None):
        plt.gcf().clf()
        plt.gcf().add_subplot(111, projection='3d')

    def stopping_kpcs(*args):
        raise _ReachedTheSolver()

    monkeypatch.setattr(module, 'volplot', clearing_volplot)
    monkeypatch.setattr(module, 'kpcs', stopping_kpcs)
    plt.close('all')
    with pytest.raises(_ReachedTheSolver):
        module.point_vs_distr()
    yield plt.gcf().axes[0]
    plt.close('all')


def test_the_nuclei_are_drawn_into_the_figure_that_is_shown(density_axes):
    assert len(density_axes.lines) == 1


def test_all_hundred_nuclei_are_in_that_line(density_axes):
    assert len(density_axes.lines[0].get_xdata()) == 100


def test_the_real_volplot_leaves_one_axes_with_the_nuclei_on_it(monkeypatch):
    # The real volplot, on a small cube, so that what it clears and what it leaves current is its own
    real_volplot = module.volplot

    def small_cube_volplot(cube, ext):
        real_volplot(np.ones((3, 3, 3)), ext)

    def stopping_kpcs(*args):
        raise _ReachedTheSolver()

    monkeypatch.setattr(module, 'volplot', small_cube_volplot)
    monkeypatch.setattr(module, 'kpcs', stopping_kpcs)
    plt.close('all')
    with pytest.raises(_ReachedTheSolver):
        module.point_vs_distr()
    figure_count = len(plt.get_fignums())
    shown_axes = plt.gcf().axes
    plt.close('all')
    assert figure_count == 1
    assert len(shown_axes) == 1
    assert shown_axes[0].name == '3d'

    # The nuclei share the axes with the density planes the real volplot drew
    assert len(shown_axes[0].collections) > 0
    assert len(shown_axes[0].lines) == 1
    assert len(shown_axes[0].lines[0].get_data_3d()[2]) == 100
