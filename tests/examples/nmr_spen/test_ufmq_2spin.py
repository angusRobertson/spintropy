"""Tests for examples/nmr_spen/ufmq_2spin.py: the figure.

The `.m` opens a figure with kfigure, draws the echoes with imagesc in the
left panel and the ultrafast spectrum with plot_uf in the right one. The
simulation is replaced by a stand-in that returns known echoes, and the
figure drawn is read.

Coverage: PARTIAL -- the figure's panels, what each one shows, the echo
panel's limits and the labels, and the outputs handed to the capture.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.contour import ContourSet
from numpy.fft import fft, fftshift

import spintropy.examples.nmr_spen.ufmq_2spin as module
from spintropy import kfigure

# The example's own echo array size: k-space points by acquisition loops
ECHO_SIZE = (120, 50)

# Known complex echoes for the stand-in simulation to return
_GENERATOR = np.random.default_rng(20261115)
KNOWN_ECHOES = _GENERATOR.standard_normal(ECHO_SIZE) + 1j * _GENERATOR.standard_normal(ECHO_SIZE)


@pytest.fixture
def run(monkeypatch):
    """Run the example on stand-ins; return the figures it opened, drawn once, and what it captured."""
    captured = {}
    monkeypatch.setattr(module, 'create', lambda sys, inter: {'inter': {'magnet': sys['magnet']}})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'state', lambda *args: np.ones((1, 1)))
    monkeypatch.setattr(module, 'imaging', lambda spin_system, pulse_sequence, parameters: KNOWN_ECHOES.copy())
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: captured.update(outputs))
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    open_before = set(plt.get_fignums())
    module.ufmq_2spin()
    figures = [plt.figure(number) for number in sorted(set(plt.get_fignums()) - open_before)]
    for figure in figures:
        figure.canvas.draw()
    yield figures, captured
    for figure in figures:
        plt.close(figure)


@pytest.fixture
def figure(run):
    """The one figure the example draws."""
    figures, _ = run
    assert len(figures) == 1
    return figures[0]


def test_one_figure_is_drawn(run):
    figures, _ = run
    assert len(figures) == 1


def test_the_figure_is_opened_by_kfigure(figure):
    reference = kfigure()
    engine_type = type(reference.get_layout_engine())
    plt.close(reference)
    assert figure.get_layout_engine() is not None
    assert type(figure.get_layout_engine()) is engine_type


def test_two_panels_sit_side_by_side(figure):
    assert len(figure.axes) == 2
    for k, axes in enumerate(figure.axes):
        spec = axes.get_subplotspec()
        assert spec.get_geometry()[:2] == (1, 2)
        assert spec.num1 == k


def test_the_left_panel_shows_the_imaginary_part_of_the_echoes(figure):
    echo_axes = figure.axes[0]
    assert len(echo_axes.images) == 1
    np.testing.assert_array_equal(np.asarray(echo_axes.images[0].get_array()), np.imag(KNOWN_ECHOES))


def test_each_echo_pixel_is_centred_on_its_1_based_index(figure):
    echo_axes = figure.axes[0]
    n_k_points, n_t2_points = ECHO_SIZE
    assert echo_axes.images[0].get_extent() == pytest.approx([0.5, n_t2_points + 0.5, n_k_points + 0.5, 0.5])
    assert echo_axes.get_xlim() == pytest.approx((0.5, n_t2_points + 0.5))
    assert echo_axes.get_ylim() == pytest.approx((n_k_points + 0.5, 0.5))


def test_the_echo_panel_fills_its_box(figure):
    assert figure.axes[0].get_aspect() == 'auto'


def test_the_right_panel_is_a_contour_plot_with_both_axes_reversed(figure):
    spectrum_axes = figure.axes[1]
    assert sum(isinstance(artist, ContourSet) for artist in spectrum_axes.collections) == 1
    assert spectrum_axes.xaxis_inverted()
    assert spectrum_axes.yaxis_inverted()


def test_the_axis_labels_are_those_of_the_m(figure):
    labels = [(axes.get_xlabel(), axes.get_ylabel()) for axes in figure.axes]
    assert labels == [(r'$t_2$ dimension points', 'k-space points'), ('1Q / ppm', 'MQ / ppm')]


def test_the_captured_outputs_are_the_echoes_and_their_spectrum(run):
    _, captured = run
    assert sorted(captured) == ['ktdata', 'kwdata_sim']
    np.testing.assert_array_equal(captured['ktdata'], KNOWN_ECHOES)
    np.testing.assert_array_equal(captured['kwdata_sim'], fftshift(fft(KNOWN_ECHOES, axis=1), axes=1))
