"""Tests for examples/nmr_liquids/inad_three_spin_2d.py: the plotted axis and the decoupling field.

The .m plots with a copy of its parameters whose F1 offset is doubled, so that
the double-quantum axis is calibrated, and it sets `parameters.decouple={}`. The
simulation is replaced by stand-ins and what reaches `plot_2d` and `parfor` is read.

Coverage: PARTIAL -- the plotting parameters and the decoupling field.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.nmr_liquids.inad_three_spin_2d as module


@pytest.fixture
def seen(monkeypatch):
    """Run the example on stand-ins; record the parameters parfor and plot_2d received."""
    record: dict = {}

    def recording_parfor(function, indices, arguments, **keywords):
        record['simulation_parameters'] = arguments[2]
        record['simulation_parameters_before'] = dict(arguments[2])
        return keywords['initial']

    def recording_plot_2d(spin_system, spectrum, parameters, *arguments):
        record['plot_parameters'] = parameters

    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'dilute', lambda *args, **kwargs: [])
    monkeypatch.setattr(module, 'parfor', recording_parfor)
    monkeypatch.setattr(module, 'plot_2d', recording_plot_2d)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.inad_three_spin_2d()
    plt.close('all')
    return record


def test_the_f1_offset_of_the_plot_is_doubled(seen):
    assert list(seen['plot_parameters']['offset']) == [2 * 17604.78, 17604.78]


def test_the_simulation_keeps_the_scalar_offset(seen):
    assert seen['simulation_parameters']['offset'] == 17604.78


def test_the_simulation_parameters_carry_an_empty_decoupling_list(seen):
    assert seen['simulation_parameters']['decouple'] == []


def test_the_plot_parameters_are_a_copy(seen):
    assert seen['plot_parameters'] is not seen['simulation_parameters']
    assert np.isscalar(seen['simulation_parameters']['offset'])


def test_the_double_quantum_axis_is_centred_on_twice_the_single_quantum_axis(monkeypatch):
    # A double-quantum coherence of two like spins precesses at the sum of their offsets, so
    # the real plot_2d must draw F1 about 200 ppm where F2 stays about the 100 ppm carrier
    def peak_spectrum(function, indices, arguments, **keywords):
        spectrum = np.zeros_like(keywords['initial'])
        spectrum[4096, 256] = 1.0
        spectrum[4100, 260] = -1.0
        return spectrum

    monkeypatch.setattr(module, 'dilute', lambda *args, **kwargs: [])
    monkeypatch.setattr(module, 'parfor', peak_spectrum)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.inad_three_spin_2d()
    axes = plt.gcf().axes[0]
    f1_centre = np.mean(axes.get_ylim())
    f2_centre = np.mean(axes.get_xlim())
    plt.close('all')
    assert f2_centre == pytest.approx(100.0, abs=1.0)
    assert f1_centre == pytest.approx(200.0, abs=1.0)
