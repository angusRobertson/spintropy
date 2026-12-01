"""Tests for examples/nmr_proteins/ct_hsqc_gb1.py: the plotted quantity.

The .m plots `-real(spectrum)` with the 'positive' contour option, the
sign-inverted absorptive part of its States-processed spectrum, where an older
revision plotted the magnitude. The simulation is replaced by stand-ins whose
fid is built so that the real part is negative at one point and the magnitude is
not, and the array handed to `plot_2d` is read.

Coverage: PARTIAL -- the array and the sign option handed to `plot_2d`.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.nmr_proteins.ct_hsqc_gb1 as module


@pytest.fixture
def seen(monkeypatch):
    """Run the example on stand-ins; return the spectrum captured and what plot_2d received."""
    record: dict = {}
    rng = np.random.default_rng(7)
    shape = (16, 16)
    fid = {
        'pos': rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        'neg': rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
    }

    def recording_plot_2d(spin_system, spectrum, parameters, *arguments):
        record['plotted'] = np.array(spectrum)
        record['arguments'] = arguments

    monkeypatch.setattr(module, 'create', lambda sys, inter: {'comp': {'isotopes': []}})
    monkeypatch.setattr(module, 'kill_spin', lambda spin_system, mask: spin_system)
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'liquid', lambda *args: fid)
    monkeypatch.setattr(module, 'apodisation', lambda spin_system, signal, window: signal)
    monkeypatch.setattr(module, 'plot_2d', recording_plot_2d)
    monkeypatch.setattr(
        module, 'spinach_capture', lambda **outputs: record.update(captured=outputs['spectrum']), raising=False
    )
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.ct_hsqc_gb1()
    plt.close('all')
    return record


def test_the_plotted_array_is_minus_the_real_part(seen):
    np.testing.assert_array_equal(seen['plotted'], -np.real(seen['captured']))


def test_the_plotted_array_is_not_the_magnitude(seen):
    assert np.any(seen['plotted'] < 0)
    assert not np.array_equal(seen['plotted'], np.abs(seen['captured']))


def test_the_contours_are_the_positive_ones(seen):
    assert seen['arguments'][-1] == 'positive'
