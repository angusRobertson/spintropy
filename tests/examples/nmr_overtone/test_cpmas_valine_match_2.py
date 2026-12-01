"""Tests for examples/nmr_overtone/cpmas_valine_match_2.py: the orientation of the image.

`intensities` has one row per RF power and one column per spinning rate. The
.m draws `imagesc(x, y, intensities.')`, so the columns of the drawn matrix run
along the RF power axis and its rows along the spinning rate axis. The
simulation is replaced by stand-ins whose value at each grid point encodes its
two indices, and the image the example draws is read.

Coverage: PARTIAL -- the orientation of the image and the captured array.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.nmr_overtone.cpmas_valine_match_2 as module

# The example's own grid: fifty RF powers by fifty spinning rates
GRID = 50


@pytest.fixture
def drawn(monkeypatch):
    """Run the example on stand-ins; return the drawn image array and the captured intensities."""
    captured: dict = {}
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'state', lambda *args: np.zeros(1))
    monkeypatch.setattr(module, 'operator', lambda *args: np.zeros(1))
    monkeypatch.setattr(module, 'parfor', lambda function, indices, arguments: [float(n) for n in indices])
    monkeypatch.setattr(module, 'spinach_capture', captured.update, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.cpmas_valine_match_2()
    image = np.asarray(plt.gcf().axes[0].images[0].get_array())
    yield image, captured['intensities']
    plt.close('all')


def test_the_image_has_the_spinning_rate_down_its_rows(drawn):
    image, _ = drawn
    rf_index, spin_rate_index = 7, 31
    assert image[spin_rate_index, rf_index] == GRID * rf_index + spin_rate_index


def test_the_captured_array_stays_untransposed(drawn):
    _, intensities = drawn
    assert intensities[7, 31] == GRID * 7 + 31
