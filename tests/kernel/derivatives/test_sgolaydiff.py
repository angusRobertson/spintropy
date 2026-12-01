"""Tests for kernel/derivatives/sgolaydiff.py: the column its one library caller hands it, and the shapes around that.

The expected derivative of a sampled parabola is an identity, a quadratic local fit being exact, and is also what
the reference printed for this input in a real run: 2, 4, ... 18, edge samples included.

Coverage: PARTIAL -- this pins the column form, the one-dimensional form, the refusal of a row and the shape the
one library caller hands over. The rest of the contract is asserted by Spinach's finite difference oracle.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from spintropy import inst_freq, sgolaydiff

inst_freq_module = importlib.import_module('spintropy.kernel.optimcon.inst_freq')

SAMPLES = np.arange(1.0, 10.0)
PARABOLA = SAMPLES**2
SLOPE = 2.0 * SAMPLES


def test_a_column_gives_the_exact_slope_of_a_parabola_as_a_column():
    """Identity: a quadratic fit over five points reproduces a parabola, at the edges too."""
    derivative = sgolaydiff(PARABOLA.reshape(-1, 1), 1, 5, 2)
    assert derivative.shape == (9, 1)
    np.testing.assert_allclose(derivative[:, 0], SLOPE, rtol=0, atol=1e-11)


def test_a_one_dimensional_signal_gives_the_numbers_of_the_column():
    """sgolaydiff also takes a one-dimensional array, and returns it in that shape."""
    derivative = sgolaydiff(PARABOLA, 1, 5, 2)
    assert derivative.shape == (9,)
    np.testing.assert_array_equal(derivative, sgolaydiff(PARABOLA.reshape(-1, 1), 1, 5, 2)[:, 0])


def test_a_row_is_refused_as_the_reference_refuses_it():
    """A 1-by-9 row has one sample row: the reference raises this message for the same input."""
    with pytest.raises(ValueError, match='y must contain at least three sample rows.'):
        sgolaydiff(PARABOLA.reshape(1, -1), 1, 5, 2)


def test_the_library_caller_hands_over_a_column(monkeypatch):
    """inst_freq unwraps a column and differentiates it, so the shape is settled by the caller."""
    received = []
    real_sgolaydiff = inst_freq_module.sgolaydiff

    def recording_sgolaydiff(signal, *arguments):
        received.append(signal.shape)
        return real_sgolaydiff(signal, *arguments)

    monkeypatch.setattr(inst_freq_module, 'sgolaydiff', recording_sgolaydiff)
    dt = 1e-3
    tone = np.exp(2j * np.pi * 50.0 * dt * np.arange(64.0))
    frequency = inst_freq(tone, dt, 5, 2, 0.0)
    assert received == [(64, 1)]
    np.testing.assert_allclose(frequency, 50.0, rtol=1e-10)
