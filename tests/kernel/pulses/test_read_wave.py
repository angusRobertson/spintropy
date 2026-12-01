"""Tests for kernel/pulses/read_wave.py.

For one output point MATLAB's linspace(0, 1, 1) returns 1, so the waveform is sampled at its last point.
np.linspace(0, 1, 1) returns 0, the first point.

Coverage: SCOPE31-PARTIAL - this pins the one-point resampling against the file's own first and last rows.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import spintropy.kernel.pulses.read_wave as read_wave_module
from spintropy import read_wave

WAVEFORM_FILE = 'q5_1000.pk'


def _data_rows():
    """The amplitude and phase columns of the waveform file, as the file lists them."""
    path = os.path.join(os.path.dirname(read_wave_module.__file__), 'pk_files', WAVEFORM_FILE)
    rows = []
    with open(path) as handle:
        for line in handle:
            parts = line.replace(',', ' ').split()
            if len(parts) >= 2 and not line.startswith('#'):
                try:
                    rows.append([float(parts[0]), float(parts[1])])
                except ValueError:
                    continue
    return np.array(rows)


class TestOnePointResampling:
    """The single sample is the last point of the waveform."""

    def test_the_amplitude_is_the_last_amplitude_of_the_file(self):
        amplitude, _, _, _, _ = read_wave(WAVEFORM_FILE, 1)
        np.testing.assert_allclose(amplitude, [_data_rows()[-1, 0] / 100.0], rtol=1e-14)

    def test_the_phase_is_the_unwrapped_phase_of_the_last_point(self):
        _, phase, _, _, _ = read_wave(WAVEFORM_FILE, 1)
        last_phase = np.unwrap(np.pi * _data_rows()[:, 1] / 180.0)[-1]
        np.testing.assert_allclose(phase, [last_phase], rtol=0, atol=1e-12)

    def test_the_amplitude_is_not_the_first_amplitude_of_the_file(self):
        amplitude, _, _, _, _ = read_wave(WAVEFORM_FILE, 1)
        assert amplitude[0] != _data_rows()[0, 0] / 100.0


class TestEndpointsOfLongerResampling:
    """With more points the first and last samples are the ends of the waveform."""

    def test_two_points_are_the_first_and_last_amplitudes(self):
        amplitude, _, _, _, _ = read_wave(WAVEFORM_FILE, 2)
        rows = _data_rows()
        np.testing.assert_allclose(amplitude, [rows[0, 0] / 100.0, rows[-1, 0] / 100.0], rtol=1e-14)


class TestResamplingOntoTheFilesOwnGrid:
    """read_wave.m builds both grids with one linspace, so at the file's own count it returns the file's amplitudes."""

    def test_the_amplitudes_come_back_exactly(self):
        amplitude, _, _, _, _ = read_wave(WAVEFORM_FILE, 1000)
        rows = _data_rows()
        assert rows.shape[0] == 1000
        np.testing.assert_array_equal(amplitude, rows[:, 0] / 100.0)


class TestAWholeNumberFloatPointCount:
    """MATLAB's validation admits a whole-number double point count, and the outputs are the integer's exactly."""

    @pytest.mark.parametrize('as_float', [float, np.float64, np.float32])
    def test_the_outputs_equal_the_integer_outputs(self, as_float):
        expected = read_wave(WAVEFORM_FILE, 200)
        actual = read_wave(WAVEFORM_FILE, as_float(200))
        for actual_output, expected_output in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(actual_output, expected_output)

    def test_the_failing_call_returns_that_many_points(self):
        amplitude, _, _, _, _ = read_wave(WAVEFORM_FILE, 200.0)
        assert amplitude.shape == (200,)

    def test_a_numpy_integer_still_works(self):
        expected = read_wave(WAVEFORM_FILE, 200)
        actual = read_wave(WAVEFORM_FILE, np.int64(200))
        for actual_output, expected_output in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(actual_output, expected_output)

    def test_a_fractional_point_count_is_still_refused(self):
        with pytest.raises(ValueError, match='npoints must be a positive real integer'):
            read_wave(WAVEFORM_FILE, 200.5)


class TestTheCartesianGate:
    """As the .m's `if nargout>3`: a caller that wants the polar waveform alone does no conversion."""

    @pytest.fixture
    def conversion_calls(self, monkeypatch) -> list:
        calls: list = []
        real_conversion = read_wave_module.polar2cartesian

        def counting_conversion(*args):
            calls.append(args)
            return real_conversion(*args)

        monkeypatch.setattr(read_wave_module, 'polar2cartesian', counting_conversion)
        return calls

    def test_the_default_converts(self, conversion_calls):
        _, _, x_part, y_part, _ = read_wave(WAVEFORM_FILE, 50)
        assert len(conversion_calls) == 1
        assert x_part is not None and y_part is not None

    def test_the_polar_waveform_alone_does_no_conversion(self, conversion_calls):
        _, _, x_part, y_part, _ = read_wave(WAVEFORM_FILE, 50, compute_cartesian=False)
        assert conversion_calls == []
        assert x_part is None and y_part is None

    def test_the_gate_changes_no_value(self):
        amplitude_gated, phase_gated, _, _, factor_gated = read_wave(WAVEFORM_FILE, 50, compute_cartesian=False)
        amplitude_full, phase_full, x_part, y_part, factor_full = read_wave(WAVEFORM_FILE, 50)
        assert amplitude_gated.tobytes() == amplitude_full.tobytes()
        assert phase_gated.tobytes() == phase_full.tobytes()
        assert factor_gated == factor_full
        np.testing.assert_allclose(x_part + 1j * y_part, amplitude_full * np.exp(1j * phase_full), rtol=0, atol=1e-14)

    def test_the_flag_must_be_true_or_false(self):
        # Routed through a loosely typed alias, so that the deliberate error is met at runtime
        call: Callable[..., Any] = read_wave
        with pytest.raises(ValueError, match='compute_cartesian must be True or False.'):
            call(WAVEFORM_FILE, 50, compute_cartesian=1)


class TestWhatMatlabReturns:
    """read_wave.m's own numbers for q5_1000.pk at 8 points, printed by R2025b.

    The amplitude and the phase were the same at two outputs and at five.
    """

    # fmt: off
    AMPLITUDE = [0.032702849999999999, 0.27934791750585419, 0.87235832026750837, 0.29510316339659098,
                 0.24483743943404121, 0.18749735374039231, 0.66146480590997259, 0.0032580880000000001]
    PHASE = [3.1415926535897931, 3.1415926535897931, 3.1415926535897931, 0, 0, 0, 0, 0]
    X_PART = [-0.032702849999999999, -0.27934791750585419, -0.87235832026750837, 0.29510316339659098,
              0.24483743943404121, 0.18749735374039231, 0.66146480590997259, 0.0032580880000000001]
    Y_PART = [4.0049440575496019e-18, 3.4210253302202321e-17, 1.0683308246251657e-16, 0, 0, 0, 0, 0]
    # fmt: on
    SCALING = 0.054509950000000001

    def test_the_default_gives_all_five(self):
        amplitude, phase, x_part, y_part, scaling = read_wave(WAVEFORM_FILE, 8)
        np.testing.assert_allclose(amplitude, self.AMPLITUDE, rtol=0, atol=1e-13)
        np.testing.assert_allclose(phase, self.PHASE, rtol=0, atol=1e-13)
        np.testing.assert_allclose(x_part, self.X_PART, rtol=0, atol=1e-13)
        np.testing.assert_allclose(y_part, self.Y_PART, rtol=0, atol=1e-13)
        assert scaling == self.SCALING

    def test_the_closed_gate_leaves_the_polar_waveform(self):
        amplitude, phase, x_part, y_part, scaling = read_wave(WAVEFORM_FILE, 8, compute_cartesian=False)
        np.testing.assert_allclose(amplitude, self.AMPLITUDE, rtol=0, atol=1e-13)
        np.testing.assert_allclose(phase, self.PHASE, rtol=0, atol=1e-13)
        assert x_part is None and y_part is None
        assert scaling == self.SCALING
