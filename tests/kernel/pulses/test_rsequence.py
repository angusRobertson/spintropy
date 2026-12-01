"""Tests for kernel/pulses/rsequence.py.

`rsequence` returns the phases, amplitude and element durations of a symmetry-based RN sequence. MATLAB's
validation tests `mod(x,1)~=0` for the three counts, so a whole-number double is a legal count there, and
`rsequence`'s validation admits a whole-number float for the same reason.

Coverage: SCOPE31-PARTIAL - this pins the phase grid of one sequence, the whole-number float counts and the
refusals.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import rsequence

ELEMENTS = ('180_pulse', '90270_pulse')
SUPERCYCLES = ('hetero_single_quantum', 'homo_double_quantum_nupicycle', 'homo_double_quantum_nucycle')


def _assert_outputs_equal(actual, expected):
    """The three outputs agree exactly, array for array."""
    for actual_output, expected_output in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(actual_output, expected_output)


class TestPhaseGrid:
    """The alternating phase of a plain inversion-pulse sequence."""

    def test_the_phases_alternate_in_sign(self):
        phases, _, _ = rsequence(1, 4, 1, 1, 1000, '180_pulse', 'homo_double_quantum_nucycle')
        unit = np.pi / 4
        np.testing.assert_allclose(phases, [unit, -unit, unit, -unit, -unit, unit, -unit, unit], rtol=0, atol=1e-15)

    def test_the_repeats_tile_the_phases(self):
        once, _, _ = rsequence(1, 4, 1, 1, 1000, '180_pulse', 'homo_double_quantum_nucycle')
        twice, _, _ = rsequence(1, 4, 1, 2, 1000, '180_pulse', 'homo_double_quantum_nucycle')
        np.testing.assert_array_equal(twice, np.tile(once, 2))


class TestWholeNumberFloatCounts:
    """Whole-number floats are the .m's natural counts and give the integer call's outputs exactly."""

    @pytest.mark.parametrize('element_type', ELEMENTS)
    @pytest.mark.parametrize('supercycle_type', SUPERCYCLES)
    @pytest.mark.parametrize('as_float', [float, np.float64])
    def test_a_float_block_count_equals_the_integer_call(self, element_type, supercycle_type, as_float):
        expected = rsequence(1, 4, 1, 1, 1000, element_type, supercycle_type)
        actual = rsequence(1, as_float(4), 1, 1, 1000, element_type, supercycle_type)
        _assert_outputs_equal(actual, expected)

    @pytest.mark.parametrize('as_float', [float, np.float64])
    def test_a_float_repeat_count_equals_the_integer_call(self, as_float):
        expected = rsequence(1, 4, 1, 3, 1000, '180_pulse', 'homo_double_quantum_nucycle')
        actual = rsequence(1, 4, 1, as_float(3), 1000, '180_pulse', 'homo_double_quantum_nucycle')
        _assert_outputs_equal(actual, expected)

    def test_all_three_counts_as_floats_equal_the_integer_call(self):
        expected = rsequence(2, 9, 1, 2, 1000, '90270_pulse', 'hetero_single_quantum')
        actual = rsequence(2.0, 9.0, 1, 2.0, 1000, '90270_pulse', 'hetero_single_quantum')
        _assert_outputs_equal(actual, expected)

    def test_numpy_integers_still_work(self):
        expected = rsequence(1, 4, 1, 2, 1000, '180_pulse', 'homo_double_quantum_nucycle')
        actual = rsequence(np.int64(1), np.int64(4), 1, np.int64(2), 1000, '180_pulse', 'homo_double_quantum_nucycle')
        _assert_outputs_equal(actual, expected)


class TestRefusals:
    """A count that is not a positive whole number is refused, and so is an unknown element type."""

    @pytest.mark.parametrize('block_count', [0, 2.5])
    def test_a_bad_block_count_is_refused(self, block_count):
        with pytest.raises(ValueError, match='n_blocks_per_period must be a positive real integer'):
            rsequence(1, block_count, 1, 1, 1000, '180_pulse', 'homo_double_quantum_nucycle')

    @pytest.mark.parametrize('repeats', [0, 1.5])
    def test_a_bad_repeat_count_is_refused(self, repeats):
        with pytest.raises(ValueError, match='n_cycle_repeats must be a positive real integer'):
            rsequence(1, 4, 1, repeats, 1000, '180_pulse', 'homo_double_quantum_nucycle')

    def test_an_unknown_element_is_refused(self):
        with pytest.raises(ValueError, match='unknown sequence element type'):
            rsequence(1, 4, 1, 1, 1000, 'nope', 'homo_double_quantum_nucycle')
