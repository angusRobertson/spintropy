"""Tests for kernel/plotting/axis_1d.py.

With a two-element sweep and a zero-fill of 1, the axis has one point. MATLAB's linspace returns the end of
the sweep for one point, where np.linspace returns its start.

axis_1d.m indexes the sweep linearly, parameters.sweep(1) and parameters.sweep(2), and takes any 1 x 1 as a scalar,
so a sweep is the same in any shape. It refuses a non-numeric sweep. Measured in R2025b: [-1000 3000] and
[-1000; 3000] give the same axis, 2500 gives -1250 to 937.5 at 8 points, and a char, a logical, a cell and a complex
sweep each raise 'elements of parameters.sweep must be real numbers.'.

Coverage: SCOPE31-PARTIAL - this pins the one-point axis, a three-point axis, the shape and the type of the sweep.
"""

from __future__ import annotations

import struct
import warnings

import numpy as np
import pytest
from matplotlib.mathtext import MathTextParser

from spintropy import axis_1d


def _spin_system():
    """A silent spin system with one carbon and no field."""
    return {'comp': {'isotopes': ['13C']}, 'inter': {'magnet': 0.0}, 'sys': {'output': 'hush'}}


class TestTwoElementSweep:
    """The axis runs from the first to the second element of the sweep."""

    def test_one_point_is_the_upper_edge_of_the_sweep(self):
        parameters = {'spins': ['13C'], 'sweep': [-200, 300], 'zerofill': 1, 'axis_units': 'Hz'}
        ax, _ = axis_1d(_spin_system(), parameters)
        np.testing.assert_array_equal(ax, [300.0])

    def test_three_points_span_the_sweep(self):
        parameters = {'spins': ['13C'], 'sweep': [-200, 300], 'zerofill': 3, 'axis_units': 'Hz'}
        ax, _ = axis_1d(_spin_system(), parameters)
        np.testing.assert_array_equal(ax, [-200.0, 50.0, 300.0])


class TestAgainstMatlabToTheBit:
    """axis_1d.m in R2025b with a two-element sweep of [-200 300], printed with %bx."""

    def test_one_point(self):
        parameters = {'spins': ['13C'], 'sweep': [-200, 300], 'zerofill': 1, 'axis_units': 'Hz'}
        ax, _ = axis_1d(_spin_system(), parameters)
        assert ax.tolist() == [struct.unpack('>d', bytes.fromhex('4072c00000000000'))[0]]

    def test_seven_points(self):
        parameters = {'spins': ['13C'], 'sweep': [-200, 300], 'zerofill': 7, 'axis_units': 'Hz'}
        ax, _ = axis_1d(_spin_system(), parameters)
        matlab_bits = [
            'c069000000000000',
            'c05d2aaaaaaaaaab',
            'c040aaaaaaaaaaac',
            '4049000000000000',
            '4060aaaaaaaaaaaa',
            '406b155555555556',
            '4072c00000000000',
        ]
        expected = [struct.unpack('>d', bytes.fromhex(word))[0] for word in matlab_bits]
        np.testing.assert_array_equal(ax, expected)


def _bits(word: str) -> float:
    """The double that MATLAB printed with %bx."""
    return struct.unpack('>d', bytes.fromhex(word))[0]


class TestTheShapeOfTheSweep:
    """MATLAB's isscalar and linear indexing see no difference between the shapes of a sweep."""

    def test_a_one_by_one_sweep_is_the_number_with_no_numpy_warning(self):
        common = {'spins': ['13C'], 'offset': 0.0, 'zerofill': 8, 'axis_units': 'Hz'}
        expected, _ = axis_1d(_spin_system(), {**common, 'sweep': 2500.0})

        # numpy 2.3 deprecates float() of an array with ndim > 0, and says it will become an error
        with warnings.catch_warnings():
            warnings.simplefilter('error', DeprecationWarning)
            ax, _ = axis_1d(_spin_system(), {**common, 'sweep': np.array([[2500.0]])})

        np.testing.assert_array_equal(ax, expected)
        assert ax[0] == _bits('c093880000000000')
        assert ax[-1] == _bits('408d4c0000000000')

    @pytest.mark.parametrize(
        'sweep',
        [np.array([[-1000.0, 3000.0]]), np.array([[-1000.0], [3000.0]])],
        ids=['1x2-row', '2x1-column'],
    )
    def test_a_two_element_sweep_in_two_dimensions_is_read_linearly(self, sweep):
        common = {'spins': ['13C'], 'zerofill': 8, 'axis_units': 'Hz'}
        expected, _ = axis_1d(_spin_system(), {**common, 'sweep': [-1000.0, 3000.0]})
        ax, _ = axis_1d(_spin_system(), {**common, 'sweep': sweep})

        np.testing.assert_array_equal(ax, expected)
        assert ax[0] == _bits('c08f400000000000')
        assert ax[-1] == _bits('40a7700000000000')

    def test_a_row_in_the_wrong_order_is_refused_as_the_list_is(self):
        parameters = {'spins': ['13C'], 'zerofill': 8, 'axis_units': 'Hz', 'sweep': np.array([[3000.0, -1000.0]])}
        with pytest.raises(ValueError, match='must be smaller than the second'):
            axis_1d(_spin_system(), parameters)


class TestTheTypeOfTheSweep:
    """The grumble of axis_1d.m refuses whatever isnumeric refuses, and anything complex."""

    @pytest.mark.parametrize(
        'sweep',
        ['abc', True, None, [None], [True, False], [1.0 + 2.0j, 3.0]],
        ids=['string', 'bool', 'none', 'list-of-none', 'list-of-bool', 'complex'],
    )
    def test_a_sweep_that_is_not_real_numbers_is_refused(self, sweep):
        parameters = {'spins': ['13C'], 'offset': 0.0, 'zerofill': 8, 'axis_units': 'Hz', 'sweep': sweep}
        with pytest.raises(ValueError, match='must be real numbers'):
            axis_1d(_spin_system(), parameters)

    @pytest.mark.parametrize('sweep', [2500, np.int64(2500), np.float32(2500.0), np.array(2500)])
    def test_every_numeric_type_is_taken(self, sweep):
        common = {'spins': ['13C'], 'offset': 0.0, 'zerofill': 8, 'axis_units': 'Hz'}
        ax, _ = axis_1d(_spin_system(), {**common, 'sweep': sweep})
        expected, _ = axis_1d(_spin_system(), {**common, 'sweep': 2500.0})
        np.testing.assert_array_equal(ax, expected)


class TestTheZeroFill:
    """The grumble of axis_1d.m requires zerofill to be present and to be a positive whole real scalar."""

    @staticmethod
    def _parameters(**changes):
        parameters = {'spins': ['13C'], 'offset': 0.0, 'zerofill': 8, 'axis_units': 'Hz', 'sweep': 1000.0}
        parameters.update(changes)
        return parameters

    @pytest.mark.parametrize(
        'zerofill',
        [256.5, [256, 512], 0, -4, 2.0 + 1.0j, 'abc', True, np.array([8, 16]), np.nan, np.inf],
        ids=['fraction', 'two-element', 'zero', 'negative', 'complex', 'string', 'bool', 'array', 'nan', 'inf'],
    )
    def test_a_zerofill_that_is_not_a_positive_integer_is_refused(self, zerofill):
        with pytest.raises(ValueError, match='zerofill.* must be a positive integer'):
            axis_1d(_spin_system(), self._parameters(zerofill=zerofill))

    def test_a_missing_zerofill_is_refused_with_the_message_of_the_m(self):
        parameters = self._parameters()
        del parameters['zerofill']
        with pytest.raises(ValueError, match='zerofill should be specified'):
            axis_1d(_spin_system(), parameters)

    @pytest.mark.parametrize('zerofill', [8, np.int64(8), 8.0, np.float32(8.0), np.array(8), [8], np.array([8.0])])
    def test_every_way_of_writing_a_whole_scalar_gives_the_same_axis(self, zerofill):
        ax, _ = axis_1d(_spin_system(), self._parameters(zerofill=zerofill))
        expected, _ = axis_1d(_spin_system(), self._parameters(zerofill=8))
        assert ax.shape == (8,)
        np.testing.assert_array_equal(ax, expected)

    def test_the_smallest_zerofill_the_reference_measures_gives_that_many_points(self):
        """Measured in R2025b: a zero-fill of 3 gives 3 points."""

        ax, _ = axis_1d(_spin_system(), self._parameters(zerofill=3))
        assert ax.shape == (3,)

    def test_a_zero_imaginary_part_is_not_a_complex_zerofill(self):
        """Measured in R2025b: 256+0i narrows to 256 and gives 256 points, as 256 does."""

        ax, _ = axis_1d(_spin_system(), self._parameters(zerofill=8 + 0j))
        expected, _ = axis_1d(_spin_system(), self._parameters(zerofill=8))
        np.testing.assert_array_equal(ax, expected)


class TestIsotopeLabel:
    """The label puts the mass number in a LaTeX superscript, as the .m's iso_label does."""

    @pytest.mark.parametrize(
        'units, tail',
        [
            ('Hz', ' offset frequency / Hz'),
            ('kHz', ' offset frequency / kHz'),
            ('MHz', ' offset frequency / MHz'),
            ('GHz', ' offset frequency / GHz'),
            ('MHz-labframe', ' frequency / MHz'),
            ('GHz-labframe', ' frequency / GHz'),
        ],
    )
    def test_a_nuclear_isotope_gets_a_superscript(self, units, tail):
        parameters = {'spins': ['195Pt'], 'sweep': [-200, 300], 'zerofill': 3, 'axis_units': units}
        system = {'comp': {'isotopes': ['195Pt']}, 'inter': {'magnet': 5.0}, 'sys': {'output': 'hush'}}
        _, ax_label = axis_1d(system, parameters)
        assert ax_label == '$^{195}$Pt' + tail

    def test_ppm_label_has_the_superscript(self):
        parameters = {'spins': ['1H'], 'sweep': [-200, 300], 'zerofill': 3, 'axis_units': 'ppm'}
        system = {'comp': {'isotopes': ['1H']}, 'inter': {'magnet': 5.0}, 'sys': {'output': 'hush'}}
        _, ax_label = axis_1d(system, parameters)
        assert ax_label == '$^{1}$H chemical shift / ppm'

    def test_an_electron_is_left_alone(self):
        parameters = {'spins': ['E'], 'sweep': [-200, 300], 'zerofill': 3, 'axis_units': 'Hz'}
        system = {'comp': {'isotopes': ['E']}, 'inter': {'magnet': 5.0}, 'sys': {'output': 'hush'}}
        _, ax_label = axis_1d(system, parameters)
        assert ax_label == 'E offset frequency / Hz'

    def test_a_label_starting_with_a_letter_followed_by_digits_is_left_alone(self):
        parameters = {'spins': ['E8'], 'sweep': [-200, 300], 'zerofill': 3, 'axis_units': 'Hz'}
        system = {'comp': {'isotopes': ['E8']}, 'inter': {'magnet': 5.0}, 'sys': {'output': 'hush'}}
        _, ax_label = axis_1d(system, parameters)
        assert ax_label == 'E8 offset frequency / Hz'

    @pytest.mark.parametrize(
        'spin_name, units, expected',
        [
            ('195Pt', 'ppm', '$^{195}$Pt chemical shift / ppm'),
            ('195Pt', 'gtensor', '$^{195}$Pt g-tensor / $\\mu_B$'),
            ('1H', 'gtensor', '$^{1}$H g-tensor / $\\mu_B$'),
            ('E', 'gtensor', 'E g-tensor / $\\mu_B$'),
            ('195Pt', 'Gauss', 'Magnetic induction / Gauss'),
            ('195Pt', 'points', 'digitisation points'),
        ],
    )
    def test_the_label_is_the_dot_ms_and_matplotlib_can_typeset_it(self, spin_name, units, expected):
        """The label reads as sprintf('$^{%s}$%s',...) builds it, and mathtext parses the whole of it."""
        parameters = {'spins': [spin_name], 'sweep': [-200, 300], 'zerofill': 3, 'axis_units': units}
        system = {
            'comp': {'isotopes': [spin_name]},
            'inter': {'magnet': 5.0},
            'sys': {'output': 'hush'},
            'tols': {'freeg': 2.0023},
        }
        _, ax_label = axis_1d(system, parameters)
        assert ax_label == expected
        assert MathTextParser('path').parse(ax_label) is not None
