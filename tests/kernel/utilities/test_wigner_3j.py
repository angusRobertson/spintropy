"""Tests for kernel/utilities/wigner_3j.py.

Both headers promise "if physically inadmissible indices are supplied, a zero is
returned". The expected values are MATLAB R2025b's, measured by running
`wigner_3j.m`:

    wigner_3j(1,0,0.5,0.5,1,0)       0, real
    wigner_3j(0,0,0,0,0,1)           0, real
    wigner_3j(1,1,1,-1,-1,0)         0, real
    wigner_3j(0.5,0.5,0,0,-0.5,-0.5) NaN, real
    wigner_3j(0.5,0,0,0,-0.5,0)      0 + NaNi
    wigner_3j(1,0,1,0,0,0)           -0.57735026918962573
    wigner_3j(1,1,1,-1,2,0)          0.18257418583505536
    wigner_3j(0.5,0.5,0.5,-0.5,1,0)  -0.40824829046386307
    wigner_3j(2,1,1,-1,3,0)          -0.1690308509457033

MATLAB's `(-1)^x` is complex on a half-integer exponent and real otherwise, its
`sqrt` is complex below zero, and the zero coefficient then gives a complex zero
that narrows to a real one. numpy's `(-1)**x` gives NaN for a float index and
raises for a negative integer one, and Python's gives a complex zero for a plain
float.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from spintropy import wigner_3j


def _as_type(indices, kind):
    """The six indices in one numeric spelling."""

    return [kind(index) for index in indices]


class TestAdmissibleAgainstMatlab:
    """Admissible indices, which no dtype handling may move."""

    @pytest.mark.parametrize(
        'indices, expected',
        [
            ((1, 0, 1, 0, 0, 0), -0.57735026918962573),
            ((1, 1, 1, -1, 2, 0), 0.18257418583505536),
            ((0.5, 0.5, 0.5, -0.5, 1, 0), -0.40824829046386307),
            ((2, 1, 1, -1, 3, 0), -0.1690308509457033),
        ],
    )
    @pytest.mark.parametrize('kind', [float, np.float64])
    def test_the_values(self, indices, expected, kind):
        value = wigner_3j(*_as_type(indices, kind))

        assert np.isrealobj(value)
        assert value == pytest.approx(expected, rel=1e-15)

    def test_whole_indices_take_any_integer_type(self):
        indices = (1, 1, 1, -1, 2, 0)
        expected = wigner_3j(*_as_type(indices, float))

        assert wigner_3j(*indices) == expected
        assert wigner_3j(*_as_type(indices, np.int64)) == expected
        assert wigner_3j(*_as_type(indices, np.int8)) == expected

    def test_an_unsigned_projection_is_not_negated_in_its_own_width(self):
        expected = wigner_3j(1, -1, 1, 0, 1, 1)

        assert expected != 0
        assert wigner_3j(1, -1, 1, 0, 1, np.uint8(1)) == expected


class TestInadmissibleIndicesGiveAZero:
    """The failing inputs, in every numeric spelling."""

    @pytest.mark.parametrize('kind', [float, np.float64])
    @pytest.mark.parametrize(
        'indices',
        [
            (1, 0, 0.5, 0.5, 1, 0),
            (1, 0, 0, 0, 0.5, 0),
            (0, 0, 0, 0, 0, 1),
            (1, 1, 1, -1, -1, 0),
            (1, 0, 1, 0, -3, 0),
        ],
    )
    def test_a_real_zero(self, indices, kind):
        value = wigner_3j(*_as_type(indices, kind))

        assert np.isrealobj(value)
        assert value == 0

    @pytest.mark.parametrize('kind', [int, np.int64])
    def test_a_negative_integer_exponent(self, kind):
        """(-1)^(-1) is -1 in MATLAB, and numpy refuses it on an integer base."""

        value = wigner_3j(*_as_type((0, 0, 0, 0, 0, 1), kind))

        assert np.isrealobj(value)
        assert value == 0


class TestTheNaNThatMatlabGivesToo:
    """Rank -1/2 divides by zero in both languages, and the header's zero does not hold."""

    def test_an_integer_exponent_gives_a_real_nan(self):
        with np.errstate(divide='ignore', invalid='ignore'):
            value = wigner_3j(0.5, 0.5, 0.0, 0.0, -0.5, -0.5)

        assert np.isrealobj(value)
        assert np.isnan(value)

    def test_a_half_integer_exponent_gives_a_complex_nan(self):
        with np.errstate(divide='ignore', invalid='ignore'):
            value = wigner_3j(0.5, 0.0, 0.0, 0.0, -0.5, 0.0)

        assert np.iscomplexobj(value)
        assert np.isnan(value.imag)


class TestGrumble:
    """Upstream's clauses."""

    def test_a_non_numeric_index_is_refused(self):
        with pytest.raises(ValueError, match='all arguments must be numeric.'):
            wigner_3j('1', 0, 1, 0, 0, 0)

    def test_a_complex_index_is_refused(self):
        with pytest.raises(ValueError, match='all arguments must be numeric.'):
            wigner_3j(1j, 0, 1, 0, 0, 0)

    def test_a_third_integer_is_refused(self):
        with pytest.raises(ValueError, match='all arguments must be integer or half-integer.'):
            wigner_3j(1 / 3, 0, 1, 0, 0, 0)


class TestSelectionRulesAndSymmetries:
    """What the 3j symbol is, whichever way the phase is computed."""

    @staticmethod
    def _spin_states(rank):
        """The projections of one rank, from -rank to rank."""

        return [-rank + k for k in range(int(2 * rank) + 1)]

    @pytest.mark.parametrize('kind', [float, np.float64])
    def test_every_selection_rule_violation_on_a_lattice_is_a_real_zero(self, kind):
        """Ranks and projections up to one: the projections not summing to zero, or a broken triangle."""

        lattice = [0, 0.5, 1]
        projections = [-1, -0.5, 0, 0.5, 1]
        for j1, j2, j3 in itertools.product(lattice, repeat=3):
            for m1, m2, m3 in itertools.product(projections, repeat=3):
                triangle = abs(j1 - j2) <= j3 <= j1 + j2
                if triangle and m1 + m2 + m3 == 0:
                    continue

                value = wigner_3j(*_as_type((j1, m1, j2, m2, j3, m3), kind))

                assert np.isrealobj(value), (j1, m1, j2, m2, j3, m3)
                assert value == 0, (j1, m1, j2, m2, j3, m3)

    @pytest.mark.parametrize('j1, j2, j3', [(1, 1, 1), (1, 1, 2), (1.5, 1, 0.5), (2, 1, 2), (1.5, 1.5, 3)])
    def test_the_orthogonality_sum(self, j1, j2, j3):
        """(2*j3+1) times the sum of squares over m1 and m2 at a fixed m3 is one."""

        for m3 in self._spin_states(j3):
            squares = sum(
                wigner_3j(j1, m1, j2, m2, j3, m3) ** 2 for m1 in self._spin_states(j1) for m2 in self._spin_states(j2)
            )

            assert (2 * j3 + 1) * squares == pytest.approx(1.0, rel=1e-13)

    @pytest.mark.parametrize('j1, j2, j3', [(1, 1, 0), (1, 1, 1), (1, 1, 2), (2, 1, 1), (2, 1, 2), (2, 2, 3)])
    def test_swapping_two_columns_multiplies_by_the_phase_of_the_ranks(self, j1, j2, j3):
        """Whole ranks: the symbol changes by (-1)**(j1+j2+j3), which fixes the sign of the phase."""

        sign = (-1) ** int(j1 + j2 + j3)
        for m1 in self._spin_states(j1):
            for m2 in self._spin_states(j2):
                m3 = -m1 - m2
                if abs(m3) > j3:
                    continue

                swapped = wigner_3j(j2, m2, j1, m1, j3, m3)

                assert swapped == pytest.approx(sign * wigner_3j(j1, m1, j2, m2, j3, m3), abs=1e-14)
