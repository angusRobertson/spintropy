"""Tests for kernel/utilities/cubic_lattice.py.

cubic_lattice.m builds the lattice from n_periods, a double, so n_periods=2 is
the ordinary call there. cubic_lattice()'s validation accepts an integer-valued float
for it, and the body must then behave as it does for the integer: the same
isotope list, the same coordinates and the same translation vectors.

Coverage: the integer-valued float period count (the Python float, the numpy
float and the numpy integer), the lattice itself, and the rejection of a
fractional or non-positive count.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import cubic_lattice


def _lattice_arrays(sys, inter):
    """The lattice as plain data: the isotope list, the coordinate rows and the translation vectors."""
    return sys['isotopes'], np.array(inter['coordinates']), np.array(inter['pbc'])


@pytest.mark.parametrize('n_periods', [2.0, np.float64(2.0), np.int64(2)])
def test_an_integer_valued_period_count_gives_the_integer_lattice(n_periods):
    """cubic_lattice('13C', 2, n_periods) is the same lattice for every way of writing 2."""
    expected_isotopes, expected_coordinates, expected_pbc = _lattice_arrays(*cubic_lattice('13C', 2, 2))
    isotopes, coordinates, pbc = _lattice_arrays(*cubic_lattice('13C', 2, n_periods))
    assert isotopes == expected_isotopes
    assert np.array_equal(coordinates, expected_coordinates)
    assert np.array_equal(pbc, expected_pbc)


def test_a_float_period_count_builds_the_whole_lattice():
    """Two periods in each of three dimensions give eight 13C, a 2 Angstrom grid and three 4 Angstrom vectors."""
    isotopes, coordinates, pbc = _lattice_arrays(*cubic_lattice('13C', 2, 2.0))
    assert isotopes == ['13C'] * 8
    assert coordinates.shape == (8, 3)
    assert sorted(map(tuple, coordinates.tolist())) == [
        (x, y, z) for x in (0.0, 2.0) for y in (0.0, 2.0) for z in (0.0, 2.0)
    ]
    assert np.array_equal(pbc, 4.0 * np.eye(3))


def test_the_period_count_the_caller_passed_is_not_modified():
    """A float is converted in the function's own scope, and the numpy scalar the caller holds is unchanged."""
    n_periods = np.float64(3.0)
    cubic_lattice('1H', 1.5, n_periods)
    assert isinstance(n_periods, np.float64) and n_periods == 3.0


@pytest.mark.parametrize('n_periods', [0, -1, 2.5])
def test_a_bad_period_count_is_rejected(n_periods):
    """A non-positive or fractional count raises, as it did before."""
    with pytest.raises(ValueError, match='n_periods must be a positive real integer.'):
        cubic_lattice('13C', 2, n_periods)
