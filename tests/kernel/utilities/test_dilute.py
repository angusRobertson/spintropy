"""Tests for kernel/utilities/dilute.py.

dilute.m picks tuples of the dilute isotope with nchoosek, and tuples is a
double there, so tuples=2 is the ordinary call. dilute()'s validation accepts an
integer-valued float for tuples, and the body must then return the subsystems
the integer returns.

Coverage: tuples as an integer, a float, a numpy float and a numpy integer,
checked against the isotope content of the subsystems, the argument left as the
caller wrote it, the default of one, and the rejection of a fractional tuple size.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import create, dilute


def _spin_system():
    """Three 13C and one 1H, so that tuples of one, two and three are all possible."""
    sys = {'magnet': 14.1, 'isotopes': ['13C', '1H', '13C', '13C'], 'output': 'hush'}
    sys['disable'] = ['hygiene']
    inter = {
        'zeeman': {'scalar': [0.0, 1.0, 2.0, 3.0]},
        'coupling': {
            'scalar': [
                [None, 10.0, 20.0, 30.0],
                [None, None, 40.0, 50.0],
                [None, None, None, 60.0],
                [None, None, None, None],
            ]
        },
    }
    return create(sys, inter)


def _content(subsystems):
    """What identifies each subsystem: its composition and its interactions, as text."""
    return [(repr(subsystem['comp']), repr(subsystem['inter'])) for subsystem in subsystems]


def _same_subsystems(result, expected):
    """True when two lists of subsystems hold the same composition and the same interactions, in the same order."""
    return _content(result) == _content(expected)


@pytest.mark.parametrize('tuples', [2.0, np.float64(2.0), np.int64(2)])
def test_an_integer_valued_tuple_size_gives_the_integer_subsystems(tuples):
    """dilute(spin_system, '13C', 2.0) returns the three pairs that dilute(..., 2) returns."""
    spin_system = _spin_system()
    expected = dilute(spin_system, '13C', 2)
    result = dilute(spin_system, '13C', tuples)
    assert len(expected) == 3
    assert _same_subsystems(result, expected)
    assert all(list(subsystem['comp']['isotopes']).count('13C') == 2 for subsystem in result)


def test_a_float_tuple_size_of_three_returns_the_one_subsystem_with_all_of_them():
    """Tuples of three out of three 13C is one subsystem, which keeps all three and the proton."""
    spin_system = _spin_system()
    result = dilute(spin_system, '13C', 3.0)
    assert _same_subsystems(result, dilute(spin_system, '13C', 3))
    assert [list(subsystem['comp']['isotopes']) for subsystem in result] == [['13C', '1H', '13C', '13C']]


def test_the_default_tuple_size_of_one_is_unchanged():
    """With no tuples given, each of the three 13C gets a subsystem of its own, and 1.0 gives the same."""
    spin_system = _spin_system()
    default = dilute(spin_system, '13C')
    assert len(default) == 3
    assert _same_subsystems(dilute(spin_system, '13C', 1.0), default)


def test_the_tuple_size_and_the_spin_system_the_caller_holds_are_not_modified():
    """A float is converted in the function's own scope, and the spin system is copied for each subsystem."""
    spin_system = _spin_system()
    isotopes_before = list(spin_system['comp']['isotopes'])
    tuples = np.float64(2.0)
    dilute(spin_system, '13C', tuples)
    assert isinstance(tuples, np.float64) and tuples == 2.0
    assert list(spin_system['comp']['isotopes']) == isotopes_before


@pytest.mark.parametrize('tuples', [0, 1.5])
def test_a_bad_tuple_size_is_rejected(tuples):
    """A non-positive or fractional tuple size raises, as before."""
    with pytest.raises(ValueError, match='tuples must be a positive integer.'):
        dilute(_spin_system(), '13C', tuples)
