"""Tests for kernel/conventions/transforms/euler2dcm.py.

Target: src/spintropy/kernel/conventions/transforms/euler2dcm.py

The gate refuses a logical, as the .m's isnumeric does, and a number gives what it gave.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import euler2dcm


@pytest.mark.parametrize('slot', range(3))
def test_a_logical_is_refused_with_the_message_of_the_m(slot):
    arguments = [0.1, 0.2, 0.3]
    arguments[slot] = True
    with pytest.raises(ValueError, match='all inputs must be numeric.'):
        euler2dcm(*arguments)


def test_a_logical_vector_is_refused_with_the_message_of_the_m():
    with pytest.raises(ValueError, match='all inputs must be numeric.'):
        euler2dcm(np.array([True, False, True]))


def test_an_integer_gives_what_the_same_double_gives():
    assert np.array_equal(euler2dcm(1, 2, 3), euler2dcm(1.0, 2.0, 3.0))
    assert np.array_equal(euler2dcm(np.array([1, 2, 3])), euler2dcm(1.0, 2.0, 3.0))
