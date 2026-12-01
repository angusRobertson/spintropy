"""Tests for kernel/conventions/transforms/axrh2mat.py.

Target: src/spintropy/kernel/conventions/transforms/axrh2mat.py

The gate refuses a logical, as the .m's isnumeric does, and a number gives what it gave.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import axrh2mat


@pytest.mark.parametrize('slot', range(6))
def test_a_logical_is_refused_with_the_message_of_the_m(slot):
    arguments = [1.0, 2.0, 0.5, 0.1, 0.2, 0.3]
    arguments[slot] = True
    with pytest.raises(ValueError, match='all inputs must be real scalars.'):
        axrh2mat(*arguments)


def test_an_integer_gives_what_the_same_double_gives():
    assert np.array_equal(axrh2mat(1, 2, 1, 0, 0, 0), axrh2mat(1.0, 2.0, 1.0, 0.0, 0.0, 0.0))
