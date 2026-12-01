"""Tests for kernel/conventions/transforms/weblab2nqi.py.

Target: src/spintropy/kernel/conventions/transforms/weblab2nqi.py

The gate refuses a logical, as the .m's isnumeric does, and a number gives what it gave.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import weblab2nqi


@pytest.mark.parametrize('slot', range(6))
def test_a_logical_is_refused_with_the_message_of_the_m(slot):
    arguments = [1.0, 0.5, 1.5, 0.1, 0.2, 0.3, 2]
    arguments[slot] = True
    with pytest.raises(ValueError, match='all inputs must be numeric.'):
        weblab2nqi(*arguments)


def test_an_integer_gives_what_the_same_double_gives():
    with_integers = weblab2nqi(1, 0, 2, 0, 0, 0, 2)
    with_doubles = weblab2nqi(1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2)
    assert all(np.array_equal(left, right) for left, right in zip(with_integers, with_doubles))
