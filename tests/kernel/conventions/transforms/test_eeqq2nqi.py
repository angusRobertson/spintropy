"""Tests for kernel/conventions/transforms/eeqq2nqi.py.

Target: src/spintropy/kernel/conventions/transforms/eeqq2nqi.py

The gate refuses a logical, as the .m's isnumeric does, and a number gives what it gave.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import eeqq2nqi


@pytest.mark.parametrize(
    'arguments',
    [
        (True, 0.5, 1.5, [0.1, 0.2, 0.3]),
        (1.0, True, 1.5, [0.1, 0.2, 0.3]),
        (1.0, 0.5, True, [0.1, 0.2, 0.3]),
        (1.0, 0.5, 1.5, [True, False, True]),
    ],
)
def test_a_logical_is_refused_with_the_message_of_the_m(arguments):
    with pytest.raises(ValueError, match='all inputs must be numeric.'):
        eeqq2nqi(*arguments)


def test_an_integer_gives_what_the_same_double_gives():
    assert np.array_equal(eeqq2nqi(1, 0, 2, [0, 0, 0]), eeqq2nqi(1.0, 0.0, 2.0, [0.0, 0.0, 0.0]))
