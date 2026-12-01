"""Tests for kernel/conventions/transforms/anax2qter.py.

Target: src/spintropy/kernel/conventions/transforms/anax2qter.py

The gate refuses a logical, as the .m's isnumeric does, and a number gives what it gave.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import anax2qter


@pytest.mark.parametrize(
    'arguments',
    [
        ([False, False, True], 0.5),
        (np.array([False, False, True]), 0.5),
        ([0.0, 0.0, 1.0], True),
    ],
)
def test_a_logical_is_refused_with_the_message_of_the_m(arguments):
    with pytest.raises(ValueError, match='both inputs must be numeric.'):
        anax2qter(*arguments)


def test_an_integer_gives_what_the_same_double_gives():
    assert anax2qter([0, 0, 1], 1) == anax2qter([0.0, 0.0, 1.0], 1.0)
