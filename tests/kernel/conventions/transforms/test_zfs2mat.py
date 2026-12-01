"""Tests for kernel/conventions/transforms/zfs2mat.py.

Target: src/spintropy/kernel/conventions/transforms/zfs2mat.py

The gate refuses a logical, as the .m's isnumeric does, and a number gives what it gave.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import zfs2mat


@pytest.mark.parametrize('slot', range(5))
def test_a_logical_is_refused_with_the_message_of_the_m(slot):
    arguments = [1.0, 0.1, 0.2, 0.3, 0.4]
    arguments[slot] = True
    with pytest.raises(ValueError, match='all inputs must be real scalars.'):
        zfs2mat(*arguments)


def test_an_integer_gives_what_the_same_double_gives():
    assert np.array_equal(zfs2mat(1, 0, 0, 0, 0), zfs2mat(1.0, 0.0, 0.0, 0.0, 0.0))
