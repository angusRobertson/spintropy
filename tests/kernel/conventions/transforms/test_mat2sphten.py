"""Tests for kernel/conventions/transforms/mat2sphten.py.

Target: src/spintropy/kernel/conventions/transforms/mat2sphten.py

The gate refuses a logical, as the .m's isnumeric does, and a number gives what it gave.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import mat2sphten


def test_a_logical_is_refused_with_the_message_of_the_m():
    with pytest.raises(ValueError, match='the argument must be a real 3x3 matrix.'):
        mat2sphten(np.eye(3, dtype=bool))


def test_an_integer_gives_what_the_same_double_gives():
    with_integers = mat2sphten(np.diag([2, 4, 6]))
    with_doubles = mat2sphten(np.diag([2.0, 4.0, 6.0]))
    assert all(np.array_equal(left, right) for left, right in zip(with_integers, with_doubles))
