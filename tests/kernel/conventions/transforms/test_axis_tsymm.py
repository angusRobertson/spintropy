"""Tests for kernel/conventions/transforms/axis_tsymm.py.

Target: src/spintropy/kernel/conventions/transforms/axis_tsymm.py

The gate refuses a logical, as the .m's isnumeric does, and a number gives what it gave.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import axis_tsymm


def test_a_logical_vector_is_refused_with_the_message_of_the_m():
    with pytest.raises(ValueError, match='a must be a real 3x1 vector.'):
        axis_tsymm(np.eye(3), [False, False, True])


def test_a_logical_matrix_is_refused_with_the_message_of_the_m():
    with pytest.raises(ValueError, match='T must be a real 3x3 matrix.'):
        axis_tsymm(np.eye(3, dtype=bool), [0.0, 0.0, 1.0])


def test_an_integer_gives_what_the_same_double_gives():
    assert np.array_equal(axis_tsymm(np.eye(3, dtype=int), [0, 0, 1]), axis_tsymm(np.eye(3), [0.0, 0.0, 1.0]))
