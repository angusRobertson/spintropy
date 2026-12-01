"""Tests for kernel/conventions/transforms/dcm2wigner.py.

Target: src/spintropy/kernel/conventions/transforms/dcm2wigner.py

The gate refuses a logical, as the .m's isnumeric does, and a number gives what it gave.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import dcm2wigner


def test_a_logical_is_refused_with_the_message_of_the_m():
    with pytest.raises(ValueError, match='DCM must be a real 3x3 matrix.'):
        dcm2wigner(np.eye(3, dtype=bool))


def test_an_integer_gives_what_the_same_double_gives():
    assert np.array_equal(dcm2wigner(np.eye(3, dtype=int)), dcm2wigner(np.eye(3)))
