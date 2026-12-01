"""Tests for kernel/overloads/ttclass/ttclass.py: the constructor's check of its tolerance.

The reference requires the tolerance to be a real non-negative row vector. A tolerance with a non-zero imaginary part
is refused, not cut down to its real part.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import TtClass

TOLERANCE_MESSAGE = 'tolerance must be a 1-D array with real non-negative elements.'


def build_with(tolerance) -> TtClass:
    """A one-term train of a 2x2 identity with the given tolerance."""

    return TtClass(np.array([1.0]), [[np.eye(2)]], tolerance)


@pytest.mark.parametrize(
    'tolerance',
    [
        np.array([0.1 + 0.2j]),
        np.array([0.1 + 1e-300j]),
        [0.1 + 0.2j],
        0.1 + 0.2j,
        np.array([-0.1]),
        np.array([[0.1]]),
    ],
)
def test_a_complex_negative_or_matrix_tolerance_is_refused(tolerance):
    """A complex tolerance was cut to its real part with a warning; the reference refuses it."""

    with pytest.raises(ValueError, match=TOLERANCE_MESSAGE):
        build_with(tolerance)


@pytest.mark.parametrize(
    ('tolerance', 'stored'),
    [(np.array([0.1]), 0.1), ([0.1], 0.1), (0.1, 0.1), (np.array([0.1 + 0.0j]), 0.1), (np.array([0]), 0.0)],
)
def test_a_real_tolerance_is_stored_as_given(tolerance, stored):
    """A real tolerance, however it is written, is stored as the float it is, and a zero imaginary part is real."""

    train = build_with(tolerance)
    assert np.array_equal(train.tolerance, np.array([stored]))
