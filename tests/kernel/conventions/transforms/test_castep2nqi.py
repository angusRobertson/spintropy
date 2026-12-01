"""Tests for kernel/conventions/transforms/castep2nqi.py.

Target: src/spintropy/kernel/conventions/transforms/castep2nqi.py

The gate refuses a logical, as the .m's isnumeric does, and a number gives what it gave.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import castep2nqi


@pytest.mark.parametrize(
    'arguments',
    [
        (np.eye(3), True, 1.5),
        (np.eye(3), 1.0, True),
        (np.eye(3, dtype=bool), 1.0, 1.5),
    ],
)
def test_a_logical_is_refused_with_the_message_of_the_m(arguments):
    with pytest.raises(ValueError, match='all inputs must be numeric.'):
        castep2nqi(*arguments)


def test_an_integer_gives_what_the_same_double_gives():
    assert np.array_equal(castep2nqi(np.eye(3, dtype=int), 1, 2), castep2nqi(np.eye(3), 1.0, 2.0))


def test_a_nested_list_gives_what_the_same_array_gives():
    """The gate admits a 3x3 nested list, so the body must compute with it, not raise a TypeError."""

    rows = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -3.0]]
    from_list = castep2nqi(rows, 0.1040, 1.5)
    assert isinstance(from_list, np.ndarray)
    assert np.array_equal(from_list, castep2nqi(np.array(rows), 0.1040, 1.5))


def test_the_tensor_is_scaled_by_the_constants_of_the_m():
    """Identity: the isotropic unit tensor scales by efg_atomic*Q*e/(h*2I*(2I-1)), as the .m's one line."""

    scale = 9.717362e21 * (0.1040 * 1e-28) * 1.60217657e-19 / (6.62606957e-34 * 2 * 1.5 * 2.0)
    np.testing.assert_allclose(castep2nqi(np.eye(3), 0.1040, 1.5), scale * np.eye(3), rtol=1e-14)
