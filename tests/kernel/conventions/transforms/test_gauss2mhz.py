"""Tests for kernel/conventions/transforms/gauss2mhz.py.

Target: src/spintropy/kernel/conventions/transforms/gauss2mhz.py

The gate refuses a logical, as the .m's isnumeric does, and a number gives what it gave.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import gauss2mhz


@pytest.mark.parametrize('bad', [True, False, np.array([True, False])])
def test_a_logical_coupling_is_refused_with_the_message_of_the_m(bad):
    with pytest.raises(ValueError, match='hfc_gauss must be an array of real numbers.'):
        gauss2mhz(bad, 2.0)


def test_a_logical_g_is_refused_with_the_message_of_the_m():
    with pytest.raises(ValueError, match='g must be a real number.'):
        gauss2mhz(1.0, True)


def test_a_number_gives_what_the_same_double_gives():
    assert gauss2mhz(1, 2) == gauss2mhz(1.0, 2.0)
    assert np.array_equal(gauss2mhz(np.array([1, 2]), 2.0), gauss2mhz(np.array([1.0, 2.0]), 2.0))
