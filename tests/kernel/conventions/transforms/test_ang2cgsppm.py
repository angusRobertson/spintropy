"""Tests for kernel/conventions/transforms/ang2cgsppm.py.

Target: src/spintropy/kernel/conventions/transforms/ang2cgsppm.py

The gate refuses a logical, as the .m's isnumeric does, and a number gives what it gave.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import ang2cgsppm


@pytest.mark.parametrize('bad', [True, False, np.array([True, False])])
def test_a_logical_is_refused_with_the_message_of_the_m(bad):
    with pytest.raises(ValueError, match='input must be numeric.'):
        ang2cgsppm(bad)


def test_a_number_gives_what_the_same_double_gives():
    assert ang2cgsppm(2) == ang2cgsppm(2.0)
    assert np.array_equal(ang2cgsppm(np.array([1, 2])), ang2cgsppm(np.array([1.0, 2.0])))
