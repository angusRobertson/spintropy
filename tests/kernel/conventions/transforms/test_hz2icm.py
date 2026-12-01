"""Tests for kernel/conventions/transforms/hz2icm.py.

Target: src/spintropy/kernel/conventions/transforms/hz2icm.py

The gate refuses a logical, as the .m's isnumeric does.
"""

from __future__ import annotations

import numpy as np
import pytest


class TestLogicalIsRefusedLikeMatlab:
    """isnumeric(true) is false in MATLAB, so a logical is refused."""

    @pytest.mark.parametrize('bad', [True, False, np.array([True, False])])
    @pytest.mark.parametrize('slot', [0])
    def test_logical_is_refused(self, bad, slot):
        from spintropy import hz2icm

        arguments = [2.0]
        arguments[slot] = bad
        with pytest.raises(ValueError):
            hz2icm(*arguments)

    def test_a_number_still_gives_what_it_gave(self):
        from spintropy import hz2icm

        assert np.all(np.isfinite(np.asarray(hz2icm(2.0), dtype=float)))
