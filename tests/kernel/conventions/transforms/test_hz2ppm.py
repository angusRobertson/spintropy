"""Tests for kernel/conventions/transforms/hz2ppm.py.

Target: src/spintropy/kernel/conventions/transforms/hz2ppm.py

The gate refuses a logical, as the .m's isnumeric does.
"""

from __future__ import annotations

import numpy as np
import pytest


class TestLogicalIsRefusedLikeMatlab:
    """isnumeric(true) is false in MATLAB, so a logical is refused."""

    @pytest.mark.parametrize('bad', [True, False, np.array([True, False])])
    @pytest.mark.parametrize('slot', [0, 1])
    def test_logical_is_refused(self, bad, slot):
        from spintropy import hz2ppm

        arguments = [1.0, 1.0, '1H']
        arguments[slot] = bad
        with pytest.raises(ValueError):
            hz2ppm(*arguments)

    def test_a_number_still_gives_what_it_gave(self):
        from spintropy import hz2ppm

        assert np.all(np.isfinite(np.asarray(hz2ppm(1.0, 1.0, '1H'), dtype=float)))
