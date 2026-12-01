"""Tests for kernel/conventions/transforms/xyz2sph.py.

Target: src/spintropy/kernel/conventions/transforms/xyz2sph.py

The gate refuses a logical, as the .m's isnumeric does.
"""

from __future__ import annotations

import numpy as np
import pytest


class TestLogicalIsRefusedLikeMatlab:
    """isnumeric(true) is false in MATLAB, so a logical is refused."""

    @pytest.mark.parametrize('bad', [True, False, np.array([True, False])])
    @pytest.mark.parametrize('slot', [0, 1, 2])
    def test_logical_is_refused(self, bad, slot):
        from spintropy import xyz2sph

        arguments = [1.0, 1.0, 1.0]
        arguments[slot] = bad
        with pytest.raises(ValueError):
            xyz2sph(*arguments)

    def test_a_number_still_gives_what_it_gave(self):
        from spintropy import xyz2sph

        assert np.all(np.isfinite(np.asarray(xyz2sph(1.0, 1.0, 1.0), dtype=float)))
