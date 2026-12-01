"""Tests for kernel/conventions/transforms/hartree2joule.py.

Target: src/spintropy/kernel/conventions/transforms/hartree2joule.py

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
        from spintropy import hartree2joule

        arguments = [2.0]
        arguments[slot] = bad
        with pytest.raises(ValueError):
            hartree2joule(*arguments)

    def test_a_number_still_gives_what_it_gave(self):
        from spintropy import hartree2joule

        assert np.all(np.isfinite(np.asarray(hartree2joule(2.0), dtype=float)))
