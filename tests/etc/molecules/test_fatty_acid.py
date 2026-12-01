"""Tests for etc/molecules/fatty_acid.py.

MATLAB's linspace(a, b, 1) returns b, where np.linspace(a, b, 1) returns a. With
five protons the chain ramp has one point, so the two chain protons sit at 5.0 ppm.

Coverage: SCOPE31-PARTIAL - this pins the one-point ramp and the general ramp.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import fatty_acid


class TestChainShiftRamp:
    """The chain protons come in pairs sharing one value of a ramp from 1.5 to 5.0 ppm."""

    def test_five_protons_put_the_chain_pair_at_the_end_of_the_ramp(self):
        _, inter = fatty_acid(5)
        assert inter['zeeman']['scalar'] == [1.0, 1.0, 1.0, 5.0, 5.0]

    @pytest.mark.parametrize('nprotons', [7, 9, 15])
    def test_longer_chains_run_from_the_start_to_the_end_of_the_ramp(self, nprotons):
        _, inter = fatty_acid(nprotons)
        chain = np.array(inter['zeeman']['scalar'][3:])
        n_chain = (nprotons - 3) // 2
        np.testing.assert_allclose(chain[0::2], np.linspace(1.5, 5.0, n_chain), rtol=0, atol=1e-15)
        np.testing.assert_array_equal(chain[0::2], chain[1::2])
