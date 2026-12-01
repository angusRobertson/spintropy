"""
Tests chemical shift and frequency conversion. Syntax:

    test_ppm_hz_roundtrip()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks the physical definition nu=delta*1e-6*gamma*B0/(2*pi)
and verifies that the inverse conversion preserves the sign of gamma.

Translated from test_ppm_hz_roundtrip.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import hz2ppm, ppm2hz, spin
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_ppm_hz_roundtrip():
    """ppm2hz and hz2ppm must implement the Larmor-frequency definition."""

    # Define a field and shifts for positive-gamma and negative-gamma nuclei
    B0 = 14.1
    ppm = np.array([-2.5, 0, 3.0, 12.0])

    # Check explicit frequency formula for proton shifts
    hz_ref = 1e-6 * ppm * (B0 * spin('1H')[1] / (2 * np.pi))
    hz_obs = ppm2hz(ppm, B0, '1H')
    test_close('1H explicit formula', hz_obs, hz_ref, 1e-9, 1e-14, 'chemical shift in ppm is fractional Larmor offset')
    test_close(
        '1H inverse conversion',
        hz2ppm(hz_obs, B0, '1H'),
        ppm,
        1e-12,
        1e-12,
        'frequency-to-ppm conversion is the algebraic inverse',
    )

    # Check that negative magnetogyric ratios retain sign
    hz_ref = 1e-6 * ppm * (B0 * spin('15N')[1] / (2 * np.pi))
    hz_obs = ppm2hz(ppm, B0, '15N')
    test_close(
        '15N sign preservation',
        hz_obs,
        hz_ref,
        1e-9,
        1e-14,
        'negative-gamma nuclei must produce negative offsets for positive ppm',
    )
    test_close(
        '15N inverse conversion',
        hz2ppm(hz_obs, B0, '15N'),
        ppm,
        1e-12,
        1e-12,
        'inverse conversion must preserve the sign convention',
    )
