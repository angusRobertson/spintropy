"""
Tests RF Cartesian and polar waveform conversion. Syntax:

    test_rf_cartesian_polar()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that RF amplitude/phase coordinates round-trip to X/Y
controls and that gradients transform by the chain rule.

Translated from test_rf_cartesian_polar.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import cartesian2polar, polar2cartesian
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_rf_cartesian_polar():
    """Cartesian and polar RF controls must describe the same complex waveform."""

    # Define a waveform away from the zero-amplitude singularity
    r = np.array([1.0, 2.0, 3.0])
    p = np.array([0.0, np.pi / 3, -np.pi / 2])
    Dr = np.array([4.0, 5.0, 6.0])
    Dp = np.array([0.5, -0.25, 0.75])

    # Convert to Cartesian and back
    x, y, Dx, Dy, _, _, _, _ = polar2cartesian(r, p, Dr, Dp)
    r_back, p_back, Dr_back, Dp_back, _, _, _, _ = cartesian2polar(x, y, Dx, Dy)

    # Check coordinate round-trip
    test_close('RF x coordinate', x, r * np.cos(p), 1e-15, 1e-15, 'x control is amplitude times cosine phase')
    test_close('RF y coordinate', y, r * np.sin(p), 1e-15, 1e-15, 'y control is amplitude times sine phase')
    test_close(
        'amplitude round-trip',
        r_back,
        r,
        1e-15,
        1e-15,
        'non-zero RF amplitude is invariant under coordinate round-trip',
    )
    test_close('phase round-trip', p_back, p, 1e-15, 1e-15, 'phase is recovered by atan2 for the same quadrant')

    # Check gradient round-trip
    test_close(
        'amplitude gradient round-trip', Dr_back, Dr, 1e-12, 1e-12, 'gradient components transform by the chain rule'
    )
    test_close(
        'phase gradient round-trip',
        Dp_back,
        Dp,
        1e-12,
        1e-12,
        'phase derivative is the angular component of the same gradient',
    )
