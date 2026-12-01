"""
Tests a one-slice Cartesian shaped pulse. Syntax:

    test_shaped_pulse_rotation()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test applies one rectangular X pulse slice with amplitude 1 rad/s and
duration pi seconds; the net flip angle is pi, so Lz must invert.

Translated from test_shaped_pulse_rotation.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import operator, shaped_pulse_xy, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_shaped_pulse_rotation():
    """a rectangular Cartesian shaped pulse must reproduce the hard-pulse limit."""

    # Build a one-proton Hilbert-space spin system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Define drift, controls, and one pi pulse slice
    # DIV: 1359ea5889a18d99bfeb7f
    # DIV: 7dd39b603065af8f163b87
    Lx = operator(spin_system, 'Lx', 0)
    Ly = operator(spin_system, 'Ly', 0)
    Lz = state(spin_system, 'Lz', 0)
    drift = 0 * Lx
    controls = [Lx, Ly]
    amplitudes = [np.array([1.0]), np.array([0.0])]
    slice_durs = np.array([np.pi])

    # Apply the shaped pulse
    # DIV: c9c16ee9e7da5447c1fe9a
    rho_obs, _, _ = shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, Lz, 'expm-pwc')

    # Check the physical rotation result
    test_close(
        'rectangular X pi pulse',
        rho_obs,
        -Lz,
        1e-14,
        1e-14,
        'amplitude times duration is the flip angle in radians',
    )
