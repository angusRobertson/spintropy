"""
Tests exponential FID apodisation. Syntax:

    test_apodisation_exp_window()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks the explicit exponential window and the NMR Fourier
convention that halves the first point of each active FID dimension.

Translated from test_apodisation_exp_window.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import apodisation
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_apodisation_exp_window():
    """exponential apodisation must multiply by exp(-k*x) and halve the first point."""

    # Build a minimal reporting object and a constant FID
    spin_system = {'sys': {'output': 'hush'}}
    fid = np.ones((4, 1))

    # Apply an exponential window
    fid_obs = apodisation(spin_system, fid, [['exp', 1]])
    fid_ref = np.exp(-np.linspace(0, 1, 4)).reshape(4, 1)
    fid_ref[0] = fid_ref[0] / 2

    # Check the explicit window
    test_close(
        'exp window and first-point half',
        fid_obs,
        fid_ref,
        1e-15,
        1e-15,
        'the first point is halved, then multiplied by exp(-x)',
    )
