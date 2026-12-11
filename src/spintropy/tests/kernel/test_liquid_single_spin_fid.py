"""
Tests a one-spin liquid-state free induction decay. Syntax:

    test_liquid_single_spin_fid()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test simulates a zero-offset one-spin FID. With no Hamiltonian and no
relaxation, transverse magnetisation is constant in time.
The proton carrier is fixed at its original 14.1 T regression value,
3772062842.904 rad/s, independently of isotope-data revisions.

Translated from test_liquid_single_spin_fid.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import acquire, liquid, spin, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_liquid_single_spin_fid():
    """a zero-offset isolated spin has a constant free induction decay."""

    # Build a one-spin Liouville-space system
    sys = {}
    sys['magnet'] = 3772062842.904 / spin('1H')[1]
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Set up a zero-offset acquisition
    parameters: dict = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 1000
    parameters['npoints'] = 8
    parameters['zerofill'] = 8
    parameters['axis_units'] = 'Hz'
    parameters['invert_axis'] = 0

    # Simulate the FID
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # The signal is constant and equal to its first point
    # DIV: 9a99f2eea2da0d7f417faf
    test_close(
        'constant zero-offset FID',
        fid,
        fid[0] * np.ones(np.shape(fid)),
        1e-12,
        1e-12,
        'without precession or relaxation the detected coherence is time-independent',
    )
