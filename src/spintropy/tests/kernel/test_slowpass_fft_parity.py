"""
Tests slowpass amplitude normalisation against time-domain FFT. Syntax:

    test_slowpass_fft_parity()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test compares frequency-domain acquisition from slowpass() with the
same damped one-spin signal acquired in the time domain and processed by
the unnormalised FFT.

Translated from test_slowpass_fft_parity.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import acquire, assume, ft_axis, hamiltonian, kinetics, relaxation, slowpass, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = [
    pytest.mark.physics,
    # KEEP: 49d5c04f56850019015cda
    pytest.mark.xfail(
        strict=True,
        raises=np.linalg.LinAlgError,
        reason=(
            "upstream defect: with zero-track elimination off, the unit state makes slowpass's solve singular "
            'at zero frequency; MATLAB returns NaN there and fails the amplitude check, and the port raises '
            'numpy.linalg.LinAlgError at the same solve; KEEP 49d5c04f56850019015cda'
        ),
    ),
]


def test_slowpass_fft_parity():
    """slowpass() must match the unnormalised amplitude convention of fft(acquire())."""

    # Build a damped one-spin Liouville-space system
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    inter['relaxation'] = ['damp']
    inter['damp_rate'] = 8.0
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['temperature'] = 298
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Get production generators and states
    spin_system = assume(spin_system, 'nmr')
    # DIV: 5d9471c3bc0bd9771b245f
    H, _ = hamiltonian(spin_system)
    R = relaxation(spin_system)
    K = kinetics(spin_system)
    parameters = {}
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')

    # Acquire the signal in the time domain
    parameters['decouple'] = []
    parameters['sweep'] = 4096
    parameters['npoints'] = 4096
    fid = acquire(spin_system, parameters, H, R, K)
    spectrum_fft = np.fft.fftshift(np.fft.fft(fid))

    # Use the exact FFT bins as the slowpass frequency grid
    frq_axis = ft_axis(0, parameters['sweep'], parameters['npoints'])
    parameters['sweep'] = [frq_axis[0], frq_axis[-1]]
    spectrum_slow = slowpass(spin_system, parameters, H, R, K)

    # Select the zero-frequency resonance
    # DIV: d89a1c6914922b6e8a05e1
    peak_idx = parameters['npoints'] // 2

    # Check the FFT-compatible amplitude normalisation
    test_close(
        'slowpass FFT amplitude',
        spectrum_slow[peak_idx],
        spectrum_fft[peak_idx],
        1e-6,
        2e-3,
        'frequency-domain acquisition should match the unnormalised FFT amplitude of the same damped FID',
    )

    # Check that single-point spectra are rejected before scaling
    parameters_single = dict(parameters)
    parameters_single['sweep'] = [0, 0]
    parameters_single['npoints'] = 1
    try:
        slowpass(spin_system, parameters_single, H, R, K)
        single_rejected = False
    except Exception as err:
        single_rejected = 'integer greater than one' in str(err)

    test_true(
        'slowpass single-point grumbler',
        single_rejected,
        'single-point slowpass spectra cannot be normalised to the unnormalised FFT convention',
    )
