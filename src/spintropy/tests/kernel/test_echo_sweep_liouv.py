"""
Compare echo_sweep in Hilbert and Fokker-Planck Liouville spaces.
Syntax:

    test_echo_sweep_liouv()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

A zero-rank static limit tests identical physical evolution; a
powder calculation checks that MAS changes the measured spectrum.

Translated from test_echo_sweep_liouv.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from spintropy import basis, create, diamond_p1, echo_sweep, singlerot, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_echo_sweep_liouv() -> None:
    """The Fokker-Planck callback must preserve static Hilbert dynamics and respond to MAS."""

    # P1 centre, using two representations of the same spin system
    p1: dict[str, Any] = {}
    p1['orientation'] = '111'
    p1['nitrogen'] = '14N'
    sys, inter = diamond_p1(p1)
    sys['magnet'] = 6.9156
    bas: dict[str, Any] = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    hilbert_system = basis(create(sys, inter), bas)
    bas['formalism'] = 'zeeman-liouv'
    liouville_system = basis(create(sys, inter), bas)

    # Integer-step timing permits an independent static Hilbert comparison
    parameters: dict[str, Any] = {}
    parameters['rate'] = 0
    parameters['axis'] = [1, 1, 1]
    parameters['max_rank'] = 0
    parameters['grid'] = 'single_crystal'
    parameters['spins'] = ['E']
    parameters['pulse_dur'] = 40e-9
    parameters['pulse_frq'] = 4e6
    parameters['tau'] = 30e-9
    parameters['echo_win'] = 40e-9
    parameters['timestep'] = 10e-9
    parameters['sweep'] = 2e6
    parameters['npoints'] = 5
    parameters['verbose'] = 0
    parameters['nphases'] = 1
    parameters['rho0'] = state(hilbert_system, 'Lz', 'E')
    parameters['coil'] = state(hilbert_system, 'L+', 'E')
    hilbert = singlerot(hilbert_system, echo_sweep, parameters, 'esr')

    # The Liouville callback has no explicit rotor-phase stack
    del parameters['nphases']
    parameters['rho0'] = state(liouville_system, 'Lz', 'E')
    parameters['coil'] = state(liouville_system, 'L+', 'E')
    liouville = singlerot(liouville_system, echo_sweep, parameters, 'esr')
    test_close(
        'static Hilbert/Liouville agreement',
        hilbert,
        liouville,
        1e-9 * np.linalg.norm(np.ravel(hilbert)),
        0,
        'echo integral and carrier offsets must agree',
    )

    # A zero interpulse delay is valid and requires no free propagation
    parameters['tau'] = 0
    parameters['nphases'] = 1
    parameters['rho0'] = state(hilbert_system, 'Lz', 'E')
    parameters['coil'] = state(hilbert_system, 'L+', 'E')
    zero_hilbert = singlerot(hilbert_system, echo_sweep, parameters, 'esr')
    del parameters['nphases']
    parameters['rho0'] = state(liouville_system, 'Lz', 'E')
    parameters['coil'] = state(liouville_system, 'L+', 'E')
    zero_liouville = singlerot(liouville_system, echo_sweep, parameters, 'esr')
    test_close(
        'zero-delay Hilbert/Liouville agreement',
        zero_hilbert,
        zero_liouville,
        1e-9 * np.linalg.norm(np.ravel(zero_hilbert)),
        0,
        'tau=0 must skip free propagation in both formalisms',
    )

    # A small two-orientation powder exposes Fokker-Planck rotor evolution
    parameters['max_rank'] = 2
    parameters['grid'] = 'leb_1ang_rank_3'
    parameters['pulse_dur'] = 400e-9
    parameters['pulse_frq'] = 416e3
    parameters['tau'] = 300e-9
    parameters['echo_win'] = 100e-9
    parameters['sweep'] = 5e6
    static = singlerot(liouville_system, echo_sweep, parameters, 'esr')
    parameters['rate'] = 37e3
    mas = singlerot(liouville_system, echo_sweep, parameters, 'esr')
    test_true(
        'finite static and MAS signals',
        np.all(np.isfinite(np.ravel(static, order='F')))
        and np.all(np.isfinite(np.ravel(mas, order='F')))
        and np.any(np.abs(static) > 0)
        and np.any(np.abs(mas) > 0),
        'reduced P1 spectra must be nonzero and finite',
    )
    test_true(
        'rotor-dependent spectrum',
        np.linalg.norm(np.ravel(mas - static)) > 1e-6 * np.linalg.norm(np.ravel(static)),
        'powder MAS must change the echo spectrum',
    )
