"""
Compare small MAS echoes with explicit and FFT rotor derivatives.
Syntax:

    test_fft_echo()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks complex echo parity in both Liouville formalisms.

Translated from test_fft_echo.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

from spintropy import acquire, basis, create, diamond_p1, echo_sweep, num2str, singlerot, state
from spintropy.kernel.backend import reset_backend, set_backend, to_cpu
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_fft_echo() -> None:
    """Implicit and explicit same-rank rotor generators must give identical complex echoes."""

    # A small anisotropic two-spin system exercises noncommuting MAS dynamics
    sys: dict[str, Any] = {}
    sys['isotopes'] = ['1H', '13C']
    sys['magnet'] = 1
    sys['parallel'] = ['processes', 2]
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [1, 2], 'eigs': [[0, 10, 20], [0, 0, 0]], 'euler': [[0, 0, 0], [0, 0, 0]]}
    inter['coupling'] = {'scalar': [[0, 100], [100, 0]]}
    bas: dict[str, Any] = {}
    bas['approximation'] = 'none'
    parameters: dict[str, Any] = {}
    parameters['axis'] = [1, 1, 1]
    parameters['grid'] = 'leb_2ang_rank_5'
    parameters['spins'] = ['1H']
    parameters['offset'] = 0
    parameters['pulse_dur'] = 1e-4
    parameters['pulse_frq'] = 2500
    parameters['tau'] = 2e-4
    parameters['echo_win'] = 1e-4
    parameters['timestep'] = 2e-5
    parameters['sweep'] = 1000
    parameters['npoints'] = 3
    parameters['verbose'] = 0
    parameters['serial'] = True

    # Both spin bases use the same static and signed spinning specifications
    for formalism in ['zeeman-liouv', 'sphten-liouv']:
        bas['formalism'] = formalism
        spin_system = basis(create(sys, inter), bas)
        parameters['rho0'] = state(spin_system, 'Lz', '1H')
        parameters['coil'] = state(spin_system, 'L+', '1H')
        for rotor_case in [0, 1, 2]:
            parameters['max_rank'] = rotor_case
            parameters['serial'] = rotor_case != 2
            parameters['rate'] = (-1) ** rotor_case * 500
            spin_system['sys']['enable'] = []
            reference = singlerot(spin_system, echo_sweep, parameters, 'nmr')
            spin_system['sys']['enable'] = ['polyadic']
            implicit = singlerot(spin_system, echo_sweep, parameters, 'nmr')
            test_close(
                formalism + ' rank ' + num2str(rotor_case),
                implicit,
                reference,
                1e-10 * np.linalg.norm(np.ravel(reference)),
                0,
                'complete complex echoes agree at identical rank and carrier offsets',
            )

    # Analytical decoupling remains available for implicit acquisition
    # DIV: f1055f078dd76731625d79
    acq_par = copy.deepcopy(parameters)
    acq_par['grid'] = 'single_crystal'
    acq_par['max_rank'] = 1
    acq_par['rate'] = 500
    acq_par['serial'] = True
    acq_par['npoints'] = 4
    acq_par['decouple'] = ['13C']
    acq_par['rho0'] = state(spin_system, 'L+', '1H')
    acq_par['coil'] = acq_par['rho0']
    spin_system['sys']['enable'] = []
    reference = singlerot(spin_system, acquire, acq_par, 'nmr')
    spin_system['sys']['enable'] = ['polyadic']
    implicit = singlerot(spin_system, acquire, acq_par, 'nmr')
    test_close(
        'decoupled acquisition',
        implicit,
        reference,
        1e-10 * np.linalg.norm(np.ravel(reference)),
        0,
        'projected implicit propagation matches analytical decoupling',
    )

    # GPU acquisition exercises FFT actions and analytical decoupling
    # DIV: 545050720ebf473fac6821
    if _can_use_gpu():
        try:
            spin_system['sys']['enable'] = ['gpu']
            set_backend('gpu')
            gpu_exp = singlerot(spin_system, acquire, acq_par, 'nmr')
            spin_system['sys']['enable'] = ['gpu', 'polyadic']
            gpu_fft = singlerot(spin_system, acquire, acq_par, 'nmr')
            test_close(
                'GPU explicit acquisition',
                to_cpu(gpu_exp),
                reference,
                1e-10 * np.linalg.norm(np.ravel(reference)),
                0,
                'GPU propagation agrees with the CPU reference',
            )
            test_close(
                'GPU FFT acquisition',
                to_cpu(gpu_fft),
                reference,
                1e-10 * np.linalg.norm(np.ravel(reference)),
                0,
                'FFT propagation preserves decoupling on the GPU',
            )
        finally:
            # Return the process-global arithmetic backend to the interpreter default
            reset_backend()
    else:
        print('SKIP: GPU acquisitions require a usable GPU.')

    # The motivating P1 ESR model uses the same small one-orientation grid
    p1: dict[str, Any] = {}
    p1['orientation'] = '111'
    p1['nitrogen'] = '14N'
    sys, inter = diamond_p1(p1)
    sys['magnet'] = 6.9156
    sys['parallel'] = ['processes', 2]
    bas['formalism'] = 'zeeman-liouv'
    spin_system = basis(create(sys, inter), bas)
    parameters['grid'] = 'single_crystal'
    parameters['max_rank'] = 2
    parameters['serial'] = True
    parameters['spins'] = ['E']
    parameters['rate'] = 37e3
    parameters['pulse_dur'] = 400e-9
    parameters['pulse_frq'] = 416e3
    parameters['tau'] = 300e-9
    parameters['echo_win'] = 100e-9
    parameters['timestep'] = 10e-9
    parameters['sweep'] = 5e6
    parameters['rho0'] = state(spin_system, 'Lz', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    reference = singlerot(spin_system, echo_sweep, parameters, 'esr')
    spin_system['sys']['enable'] = ['polyadic']
    implicit = singlerot(spin_system, echo_sweep, parameters, 'esr')
    test_close(
        'P1 ESR echo',
        implicit,
        reference,
        1e-10 * np.linalg.norm(np.ravel(reference)),
        0,
        'finite-pulse P1 complex echoes agree at identical rotor rank',
    )


def _can_use_gpu() -> bool:
    """Return True when a usable GPU is available through CuPy."""

    # Default to no GPU
    answer = False

    # Leave quietly when the GPU API is absent
    try:
        import cupy
    except ImportError:
        return answer

    # Try selecting the current GPU
    try:
        if cupy.cuda.runtime.getDeviceCount() > 0:
            cupy.cuda.Device().use()
            answer = True
    except Exception:
        answer = False

    return answer
