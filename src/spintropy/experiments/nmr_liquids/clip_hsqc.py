"""
CLIP-HSQC pulse sequence.

Syntax:

    fid = clip_hsqc(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']        [F1, F2] sweep widths, Hz

    parameters['npoints']      [F1, F2] numbers of points

    parameters['spins']        {F1, F2} nuclei (e.g. '1H', '13C')

    parameters['J']            active scalar coupling, Hz

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid  - dict with 'pos' and 'neg' fields containing the two
           components of the States quadrature signal

Translated from clip_hsqc.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=clip_hsqc.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import state, operator, step, evolution, coherence, report
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu


def clip_hsqc(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """CLIP-HSQC pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Coherent evolution timesteps
    timestep = 1.0 / np.asarray(parameters['sweep'])

    # J-coupling evolution time
    delta = abs(1 / (2 * parameters['J']))

    # Initial state
    rho = state(spin_system, 'Lz', parameters['spins'][1], 'cheap')

    # Detection state
    coil = state(spin_system, 'L+', parameters['spins'][1], 'cheap')

    # Pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    Lx_F1 = (Lp + Lp.conj().T) / 2
    Lp = operator(spin_system, 'L+', parameters['spins'][1])
    Lx_F2 = (Lp + Lp.conj().T) / 2
    Ly_F2 = (Lp - Lp.conj().T) / 2j

    # First pulse
    report(spin_system, 'propagating initial state forwards in time...')
    rho = step(spin_system, Lx_F2, rho, np.pi / 2)

    # Delta evolution
    rho = evolution(spin_system, L, None, rho, delta / 2, 1, 'final')

    # Second pulse
    rho = step(spin_system, Lx_F2 + Lx_F1, rho, np.pi)

    # Delta evolution
    rho = evolution(spin_system, L, None, rho, delta / 2, 1, 'final')

    # Pulses
    rho = step(spin_system, Ly_F2, rho, np.pi / 2)
    rho_px = step(spin_system, Lx_F1, rho, np.pi / 2)
    rho_mx = step(spin_system, -Lx_F1, rho, np.pi / 2)

    # F1 evolution
    rho_stack_px = evolution(spin_system, L, None, rho_px, timestep[0] / 2, parameters['npoints'][0] - 1, 'trajectory')
    rho_stack_mx = evolution(spin_system, L, None, rho_mx, timestep[0] / 2, parameters['npoints'][0] - 1, 'trajectory')
    rho_stack_px = step(spin_system, Lx_F2, rho_stack_px, np.pi)
    rho_stack_mx = step(spin_system, Lx_F2, rho_stack_mx, np.pi)
    rho_stack_px = evolution(
        spin_system, L, None, rho_stack_px, timestep[0] / 2, parameters['npoints'][0] - 1, 'refocus'
    )
    rho_stack_mx = evolution(
        spin_system, L, None, rho_stack_mx, timestep[0] / 2, parameters['npoints'][0] - 1, 'refocus'
    )

    # Coherence selection by the first gradient
    rho_stack_px_P = coherence(spin_system, rho_stack_px, [[parameters['spins'][1], 0], [parameters['spins'][0], +1]])
    rho_stack_mx_P = coherence(spin_system, rho_stack_mx, [[parameters['spins'][1], 0], [parameters['spins'][0], +1]])
    rho_stack_px_N = coherence(spin_system, rho_stack_px, [[parameters['spins'][1], 0], [parameters['spins'][0], -1]])
    rho_stack_mx_N = coherence(spin_system, rho_stack_mx, [[parameters['spins'][1], 0], [parameters['spins'][0], -1]])

    # F2 evolution
    report(spin_system, 'propagating coil state backwards in time...')
    coil_stack = evolution(
        spin_system, L.conj().T, None, coil, -timestep[1], parameters['npoints'][1] - 1, 'trajectory'
    )

    # Pulses
    coil_stack_px = step(spin_system, Lx_F1, coil_stack, -np.pi / 2)
    coil_stack_mx = step(spin_system, -Lx_F1, coil_stack, -np.pi / 2)

    # Delta evolution
    coil_stack_px = evolution(spin_system, L.conj().T, None, coil_stack_px, -delta / 2, 1, 'final')
    coil_stack_mx = evolution(spin_system, L.conj().T, None, coil_stack_mx, -delta / 2, 1, 'final')

    # Coherence selection by the second gradient
    coil_stack_px = coherence(spin_system, coil_stack_px, [[parameters['spins'][0], 0], [parameters['spins'][1], +1]])
    coil_stack_mx = coherence(spin_system, coil_stack_mx, [[parameters['spins'][0], 0], [parameters['spins'][1], +1]])

    # Pulses
    coil_stack_px = step(spin_system, Ly_F2 + Lx_F1, coil_stack_px, -np.pi)
    coil_stack_mx = step(spin_system, Ly_F2 + Lx_F1, coil_stack_mx, -np.pi)

    # Delta evolution
    coil_stack_px = evolution(spin_system, L.conj().T, None, coil_stack_px, -delta / 2, 1, 'final')
    coil_stack_mx = evolution(spin_system, L.conj().T, None, coil_stack_mx, -delta / 2, 1, 'final')

    # Phase cycled components combined
    coil_stack_px = step(spin_system, -Lx_F1, coil_stack_px, -3 * np.pi / 2) - step(
        spin_system, Lx_F1, coil_stack_px, -3 * np.pi / 2
    )
    coil_stack_mx = step(spin_system, Lx_F1, coil_stack_mx, -3 * np.pi / 2) - step(
        spin_system, -Lx_F1, coil_stack_mx, -3 * np.pi / 2
    )

    # Pulses
    coil_stack_px = step(spin_system, Lx_F2, coil_stack_px, -np.pi / 2)
    coil_stack_mx = step(spin_system, Lx_F2, coil_stack_mx, -np.pi / 2)

    # The state stacks follow the coil stacks onto the device
    # DIV: 43ee329f39b88aab342109
    if is_gpu(coil_stack_px):
        rho_stack_px_P = to_gpu(rho_stack_px_P)
        rho_stack_mx_P = to_gpu(rho_stack_mx_P)
        rho_stack_px_N = to_gpu(rho_stack_px_N)
        rho_stack_mx_N = to_gpu(rho_stack_mx_N)

    # Detect by taking the inner product of the forward and backward calculations, and gather the answer
    report(spin_system, 'combining forward and backward calculations...')
    fid = {}
    # DIV: 43ee329f39b88aab342109
    fid['pos'] = to_cpu(coil_stack_px.conj().T @ rho_stack_px_P + coil_stack_mx.conj().T @ rho_stack_mx_P)
    fid['neg'] = to_cpu(coil_stack_px.conj().T @ rho_stack_px_N + coil_stack_mx.conj().T @ rho_stack_mx_N)

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available for sphten-liouv formalism.')
    for mat in [H, R, K]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
    if not (H.shape == R.shape == K.shape):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'sweep' not in parameters:
        raise ValueError('sweep width should be specified in parameters["sweep"] variable.')
    elif len(parameters['sweep']) != 2:
        raise ValueError('parameters["sweep"] array should have exactly two elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or np.any(np.logical_not(np.isfinite(parameters['sweep'])))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError('parameters["sweep"] must contain two positive real numbers.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 2:
        raise ValueError('parameters["spins"] cell array should have exactly two elements.')
    elif (
        not isinstance(parameters['spins'], list)
        or not isinstance(parameters['spins'][0], str)
        or not isinstance(parameters['spins'][1], str)
    ):
        raise ValueError('parameters["spins"] must be a two-element list of character strings.')
    elif parameters['spins'][0] == parameters['spins'][1]:
        raise ValueError('parameters["spins"] must specify two different isotopes.')
    elif np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['spins']])):
        raise ValueError('parameters["spins"] contains isotopes that are not present in the system.')
    if 'npoints' not in parameters:
        raise ValueError('number of points should be specified in parameters["npoints"] variable.')
    elif len(parameters['npoints']) != 2:
        raise ValueError('parameters["npoints"] array should have exactly two elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError('parameters["npoints"] must contain two positive integers.')
    if 'J' not in parameters:
        raise ValueError('scalar coupling should be specified in parameters["J"] variable.')
    elif np.size(parameters['J']) != 1:
        raise ValueError('parameters["J"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['J']).dtype, np.number)
        or not np.isrealobj(parameters['J'])
        or not np.isfinite(parameters['J'])
        or np.asarray(parameters['J']) == 0
    ):
        raise ValueError('parameters["J"] must be a non-zero real scalar.')
