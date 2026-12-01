"""
2D INADEQUATE pulse sequence from:

        https://doi.org/10.1021/ja00398a044
        https://doi.org/10.1016/0022-2364(81)90060-3

Syntax:

    fid = inadequate_2d(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']              [F1, F2] sweep widths, Hz

    parameters['npoints']            [F1, F2] numbers of points

    parameters['spins']              active nucleus, e.g. ['13C']

    parameters['decouple']           optional nuclei to decouple, e.g. ['1H']

    parameters['J']                  working scalar coupling, Hz

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid['cos'], fid['sin'] -  two components of the States signal

Notes: use dilute to generate carbon pair isotopomers. The F1
       axis is a double-quantum frequency coordinate.

Translated from inadequate_2d.m

MATLAB implementation author(s):

    Theresa Hune
    Christian Griesinger

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=inadequate_2d.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution, coherence, decouple


@add_citation('Bax1981c', 'INADEQUATE carbon skeleton tracing')
@add_citation('Bax1981a', 'INADEQUATE double-quantum 13C assignment')
def inadequate_2d(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """2D INADEQUATE pulse sequence."""

    # Set default decoupling
    parameters = dict(parameters)
    if 'decouple' not in parameters:
        parameters['decouple'] = []

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Decoupling
    L, _ = decouple(spin_system, L, None, parameters['decouple'])

    # Get timing parameters
    tau = abs(1 / (4 * parameters['J']))
    timestep = 1.0 / np.asarray(parameters['sweep'])

    # Initial state along Z
    rho = state(spin_system, 'Lz', parameters['spins'][0])

    # Quadrature detection state
    coil = state(spin_system, 'L+', parameters['spins'][0])

    # Pulse operators
    Lx = operator(spin_system, 'Lx', parameters['spins'][0])
    Ly = operator(spin_system, 'Ly', parameters['spins'][0])
    Lxy = np.cos(np.pi / 4) * Lx + np.sin(np.pi / 4) * Ly

    # 90x pulse
    rho_cos = step(spin_system, Lx, rho, np.pi / 2)
    rho_sin = step(spin_system, Lxy, rho, np.pi / 2)

    # J-coupling evolution during tau
    rho_cos = evolution(spin_system, L, None, rho_cos, tau, 1, 'final')
    rho_sin = evolution(spin_system, L, None, rho_sin, tau, 1, 'final')

    # Inversion pulse
    rho_cos = step(spin_system, Lx, rho_cos, np.pi)
    rho_sin = step(spin_system, Lxy, rho_sin, np.pi)

    # Second tau evolution
    rho_cos = evolution(spin_system, L, None, rho_cos, tau, 1, 'final')
    rho_sin = evolution(spin_system, L, None, rho_sin, tau, 1, 'final')

    # 90x pulse, creation of MQC
    rho_cos = step(spin_system, Lx, rho_cos, np.pi / 2)
    rho_sin = step(spin_system, Lxy, rho_sin, np.pi / 2)

    # Apply the double-quantum filter
    rho_cos = coherence(spin_system, rho_cos, [[parameters['spins'][0], [+2, -2]]])
    rho_sin = coherence(spin_system, rho_sin, [[parameters['spins'][0], [+2, -2]]])

    # t1 evolution
    rho_stack_cos = evolution(spin_system, L, None, rho_cos, timestep[0], parameters['npoints'][0] - 1, 'trajectory')
    rho_stack_sin = evolution(spin_system, L, None, rho_sin, timestep[0], parameters['npoints'][0] - 1, 'trajectory')

    # 90x pulse, creation of observable magnetization
    rho_stack_cos = step(spin_system, Lx, rho_stack_cos, np.pi / 2)
    rho_stack_sin = step(spin_system, Lx, rho_stack_sin, np.pi / 2)

    # Run the t2 evolution
    fid = {}
    fid['cos'] = evolution(spin_system, L, coil, rho_stack_cos, timestep[1], parameters['npoints'][1] - 1, 'observable')
    fid['sin'] = evolution(spin_system, L, coil, rho_stack_sin, timestep[1], parameters['npoints'][1] - 1, 'observable')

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
    elif np.size(parameters['sweep']) != 2:
        raise ValueError('parameters["sweep"] array should have exactly two elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not np.all(np.isfinite(parameters['sweep']))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError('parameters["sweep"] must contain two positive real numbers.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 1:
        raise ValueError('parameters["spins"] cell array should have exactly one element.')
    elif not isinstance(parameters['spins'], list) or not isinstance(parameters['spins'][0], str):
        raise ValueError('parameters["spins"] must be a single-element cell array of character strings.')
    elif parameters['spins'][0] not in spin_system['comp']['isotopes']:
        raise ValueError('parameters["spins"] refers to an isotope that is not present in the system.')
    if 'decouple' in parameters and not isinstance(parameters['decouple'], list):
        raise ValueError('parameters["decouple"], if specified, must be a cell array.')
    elif 'decouple' in parameters and np.any(
        np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['decouple']])
    ):
        raise ValueError('parameters["decouple"] contains isotopes that are not present in the system.')
    if 'npoints' not in parameters:
        raise ValueError('number of points should be specified in parameters["npoints"] variable.')
    elif np.size(parameters['npoints']) != 2:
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
        or not np.all(np.isfinite(parameters['J']))
        or parameters['J'] == 0
    ):
        raise ValueError('parameters["J"] must be a non-zero real scalar.')
