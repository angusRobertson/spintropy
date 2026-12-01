"""
Non-refocused INEPT pulse sequence. This returns the directly
acquired coupled antiphase spectrum rather than a refocused,
broadband-decoupled INEPT variant. Implemented as here:

    https://doi.org/10.1021/ja00497a058

Syntax:

    fid = inept(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']            [F1] sweep width in Hz

    parameters['npoints']          [F1] number of points

    parameters['spins']            [F1, F2] working nuclei,
                                   e.g. ['15N', '1H']

    parameters['J']                working scalar coupling in Hz

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid  - free induction decay

Note: use dilute() to generate carbon isotopomers.

Translated from inept.m

MATLAB implementation author(s):

    Andrew Porter, Ilya Kuprov

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=inept.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution, equilibrium


@add_citation('Morris1979', 'INEPT polarisation transfer sequence')
def inept(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """INEPT pulse sequence."""

    # Consistency check
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Get timing parameters
    tau = abs(1 / (4 * parameters['J']))
    timestep = 1 / parameters['sweep']

    # Isotropic thermal equilibrium
    rho = equilibrium(spin_system)

    # Detection state
    coil = state(spin_system, 'L+', parameters['spins'][0], 'cheap')

    # Pulse operators
    Cx = operator(spin_system, 'Lx', parameters['spins'][0])
    Cy = operator(spin_system, 'Ly', parameters['spins'][0])
    Hx = operator(spin_system, 'Lx', parameters['spins'][1])
    Hy = operator(spin_system, 'Ly', parameters['spins'][1])

    # 90x pulse on H
    rho = step(spin_system, Hx, rho, np.pi / 2)

    # Tau evolution
    rho = evolution(spin_system, L, None, rho, tau, 1, 'final')

    # Two inversion pulses
    rho = step(spin_system, Cy + Hy, rho, np.pi)

    # Second tau evolution
    rho = evolution(spin_system, L, None, rho, tau, 1, 'final')

    # 90x pulse on C
    rho = step(spin_system, Cx, rho, np.pi / 2)

    # Split phase 90y pulses on H
    rho_pos = step(spin_system, Hy, rho, +np.pi / 2)
    rho_neg = step(spin_system, Hy, rho, -np.pi / 2)

    # Phase cycle
    rho = (rho_pos - rho_neg) / 2

    # Detection
    fid = evolution(spin_system, L, coil, rho, timestep, parameters['npoints'] - 1, 'observable')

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
        raise ValueError('this function is only available for sphten-liouv formalisms.')
    for mat in [H, R, K]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
    if not (H.shape == R.shape == K.shape):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'sweep' not in parameters:
        raise ValueError('inept: sweep width should be specified in parameters["sweep"] variable.')
    elif np.size(parameters['sweep']) != 1:
        raise ValueError('inept: parameters["sweep"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not np.isfinite(parameters['sweep'])
        or np.asarray(parameters['sweep']) <= 0
    ):
        raise ValueError('inept: parameters["sweep"] must be a positive real scalar.')
    if 'spins' not in parameters:
        raise ValueError('inept: working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 2:
        raise ValueError('inept: parameters["spins"] cell array should have exactly two elements.')
    elif (
        not isinstance(parameters['spins'], list)
        or not isinstance(parameters['spins'][0], str)
        or not isinstance(parameters['spins'][1], str)
    ):
        raise ValueError('inept: parameters["spins"] must be a two-element cell array of character strings.')
    elif parameters['spins'][0] == parameters['spins'][1]:
        raise ValueError('inept: parameters["spins"] must specify two different isotopes.')
    elif np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['spins']])):
        raise ValueError('inept: parameters["spins"] contains isotopes that are not present in the system.')
    if 'npoints' not in parameters:
        raise ValueError('inept: number of points should be specified in parameters["npoints"] variable.')
    elif np.size(parameters['npoints']) != 1:
        raise ValueError('inept: parameters["npoints"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.asarray(parameters['npoints']) < 1
        or np.mod(parameters['npoints'], 1) != 0
    ):
        raise ValueError('inept: parameters["npoints"] must be a positive integer.')
    if 'J' not in parameters:
        raise ValueError('inept: scalar coupling should be specified in parameters["J"] variable.')
    elif np.size(parameters['J']) != 1:
        raise ValueError('inept: parameters["J"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['J']).dtype, np.number)
        or not np.isrealobj(parameters['J'])
        or not np.isfinite(parameters['J'])
        or np.asarray(parameters['J']) == 0
    ):
        raise ValueError('inept: parameters["J"] must be a non-zero real scalar.')
