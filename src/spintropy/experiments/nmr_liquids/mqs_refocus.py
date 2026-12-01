"""
Multiple quantum correlation pulse sequence with refocusing.

Syntax:

    fid = mqs_refocus(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']            [F1, F2] sweep widths (Hz)

    parameters['npoints']          [F1, F2] numbers of fid points

    parameters['spins']            [F1, F2] nuclei, in this case:
                                   ['1H', '1H']

    parameters['angle']            flip angle for the final
                                   pulse, radians

    parameters['mqorder']          coherence orders to select,
                                   a list of two integers

    parameters['delay_1']          first mixing delay, seconds
    parameters['delay_2']          second mixing delay, seconds

    parameters['rho0']             initial condition

    parameters['coil']             detection state

    H  - Hamiltonian superoperator, provided by the context function

    R  - relaxation superoperator, provided by the context function

    K  - kinetics superoperator, provided by the context function

Outputs:

    fid  - 2D free induction decay for amplitude-mode processing

Translated from mqs_refocus.m

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mqs_refocus.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, step, evolution, coherence


def mqs_refocus(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Multiple quantum correlation pulse sequence with refocusing."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    Lx = (Lp + Lp.conj().T) / 2
    Ly = (Lp - Lp.conj().T) / 2j

    # Apply the first 90 deg pulse
    rho = step(spin_system, Lx, parameters['rho0'], np.pi / 2)

    # Apply first evolution period
    rho = evolution(spin_system, L, None, rho, parameters['delay_1'], 1, 'final')

    # Apply 180 deg pulse
    rho = step(spin_system, Lx, rho, np.pi)

    # Apply second evolution period
    rho = evolution(spin_system, L, None, rho, parameters['delay_1'], 1, 'final')

    # Select operator
    if parameters['mqorder'][0] % 2 == 0:
        # Apply the second 90 deg pulse about x
        rho = step(spin_system, Lx, rho, np.pi / 2)

    else:
        # Apply the second 90 deg pulse about y
        rho = step(spin_system, Ly, rho, np.pi / 2)

    # Coherence selection
    rho = coherence(spin_system, rho, [[parameters['spins'][0], parameters['mqorder'][0]]])

    # Run the F1 evolution
    rho = evolution(spin_system, L, None, rho, 1 / parameters['sweep'][0], parameters['npoints'][0] - 1, 'trajectory')

    # Apply third pulse
    rho = step(spin_system, Lx, rho, parameters['angle'])

    # Select coherence -1
    rho = coherence(spin_system, rho, [[parameters['spins'][0], parameters['mqorder'][1]]])

    # Apply first evolution period
    rho = evolution(spin_system, L, None, rho, parameters['delay_2'], 1, 'final')

    # Apply refocusing pulse
    rho = step(spin_system, Lx, rho, np.pi)

    # Apply second evolution period
    rho = evolution(spin_system, L, None, rho, parameters['delay_2'], 1, 'final')

    # Run the F2 evolution
    fid = evolution(
        spin_system, L, parameters['coil'], rho, 1 / parameters['sweep'][1], parameters['npoints'][1] - 1, 'observable'
    )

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
        raise ValueError('The sweep width should be specified in parameters["sweep"] variable.')
    elif len(parameters['sweep']) != 2:
        raise ValueError('The parameters["sweep"] array should have exactly two elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or np.any(np.logical_not(np.isfinite(parameters['sweep'])))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError('parameters["sweep"] must contain two positive real numbers.')
    if 'spins' not in parameters:
        raise ValueError('Two spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 2:
        raise ValueError('The parameters["spins"] cell array should have exactly two elements.')
    elif (
        not isinstance(parameters['spins'], list)
        or not isinstance(parameters['spins'][0], str)
        or not isinstance(parameters['spins'][1], str)
    ):
        raise ValueError('parameters["spins"] must be a two-element list of character strings.')
    elif np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['spins']])):
        raise ValueError('parameters["spins"] contains isotopes that are not present in the system.')
    if 'npoints' not in parameters:
        raise ValueError('The number of points should be specified in parameters["npoints"] variable.')
    elif len(parameters['npoints']) != 2:
        raise ValueError('The parameters["npoints"] array should have exactly two elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError('parameters["npoints"] must contain two positive integers.')
    if 'angle' not in parameters:
        raise ValueError('pulse angle should be specified in parameters["angle"] variable.')
    elif np.size(parameters['angle']) != 1:
        raise ValueError('parameters["angle"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['angle']).dtype, np.number)
        or not np.isrealobj(parameters['angle'])
        or not np.isfinite(parameters['angle'])
    ):
        raise ValueError('parameters["angle"] must be a finite real scalar.')
    if 'mqorder' not in parameters:
        raise ValueError('the multiple quantum coherence order should be specified in parameters["mqorder"] variable.')
    elif np.size(parameters['mqorder']) != 2:
        raise ValueError('parameters["mqorder"] array should have exactly two elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['mqorder']).dtype, np.number)
        or not np.isrealobj(parameters['mqorder'])
        or np.any(np.mod(parameters['mqorder'], 1) != 0)
    ):
        raise ValueError('parameters["mqorder"] must contain two integers.')
    if 'delay_1' not in parameters:
        raise ValueError('first evolution delay should be specified in parameters["delay_1"] variable.')
    elif np.size(parameters['delay_1']) != 1:
        raise ValueError('parameters["delay_1"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['delay_1']).dtype, np.number)
        or not np.isrealobj(parameters['delay_1'])
        or not np.isfinite(parameters['delay_1'])
        or np.asarray(parameters['delay_1']) < 0
    ):
        raise ValueError('parameters["delay_1"] must be a non-negative real scalar.')
    if 'delay_2' not in parameters:
        raise ValueError('second evolution delay should be specified in parameters["delay_2"] variable.')
    elif np.size(parameters['delay_2']) != 1:
        raise ValueError('parameters["delay_2"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['delay_2']).dtype, np.number)
        or not np.isrealobj(parameters['delay_2'])
        or not np.isfinite(parameters['delay_2'])
        or np.asarray(parameters['delay_2']) < 0
    ):
        raise ValueError('parameters["delay_2"] must be a non-negative real scalar.')
    if 'rho0' not in parameters:
        raise ValueError('initial state should be specified in parameters["rho0"] variable.')
    elif not (isinstance(parameters['rho0'], np.ndarray) or sps.issparse(parameters['rho0'])):
        raise ValueError('parameters["rho0"] must be a numeric array.')
    elif np.shape(parameters['rho0'])[0] != np.shape(H)[0]:
        raise ValueError('parameters["rho0"] dimension must match the Liouville space dimension.')
    if 'coil' not in parameters:
        raise ValueError('detection state should be specified in parameters["coil"] variable.')
    elif not (isinstance(parameters['coil'], np.ndarray) or sps.issparse(parameters['coil'])):
        raise ValueError('parameters["coil"] must be a numeric array.')
    elif np.shape(parameters['coil'])[0] != np.shape(H)[0]:
        raise ValueError('parameters["coil"] dimension must match the Liouville space dimension.')
