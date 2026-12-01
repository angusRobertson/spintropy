"""
Magnitude-mode HMQC pulse sequence.

Syntax:

    fid = hmqc(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']            [F1, F2] sweep widths in each
                                   frequency direction, Hz

    parameters['npoints']          [F1, F2] numbers of points in
                                   each time direction

    parameters['spins']            {F1, F2} nuclei, e.g. ['15N', '1H']

    parameters['decouple_f2']      nuclei to decouple in F2,
                                   e.g. ['15N', '13C']

    parameters['decouple_f1']      nuclei to decouple in F1,
                                   e.g. ['1H', '13C']

    parameters['J']                primary scalar coupling, Hz

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid  - free induction decay for magnitude mode processing

Note: natural abundance experiments should make use of the
      isotope dilution functionality. See dilute function.

Translated from hmqc.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hmqc.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import state, operator, step, evolution, coherence, decouple


def hmqc(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Magnitude-mode HMQC pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Evolution timesteps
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

    # Pulse on F2
    rho = step(spin_system, Lx_F2, rho, np.pi / 2)

    # Delta evolution
    rho = evolution(spin_system, L, None, rho, delta, 1, 'final')

    # Pulse on F1
    rho = step(spin_system, Lx_F1, rho, np.pi / 2)

    # Coherence selection
    rho = coherence(spin_system, rho, [[parameters['spins'][0], +1]])

    # First half of F1 evolution
    rho_stack = evolution(spin_system, L, None, rho, timestep[0] / 2, parameters['npoints'][0] - 1, 'trajectory')

    # F1 dimension decoupling
    for n in range(len(parameters['decouple_f1'])):
        Lp = operator(spin_system, 'L+', parameters['decouple_f1'][n])
        rho_stack = step(spin_system, (Lp + Lp.conj().T) / 2, rho_stack, np.pi)

    # Second half of F1 evolution
    rho_stack = evolution(spin_system, L, None, rho_stack, timestep[0] / 2, parameters['npoints'][0] - 1, 'refocus')

    # Pulse on F1
    rho_stack = step(spin_system, Lx_F1, rho_stack, np.pi / 2)

    # Delta evolution
    rho_stack = evolution(spin_system, L, None, rho_stack, delta, 1, 'final')

    # F2 dimension decoupling
    L, rho_stack = decouple(spin_system, L, rho_stack, parameters['decouple_f2'])

    # Detection on F2
    fid = evolution(spin_system, L, coil, rho_stack, timestep[1], parameters['npoints'][1] - 1, 'observable')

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
        or np.any(~np.isfinite(parameters['sweep']))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError('parameters["sweep"] must contain two positive real numbers.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 2:
        raise ValueError('parameters["spins"] cell array should have exactly two elements.')
    elif (
        not isinstance(parameters['spins'], (list, tuple))
        or not isinstance(parameters['spins'][0], str)
        or not isinstance(parameters['spins'][1], str)
    ):
        raise ValueError('parameters["spins"] must be a two-element cell array of character strings.')
    elif parameters['spins'][0] == parameters['spins'][1]:
        raise ValueError('parameters["spins"] must specify two different isotopes.')
    elif any(spin not in spin_system['comp']['isotopes'] for spin in parameters['spins']):
        raise ValueError('parameters["spins"] contains isotopes that are not present in the system.')
    if 'decouple_f2' not in parameters:
        raise ValueError('decoupling channel list should be specified in parameters["decouple_f2"] variable.')
    elif not isinstance(parameters['decouple_f2'], (list, tuple)):
        raise ValueError('parameters["decouple_f2"] must be a cell array.')
    elif any(spin not in spin_system['comp']['isotopes'] for spin in parameters['decouple_f2']):
        raise ValueError('parameters["decouple_f2"] contains isotopes that are not present in the system.')
    if 'decouple_f1' not in parameters:
        raise ValueError('decoupling channel list should be specified in parameters["decouple_f1"] variable.')
    elif not isinstance(parameters['decouple_f1'], (list, tuple)):
        raise ValueError('parameters["decouple_f1"] must be a cell array.')
    elif any(spin not in spin_system['comp']['isotopes'] for spin in parameters['decouple_f1']):
        raise ValueError('parameters["decouple_f1"] contains isotopes that are not present in the system.')
    elif parameters['spins'][0] in parameters['decouple_f1']:
        raise ValueError('parameters["decouple_f1"] must not contain the active indirect isotope.')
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
        or not np.all(np.isfinite(parameters['J']))
        or np.asarray(parameters['J']) == 0
    ):
        raise ValueError('parameters["J"] must be a non-zero real scalar.')
