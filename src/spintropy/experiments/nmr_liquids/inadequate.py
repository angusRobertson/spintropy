"""
INADEQUATE pulse sequence. Selects double-quantum coherence from
coupled carbon pairs, then converts it back into observable single-
quantum magnetisation. At natural abundance 13C, this produces only
13C pair subspectra. Implemented as described in:

               https://doi.org/10.1021/ja00534a056

Syntax:

    fid = inadequate(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']              sweep width in Hz

    parameters['npoints']            number of points in the fid

    parameters['spins']              active nuclei, e.g. ['13C']

    parameters['decouple']           nuclei to decouple, e.g. ['1H']

    parameters['J']                  working J-coupling in Hz

    H - Hamiltonian matrix, received from context function

    R - relaxation superoperator, received from context function

    K - kinetics superoperator, received from context function

Output:

    fid  - free induction decay

Note: use dilute to generate carbon pair isotopomers.

Translated from inadequate.m

MATLAB implementation author(s):

    b.macaulay@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=inadequate.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution, coherence, decouple


@add_citation('Bax1980', '13C-13C coupling via double-quantum coherence')
def inadequate(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """INADEQUATE pulse sequence."""

    # Consistency check
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Decoupling
    L, _ = decouple(spin_system, L, None, parameters['decouple'])

    # Sequence timing
    timestep = 1.0 / parameters['sweep']
    tau = abs(1 / (4 * parameters['J']))

    # Initial and detection states
    rho = state(spin_system, 'Lz', parameters['spins'][0], 'cheap')
    coil = state(spin_system, 'L+', parameters['spins'][0], 'cheap')

    # Pulse operators
    Cp = operator(spin_system, 'L+', parameters['spins'][0])
    Cx = (Cp + Cp.conj().T) / 2
    Cy = (Cp - Cp.conj().T) / 2j

    # Pulse 90x
    rho = step(spin_system, Cx, rho, np.pi / 2)

    # J-coupling evolution
    rho = step(spin_system, L, rho, tau)

    # Pulse 180y
    rho = step(spin_system, Cy, rho, np.pi)

    # J-coupling evolution
    rho = step(spin_system, L, rho, tau)

    # Pulse 90x
    rho = step(spin_system, Cx, rho, np.pi / 2)

    # Select DQC
    rho = coherence(spin_system, rho, [[parameters['spins'][0], [2, -2]]])

    # Pulse 90x
    rho = step(spin_system, Cx, rho, np.pi / 2)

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
        raise ValueError('sweep width should be specified in parameters["sweep"] variable.')
    elif np.size(parameters['sweep']) != 1:
        raise ValueError('parameters["sweep"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or np.asarray(parameters['sweep']) <= 0
    ):
        raise ValueError('parameters["sweep"] must be a positive real scalar.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 1:
        raise ValueError('parameters["spins"] cell array should have exactly one element.')
    elif not isinstance(parameters['spins'], list) or not isinstance(parameters['spins'][0], str):
        raise ValueError('parameters["spins"] must be a single-element cell array of character strings.')
    if 'decouple' not in parameters:
        raise ValueError('decoupling channel list should be specified in parameters["decouple"] variable.')
    elif not isinstance(parameters['decouple'], list):
        raise ValueError('parameters["decouple"] must be a cell array.')
    if 'npoints' not in parameters:
        raise ValueError('number of points should be specified in parameters["npoints"] variable.')
    elif np.size(parameters['npoints']) != 1:
        raise ValueError('parameters["npoints"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.asarray(parameters['npoints']) < 1
        or np.mod(np.asarray(parameters['npoints']), 1) != 0
    ):
        raise ValueError('parameters["npoints"] must be a positive integer.')
    if 'J' not in parameters:
        raise ValueError('scalar coupling should be specified in parameters["J"] variable.')
    elif np.size(parameters['J']) != 1:
        raise ValueError('parameters["J"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['J']).dtype, np.number)
        or not np.isrealobj(parameters['J'])
        or np.asarray(parameters['J']) == 0
    ):
        raise ValueError('parameters["J"] must be a non-zero real scalar.')
