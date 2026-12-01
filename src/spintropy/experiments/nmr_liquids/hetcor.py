"""
Magnitude-mode HETCOR pulse sequence from:

    https://doi.org/10.1016/0022-2364(81)90272-9

Syntax:

    fid = hetcor(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']        [F1, F2] sweep widths in the
                               two frequency directions, Hz

    parameters['npoints']      [F1, F2] numbers of points in
                               the two time directions in fid

    parameters['spins']        {F1, F2} nuclei (e.g. ['1H', '13C'])

    parameters['decouple']     list of nuclei that detection
                               time decoupling should be applied
                               to - list of strings, e.g.
                               ['1H', '15N']

    parameters['J']            working scalar coupling, Hz

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid  - two-dimensional free induction decay for magnitude-
           mode processing

Note: natural abundance experiments should make use of the
      isotope dilution functionality. See dilute function.

Note: the fixed transfer delays are delta_2=1/(2J) and
      delta_3=1/(3J), using the absolute value of J.

Translated from hetcor.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hetcor.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution, decouple


@add_citation('Bax1981b', 'Heteronuclear shift correlation HETCOR')
def hetcor(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Magnitude-mode HETCOR pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Evolution timesteps
    timestep = 1.0 / np.asarray(parameters['sweep'])

    # J-coupling evolution times
    delta_2 = abs(1 / (2 * parameters['J']))
    delta_3 = abs(1 / (3 * parameters['J']))

    # Initial state
    rho = state(spin_system, 'Lz', parameters['spins'][0])

    # Detection state
    coil = state(spin_system, 'L+', parameters['spins'][1])

    # Pulse operators
    Lx_F1 = operator(spin_system, 'Lx', parameters['spins'][0])
    Ly_F1 = operator(spin_system, 'Ly', parameters['spins'][0])
    Lx_F2 = operator(spin_system, 'Lx', parameters['spins'][1])

    # First pulse on F1 with coherence selection
    rho = step(spin_system, Lx_F1, rho, np.pi / 2) + 1j * step(spin_system, Ly_F1, rho, np.pi / 2)

    # F1 evolution
    rho_stack = evolution(spin_system, L, None, rho, timestep[0] / 2, parameters['npoints'][0] - 1, 'trajectory')
    rho_stack = step(spin_system, Lx_F2, rho_stack, np.pi)
    rho_stack = evolution(spin_system, L, None, rho_stack, timestep[0] / 2, parameters['npoints'][0] - 1, 'refocus')

    # 1/2J part of delta evolution
    rho_stack = evolution(spin_system, L, None, rho_stack, delta_2, 1, 'final')

    # Two pi/2 pulses with coherence selection
    rho_stack = +step(spin_system, Lx_F1 + Lx_F2, rho_stack, +np.pi / 2) + step(
        spin_system, Lx_F1 + Lx_F2, rho_stack, -np.pi / 2
    )

    # 1/3J part of delta evolution
    rho_stack = evolution(spin_system, L, None, rho_stack, delta_3, 1, 'final')

    # F1 decoupling
    L, rho_stack = decouple(spin_system, L, rho_stack, parameters['decouple'])

    # F2 detection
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
        or not np.all(np.isfinite(parameters['sweep']))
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
        raise ValueError('parameters["spins"] must be a two-element cell array of character strings.')
    elif parameters['spins'][0] == parameters['spins'][1]:
        raise ValueError('parameters["spins"] must specify two different isotopes.')
    elif any(s not in spin_system['comp']['isotopes'] for s in parameters['spins']):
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
    if 'decouple' not in parameters:
        raise ValueError(
            'list of decoupled spins (or an empty list) should be supplied in parameters["decouple"] variable.'
        )
    if not isinstance(parameters['decouple'], list):
        raise ValueError('parameters["decouple"] must be a list of strings.')
    if len(parameters['decouple']) > 0:
        if any(not isinstance(s, str) for s in parameters['decouple']):
            raise ValueError('elements of parameters["decouple"] list must be strings.')
        if any(s not in spin_system['comp']['isotopes'] for s in parameters['decouple']):
            raise ValueError('parameters["decouple"] contains isotopes that are not present in the system.')
    if 'J' not in parameters:
        raise ValueError('scalar coupling should be specified in parameters["J"] variable.')
    elif np.size(parameters['J']) != 1:
        raise ValueError('parameters["J"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['J']).dtype, np.number)
        or not np.isrealobj(parameters['J'])
        or not np.all(np.isfinite(parameters['J']))
        or np.any(np.asarray(parameters['J']) == 0)
    ):
        raise ValueError('parameters["J"] must be a non-zero real scalar.')
