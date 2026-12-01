"""
Phase-sensitive double-quantum filtered COSY pulse sequence.
Implemented as described in:

             https://doi.org/10.1016/0006-291X(83)91225-1
             https://doi.org/10.1021/ja00388a062

Syntax:

    fid = dqf_cosy(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']        sweep width in Hz

    parameters['npoints']      number of points for both dimensions

    parameters['spins']        nuclei on which the sequence runs,
                               specified as ['1H'], ['13C'], etc.

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid['cos'], fid['sin']  -  components of the free induction
                               decay for hypercomplex processing

Note: the double-quantum filter is implemented as an exact
      analytical coherence-order projection, not as an explicit
      phase cycle or finite-gradient selection block.

Translated from dqf_cosy.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dqf_cosy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution, coherence


@add_citation('Piantini1982', 'Multiple quantum filters for coupling networks')
@add_citation('Rance1983', 'Double-quantum filtered COSY')
def dqf_cosy(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """Phase-sensitive double-quantum filtered COSY pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Compute the evolution timestep
    timestep = 1 / parameters['sweep']

    # Initial state
    rho = state(spin_system, 'Lz', parameters['spins'][0], 'cheap')

    # Detection state
    coil = state(spin_system, 'L+', parameters['spins'][0], 'cheap')

    # Get the pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    Lx = (Lp + Lp.conj().T) / 2
    Ly = (Lp - Lp.conj().T) / 2j

    # Apply the first pulse
    rho = step(spin_system, Lx, rho, np.pi / 2)

    # Run the F1 evolution
    rho_stack = evolution(spin_system, L, None, rho, timestep, parameters['npoints'][0] - 1, 'trajectory')

    # Apply the second pulse (States hypercomplex)
    rho_stack_sin = step(spin_system, Lx, rho_stack, np.pi / 2)
    rho_stack_cos = step(spin_system, Ly, rho_stack, np.pi / 2)

    # Apply the double-quantum filter
    rho_stack_cos = coherence(spin_system, rho_stack_cos, [[parameters['spins'][0], [+2, -2]]])
    rho_stack_sin = coherence(spin_system, rho_stack_sin, [[parameters['spins'][0], [+2, -2]]])

    # Apply the third pulse
    rho_stack_sin = step(spin_system, Lx, rho_stack_sin, np.pi / 2)
    rho_stack_cos = step(spin_system, Lx, rho_stack_cos, np.pi / 2)

    # Run the F2 evolution
    fid = {}
    fid['cos'] = evolution(spin_system, L, coil, rho_stack_cos, timestep, parameters['npoints'][1] - 1, 'observable')
    fid['sin'] = evolution(spin_system, L, coil, rho_stack_sin, timestep, parameters['npoints'][1] - 1, 'observable')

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
    elif np.size(parameters['sweep']) != 1:
        raise ValueError('parameters["sweep"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not np.all(np.isfinite(parameters['sweep']))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError('parameters["sweep"] must be a positive real scalar.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 1
        or not isinstance(parameters['spins'][0], str)
    ):
        raise ValueError('parameters["spins"] must be a one-element cell array of character strings.')
    elif sum(1 for iso in spin_system['comp']['isotopes'] if iso == parameters['spins'][0]) < 2:
        raise ValueError('parameters["spins"] must select an isotope with at least two spins.')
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
