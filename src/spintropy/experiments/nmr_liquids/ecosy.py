"""
Phase-sensitive E.COSY pulse sequence.

Syntax:

    fid = ecosy(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']        sweep width in Hz

    parameters['npoints']      number of points for both dimensions

    parameters['spins']        nuclei on which the sequence runs,
                               specified as ['1H'], ['13C'], etc.

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid  - dict with 'cos' and 'sin' fields containing real and
           imaginary components of the States quadrature signal

Notes: implemented up to six-quantum orders as per the original
       paper. Let us know if you need more.

Translated from ecosy.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ecosy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import state, operator, step, evolution, coherence


def ecosy(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """Phase-sensitive E.COSY pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Compute evolution timestep
    timestep = 1 / parameters['sweep']

    # Initial (post-pulse) and detection states
    rho0 = state(spin_system, 'Lx', parameters['spins'][0])
    coil = state(spin_system, 'L+', parameters['spins'][0])

    # Get pulse operators
    Lx = operator(spin_system, 'Lx', parameters['spins'][0])
    Ly = operator(spin_system, 'Ly', parameters['spins'][0])

    # Run F1 evolution
    rho_stack = evolution(spin_system, L, None, rho0, timestep, parameters['npoints'][0] - 1, 'trajectory')

    # Apply the second pulse (States quadrature)
    rho_stack_cos = step(spin_system, Lx, rho_stack, np.pi / 2)
    rho_stack_sin = step(spin_system, Ly, rho_stack, np.pi / 2)

    # Apply the multiple-quantum filter
    spin = parameters['spins'][0]
    rho_stack_cos = (
        1 * coherence(spin_system, rho_stack_cos, [[spin, [+2, -2]]])
        + 2 * coherence(spin_system, rho_stack_cos, [[spin, [+3, -3]]])
        + 4 * coherence(spin_system, rho_stack_cos, [[spin, [+4, -4]]])
        + 6 * coherence(spin_system, rho_stack_cos, [[spin, [+5, -5]]])
        + 9 * coherence(spin_system, rho_stack_cos, [[spin, [+6, -6]]])
    )
    rho_stack_sin = (
        1 * coherence(spin_system, rho_stack_sin, [[spin, [+2, -2]]])
        + 2 * coherence(spin_system, rho_stack_sin, [[spin, [+3, -3]]])
        + 4 * coherence(spin_system, rho_stack_sin, [[spin, [+4, -4]]])
        + 6 * coherence(spin_system, rho_stack_sin, [[spin, [+5, -5]]])
        + 9 * coherence(spin_system, rho_stack_sin, [[spin, [+6, -6]]])
    )

    # Apply the third pulse
    rho_stack_cos = step(spin_system, Lx, rho_stack_cos, np.pi / 2)
    rho_stack_sin = step(spin_system, Ly, rho_stack_sin, np.pi / 2)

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
    if spin_system['bas']['formalism'] not in ('sphten-liouv',):
        raise ValueError('this function is only available for sphten-liouv formalism.')
    if (
        not (isinstance(H, np.ndarray) or sps.issparse(H))
        or not (isinstance(R, np.ndarray) or sps.issparse(R))
        or not (isinstance(K, np.ndarray) or sps.issparse(K))
        or not (np.ndim(H) <= 2)
        or not (np.ndim(R) <= 2)
        or not (np.ndim(K) <= 2)
    ):
        raise ValueError('H, R and K arguments must be matrices.')
    if not np.all(np.shape(H) == np.shape(R)) or not np.all(np.shape(R) == np.shape(K)):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")
    elif np.size(parameters['sweep']) != 1:
        raise ValueError("parameters['sweep'] array should have exactly one element.")
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not np.isfinite(parameters['sweep'])
        or np.asarray(parameters['sweep']) <= 0
    ):
        raise ValueError("parameters['sweep'] must be a positive real scalar.")
    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    elif (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 1
        or not isinstance(parameters['spins'][0], str)
    ):
        raise ValueError("parameters['spins'] must be a one-element list of character strings.")
    elif parameters['spins'][0] not in spin_system['comp']['isotopes']:
        raise ValueError("parameters['spins'] refers to an isotope that is not present in the system.")
    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    elif np.size(parameters['npoints']) != 2:
        raise ValueError("parameters['npoints'] array should have exactly two elements.")
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError("parameters['npoints'] must contain two positive integers.")
