"""
Mims ENDOR pulse sequence with ideal hard pulses.

Syntax:

    fid = endor_mims(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']    - nuclear frequency sweep width, Hz
    parameters['npoints']  - number of fid points to be computed
    parameters['tau']      - stimulated echo time, seconds

    H  - Hamiltonian matrix, received from context function
    R  - relaxation superoperator, received from context function
    K  - kinetics superoperator, received from context function

Outputs:

    fid  - free induction decay whose Fourier transform is the
           Mims ENDOR signal

Translated from endor_mims.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=endor_mims.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import coherence, evolution, operator, sim2liouv, state, step


def endor_mims(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Mims ENDOR pulse sequence with ideal hard pulses."""

    # Move into adjoint representation if needed
    spin_system, parameters, H, R, K = sim2liouv(spin_system, parameters, H, R, K)

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Initial state
    rho = state(spin_system, 'Lz', 'electrons')

    # Detection state
    coil = state(spin_system, 'L+', 'electrons')

    # Pulse operators
    Ep = operator(spin_system, 'L+', 'electrons')
    Ey = (Ep - Ep.conj().T) / 2j
    Np = operator(spin_system, 'L+', 'nuclei')
    Ny = (Np - Np.conj().T) / 2j

    # Apply the initial pulses
    rho = step(spin_system, Ey, rho, np.pi / 2)
    rho = evolution(spin_system, L, None, rho, parameters['tau'], 1, 'final')
    rho = step(spin_system, Ey, rho, np.pi / 2)

    # Analytical coherence selection
    rho = coherence(spin_system, rho, [['electrons', 0]])

    # Apply pulses on nuclear spins
    rho = step(spin_system, Ny, rho, np.pi / 2)

    # Analytical coherence selection
    rho = coherence(spin_system, rho, [['nuclei', [-1, 1]]])

    # Indirect dimension evolution
    rho_stack = evolution(spin_system, L, None, rho, 1 / parameters['sweep'], parameters['npoints'] - 1, 'trajectory')
    rho_stack = step(spin_system, Ny, rho_stack, np.pi / 2) - step(spin_system, -Ny, rho_stack, np.pi / 2)

    # Apply pulse on electron spin to refocus
    rho_stack = step(spin_system, Ey, rho_stack, np.pi / 2)
    rho_stack = evolution(spin_system, L, None, rho_stack, parameters['tau'], 1, 'final', coil)

    # Detect
    result = coil.conj().T @ rho_stack
    if sps.issparse(result):
        result = result.toarray()
    fid = np.asarray(result).ravel()

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available for sphten-liouv and zeeman-liouv formalisms.')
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
        raise ValueError("endor_mims: sweep width should be specified in parameters['sweep'] variable.")
    elif np.size(parameters['sweep']) != 1:
        raise ValueError("endor_mims: parameters['sweep'] array should have exactly one element.")
    if 'npoints' not in parameters:
        raise ValueError("endor_mims: number of points should be specified in parameters['npoints'] variable.")
    elif np.size(parameters['npoints']) != 1:
        raise ValueError("endor_mims: parameters['npoints'] array should have exactly one element.")
    if 'tau' not in parameters:
        raise ValueError("endor_mims: echo time should be specified in parameters['tau'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['tau']).dtype, np.number)
        or not np.isrealobj(parameters['tau'])
        or np.size(parameters['tau']) != 1
        or not np.isfinite(parameters['tau'])
        or np.asarray(parameters['tau']) <= 0
    ):
        raise ValueError("endor_mims: parameters['tau'] must be a finite positive real scalar.")
