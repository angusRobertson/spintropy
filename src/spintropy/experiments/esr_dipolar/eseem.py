"""
ESEEM pulse sequence with ideal hard pulses.

Syntax:

    fid = eseem(spin_system, parameters, H, R, K)

Parameters:

    parameters['npoints']    - number of points to be computed
    parameters['timestep']   - simulation time step, seconds
    parameters['rho0']       - initial state
    parameters['coil']       - detection state
    parameters['screen']     - optional screen state (must be the
                               Hermitian conjugate of the detection state)
    parameters['pulse_op']   - pulse operator

    H  - Hamiltonian matrix, received from context function
    R  - relaxation superoperator, received from context function
    K  - kinetics superoperator, received from context function

Outputs:

    fid  - time domain signal whose Fourier transform is the
           ESEEM spectrum

Translated from eseem.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=eseem.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import evolution, sim2liouv, step


def eseem(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """ESEEM pulse sequence with ideal hard pulses."""

    # Move into adjoint representation if needed
    spin_system, parameters, H, R, K = sim2liouv(spin_system, parameters, H, R, K)

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Set the defaults
    screen = parameters.get('screen', None)

    # First pulse
    rho = step(spin_system, parameters['pulse_op'], parameters['rho0'], np.pi / 2)

    # Spin echo (first half)
    rho_stack = evolution(
        spin_system, L, None, rho, parameters['timestep'] / 2, parameters['npoints'] - 1, 'trajectory', screen
    )

    # Second pulse
    rho_stack = step(spin_system, parameters['pulse_op'], rho_stack, np.pi)

    # Spin echo (second half, refocusing)
    rho_stack = evolution(
        spin_system,
        L,
        None,
        rho_stack,
        parameters['timestep'] / 2,
        parameters['npoints'] - 1,
        'refocus',
        parameters['coil'],
    )

    # Detect
    coil = parameters['coil']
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
    for mat in [H, R, K]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
    if H.shape != R.shape or R.shape != K.shape:
        raise ValueError('H, R and K matrices must have the same dimension.')

    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    if np.size(parameters['npoints']) != 1:
        raise ValueError("parameters['npoints'] array should have exactly one element.")

    if 'timestep' not in parameters:
        raise ValueError("time step should be specified in parameters['timestep'] variable.")
    if np.size(parameters['timestep']) != 1:
        raise ValueError("parameters['timestep'] array should have exactly one element.")

    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    rho0 = parameters['rho0']
    rho0_rows = rho0.shape[0] if hasattr(rho0, 'shape') else len(rho0)
    if rho0_rows != H.shape[1]:
        raise ValueError("dimensions of parameters['rho0'] and Hamiltonian must be consistent.")

    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    coil = parameters['coil']
    coil_rows = coil.shape[0] if hasattr(coil, 'shape') else len(coil)
    if coil_rows != H.shape[1]:
        raise ValueError("dimensions of parameters['coil'] and Hamiltonian must be consistent.")

    if 'screen' in parameters and parameters['screen'] is not None:
        screen = parameters['screen']
        screen_rows = screen.shape[0] if hasattr(screen, 'shape') else len(screen)
        if screen_rows != rho0_rows:
            raise ValueError(
                "if parameters['screen'] is specified, then it must have the same number of rows as parameters['rho0']."
            )

    if 'pulse_op' not in parameters:
        raise ValueError("pulse operator must be specified in parameters['pulse_op'] variable.")
    pulse_op = parameters['pulse_op']
    if hasattr(pulse_op, 'shape'):
        if pulse_op.shape[0] != H.shape[0] or pulse_op.shape[1] != H.shape[1]:
            raise ValueError("parameters['pulse_op'] must have the same dimension as the Hamiltonian.")
