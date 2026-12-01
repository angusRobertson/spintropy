"""
Cross-polarisation experiment in the rotating frame. Applies an
ideal pi/2 pulse using the specified operators, then evolves the
system with the specified spin-lock terms added to the Liouvilli-
an. The contact curve is returned.

Syntax:

    contact_curve = cp_contact_hard(spin_system, parameters, H, R, K)

Parameters:

    parameters['irr_powers'] - a 2D array containing the values of
                               the spin-lock nutation frequency on
                               each channel (rows) at each time
                               slice (cols), Hz

    parameters['irr_opers']  - a list of spin operators corresponding
                               to the spin-lock on each channel

    parameters['exc_opers']  - a list of spin operators for the ideal
                               pi/2 excitation pulse (same flip angle
                               on all channels)

    parameters['time_steps'] - a 1D array of time slice durations,
                               seconds

    parameters['rho0']       - initial state vector

    parameters['coil']       - detection state vector

    H - Hamiltonian matrix, received from context function

    R - relaxation superoperator, received from context function

    K - kinetics superoperator, received from context function

Output:

    contact_curve - contact curve detected on the coil state
                    specified in parameters['coil']

Translated from cp_contact_hard.m

MATLAB implementation author(s):

    marina.carravetta@soton.ac.uk
    p.t.williamson@soton.ac.uk
    guinevere.mathies@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cp_contact_hard.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import step
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu


def cp_contact_hard(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Cross-polarisation contact curve with hard excitation pulse.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary.
    parameters : dict
        Experiment parameters dictionary (see module docstring).
    H : ndarray or sparse matrix
        Hamiltonian matrix.
    R : ndarray or sparse matrix
        Relaxation superoperator.
    K : ndarray or sparse matrix
        Kinetics superoperator.

    Returns
    -------
    contact_curve : ndarray
        Contact curve detected on the coil state, shape
        (n_coils, n_time_steps + 1).
    """
    # Check consistency
    _grumble(parameters, H, R, K)

    # Compose the Liouvillian
    L = H + 1j * R + 1j * K

    # Build and project the excitation operator
    exc_oper = parameters['exc_opers'][0]
    for n in range(1, len(parameters['exc_opers'])):
        exc_oper = exc_oper + parameters['exc_opers'][n]
    exc_oper = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), exc_oper)

    # Apply a perfect hard pi/2 excitation pulse
    rho = step(spin_system, exc_oper, parameters['rho0'], np.pi / 2)

    # Get coil dimensions
    coil = parameters['coil']
    time_steps = np.atleast_1d(parameters['time_steps'])
    n_steps = time_steps.size

    # Preallocate contact curves
    if coil.ndim == 2:
        n_coils = coil.shape[1]
    else:
        n_coils = 1
    contact_curve = np.zeros((n_coils, n_steps + 1), dtype=complex)

    # The coil goes to the device once when the state is there, and each observable is gathered
    # DIV: 87fef0ead3d0c16d3273f1
    if is_gpu(rho):
        coil = to_gpu(coil)

    # Record the initial observable
    obs = to_cpu(coil.conj().T @ rho)
    if sps.issparse(obs):
        obs = obs.toarray()
    contact_curve[:, 0] = np.asarray(obs).ravel()

    # Loop over the time steps
    irr_powers = np.asarray(parameters['irr_powers'])
    irr_opers = parameters['irr_opers']
    spc_eye = sps.eye(parameters['spc_dim'], format='csc')

    for n in range(n_steps):
        # Build and project the spin-lock operator
        irr_oper = 2 * np.pi * irr_powers[0, n] * irr_opers[0]
        for k in range(1, len(irr_opers)):
            irr_oper = irr_oper + 2 * np.pi * irr_powers[k, n] * irr_opers[k]
        irr_oper = sps.kron(spc_eye, irr_oper)

        # Apply the evolution step
        rho = step(spin_system, L + irr_oper, rho, time_steps[n])

        # Project out the observable
        # DIV: 87fef0ead3d0c16d3273f1
        obs = to_cpu(coil.conj().T @ rho)
        if sps.issparse(obs):
            obs = obs.toarray()
        contact_curve[:, n + 1] = np.asarray(obs).ravel()

    # Squeeze a single-coil result to 1D, so that its [-1] is a scalar, not a row
    return contact_curve.squeeze()


def _grumble(
    parameters: dict, H: np.ndarray | sps.spmatrix, R: np.ndarray | sps.spmatrix, K: np.ndarray | sps.spmatrix
) -> None:
    """Input validation for cp_contact_hard."""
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
    if 'irr_powers' not in parameters:
        raise ValueError("nutation frequencies must be specified in parameters['irr_powers'] variable.")
    if (
        not (isinstance(parameters['irr_powers'], np.ndarray) or sps.issparse(parameters['irr_powers']))
        or not np.isrealobj(parameters['irr_powers'])
        or np.size(parameters['irr_powers']) == 0
    ):
        raise ValueError("parameters['irr_powers'] must be a non-empty real matrix.")
    if 'irr_opers' not in parameters:
        raise ValueError("spin-lock operators must be specified in parameters['irr_opers'] variable.")
    if not isinstance(parameters['irr_opers'], list) or len(parameters['irr_opers']) == 0:
        raise ValueError("parameters['irr_opers'] must be a non-empty list of matrices.")
    if np.shape(parameters['irr_powers'])[0] != len(parameters['irr_opers']):
        raise ValueError(
            "the number of rows in parameters['irr_powers'] must match "
            "the number of elements in parameters['irr_opers']."
        )
    if 'exc_opers' not in parameters:
        raise ValueError("excitation operators must be specified in parameters['exc_opers'] variable.")
    if not isinstance(parameters['exc_opers'], list) or len(parameters['exc_opers']) == 0:
        raise ValueError("parameters['exc_opers'] must be a non-empty list of matrices.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'spc_dim' not in parameters:
        raise ValueError("spatial problem dimension must be specified in parameters['spc_dim'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['spc_dim']).dtype, np.number)
        or not (np.size(parameters['spc_dim']) == 1)
        or not np.isrealobj(parameters['spc_dim'])
        or np.asarray(parameters['spc_dim']) < 1
        or np.mod(parameters['spc_dim'], 1) != 0
    ):
        raise ValueError("parameters['spc_dim'] must be a positive integer.")
    if 'time_steps' not in parameters:
        raise ValueError("time slice durations must be specified in parameters['time_steps'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['time_steps']).dtype, np.number)
        or not np.isrealobj(parameters['time_steps'])
        or not (np.ndim(parameters['time_steps']) <= 1)
        or np.any(np.asarray(parameters['time_steps']) <= 0)
    ):
        raise ValueError("parameters['time_steps'] must be a row vector of positive real numbers.")
    if np.shape(parameters['irr_powers'])[1] != np.size(parameters['time_steps']):
        raise ValueError(
            "the number of columns in parameters['irr_powers'] must match "
            "the number of elements in parameters['time_steps']."
        )
