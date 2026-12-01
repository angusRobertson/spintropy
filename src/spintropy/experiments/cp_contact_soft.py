"""
Cross-polarisation experiment in the rotating frame. Applies a
soft pi/2 pulse using the specified operators, then evolves the
system with the specified spin-lock terms added to the Liouvilli-
an. The contact curve is returned.

Syntax:

    contact_curve = cp_contact_soft(spin_system, parameters, H, R, K)

Parameters:

    parameters['spins']      - working spins, a list of strings with
                               high-gamma spins first and low-gamma
                               spins last, for example ['1H', '13C']

    parameters['hi_pwr']     - nutation frequency of the excitation
                               pulse on the high-gamma spins, Hz

    parameters['cp_pwr']     - nutation frequencies on the two channels
                               during the CP contact time, a two-element
                               list or array, Hz

    parameters['timestep']   - time step of the CP contact time, seconds

    parameters['nsteps']     - number of time steps to take during
                               the CP contact time

    parameters['rho0']       - initial state, the state of the low-gamma
                               spins will be wiped

    parameters['coil']       - detection state vector

    H - Hamiltonian matrix, received from context function

    R - relaxation superoperator, received from context function

    K - kinetics superoperator, received from context function

Output:

    contact_curve - contact curve detected on the coil state
                    specified in parameters['coil']

Translated from cp_contact_soft.m

MATLAB implementation author(s):

    marina.carravetta@soton.ac.uk
    p.t.williamson@soton.ac.uk
    guinevere.mathies@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cp_contact_soft.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import decouple, operator, step, evolution


def cp_contact_soft(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Cross-polarisation contact curve with soft excitation pulse.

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
        Contact curve detected on the coil state.
    """
    # Check consistency
    _grumble(parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Wipe the state of the low-gamma spin (second in the list)
    _, rho = decouple(spin_system, None, parameters['rho0'], [parameters['spins'][1]])

    # Build and project high-gamma and low-gamma control operators
    Hx = operator(spin_system, 'Lx', parameters['spins'][0])
    Hy = operator(spin_system, 'Ly', parameters['spins'][0])
    Cx = operator(spin_system, 'Lx', parameters['spins'][1])
    spc_eye = sps.eye(parameters['spc_dim'], format='csc')
    Hx = sps.kron(spc_eye, Hx)
    Hy = sps.kron(spc_eye, Hy)
    Cx = sps.kron(spc_eye, Cx)

    # Apply the 90-degree pulse on the high-gamma spin along +X
    rho = step(spin_system, L + 2 * np.pi * parameters['hi_pwr'] * Hx, rho, 1.0 / (4 * parameters['hi_pwr']))

    # Run the CP contact time evolution: irradiation
    # of high-gamma along -Y, and of low-gamma along +X
    contact_curve = evolution(
        spin_system,
        L - 2 * np.pi * parameters['cp_pwr'][0] * Hy + 2 * np.pi * parameters['cp_pwr'][1] * Cx,
        parameters['coil'],
        rho,
        parameters['timestep'],
        parameters['nsteps'],
        'observable',
    )

    return contact_curve


def _grumble(
    parameters: dict, H: np.ndarray | sps.spmatrix, R: np.ndarray | sps.spmatrix, K: np.ndarray | sps.spmatrix
) -> None:
    """Input validation for cp_contact_soft."""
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
    if 'spins' not in parameters:
        raise ValueError("working spins must be specified in parameters['spins'] variable.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 2
        or not np.all([isinstance(x, str) for x in parameters['spins']])
    ):
        raise ValueError("parameters['spins'] must be a two-element list of character strings.")
    if 'hi_pwr' not in parameters:
        raise ValueError("high RF amplitude must be specified in parameters['hi_pwr'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['hi_pwr']).dtype, np.number)
        or not (np.size(parameters['hi_pwr']) == 1)
        or not np.isrealobj(parameters['hi_pwr'])
        or np.asarray(parameters['hi_pwr']) <= 0
    ):
        raise ValueError("parameters['hi_pwr'] must be a positive real scalar.")
    if 'cp_pwr' not in parameters:
        raise ValueError("CP RF amplitudes must be specified in parameters['cp_pwr'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['cp_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['cp_pwr'])
        or not (np.ndim(parameters['cp_pwr']) <= 1)
        or np.size(parameters['cp_pwr']) != 2
        or np.any(np.asarray(parameters['cp_pwr']) <= 0)
    ):
        raise ValueError("parameters['cp_pwr'] must be a two-element row vector of positive real numbers.")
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
    if 'nsteps' not in parameters:
        raise ValueError("number of time steps must be specified in parameters['nsteps'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['nsteps']).dtype, np.number)
        or np.size(parameters['nsteps']) != 1
        or not np.isrealobj(parameters['nsteps'])
        or np.asarray(parameters['nsteps']) < 1
        or np.mod(parameters['nsteps'], 1) != 0
    ):
        raise ValueError("parameters['nsteps'] must be a positive integer.")
    if 'timestep' not in parameters:
        raise ValueError("time step must be specified in parameters['timestep'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['timestep']).dtype, np.number)
        or not (np.size(parameters['timestep']) == 1)
        or not np.isrealobj(parameters['timestep'])
        or np.asarray(parameters['timestep']) <= 0
    ):
        raise ValueError("parameters['timestep'] must be a positive real scalar.")
