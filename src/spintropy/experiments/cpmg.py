"""
CPMG echo train with detection.

Syntax:

    fid = cpmg(spin_system, parameters, H, R, K)

Parameters:

    parameters['nloops']    - number of CPMG loops

    parameters['timestep']  - time step

    parameters['npoints']   - number of steps per half-echo

Outputs:

    fid - free induction decay throughout the sequence

Translated from cpmg.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cpmg.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import step, evolution


def cpmg(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """CPMG echo train with detection.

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
    fid : ndarray
        Free induction decay throughout the CPMG sequence.
    """
    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Take the loop and step counts as integers, which a whole-number float passes the check as
    nloops = int(parameters['nloops'])
    npoints = int(parameters['npoints'])

    # Project the operator
    parameters['pulse_op'] = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), parameters['pulse_op'])

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Excitation pulse
    rho = step(spin_system, parameters['pulse_op'], parameters['rho0'], np.pi / 2)

    # Run a half-echo
    traj = evolution(spin_system, L, None, rho, parameters['timestep'], npoints - 1, 'trajectory')

    # Record the half-echo
    coil = parameters['coil']
    fid = coil.conj().T @ traj
    if sps.issparse(fid):
        fid = fid.toarray()
    fid = np.asarray(fid)

    # CPMG loop
    for n in range(nloops):
        # Apply the pulse (to the last state in the trajectory)
        last_state = step(
            spin_system,
            parameters['pulse_op'],
            traj[:, -1] if traj.ndim == 2 else traj,
            np.pi,
        )

        # Run the echo
        traj = evolution(spin_system, L, None, last_state, parameters['timestep'], 2 * npoints - 1, 'trajectory')

        # Record the echo
        echo_fid = coil.conj().T @ traj
        if sps.issparse(echo_fid):
            echo_fid = echo_fid.toarray()
        echo_fid = np.asarray(echo_fid)
        fid = np.hstack([fid, echo_fid])

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Input validation for cpmg."""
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
    if 'nloops' not in parameters:
        raise ValueError("number of CPMG loops should be specified in parameters['nloops'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['nloops']).dtype, np.number)
        or np.size(parameters['nloops']) != 1
        or not np.isrealobj(parameters['nloops'])
        or np.asarray(parameters['nloops']) < 1
        or np.mod(parameters['nloops'], 1) != 0
    ):
        raise ValueError("parameters['nloops'] should be a positive integer.")
    if 'timestep' not in parameters:
        raise ValueError("time step should be specified in parameters['timestep'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['timestep']).dtype, np.number)
        or np.size(parameters['timestep']) != 1
        or not np.isrealobj(parameters['timestep'])
        or np.asarray(parameters['timestep']) <= 0
    ):
        raise ValueError("parameters['timestep'] should be a positive real number.")
    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or np.size(parameters['npoints']) != 1
        or not np.isrealobj(parameters['npoints'])
        or np.asarray(parameters['npoints']) < 1
        or np.mod(parameters['npoints'], 1) != 0
    ):
        raise ValueError("parameters['npoints'] should be a positive integer.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'pulse_op' not in parameters:
        raise ValueError("pulse operator must be specified in parameters['pulse_op'] variable.")
