"""
Standard pulse-acquire sequence with a hard pulse. The user must supply
the pulse operator, the pulse duration and the initial condition. Echo
detection may optionally be used.

Syntax:

    fid = hp_acquire(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']          - sweep width, Hz

    parameters['npoints']        - number of points in the FID

    parameters['rho0']           - initial state

    parameters['coil']           - detection state

    parameters['pulse_op']       - pulse operator

    parameters['pulse_angle']    - pulse angle, radians

    parameters['decouple']       - spins to decouple, e.g. ['15N', '13C']
                                   (sphten-liouv formalism only)

    parameters['echo_time']      - optional echo time for echo detection
                                   (echo_time - pulse - echo_time - fid)

    parameters['echo_oper']      - optional pulse operator for echo
                                   detection

    parameters['echo_angle']     - optional pulse angle for echo detection

    H - Hamiltonian matrix, received from context function

    R - relaxation superoperator, received from context function

    K - kinetics superoperator, received from context function

Outputs:

    fid - free induction decay as seen by the state specified
          in parameters['coil']

Translated from hp_acquire.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hp_acquire.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import decouple, step, evolution


def hp_acquire(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Hard pulse acquisition with optional echo detection.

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
        Free induction decay as seen by the detection state.
    """
    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Compose the Liouvillian
    L = H + 1j * R + 1j * K

    # Project pulse operator
    parameters['pulse_op'] = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), parameters['pulse_op'])

    # Apply the pulse
    rho = step(spin_system, parameters['pulse_op'], parameters['rho0'], parameters['pulse_angle'])

    # Run the echo stage if specified
    if 'echo_time' in parameters:
        # Run the first evolution time in the echo train
        rho = evolution(spin_system, L, None, rho, parameters['echo_time'], 1, 'final')

        # Project pulse operator
        parameters['echo_oper'] = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), parameters['echo_oper'])

        # Run the echo pulse
        rho = step(spin_system, parameters['echo_oper'], rho, parameters['echo_angle'])

        # Run the second evolution time in the echo train
        rho = evolution(spin_system, L, None, rho, parameters['echo_time'], 1, 'final')

    # Apply the decoupling
    L, rho = decouple(spin_system, L, rho, parameters['decouple'])

    # Run the evolution and watch the coil state
    fid = evolution(
        spin_system, L, parameters['coil'], rho, 1.0 / parameters['sweep'], parameters['npoints'] - 1, 'observable'
    )

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Input validation for hp_acquire."""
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
    if (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or np.size(parameters['sweep']) != 1
        or not np.isrealobj(parameters['sweep'])
        or np.asarray(parameters['sweep']) <= 0
    ):
        raise ValueError("parameters['sweep'] should be a positive real number.")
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
    if 'pulse_angle' not in parameters:
        raise ValueError("pulse angle must be specified in parameters['pulse_angle'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_angle']).dtype, np.number)
        or np.size(parameters['pulse_angle']) != 1
        or not np.isrealobj(parameters['pulse_angle'])
    ):
        raise ValueError("parameters['pulse_angle'] should be a real number.")
    if 'decouple' not in parameters:
        raise ValueError(
            "list of decoupled spins (or an empty list) should be supplied in parameters['decouple'] variable."
        )
    if not isinstance(parameters['decouple'], list):
        raise ValueError("parameters['decouple'] must be a list of strings.")
    if len(parameters['decouple']) > 0:
        if np.any(np.logical_not([isinstance(x, str) for x in parameters['decouple']])):
            raise ValueError("elements of parameters['decouple'] list must be strings.")
        if np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['decouple']])):
            raise ValueError("parameters['decouple'] contains isotopes that are not present in the system.")
        if spin_system['bas']['formalism'] not in ('sphten-liouv',):
            raise ValueError('analytical decoupling is only available for sphten-liouv formalism.')
    if 'echo_time' in parameters:
        if (
            not np.issubdtype(np.asarray(parameters['echo_time']).dtype, np.number)
            or not np.isrealobj(parameters['echo_time'])
            or not (np.size(parameters['echo_time']) == 1)
            or np.asarray(parameters['echo_time']) <= 0
        ):
            raise ValueError("parameters['echo_time'] must be a positive real scalar.")
        if 'echo_oper' not in parameters:
            raise ValueError("echo pulse operator must be specified in parameters['echo_oper'] variable.")
        if 'echo_angle' not in parameters:
            raise ValueError("echo pulse angle must be specified in parameters['echo_angle'] variable.")
        if (
            not np.issubdtype(np.asarray(parameters['echo_angle']).dtype, np.number)
            or not np.isrealobj(parameters['echo_angle'])
            or not (np.size(parameters['echo_angle']) == 1)
        ):
            raise ValueError("parameters['echo_angle'] must be a real scalar.")
    if 'echo_oper' in parameters or 'echo_angle' in parameters:
        if 'echo_time' not in parameters:
            raise ValueError("echo time must be specified in parameters['echo_time'] variable.")
