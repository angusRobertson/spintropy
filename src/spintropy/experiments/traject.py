"""
Simple forward time evolution trajectory.

Syntax:

    traj = traject(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']     - sweep width, Hz

    parameters['npoints']   - number of points in the trajectory

    parameters['rho0']      - initial state

    parameters['decouple']  - spins to decouple, e.g. ['15N', '13C']

    H - Hamiltonian matrix, received from context function

    R - relaxation superoperator, received from context function

    K - kinetics superoperator, received from context function

Outputs:

    traj - system trajectory, a bookshelf stack of state vectors

Translated from traject.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=traject.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import decouple, evolution


def traject(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Simple forward time evolution trajectory.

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
    traj : ndarray
        System trajectory, a bookshelf stack of state vectors.
    """
    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Apply the decoupling
    L, parameters['rho0'] = decouple(spin_system, L, parameters['rho0'], parameters['decouple'])

    # Run the evolution
    traj = evolution(
        spin_system, L, None, parameters['rho0'], 1.0 / parameters['sweep'], parameters['npoints'] - 1, 'trajectory'
    )

    return traj


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Input validation for traject."""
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
