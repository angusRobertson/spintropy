"""
Simple forward evolution experiment for the microfluidics module;
trajectory is returned.

Syntax:

    traj = simple_flow(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the meshflow() context, which
would provide H, R, K, G, and F. Because gradients are not being
used, the G input is ignored.

Parameters:

    parameters['npoints']   - number of points in the trajectory

    parameters['rho0']      - initial state in Fokker-Planck space

    parameters['dt']        - trajectory time step

Outputs:

    traj - trajectory in the Fokker-Planck space

Notes: to convert Fokker-Planck space trajectory into R3 or
       Liouville space, use fpl2phan and fpl2rho functions.

Translated from simple_flow.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=simple_flow.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import evolution


def simple_flow(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Simple forward evolution for microfluidics."""

    # Check consistency
    _grumble(parameters, H, R, K, F)

    # Compose Liouvillian
    L = H + 1j * F + 1j * R + 1j * K

    # Run the evolution and watch the coil state
    traj = evolution(
        spin_system, L, None, parameters['rho0'], parameters['dt'], parameters['npoints'] - 1, 'trajectory'
    )

    return traj


def _grumble(
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    F: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'dt' not in parameters:
        raise ValueError("time step must be specified in parameters['dt'] variable.")
    if 'npoints' not in parameters:
        raise ValueError("number of points must be specified in parameters['npoints'] variable.")
    if (
        not (isinstance(H, np.ndarray) or sps.issparse(H))
        or not (isinstance(R, np.ndarray) or sps.issparse(R))
        or not (isinstance(K, np.ndarray) or sps.issparse(K))
        or not (isinstance(F, np.ndarray) or sps.issparse(F))
        or not (np.ndim(H) <= 2)
        or not (np.ndim(R) <= 2)
        or not (np.ndim(K) <= 2)
        or not (np.ndim(F) <= 2)
    ):
        raise ValueError('H, R, K, F arguments must be matrices.')
    if (
        not np.issubdtype(np.asarray(parameters['dt']).dtype, np.number)
        or not (np.size(parameters['dt']) == 1)
        or not np.isrealobj(parameters['dt'])
        or not np.isfinite(parameters['dt'])
        or np.asarray(parameters['dt']) <= 0
    ):
        raise ValueError("parameters['dt'] should be a positive finite real scalar.")
    if (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not (np.size(parameters['npoints']) == 1)
        or not np.isrealobj(parameters['npoints'])
        or np.asarray(parameters['npoints']) < 1
        or np.mod(parameters['npoints'], 1) != 0
    ):
        raise ValueError("parameters['npoints'] should be a positive integer.")
