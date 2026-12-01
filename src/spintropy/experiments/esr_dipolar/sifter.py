"""
SIFTER pulse sequence. Syntax:

    fid = sifter(spin_system, parameters, H, R, K)

where H is the Hamiltonian matrix, R is the relaxation matrix
and K is the chemical kinetics matrix.

Parameters:

    parameters['npoints']      - number of points in time evolution

    parameters['timestep']     - simulation time step, seconds

    parameters['rho0']         - initial state

    parameters['coil']         - detection state

    parameters['pulse_opx']    - pulse operator in X phase

    parameters['pulse_opy']    - pulse operator in Y phase

Outputs:

    fid - a 2D free induction decay

Translated from sifter.m

MATLAB implementation author(s):

    alice.bowen@chem.ox.ac.uk
    asifequbal3@gmail.com

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sifter.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import step, evolution


def sifter(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """SIFTER pulse sequence."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    npoints = parameters['npoints']
    half_n = npoints // 2

    # First 90-degree pulse along X
    rho = step(spin_system, parameters['pulse_opx'], parameters['rho0'], np.pi / 2)

    # First part of the t1 period
    rho_stack = evolution(spin_system, L, None, rho, parameters['timestep'], half_n - 1, 'trajectory')

    # Second 180-degree pulse along +X
    rho_stack = step(spin_system, parameters['pulse_opx'], rho_stack, np.pi)

    # Second part of the t1 period
    rho_stack = evolution(spin_system, L, None, rho_stack, parameters['timestep'], half_n - 1, 'refocus')

    # Third 90-degree pulse along +Y
    rho_stack = step(spin_system, parameters['pulse_opy'], rho_stack, np.pi / 2)

    # First part of the t2 period (reversed column order)
    rho_stack = evolution(
        spin_system,
        L,
        None,
        rho_stack[:, ::-1],
        parameters['timestep'],
        half_n - 1,
        'refocus',
    )

    # Fourth 180-degree pulse along +X
    rho_stack = step(spin_system, parameters['pulse_opx'], rho_stack, np.pi)

    # Second part of the t2 period, 2D detection mode
    fid = evolution(spin_system, L, parameters['coil'], rho_stack, parameters['timestep'], half_n - 1, 'observable')

    return fid


def _grumble(
    parameters: dict, H: np.ndarray | sps.spmatrix, R: np.ndarray | sps.spmatrix, K: np.ndarray | sps.spmatrix
) -> None:
    """Consistency enforcement."""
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
    if 'npoints' not in parameters:
        raise ValueError("number of points in the first echo must be specified in parameters['npoints'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or not (np.size(parameters['npoints']) == 1)
        or not np.isfinite(parameters['npoints'])
        or np.asarray(parameters['npoints']) < 2
        or np.mod(parameters['npoints'], 1) != 0
        or np.mod(parameters['npoints'], 2) != 0
    ):
        raise ValueError("parameters['npoints'] must be a finite even real integer greater than or equal to 2.")
    if 'timestep' not in parameters:
        raise ValueError("time step must be specified in parameters['timestep'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['timestep']).dtype, np.number)
        or not np.isrealobj(parameters['timestep'])
        or not (np.size(parameters['timestep']) == 1)
        or np.asarray(parameters['timestep']) <= 0
    ):
        raise ValueError("parameters['timestep'] must be a positive real scalar.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'pulse_opx' not in parameters:
        raise ValueError("X pulse operator must be supplied in parameters['pulse_opx'] field.")
    if 'pulse_opy' not in parameters:
        raise ValueError("Y pulse operator must be supplied in parameters['pulse_opy'] field.")
