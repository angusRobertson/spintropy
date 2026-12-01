"""
Cross-polarisation experiment in the rotating frame, followed by
time-domain FID acquisition. The CP stage is preceded by wiping
of the low-gamma spins and followed by FID acquisition with deco-
upling of the high-gamma spins.

Syntax:

    fid = cp_acquire_soft(spin_system, parameters, H, R, K)

Parameters:

    parameters['spins']      - working spins, a list of strings with
                               high-gamma spin first, and low-gamma
                               spin last, for example ['1H', '13C']

    parameters['hi_pwr']     - nutation frequency of the excitation
                               pulse on the high-gamma channel, Hz

    parameters['cp_pwr']     - nutation frequencies on the two channels
                               during the CP contact time, a two-element
                               list or array, Hz

    parameters['cp_dur']     - duration of the contact time, s

    parameters['rho0']       - initial state, the state of the low-gamma
                               spins will be wiped

    parameters['coil']       - detection state

    H - Hamiltonian matrix, received from context function

    R - relaxation superoperator, received from context function

    K - kinetics superoperator, received from context function

Output:

    fid - signal detected on the coil state during system evolution

Translated from cp_acquire_soft.m

MATLAB implementation author(s):

    marina.carravetta@soton.ac.uk
    p.t.williamson@soton.ac.uk
    guinevere.mathies@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cp_acquire_soft.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import decouple, evolution, isnumeric, operator, step


def cp_acquire_soft(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Cross-polarisation experiment with soft pulse and FID acquisition.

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
        Free induction decay detected on the coil state.
    """
    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Wipe the state of the low-gamma spin (second in the list)
    _, rho = decouple(spin_system, None, parameters['rho0'], [parameters['spins'][1]])

    # Build and project 1H and 13C control operators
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
    rho = evolution(
        spin_system,
        L - 2 * np.pi * parameters['cp_pwr'][0] * Hy + 2 * np.pi * parameters['cp_pwr'][1] * Cx,
        None,
        rho,
        parameters['cp_dur'],
        1,
        'final',
    )

    # Wipe the state of the high-gamma spin and apply decoupling
    L, rho = decouple(spin_system, L, rho, [parameters['spins'][0]])

    # Reduce the sweep width and the point count to scalars, as either may arrive as a size-one array
    sweep = np.asarray(parameters['sweep']).item()
    npoints = int(np.asarray(parameters['npoints']).item())

    # Run the acquisition
    fid = evolution(spin_system, L, parameters['coil'], rho, 1.0 / sweep, npoints - 1, 'observable')

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Input validation for cp_acquire_soft."""
    # Validate H, R, K
    for name, mat in [('H', H), ('R', R), ('K', K)]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
        if mat.ndim != 2:
            raise ValueError('H, R and K arguments must be matrices.')

    # Validate H, R, K dimensions
    if not np.all(np.shape(H) == np.shape(R)) or not np.all(np.shape(R) == np.shape(K)):
        raise ValueError('H, R and K matrices must have the same dimension.')

    # Validate spins
    if 'spins' not in parameters:
        raise ValueError("working spins must be specified in parameters['spins'] variable.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 2
        or np.any(np.logical_not([isinstance(x, str) for x in parameters['spins']]))
    ):
        raise ValueError("parameters['spins'] must be a two-element list of character strings.")

    # Validate hi_pwr
    if 'hi_pwr' not in parameters:
        raise ValueError("high RF amplitude must be specified in parameters['hi_pwr'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['hi_pwr']).dtype, np.number)
        or not (np.size(parameters['hi_pwr']) == 1)
        or not np.isrealobj(parameters['hi_pwr'])
        or np.asarray(parameters['hi_pwr']) <= 0
    ):
        raise ValueError("parameters['hi_pwr'] must be a positive real scalar.")

    # Validate cp_pwr
    if 'cp_pwr' not in parameters:
        raise ValueError("CP RF amplitudes must be specified in parameters['cp_pwr'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['cp_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['cp_pwr'])
        or np.size(parameters['cp_pwr']) != 2
    ):
        raise ValueError("parameters['cp_pwr'] must be a two-element vector of real numbers.")

    # Validate cp_dur
    if 'cp_dur' not in parameters:
        raise ValueError("CP duration must be specified in parameters['cp_dur'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['cp_dur']).dtype, np.number)
        or not (np.size(parameters['cp_dur']) == 1)
        or not np.isrealobj(parameters['cp_dur'])
        or np.asarray(parameters['cp_dur']) <= 0
    ):
        raise ValueError("parameters['cp_dur'] must be a positive real scalar.")

    # Validate that every working spin is present in the system
    if any(s not in spin_system['comp']['isotopes'] for s in parameters['spins']):
        raise ValueError("parameters['spins'] contains isotopes that are not present in the system.")

    # Validate rho0
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")

    # Validate coil
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")

    # Validate sweep
    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")
    sweep = parameters['sweep']
    if not (isnumeric(sweep) and np.size(sweep) == 1 and np.isrealobj(sweep) and np.asarray(sweep).ravel()[0] > 0):
        raise ValueError("parameters['sweep'] should be a positive real number.")

    # Validate npoints
    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    npoints = parameters['npoints']
    if not (
        isnumeric(npoints)
        and np.size(npoints) == 1
        and np.isrealobj(npoints)
        and np.asarray(npoints).ravel()[0] >= 1
        and np.asarray(npoints).ravel()[0] % 1 == 0
    ):
        raise ValueError("parameters['npoints'] should be a positive integer.")
