"""
Saturation-recovery pulse sequence with analytical saturation (just
the unit state as the initial condition).

Syntax:

    fids = sat_rec(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']       - spectrum sweep width, Hz

    parameters['npoints']     - number of points in the FID

    parameters['spins']       - nuclei on which the sequence runs,
                                specified as ['1H'], ['13C'], etc.

    parameters['max_delay']   - longest relaxation delay

    parameters['n_delays']    - number of relaxation delays to run

    H - Hamiltonian matrix, received from context function

    R - relaxation superoperator, received from context function

    K - kinetics superoperator, received from context function

Outputs:

    fids - free induction decays for each delay starting from zero,
           a matrix with individual FIDs in columns

Note: the relaxation superoperator must be thermalised.

Translated from sat_rec.m

MATLAB implementation author(s):

    Zak El-Machachi
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sat_rec.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import unit_state, state, operator, step, evolution


def sat_rec(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Saturation-recovery pulse sequence.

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
    fids : ndarray
        Free induction decays for each delay, matrix with
        individual FIDs in columns.
    """
    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Get the initial condition
    rho0 = unit_state(spin_system)

    # Get the detection state
    coil = state(spin_system, 'L+', parameters['spins'][0])

    # Get the pulse operator
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    Ly = (Lp - Lp.conj().T) / 2j

    # Run relaxation periods
    rho_stack = evolution(
        spin_system,
        L,
        None,
        rho0,
        parameters['max_delay'] / parameters['n_delays'],
        parameters['n_delays'],
        'trajectory',
    )

    # Run a 90-degree pulse
    rho_stack = step(spin_system, Ly, rho_stack, np.pi / 2)

    # Run the detection period
    fids = evolution(
        spin_system, L, coil, rho_stack, 1.0 / parameters['sweep'], parameters['npoints'] - 1, 'observable'
    )

    return fids


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Input validation for sat_rec."""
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
    if 'spins' not in parameters:
        raise ValueError("working spins must be specified in parameters['spins'] variable.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 1
        or not isinstance(parameters['spins'][0], str)
    ):
        raise ValueError("parameters['spins'] must be a one-element list of character strings.")
    if parameters['spins'][0] not in spin_system['comp']['isotopes']:
        raise ValueError("parameters['spins'] contains an isotope that is not present in the system.")
    if 'max_delay' not in parameters:
        raise ValueError("longest relaxation delay must be specified in parameters['max_delay'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['max_delay']).dtype, np.number)
        or not np.isrealobj(parameters['max_delay'])
        or not (np.size(parameters['max_delay']) == 1)
        or np.asarray(parameters['max_delay']) <= 0
    ):
        raise ValueError("parameters['max_delay'] should be a positive real number.")
    if 'n_delays' not in parameters:
        raise ValueError("number of relaxation delays must be specified in parameters['n_delays'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['n_delays']).dtype, np.number)
        or not np.isrealobj(parameters['n_delays'])
        or not (np.size(parameters['n_delays']) == 1)
        or np.mod(parameters['n_delays'], 1) != 0
        or np.asarray(parameters['n_delays']) < 1
    ):
        raise ValueError("parameters['n_delays'] should be a positive integer.")
    if spin_system['rlx']['equilibrium'] == 'zero':
        raise ValueError("inter['equilibrium'] cannot be 'zero' in this experiment.")
