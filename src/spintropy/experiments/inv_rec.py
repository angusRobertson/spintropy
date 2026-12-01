"""
Inversion-recovery pulse sequence.

Syntax:

    fids = inv_rec(spin_system, parameters, H, R, K)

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

Translated from inv_rec.m

MATLAB implementation author(s):

    Zak El-Machachi
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=inv_rec.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import equilibrium, state, operator, step, evolution


def inv_rec(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Inversion-recovery pulse sequence.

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

    # Isotropic thermal equilibrium
    rho0 = equilibrium(spin_system)

    # Get the detection state
    coil = state(spin_system, 'L+', parameters['spins'][0])

    # Get the pulse operator
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    Ly = (Lp - Lp.conj().T) / 2j

    # Run a 180-degree pulse
    rho = step(spin_system, Ly, rho0, np.pi)

    # Run relaxation periods
    rho_stack = evolution(
        spin_system,
        L,
        None,
        rho,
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
    """Input validation for inv_rec."""
    # Validate H, R, K
    for name, mat in [('H', H), ('R', R), ('K', K)]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
        if mat.ndim != 2:
            raise ValueError('H, R and K arguments must be matrices.')

    # Validate H, R, K dimensions
    if not np.all(np.shape(H) == np.shape(R)) or not np.all(np.shape(R) == np.shape(K)):
        raise ValueError('H, R and K matrices must have the same dimension.')

    # Validate sweep
    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")
    sweep = parameters['sweep']
    if not (isinstance(sweep, (int, float)) and np.isreal(sweep) and sweep > 0):
        raise ValueError("parameters['sweep'] should be a positive real number.")

    # Validate npoints
    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    npoints = parameters['npoints']
    if not (isinstance(npoints, (int, np.integer)) and int(npoints) >= 1 and int(npoints) == npoints):
        raise ValueError("parameters['npoints'] should be a positive integer.")

    # Validate spins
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

    # Validate max_delay
    if 'max_delay' not in parameters:
        raise ValueError("longest relaxation delay must be specified in parameters['max_delay'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['max_delay']).dtype, np.number)
        or not np.isrealobj(parameters['max_delay'])
        or np.size(parameters['max_delay']) != 1
        or np.asarray(parameters['max_delay']) <= 0
    ):
        raise ValueError("parameters['max_delay'] should be a positive real number.")

    # Validate n_delays
    if 'n_delays' not in parameters:
        raise ValueError("number of relaxation delays must be specified in parameters['n_delays'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['n_delays']).dtype, np.number)
        or not np.isrealobj(parameters['n_delays'])
        or np.size(parameters['n_delays']) != 1
        or np.mod(parameters['n_delays'], 1) != 0
        or np.asarray(parameters['n_delays']) < 1
    ):
        raise ValueError("parameters['n_delays'] should be a positive integer.")

    # Validate equilibrium is not zero
    if spin_system['rlx']['equilibrium'] == 'zero':
        raise ValueError("inter['equilibrium'] cannot be 'zero' in this experiment.")
