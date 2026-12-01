"""
Stimulated echo diagnostics for the Mims ENDOR sequence.

Syntax:

    stim_echo = endor_mims_echo(spin_system, parameters, H, R, K)

Parameters:

    parameters['spins']      - working spins, normally ['E']; specify
                               multiplicity if electron spin is not 1/2,
                               for example ['7E'] for gadolinium

    parameters['electrons']  - a list of integers specifying which spins
                               in spin_system isotopes are electrons
                               (0-based indices)

    parameters['tau']        - the delay between the first two 90-degree
                               pulses of the Mims ENDOR sequence, seconds;
                               200e-9 is typical

    parameters['n_dur']      - duration of the nuclear pulse, which is
                               NOT ACTUALLY APPLIED within this pulse
                               sequence, seconds; 50e-6 is typical

    parameters['nsteps']     - number of time steps to make in the
                               detection period, which runs from 0 to
                               2 * parameters['tau']

    H  - Hamiltonian matrix, received from context function
    R  - relaxation superoperator, received from context function
    K  - kinetics superoperator, received from context function

Outputs:

    stim_echo - stimulated echo seen in the Mims ENDOR sequence
                in the absence of the nuclear RF pulse

Translated from endor_mims_echo.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=endor_mims_echo.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import evolution, operator, sim2liouv, state, step


def endor_mims_echo(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Stimulated echo diagnostics for Mims ENDOR."""

    # Move into adjoint representation if needed
    spin_system, parameters, H, R, K = sim2liouv(spin_system, parameters, H, R, K)

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Normalize electrons to a list of integers
    electrons = parameters['electrons']
    if isinstance(electrons, (int, np.integer)):
        electrons = [int(electrons)]

    # Ideal pulse operators on all electrons
    Ex = operator(spin_system, 'Lx', electrons)
    Ey = operator(spin_system, 'Ly', electrons)

    # Ideal initial and detection states
    rho0 = state(spin_system, 'Lz', electrons)
    coil = state(spin_system, 'L+', electrons)

    # Ideal pi/2 pulse on the electrons
    rho = step(spin_system, Ex, rho0, np.pi / 2)

    # Run stimulated echo delay
    rho = step(spin_system, L, rho, parameters['tau'])

    # Ideal pi/2 pulse on the electrons
    rho = step(spin_system, Ex, rho, np.pi / 2)

    # Delay corresponding to the missing nuclear pulse
    rho = evolution(spin_system, L, None, rho, parameters['n_dur'], 1, 'final')

    # Ideal pi/2 pulse on the electrons
    rho = step(spin_system, Ey, rho, -np.pi / 2)

    # Digitise the stimulated echo
    stim_echo = evolution(
        spin_system, L, coil, rho, 2 * parameters['tau'] / parameters['nsteps'], parameters['nsteps'], 'observable'
    )

    return stim_echo


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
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
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available in Liouville space.')
    if 'spins' not in parameters:
        raise ValueError("working spins must be specified in parameters['spins'] field.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 1
        or not isinstance(parameters['spins'][0], str)
    ):
        raise ValueError("parameters['spins'] must be a one-element list of character strings.")
    if 'n_dur' not in parameters:
        raise ValueError("nuclear pulse duration must be specified in parameters['n_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['n_dur']).dtype, np.number)
        or not np.isrealobj(parameters['n_dur'])
        or not (np.size(parameters['n_dur']) == 1)
        or np.asarray(parameters['n_dur']) <= 0
    ):
        raise ValueError("parameters['n_dur'] must be a positive real scalar.")
    if 'tau' not in parameters:
        raise ValueError("echo delay must be specified in parameters['tau'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['tau']).dtype, np.number)
        or not np.isrealobj(parameters['tau'])
        or not (np.size(parameters['tau']) == 1)
        or np.asarray(parameters['tau']) <= 0
    ):
        raise ValueError("parameters['tau'] must be a positive real scalar.")
    if 'electrons' not in parameters:
        raise ValueError("electrons must be enumerated in parameters['electrons'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['electrons']).dtype, np.number)
        or not np.isrealobj(parameters['electrons'])
        or not (np.ndim(parameters['electrons']) <= 1)
        or np.size(parameters['electrons']) < 1
        or np.any(np.mod(parameters['electrons'], 1) != 0)
    ):
        raise ValueError("parameters['electrons'] must be a row vector of positive integers.")
    if 'nsteps' not in parameters:
        raise ValueError("number of steps in the detection period must be specified in parameters['nsteps'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['nsteps']).dtype, np.number)
        or not np.isrealobj(parameters['nsteps'])
        or not (np.size(parameters['nsteps']) == 1)
        or np.mod(parameters['nsteps'], 1) != 0
        or np.asarray(parameters['nsteps']) < 1
    ):
        raise ValueError("parameters['nsteps'] must be a positive real integer.")
