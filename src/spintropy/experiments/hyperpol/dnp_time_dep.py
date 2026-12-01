"""
Time-domain spin dynamics under microwave irradiation.

Syntax:

    answer = dnp_time_dep(spin_system, parameters, H, R, K)

Parameters:

    parameters['mw_pwr']    - microwave power, rad/s
    parameters['mw_off']    - microwave frequency offset from free
                              electron, rad/s
    parameters['rho0']      - thermal equilibrium state
    parameters['coil']      - coil state vector or a horizontal stack thereof
    parameters['mw_oper']   - microwave irradiation operator
    parameters['ez_oper']   - Lz operator on the electrons
    parameters['dt']        - time step, seconds
    parameters['nsteps']    - number of time steps

    H - Hamiltonian matrix, received from context function
    R - relaxation superoperator, received from context function
    K - kinetics superoperator, received from context function

Outputs:

    answer - a matrix of projections of the trajectory on each
             of the coils provided at each time step

Note: the relaxation superoperator must be thermalised for this
      type of calculation.

Translated from dnp_time_dep.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dnp_time_dep.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import evolution, sim2liouv


def dnp_time_dep(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Time-domain spin dynamics under microwave irradiation."""

    # Move into adjoint representation if needed
    spin_system, parameters, H, R, K = sim2liouv(spin_system, parameters, H, R, K)

    # Check consistency
    _grumble(spin_system, parameters)

    # Add microwave terms to the Hamiltonian
    H = H + parameters['mw_pwr'] * parameters['mw_oper']

    # Add microwave offset to the Hamiltonian
    H = H - parameters['mw_off'] * parameters['ez_oper']

    # Run the time evolution
    answer = evolution(
        spin_system,
        H + 1j * R + 1j * K,
        parameters['coil'],
        parameters['rho0'],
        parameters['dt'],
        parameters['nsteps'],
        'multichannel',
    )

    return answer


def _grumble(spin_system: dict, parameters: dict) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available for sphten-liouv and zeeman-liouv formalisms.')
    if 'mw_pwr' not in parameters:
        raise ValueError("microwave power should be specified in parameters['mw_pwr'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['mw_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['mw_pwr'])
        or np.size(parameters['mw_pwr']) != 1
    ):
        raise ValueError("parameters['mw_pwr'] should be a real scalar.")
    if 'mw_off' not in parameters:
        raise ValueError("microwave offset should be specified in parameters['mw_off'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['mw_off']).dtype, np.number)
        or not np.isrealobj(parameters['mw_off'])
        or np.size(parameters['mw_off']) != 1
    ):
        raise ValueError("parameters['mw_off'] should be a real scalar.")
    if 'rho0' not in parameters:
        raise ValueError("thermal equilibrium state should be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("coil state should be specified in parameters['coil'] variable.")
    if 'mw_oper' not in parameters:
        raise ValueError("microwave irradiation operator should be specified in parameters['mw_oper'] variable.")
    if 'ez_oper' not in parameters:
        raise ValueError("electron Lz operator should be specified in parameters['ez_oper'] variable.")
    if 'nsteps' not in parameters:
        raise ValueError("number of time steps should be specified in parameters['nsteps'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['nsteps']).dtype, np.number)
        or not np.isrealobj(parameters['nsteps'])
        or np.size(parameters['nsteps']) != 1
        or np.mod(parameters['nsteps'], 1) != 0
        or np.asarray(parameters['nsteps']) < 1
    ):
        raise ValueError("parameters['nsteps'] should be a positive real integer.")
    if 'dt' not in parameters:
        raise ValueError("time step length should be specified in parameters['dt'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['dt']).dtype, np.number)
        or not np.isrealobj(parameters['dt'])
        or np.size(parameters['dt']) != 1
        or np.asarray(parameters['dt']) <= 0
    ):
        raise ValueError("parameters['dt'] should be a positive real scalar.")
