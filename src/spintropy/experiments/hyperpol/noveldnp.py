"""
Nuclear spin Orientation via Electron spin Locking (NOVEL) and pulsed
solid effect (SE). For futher information see:

    https://doi.org/10.1016/0022-2364(88)90190-4
    https://doi.org/10.1063/1.5000528

Syntax (call from powder context):

    contact_curve = noveldnp(spin_system, parameters, H, R, K)

Parameters:

    H - Hamiltonian matrix, received from context function
    R - relaxation superoperator, received from context function
    K - kinetics superoperator, received from context function

    parameters['irr_powers']  - microwave amplitude (aka electron
                                nutation frequency), Hz
    parameters['rho0']        - initial state
    parameters['coil']        - detection state
    parameters['timestep']    - time step of the contact curve, s
    parameters['nsteps']      - number of time steps in the contact curve
    parameters['flippulse']   - 0: Solid Effect (no flip pulse)
                                1: NOVEL (90-degree flip pulse)
    parameters['pulse_dur']   - duration of the 90-degree flip pulse, s
                                (required when flippulse=1)

Output:

    contact_curve - time dependence of the coil state

Translated from noveldnp.m

MATLAB implementation author(s):

    venkata-subbarao.redrouthu@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il
    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=noveldnp.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, operator, evolution


@add_citation('Henstra1988', 'NOVEL electron spin locking DNP')
@add_citation('Jain2017', 'Off-resonance NOVEL DNP')
def noveldnp(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """NOVEL/pulsed solid effect DNP experiment."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Build electron control operators
    Ep = operator(spin_system, 'L+', 'E')
    Ex = (Ep + Ep.conj().T) / 2
    Ey = (Ep - Ep.conj().T) / 2j

    # Compose the Liouvillian
    L = H + 1j * R + 1j * K

    # 90-degree flip pulse
    if parameters['flippulse']:
        # Add microwave irradiation along X during the 90-degree flip pulse
        # cosd(0) = 1, sind(0) = 0
        L_pulse = L + 2 * np.pi * parameters['irr_powers'] * Ex

        # Apply the 90-degree flip pulse
        rho = evolution(spin_system, L_pulse, None, parameters['rho0'], parameters['pulse_dur'], 1, 'final')

    else:
        # Do nothing
        rho = parameters['rho0']

    # Set the spin lock direction to -Y
    # cosd(270) = 0, sind(270) = -1
    L_slock = L + 2 * np.pi * parameters['irr_powers'] * (-Ey)

    # Compute the contact curve
    contact_curve = evolution(
        spin_system, L_slock, parameters['coil'], rho, parameters['timestep'], parameters['nsteps'], 'observable'
    )

    return contact_curve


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
    if 'irr_powers' not in parameters:
        raise ValueError("microwave amplitude must be specified in parameters['irr_powers'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['irr_powers']).dtype, np.number)
        or not np.isrealobj(parameters['irr_powers'])
        or not (np.size(parameters['irr_powers']) == 1)
        or np.asarray(parameters['irr_powers']) < 0
    ):
        raise ValueError("parameters['irr_powers'] should be a non-negative real scalar.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'timestep' not in parameters:
        raise ValueError("time step should be specified in parameters['timestep'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['timestep']).dtype, np.number)
        or not np.isrealobj(parameters['timestep'])
        or not (np.size(parameters['timestep']) == 1)
        or np.asarray(parameters['timestep']) <= 0
    ):
        raise ValueError("parameters['timestep'] should be a positive real scalar.")
    if 'nsteps' not in parameters:
        raise ValueError("number of steps should be specified in parameters['nsteps'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['nsteps']).dtype, np.number)
        or np.size(parameters['nsteps']) != 1
        or not np.isrealobj(parameters['nsteps'])
        or np.asarray(parameters['nsteps']) < 1
        or np.mod(parameters['nsteps'], 1) != 0
    ):
        raise ValueError("parameters['nsteps'] should be a positive integer.")
    if 'flippulse' not in parameters:
        raise ValueError("flip pulse switch should be specified in parameters['flippulse'] variable.")
    if np.asarray(parameters['flippulse']) != 1 and np.asarray(parameters['flippulse']) != 0:
        raise ValueError("parameters['flippulse'] can only be 0 or 1.")
    if parameters['flippulse'] and 'pulse_dur' not in parameters:
        raise ValueError("pulse duration should be specified in parameters['pulse_dur'] variable.")
    if 'pulse_dur' in parameters:
        if (
            not np.issubdtype(np.asarray(parameters['pulse_dur']).dtype, np.number)
            or not np.isrealobj(parameters['pulse_dur'])
            or not (np.size(parameters['pulse_dur']) == 1)
            or np.asarray(parameters['pulse_dur']) <= 0
        ):
            raise ValueError("parameters['pulse_dur'] should be a positive real scalar.")
