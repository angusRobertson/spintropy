"""
DANTE pulse sequence. Syntax:

    fid = dante(spin_system, parameters, H, R, K)

This function should normally be called using singlerot context
that would provide H, R, and K.

Parameters:

    parameters['pulse_dur'] - duration of each pulse, seconds

    parameters['pulse_amp'] - amplitude of each pulse, Hz

    parameters['pulse_num'] - number of pulses within rotor period

    parameters['n_periods'] - number of rotor periods that the
                              sequence is active for

    parameters['spins']     - working spin, specified as a
                              single-element list

    parameters['decouple']  - isotopes to decouple, specified
                              as a list

    parameters['rate']      - rotor frequency in Hz

    parameters['sweep']     - acquisition sweep width in Hz

    parameters['npoints']   - number of acquisition points

    parameters['spc_dim']   - Fokker-Planck spatial dimension

    parameters['rho0']      - initial condition, usually Lz

    parameters['coil']      - detection state, usually L+

Outputs:

    fid                     - free induction decay

Translated from dante.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    m.carravetta@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dante.m

"""

from __future__ import annotations


import numpy as np
import scipy.sparse as sps

from spintropy import operator, decouple, evolution


def dante(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> np.ndarray:
    """DANTE pulse sequence for MAS NMR."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Take the counts as integers, which whole-number floats pass the check as
    n_periods = int(parameters['n_periods'])
    pulse_num = int(parameters['pulse_num'])
    npoints = int(parameters['npoints'])

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    Lx = (Lp + Lp.conj().T) / 2
    Lx = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Lx)

    # Apply the decoupling
    L, rho0 = decouple(spin_system, L, parameters['rho0'], parameters['decouple'])

    # Timing parameters
    rotor_period = abs(1.0 / parameters['rate'])
    cycle_length = rotor_period / pulse_num

    # Bomb out if the schedule makes no sense
    if (cycle_length - parameters['pulse_dur']) < 0:
        raise ValueError('DANTE pulse schedule does not fit into the rotor period.')

    # Get the state vector going
    rho = rho0

    # Loop over rotor cycles
    for k in range(n_periods):
        # Loop over pulses within the rotor cycle
        for n in range(pulse_num):
            # Pulse
            rho = evolution(
                spin_system,
                L + 2 * np.pi * parameters['pulse_amp'] * Lx,
                None,
                rho,
                parameters['pulse_dur'],
                1,
                'final',
            )

            # Free evolution
            rho = evolution(spin_system, L, None, rho, cycle_length - parameters['pulse_dur'], 1, 'final')

    # Run the evolution and watch the coil state
    fid = evolution(spin_system, L, parameters['coil'], rho, 1.0 / parameters['sweep'], npoints - 1, 'observable')

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> None:
    """Input validation for dante."""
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
    if 'spins' not in parameters:
        raise ValueError("working spin must be specified in parameters['spins'] variable.")
    elif not isinstance(parameters['spins'], list) or len(parameters['spins']) != 1:
        raise ValueError("parameters['spins'] must be a single-element list.")
    elif not np.all([x in spin_system['comp']['isotopes'] for x in parameters['spins']]):
        raise ValueError("parameters['spins'] must contain isotopes present in the system.")
    if 'spc_dim' not in parameters:
        raise ValueError("Fokker-Planck dimension should be specified in parameters['spc_dim'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['spc_dim']).dtype, np.number)
        or not np.isrealobj(parameters['spc_dim'])
        or np.size(parameters['spc_dim']) != 1
        or np.asarray(parameters['spc_dim']) < 1
        or np.mod(parameters['spc_dim'], 1) != 0
    ):
        raise ValueError("parameters['spc_dim'] should be a positive integer.")
    if 'rate' not in parameters:
        raise ValueError("MAS rate should be specified in parameters['rate'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['rate']).dtype, np.number)
        or not np.isrealobj(parameters['rate'])
        or np.size(parameters['rate']) != 1
        or np.asarray(parameters['rate']) == 0
    ):
        raise ValueError("parameters['rate'] should be a non-zero real number.")
    if 'pulse_dur' not in parameters:
        raise ValueError("pulse duration must be supplied in parameters['pulse_dur'] field.")
    elif (
        not np.issubdtype(np.asarray(parameters['pulse_dur']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_dur'])
        or np.size(parameters['pulse_dur']) != 1
        or np.asarray(parameters['pulse_dur']) <= 0
    ):
        raise ValueError("parameters['pulse_dur'] should be a positive real number.")
    if 'pulse_amp' not in parameters:
        raise ValueError("pulse amplitude must be supplied in parameters['pulse_amp'] field.")
    elif (
        not np.issubdtype(np.asarray(parameters['pulse_amp']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_amp'])
        or np.size(parameters['pulse_amp']) != 1
    ):
        raise ValueError("parameters['pulse_amp'] should be a real number.")
    if 'pulse_num' not in parameters:
        raise ValueError("number of pulses must be supplied in parameters['pulse_num'] field.")
    elif (
        not np.issubdtype(np.asarray(parameters['pulse_num']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_num'])
        or np.size(parameters['pulse_num']) != 1
        or np.asarray(parameters['pulse_num']) < 1
        or np.mod(parameters['pulse_num'], 1) != 0
    ):
        raise ValueError("parameters['pulse_num'] should be a positive integer.")
    if 'n_periods' not in parameters:
        raise ValueError("number of rotor periods must be supplied in parameters['n_periods'] field.")
    elif (
        not np.issubdtype(np.asarray(parameters['n_periods']).dtype, np.number)
        or not np.isrealobj(parameters['n_periods'])
        or np.size(parameters['n_periods']) != 1
        or np.asarray(parameters['n_periods']) < 1
        or np.mod(parameters['n_periods'], 1) != 0
    ):
        raise ValueError("parameters['n_periods'] should be a positive integer.")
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


# Normality is a paved road: it is comfortable to walk,
# but no flowers grow on it.
#
# Vincent van Gogh
