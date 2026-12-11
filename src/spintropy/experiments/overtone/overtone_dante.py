"""
Overtone DANTE experiment with frequency-domain acquisition.
Syntax:

    spectrum = overtone_dante(spin_system, parameters, H, R, K)

Parameters:

    parameters['pulse_dur'] - duration of the pulse, seconds

    parameters['pulse_amp'] - amplitude of the pulse, rad/s

    parameters['pulse_num'] - number of pulses within the
                              rotor period

    parameters['n_periods'] - number of rotor periods that the
                              sequence is active for

    parameters['spins']     - overtone-active nucleus, specified
                              as a single-element list

    parameters['spc_dim']   - Fokker-Planck spatial dimension

    parameters['Lx']        - X Zeeman operator on the
                              quadrupolar nucleus

    parameters['rf_frq']    - pulse frequency offset from the
                              overtone frequency, Hz

    parameters['rate']      - rotor frequency in Hz

    parameters['sweep']     - acquisition sweep range, Hz

    parameters['npoints']   - number of acquisition points

    parameters['rho0']      - initial condition, usually Lz

    parameters['coil']      - detection state, usually L+

    H     - Hamiltonian matrix, received from context function

    R     - relaxation superoperator, received from context function

    K     - kinetics superoperator, received from context function

Outputs:

    spectrum             - overtone spectrum

Translated from overtone_dante.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    m.carravetta@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=Overtone_dante.m

"""

from __future__ import annotations


import numpy as np
import scipy.sparse as sps

from spintropy import spin, average, clean_up, multiprop, propagator, overtone_a


def overtone_dante(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> np.ndarray:
    """Overtone DANTE experiment with frequency-domain acquisition."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Get the overtone frequency
    _, gamma, _ = spin(parameters['spins'][0])
    ovt_frq = -2 * gamma * spin_system['inter']['magnet'] / (2 * np.pi)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Project pulse operators
    Lx = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), parameters['Lx'])

    # Timing parameters
    rotor_period = abs(1.0 / parameters['rate'])
    cycle_length = rotor_period / parameters['pulse_num']

    # Bomb out if the schedule makes no sense
    if (cycle_length - parameters['pulse_dur']) < 0:
        raise ValueError('DANTE pulse schedule does not fit into the rotor period.')

    # Get the pulse frequency
    omega = 2 * np.pi * ovt_frq - 2 * np.pi * parameters['rf_frq']

    # Get the pulse Hamiltonian
    pulseop = parameters['pulse_amp'] * Lx
    pulseop = average(spin_system, pulseop / 2, L, pulseop / 2, omega, 'matrix_log')

    # Precompute pulse propagator
    PP = propagator(spin_system, pulseop, parameters['pulse_dur'])

    # Precompute evolution propagator
    PE = propagator(spin_system, L, cycle_length - parameters['pulse_dur'])

    # Combine the propagators
    P = clean_up(spin_system, PE @ PP, spin_system['tols']['prop_chop'])

    # Apply the DANTE pulse train
    parameters['rho0'] = multiprop(
        spin_system, P, parameters['rho0'], parameters['n_periods'] * parameters['pulse_num']
    )

    # Call the acquisition
    spectrum = overtone_a(spin_system, parameters, H, R, K)

    return spectrum


def _grumble(
    parameters: dict, H: sps.spmatrix | np.ndarray, R: sps.spmatrix | np.ndarray, K: sps.spmatrix | np.ndarray
) -> None:
    """Input validation for overtone_dante."""

    for name, mat in [('H', H), ('R', R), ('K', K)]:
        if not (isinstance(mat, np.ndarray) or sps.issparse(mat)):
            raise ValueError('H, R and K arguments must be matrices.')

    if not (H.shape == R.shape == K.shape):
        raise ValueError('H, R and K matrices must have the same dimension.')

    if 'spins' not in parameters:
        raise ValueError("overtone-active nucleus must be specified in parameters['spins'].")
    elif not isinstance(parameters['spins'], list) or len(parameters['spins']) != 1:
        raise ValueError("parameters['spins'] should be a single-element cell array.")

    if 'spc_dim' not in parameters:
        raise ValueError("Fokker-Planck dimension should be specified in parameters['spc_dim'].")
    elif not _is_positive_integer(parameters['spc_dim']):
        raise ValueError("parameters['spc_dim'] should be a positive integer.")

    if 'Lx' not in parameters:
        raise ValueError("quadrupolar nucleus X pulse operator must be supplied in parameters['Lx'] field.")

    if 'rf_frq' not in parameters:
        raise ValueError("parameters['rf_frq'] field is missing.")
    elif not _is_real_scalar(parameters['rf_frq']):
        raise ValueError("parameters['rf_frq'] should be a real scalar.")

    if 'rate' not in parameters:
        raise ValueError("rotor frequency must be specified in parameters['rate'].")
    elif not _is_real_scalar(parameters['rate']) or parameters['rate'] == 0:
        raise ValueError("parameters['rate'] should be a non-zero real scalar.")

    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'].")
    npoints = parameters['npoints']
    if not isinstance(npoints, (int, np.integer)) or npoints < 1:
        raise ValueError("parameters['npoints'] should be a positive integer.")

    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'].")

    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'].")

    if 'sweep' not in parameters:
        raise ValueError("spectral range must be specified in parameters['sweep'].")
    sweep = parameters['sweep']
    if not hasattr(sweep, '__len__') or len(sweep) != 2 or not all(np.isreal(s) for s in sweep):
        raise ValueError("parameters['sweep'] vector must have two real elements.")

    if 'pulse_dur' not in parameters:
        raise ValueError("pulse duration must be supplied in parameters['pulse_dur'] field.")
    elif not _is_real_scalar(parameters['pulse_dur']) or parameters['pulse_dur'] <= 0:
        raise ValueError("parameters['pulse_dur'] should be a positive real scalar.")

    if 'pulse_amp' not in parameters:
        raise ValueError("pulse amplitude must be supplied in parameters['pulse_amp'] field.")
    elif not _is_real_scalar(parameters['pulse_amp']):
        raise ValueError("parameters['pulse_amp'] should be a real scalar.")

    if 'pulse_num' not in parameters:
        raise ValueError("number of pulses must be supplied in parameters['pulse_num'] field.")
    elif not _is_positive_integer(parameters['pulse_num']):
        raise ValueError("parameters['pulse_num'] should be a positive integer.")

    if 'n_periods' not in parameters:
        raise ValueError("number of rotor periods must be supplied in parameters['n_periods'] field.")
    elif not _is_positive_integer(parameters['n_periods']):
        raise ValueError("parameters['n_periods'] should be a positive integer.")


def _is_real_scalar(value) -> bool:
    """True for a one-element real numeric value."""

    # Refuse anything that is not a single real number
    arr = np.asarray(value)
    return bool(np.issubdtype(arr.dtype, np.number) and np.isrealobj(arr) and arr.size == 1)


def _is_positive_integer(value) -> bool:
    """True for a one-element real integer value of at least one."""

    # Reuse the scalar test, then require integrality and positivity
    if not _is_real_scalar(value):
        return False
    arr = np.asarray(value)
    return bool(arr >= 1) and bool(np.mod(arr, 1) == 0)


# Many respectable physicists said that they weren't going to stand
# for this - partly because it was a debasement of science, but most-
# ly because they didn't get invited to those sorts of parties.
#
# Douglas Adams, "The Hitchhiker's Guide to the Galaxy"
