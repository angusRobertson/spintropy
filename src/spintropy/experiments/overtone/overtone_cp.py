"""
Cross-polarization overtone experiment. Syntax:

    spectrum = overtone_cp(spin_system, parameters, H, R, K)

Parameters:

    parameters['spins']           overtone-active nucleus, specified
                                  as a single-element list

    parameters['spc_dim']         Fokker-Planck spatial dimension

    parameters['method']          pulse simulation method, either
                                  'average' or 'fplanck'

    parameters['sweep']           vector with two elements giving
                                  the spectrum frequency extents
                                  in Hz around the overtone frequency

    parameters['npoints']         number of points in the spectrum

    parameters['rho0']            initial state

    parameters['coil']            detection state

    parameters['Nx']              X Zeeman operator on the
                                  quadrupolar nucleus

    parameters['Hx']              X Zeeman operator on the
                                  spin-1/2 nucleus

    parameters['rf_frq']          spin-lock frequency offset from
                                  the overtone frequency on the
                                  quadrupolar nucleus, Hz

    parameters['rf_pwr']          a vector of spin-lock powers on
                                  the quadrupolar nucleus (first
                                  element) and the spin-1/2 nucleus
                                  (second element), rad/s

    parameters['rf_dur']          spin-lock pulse duration, seconds

    H     - Hamiltonian matrix, received from context function

    R     - relaxation superoperator, received from context function

    K     - kinetics superoperator, received from context function

Outputs:

    spectrum - the resulting spectrum

Notes: relaxation must be present in the system dynamics, or the
       matrix inversion in overtone_a function call would fail to
       converge. The relaxation matrix must *not* be thermalised.

Translated from overtone_cp.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=overtone_cp.m

"""

from __future__ import annotations


import numpy as np
import scipy.sparse as sps

from spintropy import spin, average, propagator, shaped_pulse_af, overtone_a


def overtone_cp(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> np.ndarray:
    """Cross-polarization overtone experiment."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Get the overtone frequency
    _, gamma, _ = spin(parameters['spins'][0])
    ovt_frq = -2 * gamma * spin_system['inter']['magnet'] / (2 * np.pi)

    # Project pulse operators
    Nx = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), parameters['Nx'])
    Hx = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), parameters['Hx'])

    # Choose the method
    if parameters['method'] == 'average':
        # Get the frequency
        omega = 2 * np.pi * ovt_frq - 2 * np.pi * parameters['rf_frq']

        # Get the pulse Hamiltonian
        pulseop = average(
            spin_system,
            parameters['rf_pwr'][0] * Nx / 2,
            H + parameters['rf_pwr'][1] * Hx,
            parameters['rf_pwr'][0] * Nx / 2,
            omega,
            'matrix_log',
        )

        # Apply the pulse
        P = propagator(spin_system, pulseop, parameters['rf_dur'])
        parameters['rho0'] = P @ parameters['rho0']

    elif parameters['method'] == 'fplanck':
        # Get the frequency
        omega = ovt_frq - parameters['rf_frq']

        # Apply the pulse
        parameters['rho0'], _, _ = shaped_pulse_af(
            spin_system,
            H + parameters['rf_pwr'][1] * Hx,
            Nx,
            0 * Nx,
            parameters['rho0'],
            omega,
            parameters['rf_pwr'][0],
            parameters['rf_dur'],
            -np.pi / 2,
            2,
            'expm',
        )

    # Call the acquisition
    spectrum = overtone_a(spin_system, parameters, H, R, K)

    return spectrum


def _grumble(
    parameters: dict, H: sps.spmatrix | np.ndarray, R: sps.spmatrix | np.ndarray, K: sps.spmatrix | np.ndarray
) -> None:
    """Input validation for overtone_cp."""
    if (
        not (isinstance(H, np.ndarray) or sps.issparse(H))
        or not (isinstance(R, np.ndarray) or sps.issparse(R))
        or not (isinstance(K, np.ndarray) or sps.issparse(K))
        or not (np.ndim(H) <= 2)
        or not (np.ndim(R) <= 2)
        or not (np.ndim(K) <= 2)
    ):
        raise ValueError('H, R and K arguments must be matrices.')
    if 'spins' not in parameters:
        raise ValueError("overtone-active nucleus must be specified in parameters['spins'] variable.")
    elif not isinstance(parameters['spins'], list) or len(parameters['spins']) != 1:
        raise ValueError("parameters['spins'] should be a single-element list.")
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
    if 'method' not in parameters:
        raise ValueError("pulse simulation method must be specified in parameters['method'] variable.")
    elif parameters['method'] not in ('average', 'fplanck'):
        raise ValueError("parameters['method'] must be 'average' or 'fplanck'.")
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
    if 'sweep' not in parameters:
        raise ValueError("spectral range must be specified in parameters['sweep'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or np.size(parameters['sweep']) != 2
    ):
        raise ValueError("parameters['sweep'] vector must have two real elements.")
    if 'Nx' not in parameters:
        raise ValueError("quadrupolar nucleus X pulse operator must be supplied in parameters['Nx'] field.")
    if 'Hx' not in parameters:
        raise ValueError("spin-1/2 nucleus X pulse operator must be supplied in parameters['Hx'] field.")
    if 'rf_frq' not in parameters:
        raise ValueError("parameters['rf_frq'] field is missing.")
    elif (
        not np.issubdtype(np.asarray(parameters['rf_frq']).dtype, np.number)
        or not np.isrealobj(parameters['rf_frq'])
        or np.size(parameters['rf_frq']) != 1
    ):
        raise ValueError("parameters['rf_frq'] should be a real scalar.")
    if 'rf_pwr' not in parameters:
        raise ValueError("parameters['rf_pwr'] field is missing.")
    elif (
        not np.issubdtype(np.asarray(parameters['rf_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['rf_pwr'])
        or np.size(parameters['rf_pwr']) != 2
    ):
        raise ValueError("parameters['rf_pwr'] should be a two-element real vector.")
    if 'rf_dur' not in parameters:
        raise ValueError("parameters['rf_dur'] field is missing.")
    elif (
        not np.issubdtype(np.asarray(parameters['rf_dur']).dtype, np.number)
        or not np.isrealobj(parameters['rf_dur'])
        or np.size(parameters['rf_dur']) != 1
        or np.asarray(parameters['rf_dur']) <= 0
    ):
        raise ValueError("parameters['rf_dur'] should be a positive real scalar.")


# Violence does not stem from a psychopathic lack of
# morality. Quite the reverse: it comes from the ex-
# ercise of perceived moral rights and obligations.
#
# Tage Rai
