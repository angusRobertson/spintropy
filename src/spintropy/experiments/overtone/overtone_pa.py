"""
Overtone soft pulse-acquire experiment. Syntax:

    spectrum = overtone_pa(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']           vector with two elements giving
                                  the spectrum frequency extents
                                  in Hz around the overtone frequency

    parameters['npoints']         number of points in the spectrum

    parameters['spins']           overtone-active nucleus, specified as a
                                  single-element list

    parameters['spc_dim']         Fokker-Planck spatial dimension

    parameters['rho0']            initial state

    parameters['coil']            detection state

    parameters['Lx']              X Zeeman operator on the
                                  quadrupolar nucleus

    parameters['rf_frq']          pulse frequency offset from
                                  the overtone frequency on the
                                  quadrupolar nucleus, Hz

    parameters['rf_pwr']          pulse power on the quadrupolar
                                  nucleus, rad/s

    parameters['rf_dur']          pulse duration, seconds

    parameters['method']          'average' uses the average Hamil-
                                  tonian theory, 'fplanck' uses
                                  Fokker-Planck formalism

    H     - Hamiltonian matrix, received from context function

    R     - relaxation superoperator, received from context function

    K     - kinetics superoperator, received from context function

Outputs:

    spectrum  - the spectrum of the system with the specified
                starting state detected on the specified coil
                state within the frequency interval requested

Note: relaxation must be present in the system dynamics, or the matrix
      inversion operation in the overtone_a call would fail. The rela-
      xation superoperator R must *not* be thermalised.

Translated from overtone_pa.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=overtone_pa.m

"""

from __future__ import annotations


import numpy as np
import scipy.sparse as sps

from spintropy import spin, average, propagator, shaped_pulse_af, overtone_a


def overtone_pa(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> np.ndarray:
    """Overtone soft pulse-acquire experiment."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Get the overtone frequency
    _, gamma, _ = spin(parameters['spins'][0])
    ovt_frq = -2 * gamma * spin_system['inter']['magnet'] / (2 * np.pi)

    # Project pulse operators
    Lx = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), parameters['Lx'])

    # Choose the method
    if parameters['method'] == 'average':
        # Get the pulse frequency
        omega = 2 * np.pi * ovt_frq - 2 * np.pi * parameters['rf_frq']

        # Get the pulse Hamiltonian
        pulseop = parameters['rf_pwr'] * Lx
        pulseop = average(spin_system, pulseop / 2, H + 1j * R + 1j * K, pulseop / 2, omega, 'matrix_log')

        # Apply the pulse
        P = propagator(spin_system, pulseop, parameters['rf_dur'])
        parameters['rho0'] = P @ parameters['rho0']

    elif parameters['method'] == 'fplanck':
        # Get the pulse frequency
        pulse_frq = ovt_frq - parameters['rf_frq']

        # Apply the pulse
        parameters['rho0'], _, _ = shaped_pulse_af(
            spin_system,
            H + 1j * R + 1j * K,
            Lx,
            0 * Lx,
            parameters['rho0'],
            pulse_frq,
            parameters['rf_pwr'],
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
    """Input validation for overtone_pa."""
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
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or np.size(parameters['sweep']) != 2
    ):
        raise ValueError("parameters['sweep'] vector must have two real elements.")
    if 'Lx' not in parameters:
        raise ValueError("quadrupolar nucleus X pulse operator must be supplied in parameters['Lx'] field.")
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
        or np.size(parameters['rf_pwr']) != 1
    ):
        raise ValueError("parameters['rf_pwr'] should be a real scalar.")
    if 'rf_dur' not in parameters:
        raise ValueError("parameters['rf_dur'] field is missing.")
    elif (
        not np.issubdtype(np.asarray(parameters['rf_dur']).dtype, np.number)
        or not np.isrealobj(parameters['rf_dur'])
        or np.size(parameters['rf_dur']) != 1
        or np.asarray(parameters['rf_dur']) <= 0
    ):
        raise ValueError("parameters['rf_dur'] should be a positive real scalar.")
    if 'method' not in parameters:
        raise ValueError("pulse simulation method must be specified in parameters['method'] variable.")
    elif parameters['method'] not in ('average', 'fplanck'):
        raise ValueError("parameters['method'] must be 'average' or 'fplanck'.")


# The Nirvana Fallacy is a name given to the informal fallacy of
# comparing actual things with unrealistic, idealized alternati-
# ves. [...] By creating a false dichotomy that presents one op-
# tion which is obviously advantageous - while at the same time
# being completely implausible - a person using the nirvana fal-
# lacy can attack any opposing idea because it is imperfect. Un-
# der this fallacy, the choice is not between real world soluti-
# ons; it is, rather, a choice between one realistic achievable
# possibility and another unrealistic solution that could in so-
# me way be "better".
#
# Wikipedia
