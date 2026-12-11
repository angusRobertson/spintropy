"""
Overtone signal acquisition experiment in the frequency domain. Syntax:

    spectrum = overtone_a(spin_system, parameters, H, R, K)

Parameters:

    parameters['spins']           overtone-active nucleus, specified as a
                                  single-element list

    parameters['sweep']           vector with two elements giving
                                  the spectrum frequency extents
                                  in Hz around the overtone frequency

    parameters['npoints']         number of points in the spectrum

    parameters['rho0']            initial state

    parameters['coil']            detection state

    H     - Hamiltonian matrix, received from context function

    R     - relaxation superoperator, received from context function

    K     - kinetics superoperator, received from context function

Outputs:

    spectrum  - the spectrum of the system with the specified
                starting state detected on the specified coil
                state within the frequency interval requested

Note: relaxation must be present in the system dynamics, or the matrix
      inversion operation in the slowpass call would fail. The relaxa-
      tion superoperator R must *not* be thermalised.

Translated from overtone_a.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=overtone_a.m

"""

from __future__ import annotations


import numpy as np
import scipy.sparse as sps

from spintropy import spin, slowpass


def overtone_a(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> np.ndarray:
    """Overtone signal acquisition in the frequency domain."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Get the overtone frequency
    _, gamma, _ = spin(parameters['spins'][0])
    ovt_frq = -2 * gamma * spin_system['inter']['magnet'] / (2 * np.pi)

    # Convert sweep to absolute frequencies
    parameters['sweep'] = [ovt_frq - s for s in parameters['sweep']]

    # Call slowpass
    spectrum = slowpass(spin_system, parameters, H, R, K)

    return spectrum


def _grumble(
    parameters: dict, H: sps.spmatrix | np.ndarray, R: sps.spmatrix | np.ndarray, K: sps.spmatrix | np.ndarray
) -> None:
    """Input validation for overtone_a."""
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
        raise ValueError("parameters['sweep'] vector must have two real elements")


# You would never earn a lot of money if you
# think that money is earned.
#
# A Russian saying
