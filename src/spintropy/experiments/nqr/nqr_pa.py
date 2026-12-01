"""
Nuclear quadrupole resonance soft pulse-acquire experiment. Idealised
acquisition with infinite bandwidth is done. Syntax:

    spectrum = nqr_pa(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']           list with two elements giving
                                  the spectrum window extents, Hz

    parameters['npoints']         number of points in the spectrum

    parameters['rho0']            initial state

    parameters['coil']            detection state

    parameters['Lx']              Lx and Ly operators that go into
    parameters['Ly']              the RF Hamiltonian

    parameters['rf_frq']          RF irradiation frequency, Hz

    parameters['rf_pwr']          the multiplier (rad/s) in front
                                  of [Lx*cos(wt)+Ly*sin(wt)] in the
                                  RF Hamiltonian

    parameters['rf_dur']          pulse duration, seconds

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    spectrum  - the spectrum of the system with the specified
                starting state detected on the specified coil
                state within the frequency interval requested

Note: relaxation must be present in the system dynamics, or the
      matrix inversion operation would fail to converge. The re-
      laxation matrix R should *not* be thermalised.

Translated from nqr_pa.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    lewis.robertson@csiro.au

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=nqr_pa.m

"""

from __future__ import annotations


import numpy as np
import scipy.sparse as sps

from spintropy import hilb2liouv, shaped_pulse_af, sim2liouv, slowpass


def nqr_pa(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> np.ndarray:
    """Nuclear quadrupole resonance soft pulse-acquire experiment."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Move into Liouville space if starting in zeeman-hilb
    was_hilbert = spin_system['bas']['formalism'] == 'zeeman-hilb'
    spin_system, parameters, H, R, K = sim2liouv(spin_system, parameters, H, R, K)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Fold the RF operators into commutation superoperators too
    if was_hilbert:
        parameters['Lx'] = hilb2liouv(parameters['Lx'], 'comm')
        parameters['Ly'] = hilb2liouv(parameters['Ly'], 'comm')

    # Project pulse operators
    Lx = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), parameters['Lx'])
    Ly = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), parameters['Ly'])

    # Apply the soft off-resonance pulse
    parameters['rho0'], _, _ = shaped_pulse_af(
        spin_system,
        H + 1j * R + 1j * K,
        Lx,
        Ly,
        parameters['rho0'],
        parameters['rf_frq'],
        parameters['rf_pwr'],
        parameters['rf_dur'],
        0,
        2,
        'expm',
    )

    # Call frequency domain acquisition
    spectrum = slowpass(spin_system, parameters, H, R, K)

    return spectrum


def _grumble(
    parameters: dict, H: sps.spmatrix | np.ndarray, R: sps.spmatrix | np.ndarray, K: sps.spmatrix | np.ndarray
) -> None:
    """Input validation for nqr_pa."""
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
        raise ValueError("sweep window must be specified in parameters['sweep'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not (np.ndim(parameters['sweep']) <= 1)
        or np.size(parameters['sweep']) != 2
        or np.ravel(parameters['sweep'])[0] >= np.ravel(parameters['sweep'])[1]
    ):
        raise ValueError("parameters['sweep'] must be a row vector with two elements in ascending order.")
    if 'npoints' not in parameters:
        raise ValueError("point count must be specified in parameters['npoints'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or np.size(parameters['npoints']) != 1
        or not np.isrealobj(parameters['npoints'])
        or np.asarray(parameters['npoints']) < 1
        or np.mod(parameters['npoints'], 1) != 0
    ):
        raise ValueError("parameters['npoints'] must be a positive integer.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'Lx' not in parameters:
        raise ValueError("RF Hamiltonian operator Lx must be specified in parameters['Lx'] variable.")
    if not (isinstance(parameters['Lx'], np.ndarray) or sps.issparse(parameters['Lx'])) or not (
        np.ndim(parameters['Lx']) <= 2
    ):
        raise ValueError("parameters['Lx'] must be a numeric matrix.")
    if 'Ly' not in parameters:
        raise ValueError("RF Hamiltonian operator Ly must be specified in parameters['Ly'] variable.")
    if not (isinstance(parameters['Ly'], np.ndarray) or sps.issparse(parameters['Ly'])) or not (
        np.ndim(parameters['Ly']) <= 2
    ):
        raise ValueError("parameters['Ly'] must be a numeric matrix.")
    if not np.shape(parameters['Lx']) == np.shape(parameters['Ly']):
        raise ValueError("parameters['Lx'] and parameters['Ly'] must have the same dimension.")
    if 'rf_frq' not in parameters:
        raise ValueError("RF irradiation frequency must be specified in parameters['rf_frq'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['rf_frq']).dtype, np.number)
        or not np.isrealobj(parameters['rf_frq'])
        or not (np.size(parameters['rf_frq']) == 1)
    ):
        raise ValueError("parameters['rf_frq'] must be a real scalar.")
    if 'rf_pwr' not in parameters:
        raise ValueError("RF irradiation power must be specified in parameters['rf_pwr'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['rf_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['rf_pwr'])
        or not (np.size(parameters['rf_pwr']) == 1)
    ):
        raise ValueError("parameters['rf_pwr'] must be a real scalar.")
    if 'rf_dur' not in parameters:
        raise ValueError("RF pulse duration must be specified in parameters['rf_dur'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['rf_dur']).dtype, np.number)
        or not np.isrealobj(parameters['rf_dur'])
        or not (np.size(parameters['rf_dur']) == 1)
        or np.asarray(parameters['rf_dur']) < 0
    ):
        raise ValueError("parameters['rf_dur'] must be a non-negative real scalar.")


# Except where the backbone is an actual backbone. Ever been
# to Malacath's realm...? Nasty stuff. But, back to the busi-
# ness at hand.
#
# Sheogorath
