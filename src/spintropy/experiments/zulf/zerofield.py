"""
Budker group style gamma-weighted pulse-acquire sequence in zero
field. Uses gamma-weighted initial state (corresponding to using
a pre-polarisation magnet at high temperature), gamma-weighted
pulse operators, and gamma-weighted detection state. Syntax:

    fid = zerofield(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']      - the width of the spectral window (Hz)

    parameters['npoints']    - number time steps in the simulation

    parameters['detection']  - 'uniaxial' to emulate common ZULF
                               hardware, 'quadrature' for proper
                               frequency sign discrimination

    parameters['flip_angle'] - pulse flip angle in radians for
                               protons; for other nuclei, this
                               will be scaled by the gamma ratio

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid - free induction decay

Translated from zerofield.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=zerofield.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import spin, state, operator, step, evolution


def zerofield(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Gamma-weighted pulse-acquire at zero field.

    Parameters
    ----------
    spin_system : dict
        Spin system specification dictionary.
    parameters : dict
        Experiment parameters (see module docstring).
    H : array_like
        Hamiltonian matrix.
    R : array_like
        Relaxation superoperator.
    K : array_like
        Kinetics superoperator.

    Returns
    -------
    fid : np.ndarray
        Free induction decay.
    """

    # Check consistency
    _grumble(parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Magnetogyric ratio weights relative to 1H
    gammas = np.asarray(spin_system['inter']['gammas'])
    _, gamma_1H, _ = spin('1H')
    weights = gammas / gamma_1H

    nspins = spin_system['comp']['nspins']

    # Get gamma-weighted initial state
    rho = 0
    for n in range(nspins):
        rho = rho + weights[n] * state(spin_system, ['Lz'], [n])

    # Get gamma-weighted detection state
    coil = 0
    for n in range(nspins):
        coil = coil + weights[n] * state(spin_system, ['L+'], [n])

    # Get gamma-weighted pulse operator
    Sy = sps.csr_matrix(L.shape, dtype=complex)
    for n in range(nspins):
        Sy = Sy + weights[n] * operator(spin_system, ['Ly'], [n])

    # Apply the pulse
    rho = step(spin_system, Sy, rho, parameters['flip_angle'])

    # Compute the digitisation parameters
    timestep = 1.0 / parameters['sweep']

    # Run the simulation
    fid = evolution(spin_system, L, coil, rho, timestep, parameters['npoints'] - 1, 'observable')

    # Emulate detection hardware
    if parameters['detection'] == 'uniaxial':
        fid = np.real(fid)
    elif parameters['detection'] == 'quadrature':
        # Do nothing
        pass

    return fid


def _grumble(
    parameters: dict, H: np.ndarray | sps.spmatrix, R: np.ndarray | sps.spmatrix, K: np.ndarray | sps.spmatrix
) -> None:
    """Consistency enforcement for zerofield."""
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
    if 'detection' not in parameters:
        raise ValueError("detection mode must be specified in parameters['detection']")
    if parameters['detection'] not in ('uniaxial', 'quadrature'):
        raise ValueError("parameters['detection'] must be 'uniaxial' or 'quadrature'")
    if 'flip_angle' not in parameters:
        raise ValueError("proton flip angle must be specified in parameters['flip_angle']")
    elif (
        not np.issubdtype(np.asarray(parameters['flip_angle']).dtype, np.number)
        or not np.isrealobj(parameters['flip_angle'])
        or np.size(parameters['flip_angle']) != 1
    ):
        raise ValueError("parameters['flip_angle'] should be a real scalar.")
