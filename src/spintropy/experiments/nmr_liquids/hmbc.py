"""
Magnitude-mode HMBC pulse sequence from:

           https://doi.org/10.1021/ja00268a061
           https://doi.org/10.1016/0022-2364(88)90172-2

Syntax:

    fid = hmbc(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']          [F1, F2] sweep widths in each
                                 frequency direction, Hz

    parameters['npoints']        [F1, F2] numbers of points in
                                 each time direction

    parameters['spins']          [F1, F2] nuclei, e.g. ['15N', '1H']

    parameters['J']              primary scalar coupling, Hz

    parameters['delta_b']        delta_2 delay from the paper
                                 cited above; the authors recom-
                                 mend 60e-3 seconds

    H - Hamiltonian matrix, received from context function

    R - relaxation superoperator, received from context function

    K - kinetics superoperator, received from context function

Outputs:

    fid - free induction decay for magnitude mode processing

Note: natural abundance experiments should make use of the iso-
      tope dilution functionality. See dilute function.

Translated from hmbc.m

MATLAB implementation author(s):

    b.macaulay@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hmbc.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, coherence, evolution, isnumeric, operator, state, step


@add_citation('Bax1986', 'HMBC pulse sequence')
@add_citation('Bax1988', '1H-detected HMBC with improved resolution and sensitivity')
def hmbc(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Magnitude-mode HMBC pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # A row or a column of two elements is read by linear index, and a zero imaginary part is not held
    npoints = [int(count) for count in np.real(np.ravel(parameters['npoints']))]

    # Get evolution time step
    timestep = 1.0 / np.real(np.ravel(parameters['sweep']))

    # Fixed evolution times
    delta_a = abs(1 / (2 * parameters['J']))
    delta_b = parameters['delta_b']

    # Initial and detection states
    rho0 = state(spin_system, 'Lz', parameters['spins'][1], 'cheap')
    coil = state(spin_system, 'L+', parameters['spins'][1], 'cheap')

    # Operators
    Cp = operator(spin_system, 'L+', parameters['spins'][0])
    Hp = operator(spin_system, 'L+', parameters['spins'][1])
    Cx = (Cp + Cp.conj().T) / 2
    Hx = (Hp + Hp.conj().T) / 2

    # First proton pulse
    rho = step(spin_system, Hx, rho0, np.pi / 2)

    # First evolution period
    rho = evolution(spin_system, L, None, rho, delta_a, 1, 'final')

    # First carbon pulse
    rho = step(spin_system, Cx, rho, +np.pi / 2)

    # Second evolution period
    rho = evolution(spin_system, L, None, rho, delta_b, 1, 'final')

    # Second carbon pulse
    rho = step(spin_system, Cx, rho, +np.pi / 2) - step(spin_system, Cx, rho, -np.pi / 2)

    # Coherence selection
    rho = coherence(spin_system, rho, [[parameters['spins'][0], +1]])

    # F1 evolution period, first half
    rho_stack = evolution(spin_system, L, None, rho, timestep[0] / 2, npoints[0] - 1, 'trajectory')

    # Proton decoupling pulse
    rho_stack = step(spin_system, Hx, rho_stack, np.pi)

    # F1 evolution period, second half
    rho_stack = evolution(spin_system, L, None, rho_stack, timestep[0] / 2, npoints[0] - 1, 'refocus')

    # Third carbon pulse
    rho_stack = step(spin_system, Cx, rho_stack, np.pi / 2)

    # Detection
    fid = evolution(spin_system, L, coil, rho_stack, timestep[1], npoints[1] - 1, 'observable')

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available for sphten-liouv formalism.')
    for mat in [H, R, K]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
    if not (H.shape == R.shape == K.shape):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'sweep' not in parameters:
        raise ValueError('sweep width should be specified in parameters["sweep"] variable.')
    elif np.size(parameters['sweep']) != 2:
        raise ValueError('parameters["sweep"] array should have exactly two elements.')
    elif (
        not isnumeric(parameters['sweep'])
        or np.any(np.imag(np.asarray(parameters['sweep'])) != 0)
        or not np.all(np.isfinite(parameters['sweep']))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError('parameters["sweep"] must contain two positive real numbers.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 2:
        raise ValueError('parameters["spins"] cell array should have exactly two elements.')
    elif not isinstance(parameters['spins'], list) or not all(isinstance(x, str) for x in parameters['spins']):
        raise ValueError('parameters["spins"] must be a two-element cell array of character strings.')
    elif parameters['spins'][0] == parameters['spins'][1]:
        raise ValueError('parameters["spins"] must specify two different isotopes.')
    elif any(x not in spin_system['comp']['isotopes'] for x in parameters['spins']):
        raise ValueError('parameters["spins"] contains isotopes that are not present in the system.')
    if 'npoints' not in parameters:
        raise ValueError('number of points should be specified in parameters["npoints"] variable.')
    elif np.size(parameters['npoints']) != 2:
        raise ValueError('parameters["npoints"] array should have exactly two elements.')
    elif (
        not isnumeric(parameters['npoints'])
        or np.any(np.imag(np.asarray(parameters['npoints'])) != 0)
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(np.real(parameters['npoints']), 1) != 0)
    ):
        raise ValueError('parameters["npoints"] must contain two positive integers.')
    if 'J' not in parameters:
        raise ValueError('scalar coupling should be specified in parameters["J"] variable.')
    elif np.size(parameters['J']) != 1:
        raise ValueError('parameters["J"] array should have exactly one element.')
    elif (
        not isnumeric(parameters['J'])
        or np.any(np.imag(np.asarray(parameters['J'])) != 0)
        or not np.all(np.isfinite(parameters['J']))
        or np.any(np.asarray(parameters['J']) == 0)
    ):
        raise ValueError('parameters["J"] must be a non-zero real scalar.')
    if 'delta_b' not in parameters:
        raise ValueError('second delay should be specified in parameters["delta_b"] variable.')
    elif np.size(parameters['delta_b']) != 1:
        raise ValueError('parameters["delta_b"] array should have exactly one element.')
    elif (
        not isnumeric(parameters['delta_b'])
        or np.any(np.imag(np.asarray(parameters['delta_b'])) != 0)
        or not np.all(np.isfinite(parameters['delta_b']))
        or np.any(np.asarray(parameters['delta_b']) <= 0)
    ):
        raise ValueError('parameters["delta_b"] must be a positive real scalar.')
