"""
COLOC NMR pulse sequence from:

    https://doi.org/10.1016/0022-2364(84)90136-7

Implemented as shown in Fig 1b, without the dashed pulses during
the delta(2) period. Delta(1) defaults to half of the maximum F1
evolution time implied by the sweep width, delta(2) must be spe-
cified.

Syntax:

    fid = coloc(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']        [F1, F2] sweep widths, Hz

    parameters['npoints']      [F1, F2] numbers of points

    parameters['spins']        {F1, F2} nuclei (e.g. '13C', '1H')

    parameters['delta2']       COLOC delta2 (see the paper),
                               typically 40e-3 seconds

    parameters['delta1']       optional COLOC delta1 delay, seconds;
                               must be at least half of maximum t1

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid  - free induction decay for magnitude mode processing

Note: natural abundance simulations should make use of the isotope
      dilution functionality. See dilute function.

Translated from coloc.m

MATLAB implementation author(s):

    b.macaulay@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=coloc.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution, coherence, decouple, num2str, report


@add_citation('Kessler1984', 'COLOC long-range heteronuclear correlation')
def coloc(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """COLOC NMR pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Set default delta1 delay
    if 'delta1' not in parameters:
        parameters = dict(parameters)
        parameters['delta1'] = (parameters['npoints'][0] - 1) / (2 * parameters['sweep'][0])

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Sequence timing
    timestep = 1.0 / np.asarray(parameters['sweep'])
    t1_grid = np.arange(parameters['npoints'][0]) * timestep[0]

    # Initial state
    rho = state(spin_system, 'Lz', parameters['spins'][0], 'cheap')

    # Detection state
    coil = state(spin_system, 'L+', parameters['spins'][1], 'cheap')

    # Pulse operators
    Hx = operator(spin_system, 'Lx', parameters['spins'][0])
    Cx = operator(spin_system, 'Lx', parameters['spins'][1])
    Cy = operator(spin_system, 'Ly', parameters['spins'][1])

    # 90 degree pulse on H
    rho = step(spin_system, Hx, rho, np.pi / 2)

    # Report the delta(1)
    report(spin_system, 'COLOC delta(1), seconds: ' + num2str(parameters['delta1']))

    # Preallocate the evolution stack
    rho_stack = np.zeros((_nrows(rho), int(parameters['npoints'][0])), dtype=complex)

    # Loop over the embedded-echo evolution time
    for n in range(int(parameters['npoints'][0])):
        # First part of the echo block
        rho_current = evolution(spin_system, L, None, rho, t1_grid[n] / 2, 1, 'final')

        # Echo pulse pair
        rho_current = step(spin_system, Hx, rho_current, np.pi)
        rho_current = step(spin_system, Cx, rho_current, np.pi)

        # Second part of the echo block
        rho_current = evolution(spin_system, L, None, rho_current, parameters['delta1'] - t1_grid[n] / 2, 1, 'final')

        # Assign the stack element
        rho_stack[:, n] = _as_column(rho_current)

    # Proton coherence selection
    rho_stack = coherence(spin_system, rho_stack, [[parameters['spins'][0], -1]])

    # 90 degree pulses on H and C
    rho_stack = step(spin_system, Hx, rho_stack, np.pi / 2)
    rho_stack = step(spin_system, Cy, rho_stack, np.pi / 2)

    # Delta evolution
    rho_stack = evolution(spin_system, L, None, rho_stack, parameters['delta2'], 1, 'final')

    # Carbon coherence selection
    rho_stack = coherence(spin_system, rho_stack, [[parameters['spins'][1], +1]])

    # Proton decoupling
    L, rho_stack = decouple(spin_system, L, rho_stack, parameters['spins'][0:1])

    # Detection on C
    fid = evolution(spin_system, L, coil, rho_stack, timestep[1], parameters['npoints'][1] - 1, 'observable')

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
    elif len(parameters['sweep']) != 2:
        raise ValueError('parameters["sweep"] array should have exactly two elements.')
    else:
        sweep = np.asarray(parameters['sweep'])
        if (
            not np.issubdtype(sweep.dtype, np.number)
            or not np.isrealobj(sweep)
            or not np.all(np.isfinite(sweep))
            or np.any(sweep <= 0)
        ):
            raise ValueError('parameters["sweep"] must contain two positive real numbers.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 2:
        raise ValueError('parameters["spins"] cell array should have exactly two elements.')
    elif not isinstance(parameters['spins'], list) or not all(isinstance(s, str) for s in parameters['spins']):
        raise ValueError('parameters["spins"] must be a two-element cell array of character strings.')
    elif any(s not in spin_system['comp']['isotopes'] for s in parameters['spins']):
        raise ValueError('parameters["spins"] contains isotopes that are not present in the system.')
    if 'npoints' not in parameters:
        raise ValueError('number of points should be specified in parameters["npoints"] variable.')
    elif len(parameters['npoints']) != 2:
        raise ValueError('parameters["npoints"] array should have exactly two elements.')
    else:
        npoints = np.asarray(parameters['npoints'])
        if (
            not np.issubdtype(npoints.dtype, np.number)
            or not np.isrealobj(npoints)
            or np.any(npoints < 1)
            or np.any(np.mod(npoints, 1) != 0)
        ):
            raise ValueError('parameters["npoints"] must contain two positive integers.')
    if 'delta2' not in parameters:
        raise ValueError('Delta2 delay should be specified in parameters["delta2"] variable.')
    elif np.size(parameters['delta2']) != 1:
        raise ValueError('parameters["delta2"] array should have exactly one element.')
    elif not _is_finite_real_scalar(parameters['delta2']) or parameters['delta2'] <= 0:
        raise ValueError('parameters["delta2"] must be a positive real scalar.')
    if 'delta1' in parameters:
        max_t1 = (parameters['npoints'][0] - 1) / parameters['sweep'][0]
        if np.size(parameters['delta1']) != 1:
            raise ValueError('parameters["delta1"] array should have exactly one element.')
        elif not _is_finite_real_scalar(parameters['delta1']) or parameters['delta1'] < 0:
            raise ValueError('parameters["delta1"] must be a non-negative real scalar.')
        elif parameters['delta1'] < max_t1 / 2:
            raise ValueError('parameters["delta1"] must be at least half of the maximum F1 evolution time.')


def _is_finite_real_scalar(value) -> bool:
    """True for a one-element, finite, real numeric value."""

    # Refuse anything that is not a single real number
    arr = np.asarray(value)
    if not np.issubdtype(arr.dtype, np.number) or not np.isrealobj(arr) or arr.size != 1:
        return False

    # A NaN or an infinity is not an acceptable delay
    return bool(np.isfinite(arr).all())


def _nrows(rho) -> int:
    """Row count of a state vector that may be sparse, dense or flat."""

    # Both sparse matrices and 2-D arrays carry their row count first
    return int(rho.shape[0])


def _as_column(rho) -> np.ndarray:
    """Flatten a state vector into a 1-D complex array."""

    # Sparse columns have to be densified before they can be stacked
    if sps.issparse(rho):
        rho = rho.toarray()

    # Drop the trailing singleton dimension
    return np.asarray(rho).reshape(-1)
