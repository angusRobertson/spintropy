"""
Constant-time COSY pulse sequence with analytical coherence selec-
tion, as described in:

    https://doi.org/10.1006/jmra.1994.1095
    https://doi.org/10.1080/00387010009350054
    https://doi.org/10.1002/chem.201406283

The F1 trace is flipped at the end to preserve the conventional
indirect-dimension sign for the reversed-delay implementation.

Syntax:

    fid = ct_cosy(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']        a two-element list giving the
                               sweep widths in F1 and F2

    parameters['npoints']      a two-element list giving the
                               number of points in F1 and F2

    parameters['spins']        nuclei on which the sequence runs,
                               specified as ['1H'], ['13C'], etc.

    parameters['angle']        final pulse angle in radians, defaults
                               to pi/2

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid  - two-dimensional free induction decay

Translated from ct_cosy.m

MATLAB implementation author(s):

    mrw1g16@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ct_cosy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, coherence, evolution, isnumeric, operator, parfor, state, step


def _ct_cosy_algorithm(n, spin_system, L, rho, Hx, CT, t1_grid):
    """One t1 point of the constant-time period."""

    # Run the first delay
    rho_current = evolution(spin_system, L, None, rho, CT / 2 - t1_grid[n] / 2, 1, 'final')

    # Run the pi pulse
    rho_current = step(spin_system, Hx, rho_current, np.pi)

    # Run the second delay
    return evolution(spin_system, L, None, rho_current, CT / 2 + t1_grid[n] / 2, 1, 'final')


@add_citation('Girvin1994', 'Constant-time COSY')
@add_citation('Berger2000', 'Constant time gradient-selected COSY')
@add_citation('Aguilar2015', 'Constant-time COSY spectral decluttering')
def ct_cosy(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Constant-time COSY pulse sequence."""

    # Localise the parameters dict before writing into it
    parameters = dict(parameters)

    # Set default final pulse angle
    if 'angle' not in parameters:
        parameters['angle'] = np.pi / 2

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Initial condition
    if 'rho0' not in parameters:
        rho0 = state(spin_system, 'Lz', parameters['spins'][0], 'cheap')
    else:
        rho0 = parameters['rho0']

    # Detection state
    if 'coil' not in parameters:
        coil = state(spin_system, 'L+', parameters['spins'][0], 'cheap')
    else:
        coil = parameters['coil']

    # A row or a column of two elements is read by linear index, and a zero imaginary part is not held
    sweep = np.real(np.ravel(parameters['sweep']))
    npoints = [int(count) for count in np.real(np.ravel(parameters['npoints']))]

    # Get the time grid for the CT period
    t1_grid = np.arange(npoints[0]) / sweep[0]
    CT = float(t1_grid[-1])

    # Get the pulse operator
    Hx = operator(spin_system, 'Lx', parameters['spins'][0])

    # Apply the first 90 degree pulse
    rho = step(spin_system, Hx, rho0, np.pi / 2)

    # Select "+1" coherence
    rho = coherence(spin_system, rho, [[parameters['spins'][0], +1]])

    # Preallocate rho stack
    dim = rho.shape[0]
    rho_stack = np.zeros((dim, npoints[0]), dtype=complex)

    # Loop over the value of t1
    rho_columns = parfor(_ct_cosy_algorithm, range(npoints[0]), (spin_system, L, rho, Hx, CT, t1_grid))

    # Assign the stack elements
    for n in range(npoints[0]):
        rho_current = rho_columns[n]
        if sps.issparse(rho_current):
            rho_current = rho_current.toarray()
        rho_stack[:, n] = rho_current.ravel()

    # Final pulse
    rho_stack = step(spin_system, Hx, rho_stack, parameters['angle'])

    # Run the F2 evolution
    fid = evolution(spin_system, L, coil, rho_stack, 1 / sweep[1], npoints[1] - 1, 'observable')

    # A single t1 point is still a column of the fid matrix
    if fid.ndim == 1:
        fid = fid.reshape(-1, 1)

    # Flip t1 direction
    fid = np.fliplr(fid)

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
    elif len(parameters['spins']) != 1:
        raise ValueError('parameters["spins"] cell array should have exactly one element.')
    elif not isinstance(parameters['spins'], list) or not isinstance(parameters['spins'][0], str):
        raise ValueError('parameters["spins"] must be a one-element cell array of character strings.')
    elif parameters['spins'][0] not in spin_system['comp']['isotopes']:
        raise ValueError('parameters["spins"] refers to an isotope that is not present in the system.')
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
    if 'angle' not in parameters:
        raise ValueError('final pulse angle should be specified in parameters["angle"] variable.')
    elif np.size(parameters['angle']) != 1:
        raise ValueError('parameters["angle"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['angle']).dtype, np.number)
        or not np.isrealobj(parameters['angle'])
        or not np.all(np.isfinite(parameters['angle']))
    ):
        raise ValueError('parameters["angle"] must be a finite real scalar.')
