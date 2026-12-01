"""
Phase-sensitive COSY pulse sequence from:

    https://doi.org/10.1063/1.432450
    https://doi.org/10.1016/0022-2364(82)90279-7

Syntax:

    fid = cosy(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']        sweep width in Hz

    parameters['npoints']      number of points for both dimensions

    parameters['spins']        nuclei on which the sequence runs,
                               specified as ['1H'], ['13C'], etc.

    parameters['angle']        second pulse angle in radians, usu-
                               ally pi/2, but also allows COSY45,
                               COSY60, etc.

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid  - two-dimensional free induction decay

Note: if the second pulse angle differs from 90 degrees, magni-
      tude mode plotting is advised.

Note: the implementation analytically retains the +1 t1 coher-
      ence order, corresponding to a single phase-sensitive
      pathway.

Translated from cosy.m

MATLAB implementation author(s):

    gareth.charnock@oerc.ox.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cosy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution, coherence


@add_citation('Aue1976', 'Phase-sensitive 2D COSY sequence')
@add_citation('States1982', 'Phase-sensitive 2D homonuclear correlation')
def cosy(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Phase-sensitive COSY pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Initial state up to an overall multiplier
    rho = state(spin_system, 'Lz', parameters['spins'][0], 'cheap')

    # Detection state up to an overall multiplier
    coil = state(spin_system, 'L+', parameters['spins'][0], 'cheap')

    # Get the pulse operator
    Lx = operator(spin_system, 'Lx', parameters['spins'][0])

    # Apply the first pulse
    rho = step(spin_system, Lx, rho, np.pi / 2)

    # Run the F1 evolution
    rho_stack = evolution(
        spin_system, L, None, rho, 1 / parameters['sweep'], parameters['npoints'][0] - 1, 'trajectory'
    )

    # Select "+1" coherence
    rho_stack = coherence(spin_system, rho_stack, [[parameters['spins'][0], +1]])

    # Apply the second pulse
    rho_stack = step(spin_system, Lx, rho_stack, parameters['angle'])

    # Run the F2 evolution
    fid = evolution(
        spin_system, L, coil, rho_stack, 1 / parameters['sweep'], parameters['npoints'][1] - 1, 'observable'
    )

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
    elif np.size(parameters['sweep']) != 1:
        raise ValueError('parameters["sweep"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not np.all(np.isfinite(parameters['sweep']))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError('parameters["sweep"] must be a positive real scalar.')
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
    elif len(parameters['npoints']) != 2:
        raise ValueError('parameters["npoints"] array should have exactly two elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError('parameters["npoints"] must contain two positive integers.')
    if 'angle' not in parameters:
        raise ValueError('second pulse angle should be specified in parameters["angle"] variable.')
    elif np.size(parameters['angle']) != 1:
        raise ValueError('parameters["angle"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['angle']).dtype, np.number)
        or not np.isrealobj(parameters['angle'])
        or not np.all(np.isfinite(parameters['angle']))
    ):
        raise ValueError('parameters["angle"] must be a finite real scalar.')
