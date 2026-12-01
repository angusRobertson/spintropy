"""
2D multiple-quantum NMR pulse sequence from:

    https://doi.org/10.1002/cphc.201800667
    https://doi.org/10.1039/d1cc03079e

Syntax:

    fid = mqs(spin_system, parameters, H, R, K)

This function should be invoked through liquid context,
which would provide H, R, and K.

Parameters:

    parameters['sweep']            [F1, F2] sweep widths (Hz)

    parameters['npoints']          [F1, F2] numbers of points

    parameters['spins']            working spins, e.g. ['1H', '1H']

    parameters['angle']            flip angle, radians

    parameters['delay']            J-coupling evolution delay, seconds

    parameters['mqorder']          coherence order to select

    parameters['rho0']             initial state

    parameters['coil']             detection state

Outputs:

    fid - 2D magnitude-mode free induction decay

Note: this is the non-refocused multiple-quantum/MaxQ variant.
      Use mqs_refocus when post-mixing refocusing is required.

Translated from mqs.m

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    jean-nicolas.dumez@univ-nantes.fr

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mqs.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, operator, step, evolution, coherence


@add_citation('Concilio2018', 'Ultrafast maximum-quantum NMR')
@add_citation('Singh2021', 'Ultrafast 2D 1H-1H NMR of hyperpolarised substrates')
def mqs(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """2D multiple-quantum NMR pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    Lx = (Lp + Lp.conj().T) / 2
    Ly = (Lp - Lp.conj().T) / 2j

    # Apply the first 90 deg pulse
    rho = step(spin_system, Lx, parameters['rho0'], np.pi / 2)

    # Apply first evolution period
    rho = evolution(spin_system, L, None, rho, parameters['delay'], 1, 'final')

    # Apply 180 deg pulse
    rho = step(spin_system, Lx, rho, np.pi)

    # Apply second evolution period
    rho = evolution(spin_system, L, None, rho, parameters['delay'], 1, 'final')

    # Select operator
    if parameters['mqorder'] % 2 == 0:
        # Apply the second 90 deg pulse about x
        rho = step(spin_system, Lx, rho, np.pi / 2)

    else:
        # Apply the second 90 deg pulse about y
        rho = step(spin_system, Ly, rho, np.pi / 2)

    # Coherence selection
    rho = coherence(spin_system, rho, [[parameters['spins'][0], parameters['mqorder']]])

    # Run the F1 evolution
    rho_stack = evolution(
        spin_system, L, None, rho, 1 / parameters['sweep'][0], parameters['npoints'][0] - 1, 'trajectory'
    )

    # Apply third 90 deg pulse
    rho_stack = step(spin_system, Lx, rho_stack, parameters['angle'])

    # Run the F2 evolution
    fid = evolution(
        spin_system,
        L,
        parameters['coil'],
        rho_stack,
        1 / parameters['sweep'][1],
        parameters['npoints'][1] - 1,
        'observable',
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
        raise ValueError('The sweep width should be specified in parameters["sweep"] variable.')
    elif len(parameters['sweep']) != 2:
        raise ValueError('The parameters["sweep"] array should have exactly two elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or np.any(np.logical_not(np.isfinite(parameters['sweep'])))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError('parameters["sweep"] must contain two positive real numbers.')
    if 'spins' not in parameters:
        raise ValueError('Two spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 2:
        raise ValueError('The parameters["spins"] cell array should have exactly two elements.')
    elif (
        not isinstance(parameters['spins'], list)
        or not isinstance(parameters['spins'][0], str)
        or not isinstance(parameters['spins'][1], str)
    ):
        raise ValueError('parameters["spins"] must be a two-element cell array of character strings.')
    elif np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['spins']])):
        raise ValueError('parameters["spins"] contains isotopes that are not present in the system.')
    if 'npoints' not in parameters:
        raise ValueError('The number of points should be specified in parameters["npoints"] variable.')
    elif len(parameters['npoints']) != 2:
        raise ValueError('The parameters["npoints"] array should have exactly two elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError('parameters["npoints"] must contain two positive integers.')
    if 'angle' not in parameters:
        raise ValueError('pulse angle should be specified in parameters["angle"] variable.')
    elif np.size(parameters['angle']) != 1:
        raise ValueError('parameters["angle"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['angle']).dtype, np.number)
        or not np.isrealobj(parameters['angle'])
        or not np.isfinite(parameters['angle'])
    ):
        raise ValueError('parameters["angle"] must be a finite real scalar.')
    if 'delay' not in parameters:
        raise ValueError('evolution delay should be specified in parameters["delay"] variable.')
    elif np.size(parameters['delay']) != 1:
        raise ValueError('parameters["delay"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['delay']).dtype, np.number)
        or not np.isrealobj(parameters['delay'])
        or not np.isfinite(parameters['delay'])
        or np.asarray(parameters['delay']) < 0
    ):
        raise ValueError('parameters["delay"] must be a non-negative real scalar.')
    if 'mqorder' not in parameters:
        raise ValueError('the multiple quantum coherence order should be specified in parameters["mqorder"] variable.')
    elif (
        not np.issubdtype(np.asarray(parameters['mqorder']).dtype, np.number)
        or not np.isrealobj(parameters['mqorder'])
        or np.size(parameters['mqorder']) != 1
        or np.mod(parameters['mqorder'], 1) != 0
    ):
        raise ValueError('parameters["mqorder"] must be an integer scalar.')
    if 'rho0' not in parameters:
        raise ValueError('initial state should be specified in parameters["rho0"] variable.')
    elif not (isinstance(parameters['rho0'], np.ndarray) or sps.issparse(parameters['rho0'])):
        raise ValueError('parameters["rho0"] must be a numeric array.')
    elif np.shape(parameters['rho0'])[0] != np.shape(H)[0]:
        raise ValueError('parameters["rho0"] dimension must match the Liouville space dimension.')
    if 'coil' not in parameters:
        raise ValueError('detection state should be specified in parameters["coil"] variable.')
    elif not (isinstance(parameters['coil'], np.ndarray) or sps.issparse(parameters['coil'])):
        raise ValueError('parameters["coil"] must be a numeric array.')
    elif np.shape(parameters['coil'])[0] != np.shape(H)[0]:
        raise ValueError('parameters["coil"] dimension must match the Liouville space dimension.')
