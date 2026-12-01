"""
Constant-time phase-sensitive HSQC pulse sequence from:

    https://doi.org/10.1016/0022-2364(92)90144-V
    https://doi.org/10.1007/BF00227470

Syntax:

    fid = ct_hsqc(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']            [F1, F2] sweep widths, Hz

    parameters['npoints']          [F1, F2] numbers of points

    parameters['spins']            {F1, F2} nuclei (e.g. '13C', '1H')

    parameters['decouple_f2']      [optional] nuclei to decouple
                                   in F2, e.g. ['15N', '13C']

    parameters['J']                working scalar coupling, Hz

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid  - dict with 'pos' and 'neg' fields containing the two
           components of the States quadrature signal

Note: natural abundance simulations should make use of the isotope
      dilution functionality. See dilute function.

Translated from ct_hsqc.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    mrw1g16@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ct_hsqc.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution, coherence, decouple


@add_citation('Vuister1992', 'Constant-time HSQC with 13C decoupling')
@add_citation('Hallenga1995', 'Constant-time HSQC')
def ct_hsqc(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """Constant-time phase-sensitive HSQC pulse sequence."""

    # Set default detection decoupling
    parameters = dict(parameters)
    if 'decouple_f2' not in parameters:
        parameters['decouple_f2'] = []

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Take the point counts as integers, which whole-number floats pass the check as
    npoints = [int(count) for count in np.ravel(parameters['npoints'])]

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Coherent evolution timesteps
    timestep = 1.0 / np.asarray(parameters['sweep'])

    # J-coupling evolution time
    tau = abs(1 / (4 * parameters['J']))

    # Initial condition
    if 'rho0' not in parameters:
        rho0 = state(spin_system, 'Lz', parameters['spins'][1], 'cheap')
    else:
        rho0 = parameters['rho0']

    # Detection state
    if 'coil' not in parameters:
        coil = state(spin_system, 'L+', parameters['spins'][1], 'cheap')
    else:
        coil = parameters['coil']

    # Pulse operators
    Cx = operator(spin_system, 'Lx', parameters['spins'][0])
    Hx = operator(spin_system, 'Lx', parameters['spins'][1])
    Hy = operator(spin_system, 'Ly', parameters['spins'][1])

    # Pulse on I spin (1H)
    rho = step(spin_system, Hx, rho0, np.pi / 2)

    # tau evolution
    rho = evolution(spin_system, L, None, rho, tau, 1, 'final')

    # Inversion pulses
    rho = step(spin_system, Hx + Cx, rho, np.pi)

    # tau evolution
    rho = evolution(spin_system, L, None, rho, tau, 1, 'final')

    # Y pulse on I spin
    rho = step(spin_system, Hy, rho, np.pi / 2)

    # Pulse on S spin (13C) with coherence selection
    rho = step(spin_system, Cx, rho, np.pi / 2) - step(spin_system, Cx, rho, -np.pi / 2)

    # Preallocate rho stack
    dim = rho.shape[0]
    rho_stack = np.zeros((dim, npoints[0]), dtype=complex)

    # Get the time grid for the CT period
    t1_grid = np.arange(npoints[0]) / parameters['sweep'][0]
    CT = float(t1_grid[-1])

    # Loop over the value of t1_grid
    for n in range(npoints[0]):
        # Run the delay
        rho_current = evolution(spin_system, L, None, rho, (CT - t1_grid[n]) / 2, 1, 'final')

        # Run the pulse on the S spin
        rho_current = step(spin_system, Cx, rho_current, np.pi)

        # Run the delay
        rho_current = evolution(spin_system, L, None, rho_current, CT / 2, 1, 'final')

        # Run the pulse on the I spin
        rho_current = step(spin_system, Hx, rho_current, np.pi)

        # Run the delay
        rho_current = evolution(spin_system, L, None, rho_current, t1_grid[n] / 2, 1, 'final')

        # Assign the stack element
        if sps.issparse(rho_current):
            rho_current = rho_current.toarray()
        rho_stack[:, n] = rho_current.ravel()

    # Coherence selection - SQC on 13C is transferred to 1H in remaining steps
    rho_stack_pos = coherence(spin_system, rho_stack, [[parameters['spins'][1], 0], [parameters['spins'][0], +1]])
    rho_stack_neg = coherence(spin_system, rho_stack, [[parameters['spins'][1], 0], [parameters['spins'][0], -1]])

    # Pulses on both spins
    rho_stack_pos = step(spin_system, Cx + Hx, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, Cx + Hx, rho_stack_neg, np.pi / 2)

    # tau evolution
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, tau, 1, 'final')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, tau, 1, 'final')

    # Inversion pulses on both spins
    rho_stack_pos = step(spin_system, Cx + Hx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, Cx + Hx, rho_stack_neg, np.pi)

    # Delta evolution
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, tau, 1, 'final')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, tau, 1, 'final')

    # Decoupling of S spin
    L, rho_stack_pos = decouple(
        spin_system,
        L,
        rho_stack_pos,
        parameters['decouple_f2'],
    )
    L, rho_stack_neg = decouple(
        spin_system,
        L,
        rho_stack_neg,
        parameters['decouple_f2'],
    )

    # Detection on I spin
    fid = {}
    fid['pos'] = evolution(spin_system, L, coil, rho_stack_pos, timestep[1], npoints[1] - 1, 'observable')
    fid['neg'] = evolution(spin_system, L, coil, rho_stack_neg, timestep[1], npoints[1] - 1, 'observable')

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
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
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
    elif np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['spins']])):
        raise ValueError('parameters["spins"] contains isotopes that are not present in the system.')
    if 'decouple_f2' in parameters and not isinstance(parameters['decouple_f2'], list):
        raise ValueError('parameters["decouple_f2"], if specified, must be a cell array.')
    elif 'decouple_f2' in parameters and np.any(
        np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['decouple_f2']])
    ):
        raise ValueError('parameters["decouple_f2"] contains isotopes that are not present in the system.')
    if 'npoints' not in parameters:
        raise ValueError('number of points should be specified in parameters["npoints"] variable.')
    elif np.size(parameters['npoints']) != 2:
        raise ValueError('parameters["npoints"] array should have exactly two elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError('parameters["npoints"] must contain two positive integers.')
    if 'J' not in parameters:
        raise ValueError('scalar coupling should be specified in parameters["J"] variable.')
    elif np.size(parameters['J']) != 1:
        raise ValueError('parameters["J"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['J']).dtype, np.number)
        or not np.isrealobj(parameters['J'])
        or not np.all(np.isfinite(parameters['J']))
        or parameters['J'] == 0
    ):
        raise ValueError('parameters["J"] must be a non-zero real scalar.')
