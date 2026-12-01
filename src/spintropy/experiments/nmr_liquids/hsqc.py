"""
Phase-sensitive HSQC pulse sequence.

Syntax:

    fid = hsqc(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']            [F1, F2] sweep widths, Hz

    parameters['npoints']          [F1, F2] numbers of points

    parameters['spins']            [F1, F2] nuclei (e.g. '13C', '1H')

    parameters['decouple_f2']      nuclei to decouple in F2, e.g.
                                   ['15N', '13C']

    parameters['decouple_f1']      nuclei to decouple in F1, e.g.
                                   ['1H', '13C']

    parameters['J']                working scalar coupling, Hz

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid['pos'], fid['neg'] - two components of the States quadrature
                             signal.

Note: natural abundance simulations should make use of the isotope
      dilution functionality. See dilute function.

Translated from hsqc.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hsqc.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import state, operator, step, evolution, coherence, decouple


def hsqc(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """Phase-sensitive HSQC pulse sequence."""

    # Consistency check
    _grumble(spin_system, parameters, H, R, K)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Coherent evolution timesteps
    timestep = 1.0 / np.asarray(parameters['sweep'])

    # J-coupling evolution time
    delta = abs(1 / (2 * parameters['J']))

    # Initial condition
    if 'rho0' not in parameters:
        parameters['rho0'] = state(spin_system, 'Lz', parameters['spins'][1], 'cheap')

    # Detection state
    if 'coil' not in parameters:
        parameters['coil'] = state(spin_system, 'L+', parameters['spins'][1], 'cheap')

    # Pulse operators
    Lx_F1 = operator(spin_system, 'Lx', parameters['spins'][0])
    Lx_F2 = operator(spin_system, 'Lx', parameters['spins'][1])
    Ly_F2 = operator(spin_system, 'Ly', parameters['spins'][1])

    # Pulse on F2
    rho = step(spin_system, Lx_F2, parameters['rho0'], np.pi / 2)

    # Delta evolution
    rho = evolution(spin_system, L, None, rho, delta / 2, 1, 'final')

    # Inversion pulses
    rho = step(spin_system, Lx_F2 + Lx_F1, rho, np.pi)

    # Delta evolution
    rho = evolution(spin_system, L, None, rho, delta / 2, 1, 'final')

    # Pulse on F2
    rho = step(spin_system, Ly_F2, rho, np.pi / 2)

    # Pulse on F1 with coherence selection
    rho = step(spin_system, Lx_F1, rho, np.pi / 2) - step(spin_system, Lx_F1, rho, -np.pi / 2)

    # F1 evolution
    rho_stack = evolution(spin_system, L, None, rho, timestep[0] / 2, parameters['npoints'][0] - 1, 'trajectory')
    for n in range(len(parameters['decouple_f1'])):
        Lp = operator(spin_system, 'L+', parameters['decouple_f1'][n])
        rho_stack = step(spin_system, (Lp + Lp.conj().T) / 2, rho_stack, np.pi)
    rho_stack = evolution(spin_system, L, None, rho_stack, timestep[0] / 2, parameters['npoints'][0] - 1, 'refocus')

    # Coherence selection
    rho_stack_pos = coherence(spin_system, rho_stack, [[parameters['spins'][1], 0], [parameters['spins'][0], +1]])
    rho_stack_neg = coherence(spin_system, rho_stack, [[parameters['spins'][1], 0], [parameters['spins'][0], -1]])

    # Pulses on F1 and F2
    rho_stack_pos = step(
        spin_system,
        Lx_F1 + Lx_F2,
        rho_stack_pos,
        np.pi / 2,
    )
    rho_stack_neg = step(
        spin_system,
        Lx_F1 + Lx_F2,
        rho_stack_neg,
        np.pi / 2,
    )

    # Delta evolution
    rho_stack_pos = evolution(
        spin_system,
        L,
        None,
        rho_stack_pos,
        delta / 2,
        1,
        'final',
    )
    rho_stack_neg = evolution(
        spin_system,
        L,
        None,
        rho_stack_neg,
        delta / 2,
        1,
        'final',
    )

    # Pulses on F1 and F2
    rho_stack_pos = step(
        spin_system,
        Lx_F1 + Lx_F2,
        rho_stack_pos,
        np.pi,
    )
    rho_stack_neg = step(
        spin_system,
        Lx_F1 + Lx_F2,
        rho_stack_neg,
        np.pi,
    )

    # Delta evolution
    rho_stack_pos = evolution(
        spin_system,
        L,
        None,
        rho_stack_pos,
        delta / 2,
        1,
        'final',
    )
    rho_stack_neg = evolution(
        spin_system,
        L,
        None,
        rho_stack_neg,
        delta / 2,
        1,
        'final',
    )

    # Decoupling in F2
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

    # Detect
    fid = {}
    fid['pos'] = evolution(
        spin_system, L, parameters['coil'], rho_stack_pos, timestep[1], parameters['npoints'][1] - 1, 'observable'
    )
    fid['neg'] = evolution(
        spin_system, L, parameters['coil'], rho_stack_neg, timestep[1], parameters['npoints'][1] - 1, 'observable'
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
    if spin_system['bas']['formalism'] not in ('sphten-liouv',):
        raise ValueError('this function is only available for sphten-liouv formalism.')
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
    elif np.size(parameters['sweep']) != 2:
        raise ValueError("parameters['sweep'] array should have exactly two elements.")
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or np.any(np.logical_not(np.isfinite(parameters['sweep'])))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError("parameters['sweep'] must contain two positive real numbers.")
    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    elif len(parameters['spins']) != 2:
        raise ValueError("parameters['spins'] list should have exactly two elements.")
    elif (
        not isinstance(parameters['spins'], list)
        or not isinstance(parameters['spins'][0], str)
        or not isinstance(parameters['spins'][1], str)
    ):
        raise ValueError("parameters['spins'] must be a two-element list of character strings.")
    elif parameters['spins'][0] == parameters['spins'][1]:
        raise ValueError("parameters['spins'] must specify two different isotopes.")
    elif np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['spins']])):
        raise ValueError("parameters['spins'] contains isotopes that are not present in the system.")
    if 'decouple_f2' not in parameters:
        raise ValueError("decoupling channel list should be specified in parameters['decouple_f2'] variable.")
    elif not isinstance(parameters['decouple_f2'], list):
        raise ValueError("parameters['decouple_f2'] must be a list.")
    elif np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['decouple_f2']])):
        raise ValueError("parameters['decouple_f2'] contains isotopes that are not present in the system.")
    if 'decouple_f1' not in parameters:
        raise ValueError("decoupling channel list should be specified in parameters['decouple_f1'] variable.")
    elif not isinstance(parameters['decouple_f1'], list):
        raise ValueError("parameters['decouple_f1'] must be a list.")
    elif np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['decouple_f1']])):
        raise ValueError("parameters['decouple_f1'] contains isotopes that are not present in the system.")
    elif parameters['spins'][0] in parameters['decouple_f1']:
        raise ValueError("parameters['decouple_f1'] must not contain the active indirect isotope.")
    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    elif np.size(parameters['npoints']) != 2:
        raise ValueError("parameters['npoints'] array should have exactly two elements.")
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError("parameters['npoints'] must contain two positive integers.")
    if 'J' not in parameters:
        raise ValueError("scalar coupling should be specified in parameters['J'] variable.")
    elif np.size(parameters['J']) != 1:
        raise ValueError("parameters['J'] array should have exactly one element.")
    elif (
        not np.issubdtype(np.asarray(parameters['J']).dtype, np.number)
        or not np.isrealobj(parameters['J'])
        or not np.isfinite(parameters['J'])
        or np.asarray(parameters['J']) == 0
    ):
        raise ValueError("parameters['J'] must be a non-zero real scalar.")
    if 'rho0' in parameters:
        if (
            not (isinstance(parameters['rho0'], np.ndarray) or sps.issparse(parameters['rho0']))
            or np.shape(parameters['rho0'])[0] != np.shape(H)[0]
        ):
            raise ValueError("parameters['rho0'] dimension must match the Liouville space dimension.")
    if 'coil' in parameters:
        if (
            not (isinstance(parameters['coil'], np.ndarray) or sps.issparse(parameters['coil']))
            or np.shape(parameters['coil'])[0] != np.shape(H)[0]
        ):
            raise ValueError("parameters['coil'] dimension must match the Liouville space dimension.")
