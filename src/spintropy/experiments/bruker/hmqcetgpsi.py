"""
Sensitivity-improved echo/antiecho gradient-selected HMQC pulse
sequence, based on the Bruker hmqcetgpsi pulse program and the
standard HMQC sequence from:

    https://doi.org/10.1016/0022-2364(83)90241-X
    https://doi.org/10.1016/0022-2364(91)90036-S

The gradient selection is represented analytically by coherence order
selection statements

Syntax:

    fid = hmqcetgpsi(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']            [F1, F2] sweep widths, Hz

    parameters['npoints']          [F1, F2] numbers of points

    parameters['spins']            [F1, F2] nuclei (e.g. '13C', '1H')

    parameters['decouple_f2']      nuclei to decouple in F2, e.g.
                                   ['15N', '13C']

    parameters['decouple_f1']      nuclei that receive midpoint
                                   180-degree refocusing pulses in
                                   F1, e.g. ['1H']

    parameters['J']                working scalar coupling, Hz

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid['pos'], fid['neg'] - echo and antiecho components of the
                             signal.

Note: natural abundance simulations should make use of the isotope
      dilution functionality. See dilute function.

Translated from hmqcetgpsi.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hmqcetgpsi.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution, coherence, decouple


@add_citation('Bax1983', 'Multiple-quantum 1H-15N correlation')
@add_citation('Palmer1991', 'Sensitivity-enhanced HSQC and HMQC sequences')
def hmqcetgpsi(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """Sensitivity-improved echo/antiecho gradient-selected HMQC pulse sequence."""

    # Consistency check
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Coherent evolution timesteps
    timestep = 1.0 / np.asarray(parameters['sweep'])

    # J-coupling evolution time
    delta = abs(1 / (2 * parameters['J']))

    # Initial condition
    rho = state(spin_system, 'Lz', parameters['spins'][1], 'cheap')

    # Detection state
    coil = state(spin_system, 'L+', parameters['spins'][1], 'cheap')

    # Pulse operators
    Cx = operator(spin_system, 'Lx', parameters['spins'][0])
    Cy = operator(spin_system, 'Ly', parameters['spins'][0])
    Hx = operator(spin_system, 'Lx', parameters['spins'][1])
    Hy = operator(spin_system, 'Ly', parameters['spins'][1])

    # Initial proton pulse
    rho = step(spin_system, Hx, rho, np.pi / 2)

    # HMQC transfer evolution
    rho = evolution(spin_system, L, None, rho, delta, 1, 'final')

    # Ideal carbon inversion pulse
    rho = step(spin_system, Cx, rho, np.pi)

    # Carbon excitation pulse
    rho = step(spin_system, Cx, rho, np.pi / 2)

    # First half of F1 evolution
    rho_stack = evolution(spin_system, L, None, rho, timestep[0] / 2, parameters['npoints'][0] - 1, 'trajectory')

    # F1 dimension refocusing pulses
    for n in range(len(parameters['decouple_f1'])):
        Lp = operator(spin_system, 'L+', parameters['decouple_f1'][n])
        rho_stack = step(spin_system, (Lp + Lp.conj().T) / 2, rho_stack, np.pi)

    # Second half of F1 evolution
    rho_stack = evolution(spin_system, L, None, rho_stack, timestep[0] / 2, parameters['npoints'][0] - 1, 'refocus')

    # First analytical gradient selection
    rho_stack_pos = coherence(spin_system, rho_stack, [[parameters['spins'][0], +1]])
    rho_stack_neg = coherence(spin_system, rho_stack, [[parameters['spins'][0], -1]])

    # Carbon inversion pulse after the first gradient
    rho_stack_pos = step(spin_system, Cx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, Cx, rho_stack_neg, np.pi)

    # Carbon back-transfer pulse
    rho_stack_pos = step(spin_system, Cx, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, Cx, rho_stack_neg, np.pi / 2)

    # First sensitivity improvement evolution period
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, delta, 1, 'final')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, delta, 1, 'final')

    # First sensitivity improvement pulse pair
    rho_stack_pos = step(spin_system, Hx, rho_stack_pos, np.pi / 2)
    rho_stack_pos = step(spin_system, Cx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, Hx, rho_stack_neg, np.pi / 2)
    rho_stack_neg = step(spin_system, Cx, rho_stack_neg, np.pi)

    # Second sensitivity improvement evolution period
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, delta, 1, 'final')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, delta, 1, 'final')

    # Second sensitivity improvement pulse pair
    rho_stack_pos = step(spin_system, Hx, rho_stack_pos, np.pi)
    rho_stack_pos = step(spin_system, Cy, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, Hx, rho_stack_neg, np.pi)
    rho_stack_neg = step(spin_system, Cy, rho_stack_neg, np.pi / 2)

    # Third sensitivity improvement evolution period
    rho_stack_pos = evolution(spin_system, L, None, rho_stack_pos, delta, 1, 'final')
    rho_stack_neg = evolution(spin_system, L, None, rho_stack_neg, delta, 1, 'final')

    # Final sensitivity improvement proton pulse
    rho_stack_pos = step(spin_system, Hy, rho_stack_pos, np.pi / 2)
    rho_stack_neg = step(spin_system, Hy, rho_stack_neg, np.pi / 2)

    # Proton echo pulse before acquisition
    rho_stack_pos = step(spin_system, Hx, rho_stack_pos, np.pi)
    rho_stack_neg = step(spin_system, Hx, rho_stack_neg, np.pi)

    # Second analytical gradient selection
    rho_stack_pos = coherence(spin_system, rho_stack_pos, [[parameters['spins'][0], 0], [parameters['spins'][1], +1]])
    rho_stack_neg = coherence(spin_system, rho_stack_neg, [[parameters['spins'][0], 0], [parameters['spins'][1], +1]])

    # Decoupling in F2
    L, rho_stack_pos = decouple(spin_system, L, rho_stack_pos, parameters['decouple_f2'])
    L, rho_stack_neg = decouple(spin_system, L, rho_stack_neg, parameters['decouple_f2'])

    # Detection
    fid = {}
    fid['pos'] = evolution(spin_system, L, coil, rho_stack_pos, timestep[1], parameters['npoints'][1] - 1, 'observable')
    fid['neg'] = evolution(spin_system, L, coil, rho_stack_neg, timestep[1], parameters['npoints'][1] - 1, 'observable')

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
