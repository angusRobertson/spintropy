"""
Horne-Morris gradient-selected COSY pulse sequence.

Syntax:

    fid = gcosy(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']        sweep width in Hz

    parameters['npoints']      number of points for both dimensions

    parameters['spins']        nuclei on which the sequence runs,
                               specified as ['1H'], ['13C'], etc.

    parameters['angle']        second pulse angle in radians, usu-
                               ally pi/2, but also allows COSY45,
                               COSY60, etc.

    parameters['g_amp']        gradient amplitude in Gauss/cm,
                               defaults to 3

    parameters['g_dur']        gradient duration in seconds,
                               defaults to 2e-3

    parameters['g_stab_del']   post-gradient stabilisation delay in
                               seconds, defaults to 2e-4

    parameters['s_len']        active sample length in cm,
                               defaults to 1.5

    parameters['pathway']      optional coherence pathway selection,
                               either 'P', 'N', or 'P+N', defaults
                               to 'P'

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid  - two-dimensional free induction decay, or a dictionary
           with P-type fid['pos'] and N-type fid['neg'] entries in
           'P+N' mode

Note: the default P-type pathway uses opposite gradient signs
      and is less sensitive to mixing pulse phase errors. The
      N-type pathway uses equal gradient signs.

Note: 'P+N' mode returns P-type and N-type components for
      echo/anti-echo recombination in phase-sensitive processing.

Translated from gcosy.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=gcosy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import state, operator, step, evolution, propagator, grad_sandw


def gcosy(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray | dict:
    """Horne-Morris gradient-selected COSY pulse sequence."""

    # Set default gradient amplitude
    if 'g_amp' not in parameters:
        parameters['g_amp'] = 3

    # Set default gradient duration
    if 'g_dur' not in parameters:
        parameters['g_dur'] = 2e-3

    # Set default gradient stabilisation delay
    if 'g_stab_del' not in parameters:
        parameters['g_stab_del'] = 2e-4

    # Set default active sample length
    if 's_len' not in parameters:
        parameters['s_len'] = 1.5

    # Set default coherence pathway
    if 'pathway' not in parameters:
        parameters['pathway'] = 'P'

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Compute the evolution timestep
    timestep = 1 / parameters['sweep']

    # Initial state up to a constant multiplier
    rho = state(spin_system, 'Lz', parameters['spins'][0], 'cheap')

    # Detection state up to a constant multiplier
    coil = state(spin_system, 'L+', parameters['spins'][0], 'cheap')

    # Get the pulse operator
    Lx = operator(spin_system, 'Lx', parameters['spins'][0])

    # Apply the first pulse
    rho = step(spin_system, Lx, rho, np.pi / 2)

    # Run the F1 evolution
    rho_stack = evolution(spin_system, L, None, rho, timestep, parameters['npoints'][0] - 1, 'trajectory')

    # Build the second pulse propagator
    P = propagator(spin_system, Lx, parameters['angle'])

    # Include the recovery delay after the first gradient
    if parameters['g_stab_del'] > 0:
        P = P @ propagator(spin_system, L, parameters['g_stab_del'])

    # Select the requested gradient pathway
    pathway = parameters['pathway'].upper()

    if pathway == 'P':
        # Use opposite signs for P-type selection
        rho_stack = grad_sandw(
            spin_system,
            L,
            rho_stack,
            P,
            parameters['g_amp'] * np.array([1, -1]),
            parameters['s_len'],
            parameters['g_dur'] * np.array([1, 1]),
            np.array([1, 1]),
        )

        # Run the recovery delay after the second gradient
        if parameters['g_stab_del'] > 0:
            rho_stack = evolution(spin_system, L, None, rho_stack, parameters['g_stab_del'], 1, 'final')

        # Run the F2 evolution
        fid = evolution(spin_system, L, coil, rho_stack, timestep, parameters['npoints'][1] - 1, 'observable')

    elif pathway == 'N':
        # Use equal signs for N-type selection
        rho_stack = grad_sandw(
            spin_system,
            L,
            rho_stack,
            P,
            parameters['g_amp'] * np.array([1, 1]),
            parameters['s_len'],
            parameters['g_dur'] * np.array([1, 1]),
            np.array([1, 1]),
        )

        # Run the recovery delay after the second gradient
        if parameters['g_stab_del'] > 0:
            rho_stack = evolution(spin_system, L, None, rho_stack, parameters['g_stab_del'], 1, 'final')

        # Run the F2 evolution
        fid = evolution(spin_system, L, coil, rho_stack, timestep, parameters['npoints'][1] - 1, 'observable')

    elif pathway == 'P+N':
        # Select the P-type pathway with opposite gradient signs
        rho_stack_p = grad_sandw(
            spin_system,
            L,
            rho_stack,
            P,
            parameters['g_amp'] * np.array([1, -1]),
            parameters['s_len'],
            parameters['g_dur'] * np.array([1, 1]),
            np.array([1, 1]),
        )

        # Select the N-type pathway with equal gradient signs
        rho_stack_n = grad_sandw(
            spin_system,
            L,
            rho_stack,
            P,
            parameters['g_amp'] * np.array([1, 1]),
            parameters['s_len'],
            parameters['g_dur'] * np.array([1, 1]),
            np.array([1, 1]),
        )

        # Run the recovery delay after the second gradient
        if parameters['g_stab_del'] > 0:
            rho_stack_p = evolution(spin_system, L, None, rho_stack_p, parameters['g_stab_del'], 1, 'final')
            rho_stack_n = evolution(spin_system, L, None, rho_stack_n, parameters['g_stab_del'], 1, 'final')

        # Run the F2 evolution for both pathway components
        fid = {}
        fid['pos'] = evolution(spin_system, L, coil, rho_stack_p, timestep, parameters['npoints'][1] - 1, 'observable')
        fid['neg'] = evolution(spin_system, L, coil, rho_stack_n, timestep, parameters['npoints'][1] - 1, 'observable')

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
    for mat in (H, R, K):
        if not _is_numeric_matrix(mat):
            raise ValueError('H, R and K arguments must be matrices.')
    if not np.array_equal(np.shape(H), np.shape(R)) or not np.array_equal(np.shape(R), np.shape(K)):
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
    elif np.size(parameters['npoints']) != 2:
        raise ValueError('parameters["npoints"] array should have exactly two elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(np.asarray(parameters['npoints'], dtype=float), 1) != 0)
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
    if 'g_amp' not in parameters:
        raise ValueError('gradient amplitude should be specified in parameters["g_amp"] variable.')
    elif (
        not np.issubdtype(np.asarray(parameters['g_amp']).dtype, np.number)
        or not np.isrealobj(parameters['g_amp'])
        or np.size(parameters['g_amp']) != 1
        or not np.all(np.isfinite(parameters['g_amp']))
        or np.any(np.asarray(parameters['g_amp']) <= 0)
    ):
        raise ValueError('parameters["g_amp"] should be a positive real scalar.')
    if 'g_dur' not in parameters:
        raise ValueError('gradient duration should be specified in parameters["g_dur"] variable.')
    elif (
        not np.issubdtype(np.asarray(parameters['g_dur']).dtype, np.number)
        or not np.isrealobj(parameters['g_dur'])
        or np.size(parameters['g_dur']) != 1
        or not np.all(np.isfinite(parameters['g_dur']))
        or np.any(np.asarray(parameters['g_dur']) <= 0)
    ):
        raise ValueError('parameters["g_dur"] should be a positive real scalar.')
    if 'g_stab_del' not in parameters:
        raise ValueError('gradient stabilisation delay should be specified in parameters["g_stab_del"] variable.')
    elif (
        not np.issubdtype(np.asarray(parameters['g_stab_del']).dtype, np.number)
        or not np.isrealobj(parameters['g_stab_del'])
        or np.size(parameters['g_stab_del']) != 1
        or not np.all(np.isfinite(parameters['g_stab_del']))
        or np.any(np.asarray(parameters['g_stab_del']) < 0)
    ):
        raise ValueError('parameters["g_stab_del"] should be a non-negative real scalar.')
    if 's_len' not in parameters:
        raise ValueError('sample length should be specified in parameters["s_len"] variable.')
    elif (
        not np.issubdtype(np.asarray(parameters['s_len']).dtype, np.number)
        or not np.isrealobj(parameters['s_len'])
        or np.size(parameters['s_len']) != 1
        or not np.all(np.isfinite(parameters['s_len']))
        or np.any(np.asarray(parameters['s_len']) <= 0)
    ):
        raise ValueError('parameters["s_len"] should be a positive real scalar.')
    if 'pathway' not in parameters:
        raise ValueError('coherence pathway should be specified in parameters["pathway"] variable.')
    elif not isinstance(parameters['pathway'], str) or parameters['pathway'].upper() not in ('P', 'N', 'P+N'):
        raise ValueError("parameters['pathway'] should be 'P', 'N', or 'P+N'.")


def _is_numeric_matrix(a: object) -> bool:
    """True for a numeric matrix: a scalar, a sparse matrix or an array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: 2828cbaf817296dddc81f4
    if hasattr(a, 'isnumeric') and hasattr(a, 'ismatrix'):
        return bool(a.isnumeric()) and bool(a.ismatrix())

    # Sparse matrices are numeric and are always two-dimensional
    if sps.issparse(a):
        return bool(np.issubdtype(a.dtype, np.number))

    # Numeric scalars count as matrices, strings and booleans do not
    if np.isscalar(a):
        return not isinstance(a, (str, bytes, bool, np.bool_))

    # Dense arrays must carry a numeric dtype and at most two dimensions
    return isinstance(a, np.ndarray) and bool(np.issubdtype(a.dtype, np.number)) and a.ndim <= 2
