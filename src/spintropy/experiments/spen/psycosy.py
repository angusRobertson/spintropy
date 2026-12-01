"""
Alan Kenwright's spatially encoded COSY sequence described in
https://doi.org/10.1002/mrc.4727 (Figure 4).

Syntax:

    fid = psycosy(spin_system, parameters, H, R, K, G, F)

Parameters:

    parameters['sweep']      sweep width in Hz

    parameters['npoints']    number of points for both dimensions

    parameters['spins']      nuclei on which the sequence runs,
                             specified as ['1H'], ['13C'], etc.

    parameters['tmix']       mixing time, seconds

    parameters['gamp']       gradient amplitude, T/m

    parameters['sal_ang']    flip angle of the saltire chirp (degrees)

    parameters['sal_dur']    pulse width of saltire chirp (s)

    parameters['sal_del']    chirp pulse gradient duration (s)

    parameters['sal_swp']    sweep width of saltire chirp (Hz)

    parameters['sal_npt']    number of points in the saltire chirp

    parameters['sal_smf']    saltire chirp smoothing factor

    H                        Fokker-Planck Hamiltonian, received
                             from the imaging context

    R                        Fokker-Planck relaxation superoperator,
                             received from the imaging context

    K                        Fokker-Planck kinetics superoperator,
                             received from the imaging context

    G                        Fokker-Planck gradient superoperators,
                             received from the imaging context

    F                        Fokker-Planck diffusion and flow super-
                             operator, received from the context

Outputs:

    fid  - two-dimensional free induction decay

Translated from psycosy.m

MATLAB implementation author(s):

    a.m.kenwright@durham.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=psycosy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, operator, step, evolution, coherence, chirp_pulse, shaped_pulse_xy


@add_citation('Aguilar2018', 'Pure shift COSY')
def psycosy(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Spatially encoded COSY (PSYCHE-COSY) pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, F, G)

    # Compose Liouvillian
    L = H + F + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Lx = sps.kron(sps.eye(npts_prod, format='csc'), (Lp + Lp.conj().T) / 2)
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j)

    # Get chirp pulse waveform
    Cx, Cy, _, _, _, _, _ = chirp_pulse(
        parameters['sal_npt'], parameters['sal_dur'], parameters['sal_swp'], parameters['sal_smf'], 'saltire'
    )

    # Normalize chirp amplitude
    norm_factor = np.max(Cx)
    Cx = Cx / norm_factor
    Cy = Cy / norm_factor

    # Q factor for saltire flip angle
    q_beta = -(2 * np.log(np.cos(np.radians(parameters['sal_ang'])) / 2 + 1 / 2)) / np.pi

    # RF field strength of saltire chirp based on Q factor (Hz)
    rfbeta = np.sqrt(parameters['sal_swp'] * q_beta / (2 * np.pi * parameters['sal_dur']))

    # Calibrate chirps
    Cx = 2 * np.pi * rfbeta * Cx
    Cy = 2 * np.pi * rfbeta * Cy

    # Apply the first pulse
    rho_stack = step(spin_system, Lx, parameters['rho0'], np.pi / 2)

    # Run the first half of the t1 evolution
    rho_stack = evolution(
        spin_system, L, None, rho_stack, 0.5 / parameters['sweep'], parameters['npoints'][0] - 1, 'trajectory'
    )

    # Select "+1" coherence
    rho_stack = coherence(spin_system, rho_stack, [[parameters['spins'][0], +1]])

    # Apply the hard 180 pulse
    rho_stack = step(spin_system, Lx, rho_stack, np.pi)

    # Select "-1" coherence
    rho_stack = coherence(spin_system, rho_stack, [[parameters['spins'][0], -1]])

    # Apply the 1st pulse of the PSYCHE element
    durations = np.ones(len(Cx)) * parameters['sal_dur'] / len(Cx)
    rho_stack, _, _ = shaped_pulse_xy(
        spin_system, L + parameters['gamp'] * G[0], [Lx, Ly], [Cx, +Cy], durations, rho_stack, 'expv-pwc'
    )

    # Run the diffusion time evolution
    rho_stack = evolution(
        spin_system,
        L + parameters['gamp'] * G[0],
        None,
        rho_stack,
        parameters['sal_del'] - 2 * parameters['sal_dur'],
        1,
        'final',
    )

    # Select "0" coherence
    rho_stack = coherence(spin_system, rho_stack, [[parameters['spins'][0], 0]])

    # Apply the 2nd pulse of the PSYCHE element
    rho_stack, _, _ = shaped_pulse_xy(
        spin_system, L + parameters['gamp'] * G[0], [Lx, Ly], [Cx, -Cy], durations, rho_stack, 'expv-pwc'
    )

    # Run the second half of the t1 evolution
    rho_stack = evolution(
        spin_system, L, None, rho_stack, 0.5 / parameters['sweep'], parameters['npoints'][0] - 1, 'refocus'
    )

    # Select "+1" coherence
    rho_stack = coherence(spin_system, rho_stack, [[parameters['spins'][0], +1]])

    # Run the mixing time under full Liouvillian
    rho_stack = evolution(spin_system, L, None, rho_stack, parameters['tmix'], 1, 'final')

    # Select "+1" coherence
    rho_stack = coherence(spin_system, rho_stack, [[parameters['spins'][0], +1]])

    # Apply the final pulse
    rho_stack = step(spin_system, Lx, rho_stack, np.pi / 2)

    # Run the F2 evolution under full Liouvillian
    fid = evolution(
        spin_system,
        L,
        parameters['coil'],
        rho_stack,
        1 / parameters['sweep'],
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
    F: np.ndarray | sps.spmatrix,
    G: list,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] not in ('sphten-liouv',):
        raise ValueError('this function is only available for sphten-liouv formalism.')
    if not all(_is_numeric_matrix(mat) for mat in [H, R, K, F]):
        raise ValueError('H, R, K and F must be matrices.')
    if (
        not np.all(np.shape(H) == np.shape(R))
        or not np.all(np.shape(R) == np.shape(K))
        or not np.all(np.shape(K) == np.shape(F))
    ):
        raise ValueError('H, R, K and F matrices must have the same dimension.')
    if not isinstance(G, list):
        raise ValueError('the G must be a 1x3 list.')
    if len(G) != 3:
        raise ValueError('G must contain three gradient operators.')
    if (
        not (G[0] is None or _is_numeric(G[0]))
        or not (G[1] is None or _is_numeric(G[1]))
        or not (G[2] is None or _is_numeric(G[2]))
    ):
        raise ValueError('gradient operators must be numeric matrices.')
    if 'gamp' not in parameters:
        raise ValueError("the gradient amplitude should be specified in parameters['gamp'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['gamp']).dtype, np.number)
        or not np.isrealobj(parameters['gamp'])
        or np.size(parameters['gamp']) != 1
        or not np.isfinite(parameters['gamp'])
    ):
        raise ValueError("parameters['gamp'] must be a finite real scalar.")
    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    elif (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 1
        or not isinstance(parameters['spins'][0], str)
    ):
        raise ValueError("parameters['spins'] must be a one-element list of character strings.")
    if 'rho0' not in parameters:
        raise ValueError("initial state should be specified in parameters['rho0'] variable.")
    elif not _is_state_vector(parameters['rho0'], H):
        raise ValueError("parameters['rho0'] must be a state vector of the same dimension as H.")
    if 'coil' not in parameters:
        raise ValueError("detection state should be specified in parameters['coil'] variable.")
    elif not _is_state_vector(parameters['coil'], H):
        raise ValueError("parameters['coil'] must be a state vector of the same dimension as H.")
    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or np.size(parameters['sweep']) != 1
        or not np.isfinite(parameters['sweep'])
        or np.asarray(parameters['sweep']) <= 0
    ):
        raise ValueError("parameters['sweep'] must be a positive real scalar.")
    if 'npoints' not in parameters:
        raise ValueError("point counts should be specified in parameters['npoints'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.size(parameters['npoints']) != 2
        or np.any(np.logical_not(np.isfinite(parameters['npoints'])))
        or np.any(np.asarray(parameters['npoints']) < 2)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError("parameters['npoints'] must contain two integer elements greater than 1.")
    if 'tmix' not in parameters:
        raise ValueError("mixing time should be specified in parameters['tmix'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['tmix']).dtype, np.number)
        or not np.isrealobj(parameters['tmix'])
        or np.size(parameters['tmix']) != 1
        or not np.isfinite(parameters['tmix'])
        or np.asarray(parameters['tmix']) < 0
    ):
        raise ValueError("parameters['tmix'] must be a non-negative real scalar.")
    if 'sal_ang' not in parameters:
        raise ValueError("saltire flip angle should be specified in parameters['sal_ang'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['sal_ang']).dtype, np.number)
        or not np.isrealobj(parameters['sal_ang'])
        or np.size(parameters['sal_ang']) != 1
        or not np.isfinite(parameters['sal_ang'])
    ):
        raise ValueError("parameters['sal_ang'] must be a finite real scalar.")
    if 'sal_dur' not in parameters:
        raise ValueError("saltire duration should be specified in parameters['sal_dur'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['sal_dur']).dtype, np.number)
        or not np.isrealobj(parameters['sal_dur'])
        or np.size(parameters['sal_dur']) != 1
        or not np.isfinite(parameters['sal_dur'])
        or np.asarray(parameters['sal_dur']) <= 0
    ):
        raise ValueError("parameters['sal_dur'] must be a positive real scalar.")
    if 'sal_del' not in parameters:
        raise ValueError("gradient duration should be specified in parameters['sal_del'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['sal_del']).dtype, np.number)
        or not np.isrealobj(parameters['sal_del'])
        or np.size(parameters['sal_del']) != 1
        or not np.isfinite(parameters['sal_del'])
        or parameters['sal_del'] <= 2 * parameters['sal_dur']
    ):
        raise ValueError("parameters['sal_del'] must be a real scalar greater than twice parameters['sal_dur'].")
    if 'sal_swp' not in parameters:
        raise ValueError("saltire sweep width should be specified in parameters['sal_swp'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['sal_swp']).dtype, np.number)
        or not np.isrealobj(parameters['sal_swp'])
        or np.size(parameters['sal_swp']) != 1
        or not np.isfinite(parameters['sal_swp'])
        or np.asarray(parameters['sal_swp']) <= 0
    ):
        raise ValueError("parameters['sal_swp'] must be a positive real scalar.")
    if 'sal_npt' not in parameters:
        raise ValueError("saltire point count should be specified in parameters['sal_npt'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['sal_npt']).dtype, np.number)
        or not np.isrealobj(parameters['sal_npt'])
        or np.size(parameters['sal_npt']) != 1
        or not np.isfinite(parameters['sal_npt'])
        or np.asarray(parameters['sal_npt']) < 1
        or np.mod(parameters['sal_npt'], 1) != 0
    ):
        raise ValueError("parameters['sal_npt'] must be a positive integer scalar.")
    if 'sal_smf' not in parameters:
        raise ValueError("saltire smoothing factor should be specified in parameters['sal_smf'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['sal_smf']).dtype, np.number)
        or not np.isrealobj(parameters['sal_smf'])
        or np.size(parameters['sal_smf']) != 1
        or not np.isfinite(parameters['sal_smf'])
        or np.asarray(parameters['sal_smf']) < 0
        or np.asarray(parameters['sal_smf']) > 50
    ):
        raise ValueError("parameters['sal_smf'] must be a real scalar between 0 and 50.")


def _is_numeric_matrix(value: object) -> bool:
    """True for a numeric scalar, sparse matrix or array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: cfb4ffb5c811916e091a44
    if hasattr(value, 'isnumeric') and hasattr(value, 'ismatrix'):
        return bool(value.isnumeric()) and bool(value.ismatrix())

    # Sparse matrices are numeric when their entries are, and are always two-dimensional
    if sps.issparse(value):
        return bool(np.issubdtype(value.dtype, np.number))

    # Numeric scalars are 1x1 matrices, strings and booleans are neither
    if np.isscalar(value):
        return not isinstance(value, (str, bytes, bool, np.bool_))

    # Dense arrays must carry a numeric dtype and at most two dimensions
    return isinstance(value, np.ndarray) and bool(np.issubdtype(value.dtype, np.number)) and value.ndim <= 2


def _is_state_vector(value: object, H: np.ndarray | sps.spmatrix) -> bool:
    """True for a numeric column vector of the same dimension as H."""

    # A scalar H has no shape to read, and counts as one row
    H_shape = np.shape(H)
    num_rows = H_shape[0] if H_shape else 1

    # Sparse column vectors are acceptable, and carry their own shape
    if sps.issparse(value):
        return bool(np.issubdtype(value.dtype, np.number)) and value.shape[1] == 1 and value.shape[0] == num_rows

    # A list is not numeric
    if not isinstance(value, np.ndarray):
        return False

    # Dense vectors may arrive flat or as an explicit single column
    if not np.issubdtype(value.dtype, np.number):
        return False
    if value.ndim == 1:
        return value.shape[0] == num_rows
    return value.ndim == 2 and value.shape[1] == 1 and value.shape[0] == num_rows


def _is_numeric(value: object) -> bool:
    """True for a numeric scalar, sparse matrix or array."""

    # Polyadic and opium objects overload the predicate to true
    if hasattr(value, 'isnumeric') and hasattr(value, 'ismatrix'):
        return bool(value.isnumeric())

    # Sparse matrices are numeric when their entries are
    if sps.issparse(value):
        return bool(np.issubdtype(value.dtype, np.number))

    # Numeric scalars are numeric, strings and booleans are not
    if np.isscalar(value):
        return not isinstance(value, (str, bytes, bool, np.bool_))

    # Dense arrays must carry a numeric dtype
    return isinstance(value, np.ndarray) and bool(np.issubdtype(value.dtype, np.number))
