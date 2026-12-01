"""
PSYCHE pure-shift NMR pulse sequence.

Syntax:

    fid = psyche(spin_system, parameters, H, R, K, G, F)

Parameters:

    parameters['rho0']           initial state

    parameters['coil']           detection state

    parameters['spins']          nuclei on which the sequence runs

    parameters['g_amp']          gradient amplitude (T/m)

    parameters['dims']           size of the sample (m)

    parameters['npts']           number of discretisation points in the grid

    parameters['npoints']        numbers of points in the two dimensions,
                                 a two-element vector [F1, F2]

    parameters['diff']           diffusion constant (m^2/s)

    parameters['delta']          gradient evolution delay on either side
                                 of the hard 180-degree pulse (s)

    parameters['timestep1']      time step of the F1 evolution (s)

    parameters['timestep2']      time step of the F2 evolution (s)

    parameters['pulsenpoints']   number of discretisation points in the
                                 chirp pulse waveform

    parameters['duration']       duration of each of the two chirp
                                 pulses of the PSYCHE element (s)

    parameters['bandwidth']      chirp sweep bandwidth around zero
                                 frequency (Hz)

    parameters['smfactor']       chirp smoothing parameter, see the
                                 header of chirp_pulse

    parameters['chirptype']      chirp waveform type, see the header
                                 of chirp_pulse

    parameters['beta']           flip angle of the PSYCHE element,
                                 degrees

    H                            Fokker-Planck Hamiltonian, received
                                 from the imaging context

    R                            Fokker-Planck relaxation superoperator,
                                 received from the imaging context

    K                            Fokker-Planck kinetics superoperator,
                                 received from the imaging context

    G                            Fokker-Planck gradient superoperators,
                                 received from the imaging context

    F                            Fokker-Planck diffusion and flow super-
                                 operator, received from the context

Outputs:

    fid - a PSYCHE free induction decay as a 2D array

Translated from psyche.m

MATLAB implementation author(s):

    mohammadali.foroozandeh@chem.ox.ac.uk
    mariagrazia.concilio@sjtu.edu.cn

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=psyche.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, step, evolution, coherence, chirp_pulse, shaped_pulse_xy


def psyche(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """PSYCHE pure-shift NMR pulse sequence."""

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
        parameters['pulsenpoints'],
        parameters['duration'],
        parameters['bandwidth'],
        parameters['smfactor'],
        parameters['chirptype'],
    )

    # Compute chirp RF amplitudes
    if parameters['chirptype'] == 'saltire':
        rfbeta = (parameters['beta'] / 360) * np.sqrt(2 * parameters['bandwidth'] / parameters['duration'])
    else:
        q_beta = -(2 * np.log(np.cos(np.radians(parameters['beta'])) / 2 + 1 / 2)) / np.pi
        rfbeta = (
            np.sqrt(parameters['duration'] * parameters['bandwidth'] * q_beta / (2 * np.pi)) / parameters['duration']
        )

    # Calibrate chirps
    norm_factor = np.max(Cx)
    Cx = Cx / norm_factor
    Cy = Cy / norm_factor
    Cx = 2 * np.pi * rfbeta * Cx
    Cy = 2 * np.pi * rfbeta * Cy

    # Apply the first pulse
    rho = step(spin_system, Lx, parameters['rho0'], np.pi / 2)

    # Run the first half of the t1 evolution
    rho_stack = evolution(
        spin_system, L, None, rho, parameters['timestep1'] / 2, parameters['npoints'][0] - 1, 'trajectory'
    )

    # Select "+1" coherence
    rho_stack = coherence(spin_system, rho_stack, [[parameters['spins'][0], +1]])

    # Evolve for the delta period
    rho_stack = evolution(spin_system, L + parameters['g_amp'] * G[0], None, rho_stack, parameters['delta'], 1, 'final')

    # Apply the hard 180 pulse
    rho_stack = step(spin_system, Lx, rho_stack, np.pi)

    # Evolve for the delta period
    rho_stack = evolution(spin_system, L + parameters['g_amp'] * G[0], None, rho_stack, parameters['delta'], 1, 'final')

    # Select "-1" coherence
    rho_stack = coherence(spin_system, rho_stack, [[parameters['spins'][0], -1]])

    # Apply the 1st pulse of the PSYCHE element
    durations = np.ones(len(Cx)) * parameters['duration'] / len(Cx)
    rho_stack, _, _ = shaped_pulse_xy(
        spin_system, L + parameters['g_amp'] * G[0], [Lx, Ly], [Cx, +Cy], durations, rho_stack, 'expv-pwc'
    )

    # Select "0" coherence
    rho_stack = coherence(spin_system, rho_stack, [[parameters['spins'][0], 0]])

    # Apply the 2nd pulse of the PSYCHE element
    rho_stack, _, _ = shaped_pulse_xy(
        spin_system, L + parameters['g_amp'] * G[0], [Lx, Ly], [Cx, -Cy], durations, rho_stack, 'expv-pwc'
    )

    # Select "+1" coherence
    rho_stack = coherence(spin_system, rho_stack, [[parameters['spins'][0], +1]])

    # Run the second half of the t1 evolution
    rho_stack = evolution(
        spin_system, L, None, rho_stack, parameters['timestep1'] / 2, parameters['npoints'][0] - 1, 'refocus'
    )

    # Run the F2 evolution
    fid = evolution(
        spin_system,
        L,
        parameters['coil'],
        rho_stack,
        parameters['timestep2'],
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
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available for sphten-liouv formalism.')
    for mat in [H, R, K, F]:
        if not _is_numeric_matrix(mat):
            raise ValueError('H, R, K and F must be matrices.')
    if not (np.shape(H) == np.shape(R) == np.shape(K) == np.shape(F)):
        raise ValueError('H, R, K and F matrices must have the same dimension.')
    if not isinstance(G, list):
        raise ValueError('the G must be a 1x3 cell array.')
    if len(G) != 3:
        raise ValueError('G must contain three gradient operators.')
    if (
        not (G[0] is None or _is_numeric(G[0]))
        or not (G[1] is None or _is_numeric(G[1]))
        or not (G[2] is None or _is_numeric(G[2]))
    ):
        raise ValueError('gradient operators must be numeric matrices.')
    if 'g_amp' not in parameters:
        raise ValueError('the gradient amplitude should be specified in parameters["g_amp"] variable.')
    elif not _is_finite_real_scalar(parameters['g_amp']):
        raise ValueError('parameters["g_amp"] must be a finite real scalar.')
    if 'dims' not in parameters:
        raise ValueError('sample dimension should be specified in parameters["dims"] variable.')
    elif not _is_finite_real_scalar(parameters['dims']) or parameters['dims'] <= 0:
        raise ValueError('parameters["dims"] must be a positive real scalar.')
    if 'npts' not in parameters:
        raise ValueError('number of spin packets should be specified in parameters["npts"] variable.')
    elif not _is_positive_integer_scalar(parameters['npts']):
        raise ValueError('parameters["npts"] must be a positive integer scalar.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif not isinstance(parameters['spins'], list) or len(parameters['spins']) != 1:
        raise ValueError('parameters["spins"] must be a one-element cell array of character strings.')
    elif not isinstance(parameters['spins'][0], str):
        raise ValueError('parameters["spins"] must be a one-element cell array of character strings.')
    if 'diff' not in parameters:
        raise ValueError('the diffusion coefficient should be specified in parameters["diff"] variable.')
    elif not _is_finite_real_scalar(parameters['diff']) or parameters['diff'] < 0:
        raise ValueError('parameters["diff"] must be a non-negative real scalar.')
    if 'rho0' not in parameters:
        raise ValueError('initial state should be specified in parameters["rho0"] variable.')
    elif not _is_state_vector(parameters['rho0'], H):
        raise ValueError('parameters["rho0"] must be a state vector of the same dimension as H.')
    if 'coil' not in parameters:
        raise ValueError('detection state should be specified in parameters["coil"] variable.')
    elif not _is_state_vector(parameters['coil'], H):
        raise ValueError('parameters["coil"] must be a state vector of the same dimension as H.')
    if 'npoints' not in parameters:
        raise ValueError('point counts should be specified in parameters["npoints"] variable.')
    else:
        npoints = np.asarray(parameters['npoints'])
        if (
            not np.issubdtype(npoints.dtype, np.number)
            or not np.isrealobj(npoints)
            or npoints.size != 2
            or not np.all(np.isfinite(npoints))
            or np.any(npoints < 2)
            or np.any(np.mod(npoints, 1) != 0)
        ):
            raise ValueError('parameters["npoints"] must contain two integer elements greater than 1.')
    if 'pulsenpoints' not in parameters:
        raise ValueError('chirp pulse point count should be specified in parameters["pulsenpoints"] variable.')
    elif not _is_positive_integer_scalar(parameters['pulsenpoints']):
        raise ValueError('parameters["pulsenpoints"] must be a positive integer scalar.')
    if 'duration' not in parameters:
        raise ValueError('pulse duration should be specified in parameters["duration"] variable.')
    elif not _is_finite_real_scalar(parameters['duration']) or parameters['duration'] <= 0:
        raise ValueError('parameters["duration"] must be a positive real scalar.')
    if 'bandwidth' not in parameters:
        raise ValueError('pulse bandwidth should be specified in parameters["bandwidth"] variable.')
    elif not _is_finite_real_scalar(parameters['bandwidth']) or parameters['bandwidth'] <= 0:
        raise ValueError('parameters["bandwidth"] must be a positive real scalar.')
    if 'smfactor' not in parameters:
        raise ValueError('chirp smoothing factor should be specified in parameters["smfactor"] variable.')
    elif not _is_finite_real_scalar(parameters['smfactor']):
        raise ValueError('parameters["smfactor"] must be a finite real scalar.')
    if 'chirptype' not in parameters:
        raise ValueError('chirp type should be specified in parameters["chirptype"] variable.')
    elif not isinstance(parameters['chirptype'], str) or parameters['chirptype'] not in [
        'wurst',
        'wurst-adaptive',
        'smoothed',
        'smoothed-adaptive',
        'saltire',
        'saltire-adaptive',
    ]:
        raise ValueError('parameters["chirptype"] must be a supported chirp pulse type.')
    if 'beta' not in parameters:
        raise ValueError('flip angle should be specified in parameters["beta"] variable.')
    elif not _is_finite_real_scalar(parameters['beta']):
        raise ValueError('parameters["beta"] must be a finite real scalar.')
    if 'timestep1' not in parameters:
        raise ValueError('first evolution timestep should be specified in parameters["timestep1"] variable.')
    elif not _is_finite_real_scalar(parameters['timestep1']) or parameters['timestep1'] <= 0:
        raise ValueError('parameters["timestep1"] must be a positive real scalar.')
    if 'timestep2' not in parameters:
        raise ValueError('second evolution timestep should be specified in parameters["timestep2"] variable.')
    elif not _is_finite_real_scalar(parameters['timestep2']) or parameters['timestep2'] <= 0:
        raise ValueError('parameters["timestep2"] must be a positive real scalar.')
    if 'delta' not in parameters:
        raise ValueError('diffusion delay should be specified in parameters["delta"] variable.')
    elif not _is_finite_real_scalar(parameters['delta']) or parameters['delta'] < 0:
        raise ValueError('parameters["delta"] must be a non-negative real scalar.')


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


def _is_numeric_matrix(value: object) -> bool:
    """True for a numeric scalar, sparse matrix or array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: 0883e95f7f857bfd3fead3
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


def _is_finite_real_scalar(value) -> bool:
    """True for a one-element, finite, real numeric value."""

    # Refuse anything that is not a single real number
    arr = np.asarray(value)
    if not np.issubdtype(arr.dtype, np.number) or not np.isrealobj(arr) or arr.size != 1:
        return False

    # A NaN or an infinity is not an acceptable parameter
    return bool(np.isfinite(arr).all())


def _is_positive_integer_scalar(value) -> bool:
    """True for a one-element, finite, real, integer value of at least one."""

    # Reuse the scalar test, then require integrality and positivity
    if not _is_finite_real_scalar(value):
        return False
    arr = np.asarray(value)
    return bool(arr >= 1) and bool(np.mod(arr, 1) == 0)


def _is_state_vector(value: object, H: np.ndarray | sps.spmatrix) -> bool:
    """True for a numeric column vector of the same dimension as H."""

    # A scalar H has no shape to read, and counts as one row
    H_shape = np.shape(H)
    num_rows = H_shape[0] if H_shape else 1

    # Sparse column vectors are acceptable, and carry their own shape
    if sps.issparse(value):
        return value.shape[1] == 1 and value.shape[0] == num_rows

    # A list or a tuple is not numeric
    if not isinstance(value, np.ndarray):
        return False

    # Dense vectors may arrive flat or as an explicit single column
    if not np.issubdtype(value.dtype, np.number):
        return False
    if value.ndim == 1:
        return value.shape[0] == num_rows
    return value.ndim == 2 and value.shape[1] == 1 and value.shape[0] == num_rows
