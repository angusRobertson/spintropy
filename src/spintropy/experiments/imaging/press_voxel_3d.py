"""
Voxel selection diagnostics function for 3D PRESS sequences.
Returns the sample excitation profile.

Syntax:

    phan = press_voxel_3d(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F.

Parameters:

    parameters['ss_grad_amp'] - the three amplitudes of slice selection
                                gradient, T/m

    parameters['rf_frq_list'] - list of three vectors of RF frequencies
                                at each pulse slice, Hz

    parameters['rf_amp_list'] - list of three vectors of RF amplitudes
                                at each pulse slice, rad/s

    parameters['rf_dur_list'] - list of three vectors of pulse slice
                                durations, in seconds

    parameters['rf_phi']      - list of three pulse phases at time zero

    parameters['max_rank']    - list of three maximum ranks in the
                                Fokker-Planck pulse operator (2 is
                                usually enough)

Outputs:

    phan - the excitation profile imprinted into a 3D phantom.

Notes: add 'polyadic' to sys['enable'], or this will crash your computer.

Translated from press_voxel_3d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=press_voxel_3d.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import Opium, Polyadic, operator, state, coherence, evolution, shaped_pulse_af, fpl2phan


def press_voxel_3d(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Voxel selection diagnostics for 3D PRESS sequences."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Compose Liouvillian
    L = H + F + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Lx = Polyadic([[Opium(npts_prod, 1), (Lp + Lp.conj().T) / 2]])
    Ly = Polyadic([[Opium(npts_prod, 1), (Lp - Lp.conj().T) / 2j]])

    # Override input with uniform initial condition
    Lz = state(spin_system, 'Lz', parameters['spins'][0])
    rho = sps.kron(np.ones((npts_prod, 1)), Lz)

    # X slice selection pulse
    rho, _, _ = shaped_pulse_af(
        spin_system,
        L + parameters['ss_grad_amp'][0] * G[0],
        Lx,
        Ly,
        rho,
        parameters['rf_frq_list'][0],
        parameters['rf_amp_list'][0],
        parameters['rf_dur_list'][0],
        parameters['rf_phi'][0],
        parameters['max_rank'][0],
    )

    # X rephasing gradient
    rho = evolution(
        spin_system,
        L - parameters['ss_grad_amp'][0] * G[0],
        None,
        rho,
        np.sum(parameters['rf_dur_list'][0]) / 2,
        1,
        'final',
    )

    # Isolate single-quantum
    rho = coherence(spin_system, rho, [[parameters['spins'][0], 1]])

    # Y slice selection pulse (scaled down to 90 degrees)
    rho, _, _ = shaped_pulse_af(
        spin_system,
        L + parameters['ss_grad_amp'][1] * G[1],
        Lx,
        Ly,
        rho,
        parameters['rf_frq_list'][1],
        parameters['rf_amp_list'][1],
        parameters['rf_dur_list'][1] / 2,
        parameters['rf_phi'][1],
        parameters['max_rank'][1],
    )

    # Y rephasing gradient
    rho = evolution(
        spin_system,
        L - parameters['ss_grad_amp'][1] * G[1],
        None,
        rho,
        np.sum(parameters['rf_dur_list'][1]) / 4,
        1,
        'final',
    )

    # Isolate zero-quantum
    rho = coherence(spin_system, rho, [[parameters['spins'][0], 0]])

    # Z slice selection pulse (scaled down to 90 degrees)
    rho, _, _ = shaped_pulse_af(
        spin_system,
        L + parameters['ss_grad_amp'][2] * G[2],
        Lx,
        Ly,
        rho,
        parameters['rf_frq_list'][2],
        parameters['rf_amp_list'][2],
        parameters['rf_dur_list'][2] / 2,
        parameters['rf_phi'][2],
        parameters['max_rank'][2],
    )

    # Z rephasing gradient
    rho = evolution(
        spin_system,
        L - parameters['ss_grad_amp'][2] * G[2],
        None,
        rho,
        np.sum(parameters['rf_dur_list'][2]) / 4,
        1,
        'final',
    )

    # Isolate single-quantum
    rho = coherence(spin_system, rho, [[parameters['spins'][0], 1]])

    # Get the phantom
    Lp_state = state(spin_system, 'L+', parameters['spins'][0])
    phan = np.abs(fpl2phan(rho, Lp_state, parameters['npts']))

    return phan


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available in sphten-liouv and zeeman-liouv formalisms.')
    if not _is_numeric_matrix(H) or not _is_numeric_matrix(R) or not _is_numeric_matrix(K) or not _is_numeric_matrix(F):
        raise ValueError('H,R,K,F arguments must be matrices.')
    if (
        not np.all(np.shape(H) == np.shape(R))
        or not np.all(np.shape(R) == np.shape(K))
        or not np.all(np.shape(K) == np.shape(F))
    ):
        raise ValueError('H,R,K,F matrices must have the same dimension.')
    if not isinstance(G, list) or len(G) < 3:
        raise ValueError('the G argument must be a list with at least three gradient operators.')
    if 'spins' not in parameters:
        raise ValueError("parameters['spins'] field must be present.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) == 0
        or not all(isinstance(spin, str) for spin in parameters['spins'])
    ):
        raise ValueError("parameters['spins'] must be a nonempty list of character strings.")
    if 'npts' not in parameters:
        raise ValueError("parameters['npts'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['npts']).dtype, np.number)
        or not np.isrealobj(parameters['npts'])
        or np.size(parameters['npts']) != 3
        or np.any(np.asarray(parameters['npts']) < 1)
        or np.any(np.mod(parameters['npts'], 1) != 0)
    ):
        raise ValueError("parameters['npts'] must be a vector of three positive integers.")
    if 'ss_grad_amp' not in parameters:
        raise ValueError("gradient amplitude must be specified in parameters['ss_grad_amp'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['ss_grad_amp']).dtype, np.number)
        or not np.isrealobj(parameters['ss_grad_amp'])
        or np.size(parameters['ss_grad_amp']) != 3
    ):
        raise ValueError("parameters['ss_grad_amp'] must be a vector of three real numbers.")
    if 'rf_frq_list' not in parameters:
        raise ValueError("parameters['rf_frq_list'] field must be present.")
    if (
        not isinstance(parameters['rf_frq_list'], list)
        or len(parameters['rf_frq_list']) != 3
        or any(not _is_real_numeric(x) or not _is_vector(x) for x in parameters['rf_frq_list'])
    ):
        raise ValueError("parameters['rf_frq_list'] must be a list of three real vectors.")
    if 'rf_amp_list' not in parameters:
        raise ValueError("parameters['rf_amp_list'] field must be present.")
    if (
        not isinstance(parameters['rf_amp_list'], list)
        or len(parameters['rf_amp_list']) != 3
        or any(not _is_real_numeric(x) or not _is_vector(x) for x in parameters['rf_amp_list'])
    ):
        raise ValueError("parameters['rf_amp_list'] must be a list of three real vectors.")
    if 'rf_dur_list' not in parameters:
        raise ValueError("parameters['rf_dur_list'] field must be present.")
    if (
        not isinstance(parameters['rf_dur_list'], list)
        or len(parameters['rf_dur_list']) != 3
        or any(
            not _is_real_numeric(x) or not _is_vector(x) or np.any(_dense(x) <= 0) for x in parameters['rf_dur_list']
        )
    ):
        raise ValueError("parameters['rf_dur_list'] must be a list of three positive real vectors.")
    if 'rf_phi' not in parameters:
        raise ValueError("parameters['rf_phi'] field must be present.")
    if (
        not isinstance(parameters['rf_phi'], list)
        or len(parameters['rf_phi']) != 3
        or any(not _is_real_numeric(x) or not _is_scalar(x) for x in parameters['rf_phi'])
    ):
        raise ValueError("parameters['rf_phi'] must be a list of three real scalars.")
    if 'max_rank' not in parameters:
        raise ValueError("parameters['max_rank'] field must be present.")
    if (
        not isinstance(parameters['max_rank'], list)
        or len(parameters['max_rank']) != 3
        or any(
            not _is_real_numeric(x) or not _is_scalar(x) or np.any(_dense(x) < 1) or np.any(np.mod(_dense(x), 1) != 0)
            for x in parameters['max_rank']
        )
    ):
        raise ValueError("parameters['max_rank'] must be a list of three positive integers.")
    for n in range(3):
        if (
            _dense(parameters['rf_frq_list'][n]).size != _dense(parameters['rf_amp_list'][n]).size
            or _dense(parameters['rf_amp_list'][n]).size != _dense(parameters['rf_dur_list'][n]).size
        ):
            raise ValueError(
                'RF frequency, amplitude, and duration lists must match within each slice-selection pulse.'
            )


def _is_numeric_matrix(a: object) -> bool:
    """True for a numeric matrix: a scalar, a sparse matrix or an array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: 221e58b1b1a2ccb5f6c298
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


def _is_real_numeric(a: object) -> bool:
    """True for a number, numeric array or sparse matrix of a real numeric type."""

    # Strings and booleans are not numeric
    if isinstance(a, (str, bytes, bool, np.bool_)):
        return False

    # Lists and tuples are not numeric arrays
    if not isinstance(a, (int, float, np.number, np.ndarray)) and not sps.issparse(a):
        return False

    # A number, a numeric array or a sparse matrix with a real numeric type
    dtype = a.dtype if sps.issparse(a) else np.asarray(a).dtype
    return bool(np.issubdtype(dtype, np.number)) and not np.issubdtype(dtype, np.complexfloating)


def _is_vector(a: object) -> bool:
    """True for a vector: one by N or N by one, which includes a scalar, or one-dimensional."""
    shape = np.shape(a)
    return len(shape) <= 1 or (len(shape) == 2 and 1 in shape)


def _is_scalar(a: object) -> bool:
    """True for exactly one element."""
    return int(np.prod(np.shape(a))) == 1


def _dense(a: object) -> np.ndarray:
    """The values of a number, an array or a sparse matrix, as a dense array."""
    return a.toarray() if sps.issparse(a) else np.asarray(a)
