"""
Slice selection diagnostics function. Executes a shaped pulse on
the user-supplied 1D phantom and records a 1D image.

Syntax:

    fid = slice_select_1d(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F.

Parameters:

    parameters['ss_grad_amp'] - the amplitude of slice selection
                                gradient, T/m

    parameters['rf_frq_list'] - a vector of RF frequencies at each
                                pulse slice, Hz

    parameters['rf_amp_list'] - a vector of RF amplitudes at each
                                pulse slice, rad/s

    parameters['rf_dur_list'] - a vector of pulse slice durations,
                                in seconds

    parameters['rf_phi']      - pulse phase at time zero

    parameters['max_rank']    - maximum rank in the Fokker-Planck
                                pulse operator (2 is usually enough)

Outputs:

    fid - k-space signal, run an FT to get the image

Translated from slice_select_1d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=slice_select_1d.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, evolution, shaped_pulse_af, basic_1d_hard


def slice_select_1d(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Slice selection diagnostics with shaped pulse and 1D imaging."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Compose Liouvillian
    L = H + F + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Lx = sps.kron(sps.eye(npts_prod, format='csc'), (Lp + Lp.conj().T) / 2)
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j)

    # Slice selection pulse
    parameters['rho0'], _, _ = shaped_pulse_af(
        spin_system,
        L + parameters['ss_grad_amp'] * G[0],
        Lx,
        Ly,
        parameters['rho0'],
        parameters['rf_frq_list'],
        parameters['rf_amp_list'],
        parameters['rf_dur_list'],
        parameters['rf_phi'],
        parameters['max_rank'],
    )

    # Rephasing gradient
    parameters['rho0'] = evolution(
        spin_system,
        L - parameters['ss_grad_amp'] * G[0],
        None,
        parameters['rho0'],
        np.sum(parameters['rf_dur_list']) / 2,
        1,
        'final',
    )

    # Call to hard imaging
    fid = basic_1d_hard(spin_system, parameters, H, R, K, G, F)

    return fid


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
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available in sphten-liouv formalism.')
    if (
        not (isinstance(H, np.ndarray) or sps.issparse(H))
        or not (isinstance(R, np.ndarray) or sps.issparse(R))
        or not (isinstance(K, np.ndarray) or sps.issparse(K))
        or not (isinstance(F, np.ndarray) or sps.issparse(F))
        or not (np.ndim(H) <= 2)
        or not (np.ndim(R) <= 2)
        or not (np.ndim(K) <= 2)
        or not (np.ndim(F) <= 2)
    ):
        raise ValueError('H,R,K,F arguments must be matrices.')
    if (
        not np.all(np.shape(H) == np.shape(R))
        or not np.all(np.shape(R) == np.shape(K))
        or not np.all(np.shape(K) == np.shape(F))
    ):
        raise ValueError('H,R,K,F matrices must have the same dimension.')
    if not isinstance(G, list) or len(G) < 1:
        raise ValueError('the G argument must be a list with at least one gradient operator.')
    if 'spins' not in parameters:
        raise ValueError("parameters['spins'] field must be present.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) == 0
        or any(not isinstance(name, str) for name in parameters['spins'])
    ):
        raise ValueError("parameters['spins'] must be a nonempty list of character strings.")
    if 'npts' not in parameters:
        raise ValueError("parameters['npts'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['npts']).dtype, np.number)
        or not np.isrealobj(parameters['npts'])
        or not (np.size(parameters['npts']) == 1)
        or np.asarray(parameters['npts']) < 1
        or np.mod(parameters['npts'], 1) != 0
    ):
        raise ValueError("parameters['npts'] must be a positive integer.")
    if 'rho0' not in parameters:
        raise ValueError("parameters['rho0'] field must be present.")
    if not np.issubdtype(np.asarray(parameters['rho0']).dtype, np.number):
        raise ValueError("parameters['rho0'] must be numeric.")
    if 'ss_grad_amp' not in parameters:
        raise ValueError("gradient amplitude must be specified in parameters['ss_grad_amp'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['ss_grad_amp']).dtype, np.number)
        or not np.isrealobj(parameters['ss_grad_amp'])
        or not (np.size(parameters['ss_grad_amp']) == 1)
    ):
        raise ValueError("parameters['ss_grad_amp'] must be a real scalar.")
    if 'rf_frq_list' not in parameters:
        raise ValueError("parameters['rf_frq_list'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['rf_frq_list']).dtype, np.number)
        or not np.isrealobj(parameters['rf_frq_list'])
        or not (np.ndim(parameters['rf_frq_list']) <= 1)
    ):
        raise ValueError("parameters['rf_frq_list'] must be a real vector.")
    if 'rf_amp_list' not in parameters:
        raise ValueError("parameters['rf_amp_list'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['rf_amp_list']).dtype, np.number)
        or not np.isrealobj(parameters['rf_amp_list'])
        or not (np.ndim(parameters['rf_amp_list']) <= 1)
    ):
        raise ValueError("parameters['rf_amp_list'] must be a real vector.")
    if 'rf_dur_list' not in parameters:
        raise ValueError("parameters['rf_dur_list'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['rf_dur_list']).dtype, np.number)
        or not np.isrealobj(parameters['rf_dur_list'])
        or not (np.ndim(parameters['rf_dur_list']) <= 1)
        or np.any(np.asarray(parameters['rf_dur_list']) <= 0)
    ):
        raise ValueError("parameters['rf_dur_list'] must be a positive real vector.")
    if 'rf_phi' not in parameters:
        raise ValueError("parameters['rf_phi'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['rf_phi']).dtype, np.number)
        or not np.isrealobj(parameters['rf_phi'])
        or not (np.size(parameters['rf_phi']) == 1)
    ):
        raise ValueError("parameters['rf_phi'] must be a real scalar.")
    if 'max_rank' not in parameters:
        raise ValueError("parameters['max_rank'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['max_rank']).dtype, np.number)
        or not np.isrealobj(parameters['max_rank'])
        or not (np.size(parameters['max_rank']) == 1)
        or np.asarray(parameters['max_rank']) < 1
        or np.mod(parameters['max_rank'], 1) != 0
    ):
        raise ValueError("parameters['max_rank'] must be a positive integer.")
    if np.size(parameters['rf_frq_list']) != np.size(parameters['rf_amp_list']) or np.size(
        parameters['rf_amp_list']
    ) != np.size(parameters['rf_dur_list']):
        raise ValueError(
            "parameters['rf_frq_list'], parameters['rf_amp_list'], and "
            "parameters['rf_dur_list'] must have the same number of elements."
        )
