"""
2D PRESS (voxel selective NMR) pulse sequence.

Syntax:

    fid = press_2d(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F.

Parameters:

    parameters['ss_grad_amp'] - the two amplitudes of slice selection
                                gradient, T/m

    parameters['rf_frq_list'] - list of two vectors of RF frequencies
                                at each pulse slice, Hz

    parameters['rf_amp_list'] - list of two vectors of RF amplitudes
                                at each pulse slice, rad/s

    parameters['rf_dur_list'] - list of two vectors of pulse slice
                                durations, in seconds

    parameters['rf_phi']      - list of two pulse phases at time zero

    parameters['max_rank']    - list of two maximum ranks in the
                                Fokker-Planck pulse operator (2 is
                                usually enough)

    parameters['sp_grad_amp'] - crusher gradient amplitude, T/m

    parameters['sp_grad_dur'] - crusher gradient duration, seconds

Outputs:

    fid - free induction decay of the NMR spectrum

Translated from press_2d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=press_2d.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, evolution, shaped_pulse_af, acquire


def press_2d(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """2D PRESS (voxel selective NMR) pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Assemble the Liouvillian
    L = H + F + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Lx = sps.kron(sps.eye(npts_prod, format='csc'), (Lp + Lp.conj().T) / 2)
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j)

    # Slice selection 90 degree pulse
    parameters['rho0'], _, _ = shaped_pulse_af(
        spin_system,
        L + parameters['ss_grad_amp'][0] * G[0],
        Lx,
        Ly,
        parameters['rho0'],
        parameters['rf_frq_list'][0],
        parameters['rf_amp_list'][0],
        parameters['rf_dur_list'][0],
        np.asarray(parameters['rf_phi'][0]).item(),
        int(np.asarray(parameters['max_rank'][0]).item()),
    )

    # Rephasing gradient
    parameters['rho0'] = evolution(
        spin_system,
        L - parameters['ss_grad_amp'][0] * G[0],
        None,
        parameters['rho0'],
        np.sum(parameters['rf_dur_list'][0]) / 2,
        1,
        'final',
    )

    # Apply a crusher gradient
    parameters['rho0'] = evolution(
        spin_system,
        L + parameters['sp_grad_amp'] * (G[0] + G[1]),
        None,
        parameters['rho0'],
        parameters['sp_grad_dur'],
        1,
        'final',
    )

    # Slice selection 180 degree pulse
    parameters['rho0'], _, _ = shaped_pulse_af(
        spin_system,
        L + parameters['ss_grad_amp'][1] * G[1],
        Lx,
        Ly,
        parameters['rho0'],
        parameters['rf_frq_list'][1],
        2 * np.asarray(parameters['rf_amp_list'][1]),
        parameters['rf_dur_list'][1],
        np.asarray(parameters['rf_phi'][1]).item(),
        int(np.asarray(parameters['max_rank'][1]).item()),
    )

    # Apply a crusher gradient
    parameters['rho0'] = evolution(
        spin_system,
        L + parameters['sp_grad_amp'] * (G[0] + G[1]),
        None,
        parameters['rho0'],
        parameters['sp_grad_dur'],
        1,
        'final',
    )

    # Acquisition
    fid = acquire(spin_system, parameters, H + F, R, K)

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
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available in sphten-liouv and zeeman-liouv formalisms.')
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
    if not isinstance(G, list) or len(G) < 2:
        raise ValueError('the G argument must be a list with at least two gradient operators.')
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
        or np.size(parameters['npts']) != 2
        or np.any(np.asarray(parameters['npts']) < 1)
        or np.any(np.mod(parameters['npts'], 1) != 0)
    ):
        raise ValueError("parameters['npts'] must be a vector of two positive integers.")
    if 'rho0' not in parameters:
        raise ValueError("parameters['rho0'] field must be present.")
    if not np.issubdtype(np.asarray(parameters['rho0']).dtype, np.number):
        raise ValueError("parameters['rho0'] must be numeric.")
    if 'ss_grad_amp' not in parameters:
        raise ValueError("gradient amplitude must be specified in parameters['ss_grad_amp'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['ss_grad_amp']).dtype, np.number)
        or not np.isrealobj(parameters['ss_grad_amp'])
        or np.size(parameters['ss_grad_amp']) != 2
    ):
        raise ValueError("parameters['ss_grad_amp'] must be a vector of two real numbers.")
    if 'rf_frq_list' not in parameters:
        raise ValueError("parameters['rf_frq_list'] field must be present.")
    if (
        not isinstance(parameters['rf_frq_list'], list)
        or len(parameters['rf_frq_list']) != 2
        or np.any(
            [
                not np.issubdtype(np.asarray(x).dtype, np.number) or not np.isrealobj(x) or not (np.ndim(x) <= 1)
                for x in parameters['rf_frq_list']
            ]
        )
    ):
        raise ValueError("parameters['rf_frq_list'] must be a list of two real vectors.")
    if 'rf_amp_list' not in parameters:
        raise ValueError("parameters['rf_amp_list'] field must be present.")
    if (
        not isinstance(parameters['rf_amp_list'], list)
        or len(parameters['rf_amp_list']) != 2
        or np.any(
            [
                not np.issubdtype(np.asarray(x).dtype, np.number) or not np.isrealobj(x) or not (np.ndim(x) <= 1)
                for x in parameters['rf_amp_list']
            ]
        )
    ):
        raise ValueError("parameters['rf_amp_list'] must be a list of two real vectors.")
    if 'rf_dur_list' not in parameters:
        raise ValueError("parameters['rf_dur_list'] field must be present.")
    if (
        not isinstance(parameters['rf_dur_list'], list)
        or len(parameters['rf_dur_list']) != 2
        or np.any(
            [
                not np.issubdtype(np.asarray(x).dtype, np.number)
                or not np.isrealobj(x)
                or not (np.ndim(x) <= 1)
                or np.any(np.asarray(x) <= 0)
                for x in parameters['rf_dur_list']
            ]
        )
    ):
        raise ValueError("parameters['rf_dur_list'] must be a list of two positive real vectors.")
    if 'rf_phi' not in parameters:
        raise ValueError("parameters['rf_phi'] field must be present.")
    if (
        not isinstance(parameters['rf_phi'], list)
        or len(parameters['rf_phi']) != 2
        or np.any(
            [
                not np.issubdtype(np.asarray(x).dtype, np.number) or not np.isrealobj(x) or not (np.size(x) == 1)
                for x in parameters['rf_phi']
            ]
        )
    ):
        raise ValueError("parameters['rf_phi'] must be a list of two real scalars.")
    if 'max_rank' not in parameters:
        raise ValueError("parameters['max_rank'] field must be present.")
    if (
        not isinstance(parameters['max_rank'], list)
        or len(parameters['max_rank']) != 2
        or np.any(
            [
                not np.issubdtype(np.asarray(x).dtype, np.number)
                or not np.isrealobj(x)
                or not (np.size(x) == 1)
                or np.asarray(x) < 1
                or np.mod(x, 1) != 0
                for x in parameters['max_rank']
            ]
        )
    ):
        raise ValueError("parameters['max_rank'] must be a list of two positive integers.")
    if 'sp_grad_amp' not in parameters:
        raise ValueError("crusher gradient amplitude must be specified in parameters['sp_grad_amp'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['sp_grad_amp']).dtype, np.number)
        or not np.isrealobj(parameters['sp_grad_amp'])
        or not (np.size(parameters['sp_grad_amp']) == 1)
    ):
        raise ValueError("parameters['sp_grad_amp'] must be a real scalar.")
    if 'sp_grad_dur' not in parameters:
        raise ValueError("crusher gradient duration must be specified in parameters['sp_grad_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['sp_grad_dur']).dtype, np.number)
        or not np.isrealobj(parameters['sp_grad_dur'])
        or not (np.size(parameters['sp_grad_dur']) == 1)
        or np.asarray(parameters['sp_grad_dur']) <= 0
    ):
        raise ValueError("parameters['sp_grad_dur'] must be a positive real scalar.")
    for n in range(2):
        if np.size(parameters['rf_frq_list'][n]) != np.size(parameters['rf_amp_list'][n]) or np.size(
            parameters['rf_amp_list'][n]
        ) != np.size(parameters['rf_dur_list'][n]):
            raise ValueError(
                'RF frequency, amplitude, and duration lists must match within each slice-selection pulse.'
            )
