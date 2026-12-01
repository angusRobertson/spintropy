"""
Spin echo pulse sequence.

Syntax:

    fid = spin_echo(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F.

Parameters:

    parameters['g_amp']      - the amplitude of gradient T/m

    parameters['g_step_dur'] - time step duration

    parameters['g_n_steps']  - number of time steps

Outputs:

    fid - the time domain echo signal

Translated from spin_echo.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spin_echo.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, step, evolution


def spin_echo(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Spin echo pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Assemble the Liouvillian
    L = H + F + 1j * R + 1j * K

    # Make pulse operators
    Hp = operator(spin_system, 'L+', parameters['spins'][0])
    Hy = sps.kron(sps.eye(int(np.prod(parameters['npts'])), format='csc'), (Hp - Hp.conj().T) / 2j)

    # Hard 90-degree pulse
    rho = step(spin_system, Hy, parameters['rho0'], np.pi / 2)

    # Evolution under the X gradient
    rho = evolution(
        spin_system,
        L + parameters['g_amp'] * G[0],
        None,
        rho,
        parameters['g_step_dur'],
        parameters['g_n_steps'],
        'final',
    )

    # Hard 180-degree pulse
    rho = step(spin_system, Hy, rho, np.pi)

    # Detection under the X gradient
    fid = evolution(
        spin_system,
        L + parameters['g_amp'] * G[0],
        parameters['coil'],
        rho,
        parameters['g_step_dur'],
        2 * parameters['g_n_steps'],
        'observable',
    )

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
    if 'coil' not in parameters:
        raise ValueError("parameters['coil'] field must be present.")
    if not np.issubdtype(np.asarray(parameters['coil']).dtype, np.number):
        raise ValueError("parameters['coil'] must be numeric.")
    if 'g_amp' not in parameters:
        raise ValueError("gradient amplitude must be specified in parameters['g_amp'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['g_amp']).dtype, np.number)
        or not np.isrealobj(parameters['g_amp'])
        or not (np.size(parameters['g_amp']) == 1)
    ):
        raise ValueError("parameters['g_amp'] must be a real scalar.")
    if 'g_step_dur' not in parameters:
        raise ValueError("gradient step duration must be specified in parameters['g_step_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['g_step_dur']).dtype, np.number)
        or not np.isrealobj(parameters['g_step_dur'])
        or not (np.size(parameters['g_step_dur']) == 1)
        or np.asarray(parameters['g_step_dur']) <= 0
    ):
        raise ValueError("parameters['g_step_dur'] must be a positive real scalar.")
    if 'g_n_steps' not in parameters:
        raise ValueError("number of gradient steps must be specified in parameters['g_n_steps'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['g_n_steps']).dtype, np.number)
        or not np.isrealobj(parameters['g_n_steps'])
        or not (np.size(parameters['g_n_steps']) == 1)
        or np.mod(parameters['g_n_steps'], 1) != 0
        or np.asarray(parameters['g_n_steps']) < 1
    ):
        raise ValueError("parameters['g_n_steps'] must be a positive real integer.")
