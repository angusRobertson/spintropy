"""
DPFGSE signal suppression, based on Equation 3 from the paper by
Stott et al. (https://doi.org/10.1006/jmre.1997.1110). Syntax:

    fid = dpfgse_suppress(spin_system, parameters, H, R, K, G, F)

Parameters:

    parameters['g_amp']       - amplitudes of the two gradients, T/m

    parameters['g_dur']       - gradient duration, seconds

    parameters['rf_frq_list'] - soft pulse parameters that will
    parameters['rf_amp_list']   be passed to shaped_pulse_af
    parameters['rf_dur_list']   function
    parameters['rf_phi']
    parameters['max_rank']

    parameters['sweep']       - detection sweep width, Hz

    parameters['npoints']     - number of points in the fid

    parameters['offset']      - transmitter and receiver offset, Hz

Outputs:

    fid - free induction decay of what is effectively a
          1D pulse-acquire NMR experiment

Notes: at least a hundred points are required in the spatial
       dimension; increase until the answer stops changing.

Translated from dpfgse_suppress.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    p.lally@soton.ac.uk
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dpfgse_suppress.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, isnumeric, operator, step, evolution, shaped_pulse_af


@add_citation('Stott1997', 'DPFGSE selective 1D NOE')
def dpfgse_suppress(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """DPFGSE signal suppression experiment."""

    # Check consistency
    _grumble(parameters)

    # Compose Liouvillian
    L = H + F + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', '1H')
    npts_prod = int(np.prod(parameters['npts']))
    Lx = sps.kron(sps.eye(npts_prod, format='csc'), (Lp + Lp.conj().T) / 2)
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j)

    # Hard 90 on everything
    rho = step(spin_system, Ly, parameters['rho0'], np.pi / 2)

    # Gradient
    rho = step(spin_system, L + parameters['g_amp'][0] * G[0], rho, parameters['g_dur'])

    # Soft 180 on user-specified frequency
    rho, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Lx,
        Ly,
        rho,
        parameters['rf_frq_list'] - parameters['offset'],
        parameters['rf_amp_list'],
        parameters['rf_dur_list'],
        parameters['rf_phi'],
        parameters['max_rank'],
        'expv',
    )

    # Hard 180 on everything
    rho = step(spin_system, Ly, rho, -np.pi)

    # Gradients
    rho = step(spin_system, L + parameters['g_amp'][0] * G[0], rho, parameters['g_dur'])
    rho = step(spin_system, L + parameters['g_amp'][1] * G[0], rho, parameters['g_dur'])

    # Soft 180 on user-specified frequency
    rho, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Lx,
        Ly,
        rho,
        parameters['rf_frq_list'] - parameters['offset'],
        parameters['rf_amp_list'],
        parameters['rf_dur_list'],
        parameters['rf_phi'],
        parameters['max_rank'],
        'expv',
    )

    # Hard 180 on everything
    rho = step(spin_system, Ly, rho, -np.pi)

    # Gradient
    rho = step(spin_system, L + parameters['g_amp'][1] * G[0], rho, parameters['g_dur'])

    # Run the evolution and watch the coil state
    fid = evolution(
        spin_system, L, parameters['coil'], rho, 1.0 / parameters['sweep'], parameters['npoints'] - 1, 'observable'
    )

    return fid


def _grumble(parameters: dict) -> None:
    """Consistency enforcement."""
    if 'rho0' not in parameters:
        raise ValueError("parameters['rho0'] field must be present.")
    if not isnumeric(parameters['rho0']):
        raise ValueError("parameters['rho0'] must be numeric.")
    if 'coil' not in parameters:
        raise ValueError("parameters['coil'] field must be present.")
    if not isnumeric(parameters['coil']):
        raise ValueError("parameters['coil'] must be numeric.")
    if 'npts' not in parameters:
        raise ValueError("parameters['npts'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['npts']).dtype, np.number)
        or not np.isrealobj(parameters['npts'])
        or not (np.ndim(parameters['npts']) <= 1)
        or np.any(np.asarray(parameters['npts']) < 1)
        or np.any(np.mod(parameters['npts'], 1) != 0)
    ):
        raise ValueError("parameters['npts'] must be a vector of positive integers.")
    if 'offset' not in parameters:
        raise ValueError("parameters['offset'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['offset']).dtype, np.number)
        or not np.isrealobj(parameters['offset'])
        or not (np.size(parameters['offset']) == 1)
    ):
        raise ValueError("parameters['offset'] must be a real scalar.")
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
    if 'sweep' not in parameters:
        raise ValueError("parameters['sweep'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not (np.size(parameters['sweep']) == 1)
        or np.asarray(parameters['sweep']) <= 0
    ):
        raise ValueError("parameters['sweep'] must be a positive real scalar.")
    if 'npoints' not in parameters:
        raise ValueError("parameters['npoints'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or not (np.size(parameters['npoints']) == 1)
        or np.asarray(parameters['npoints']) < 1
        or np.mod(parameters['npoints'], 1) != 0
    ):
        raise ValueError("parameters['npoints'] must be a positive integer.")
    if 'g_amp' not in parameters:
        raise ValueError("gradient amplitudes should be provided in parameters['g_amp'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['g_amp']).dtype, np.number)
        or not np.isrealobj(parameters['g_amp'])
        or not (np.ndim(parameters['g_amp']) <= 1)
        or np.size(parameters['g_amp']) != 2
    ):
        raise ValueError("parameters['g_amp'] must be a vector with two real numbers.")
    if 'g_dur' not in parameters:
        raise ValueError("gradient duration should be provided in parameters['g_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['g_dur']).dtype, np.number)
        or not np.isrealobj(parameters['g_dur'])
        or not (np.size(parameters['g_dur']) == 1)
        or np.asarray(parameters['g_dur']) < 0
    ):
        raise ValueError("parameters['g_dur'] must be a non-negative real number.")
    if np.size(parameters['rf_frq_list']) != np.size(parameters['rf_amp_list']) or np.size(
        parameters['rf_amp_list']
    ) != np.size(parameters['rf_dur_list']):
        raise ValueError(
            "parameters['rf_frq_list'], parameters['rf_amp_list'], and "
            "parameters['rf_dur_list'] must have the same number of elements."
        )
