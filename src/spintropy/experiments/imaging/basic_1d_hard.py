"""
Basic 1D imaging sequence with a hard pulse.

Syntax:

    fid = basic_1d_hard(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F. Parameters:

    parameters['ro_grad_amp']  - readout gradient amplitude, T/m

    parameters['sweep']        - detection sweep width, Hz

    parameters['npoints']      - number of points in the fid

    parameters['offset']       - transmitter and receiver offset, Hz

Outputs:

    fid - free induction decay that should be Fourier transformed
          to obtain the image

Translated from basic_1d_hard.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=basic_1d_hard.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, step, evolution, acquire


def basic_1d_hard(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Basic 1D imaging sequence with a hard pulse."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Assemble the Liouvillian
    L = H + F + 1j * R + 1j * K

    # Make pulse operators
    Hp = operator(spin_system, 'L+', parameters['spins'][0])
    Hy = sps.kron(sps.eye(int(np.prod(parameters['npts'])), format='csc'), (Hp - Hp.conj().T) / 2j)
    Hx = sps.kron(sps.eye(int(np.prod(parameters['npts'])), format='csc'), (Hp + Hp.conj().T) / 2)

    # Hard 90-degree pulse
    parameters['rho0'] = step(spin_system, Hy, parameters['rho0'], np.pi / 2)

    # Echo time
    parameters['rho0'] = evolution(
        spin_system, L, None, parameters['rho0'], 0.5 / parameters['sweep'], parameters['npoints'], 'final'
    )

    # Hard 180-degree pulse
    parameters['rho0'] = step(spin_system, Hx, parameters['rho0'], np.pi)

    # Pre-phasing gradient
    parameters['rho0'] = evolution(
        spin_system,
        L - parameters['ro_grad_amp'] * G[0],
        None,
        parameters['rho0'],
        0.5 / parameters['sweep'],
        parameters['npoints'],
        'final',
    )

    # Acquisition under a gradient
    L_acq = L + parameters['ro_grad_amp'] * G[0]
    dim = L_acq.shape[0]
    fid = acquire(spin_system, parameters, L_acq, sps.csr_matrix((dim, dim)), sps.csr_matrix((dim, dim)))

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
    for name, mat in [('H', H), ('R', R), ('K', K), ('F', F)]:
        if not (isinstance(mat, (np.ndarray, sps.spmatrix))):
            raise ValueError('H, R, K, F arguments must be matrices.')
    if not (H.shape == R.shape == K.shape == F.shape):
        raise ValueError('H, R, K, F matrices must have the same dimension.')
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
        or np.size(parameters['npts']) != 1
        or np.asarray(parameters['npts']) < 1
        or np.mod(parameters['npts'], 1) != 0
    ):
        raise ValueError("parameters['npts'] must be a positive integer.")
    if 'npoints' not in parameters:
        raise ValueError("parameters['npoints'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.size(parameters['npoints']) != 1
        or not np.all(np.isfinite(parameters['npoints']))
        or np.asarray(parameters['npoints']) < 1
        or np.mod(parameters['npoints'], 1) != 0
    ):
        raise ValueError("parameters['npoints'] must be a finite positive integer.")
    if 'sweep' not in parameters:
        raise ValueError("parameters['sweep'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or np.size(parameters['sweep']) != 1
        or np.asarray(parameters['sweep']) <= 0
    ):
        raise ValueError("parameters['sweep'] must be a positive real scalar.")
    if 'rho0' not in parameters:
        raise ValueError("parameters['rho0'] field must be present.")
    if not sps.issparse(parameters['rho0']) and not np.issubdtype(np.asarray(parameters['rho0']).dtype, np.number):
        raise ValueError("parameters['rho0'] must be numeric.")
    if 'ro_grad_amp' not in parameters:
        raise ValueError("readout gradient amplitude must be specified in parameters['ro_grad_amp'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['ro_grad_amp']).dtype, np.number)
        or not np.isrealobj(parameters['ro_grad_amp'])
        or np.size(parameters['ro_grad_amp']) != 1
    ):
        raise ValueError("parameters['ro_grad_amp'] must be a real scalar.")
