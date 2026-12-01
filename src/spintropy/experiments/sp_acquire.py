"""
Soft pulse followed by acquisition. The soft pulse is simulated
using the Fokker-Planck formalism.

Syntax:

    fid = sp_acquire(spin_system, parameters, H, R, K)

Parameters:

    parameters['pulse_frq']  - frequency of the soft pulse, relative
                               to the frequency of the current
                               rotating frame, Hz

    parameters['pulse_phi']  - phase of the soft pulse, rad

    parameters['pulse_pwr']  - power of the soft pulse, rad/s

    parameters['pulse_dur']  - duration of the soft pulse, s

    parameters['pulse_rnk']  - Fokker-Planck cut-off rank, a small
                               integer: start with 2 and increase
                               until the answer stops changing

    parameters['offset']     - transmitter / receiver offset for the
                               time domain pulses and detection,
                               relative to the current rotating
                               frame, Hz

    parameters['sweep']      - sweep width for time domain
                               detection, Hz

    parameters['npoints']    - number of points in the free
                               induction decay

    parameters['rho0']       - initial state

    parameters['coil']       - detection state

    parameters['method']     - soft pulse propagation method,
                               'expv' for Krylov propagation,
                               'expm' for exponential propagation,
                               'evolution' for Spinach evolution
                               function

Outputs:

    fid - dynamics of the coil state as a function of time

Translated from sp_acquire.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sp_acquire.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import acquire, operator, shaped_pulse_af, sim2liouv


def sp_acquire(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Soft pulse followed by FID acquisition.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary.
    parameters : dict
        Experiment parameters dictionary (see module docstring).
    H : ndarray or sparse matrix
        Hamiltonian matrix.
    R : ndarray or sparse matrix
        Relaxation superoperator.
    K : ndarray or sparse matrix
        Kinetics superoperator.

    Returns
    -------
    fid : ndarray
        Free induction decay after the soft pulse.
    """
    # Move into adjoint representation if needed
    spin_system, parameters, H, R, K = sim2liouv(spin_system, parameters, H, R, K)

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Pulse operators
    Ep = operator(spin_system, 'L+', parameters['spins'][0])
    Ep = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Ep)
    Ex = (Ep + Ep.conj().T) / 2
    Ey = (Ep - Ep.conj().T) / 2j

    # A soft pulse
    pulse_frq = parameters['pulse_frq'] - parameters['offset']
    parameters['rho0'], _, _ = shaped_pulse_af(
        spin_system,
        L,
        Ex,
        Ey,
        parameters['rho0'],
        pulse_frq,
        parameters['pulse_pwr'],
        parameters['pulse_dur'],
        parameters['pulse_phi'],
        parameters['pulse_rnk'],
        parameters['method'],
    )

    # Acquisition
    fid = acquire(spin_system, parameters, H, R, K)

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Input validation for sp_acquire."""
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
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available in Liouville space.')
    if 'pulse_frq' not in parameters:
        raise ValueError("pulse frequency must be specified in parameters['pulse_frq'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_frq']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_frq'])
        or np.size(parameters['pulse_frq']) != 1
    ):
        raise ValueError("parameters['pulse_frq'] must be a real scalar.")
    if 'pulse_pwr' not in parameters:
        raise ValueError("pulse power must be specified in parameters['pulse_pwr'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_pwr'])
        or np.size(parameters['pulse_pwr']) != 1
        or np.asarray(parameters['pulse_pwr']) < 0
    ):
        raise ValueError("parameters['pulse_pwr'] must be a non-negative real scalar.")
    if 'pulse_dur' not in parameters:
        raise ValueError("pulse duration must be specified in parameters['pulse_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_dur']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_dur'])
        or np.size(parameters['pulse_dur']) != 1
        or np.asarray(parameters['pulse_dur']) <= 0
    ):
        raise ValueError("parameters['pulse_dur'] must be a positive real scalar.")
    if 'pulse_phi' not in parameters:
        raise ValueError("pulse phase must be specified in parameters['pulse_phi'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_phi']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_phi'])
        or np.size(parameters['pulse_phi']) != 1
    ):
        raise ValueError("parameters['pulse_phi'] must be a real scalar.")
    if 'pulse_rnk' not in parameters:
        raise ValueError("pulse grid rank must be specified in parameters['pulse_rnk'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_rnk']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_rnk'])
        or np.size(parameters['pulse_rnk']) != 1
        or np.mod(parameters['pulse_rnk'], 1) != 0
        or np.asarray(parameters['pulse_rnk']) < 1
    ):
        raise ValueError("parameters['pulse_rnk'] must be a positive integer.")
    if 'spins' not in parameters:
        raise ValueError("irradiated spins must be specified in parameters['spins'] field.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 1
        or not isinstance(parameters['spins'][0], str)
    ):
        raise ValueError("parameters['spins'] must be a one-element list of character strings.")
    if 'offset' not in parameters:
        raise ValueError("transmitter offset must be specified in parameters['offset'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['offset']).dtype, np.number)
        or not np.isrealobj(parameters['offset'])
        or not (np.size(parameters['offset']) == 1)
    ):
        raise ValueError("parameters['offset'] must be a real scalar.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'method' not in parameters:
        raise ValueError("shaped pulse simulation method must be specified in parameters['method'] field.")
    if not isinstance(parameters['method'], str) or parameters['method'] not in ('expv', 'expm', 'evolution'):
        raise ValueError("parameters['method'] must be 'expv', 'expm', or 'evolution'.")
    if 'sweep' not in parameters:
        raise ValueError("width of the detection window must be specified in parameters['sweep'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not (np.size(parameters['sweep']) == 1)
        or np.asarray(parameters['sweep']) <= 0
    ):
        raise ValueError("parameters['sweep'] must be a positive real scalar.")
    if 'npoints' not in parameters:
        raise ValueError("number of points in the FID must be specified in parameters['npoints'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or not (np.size(parameters['npoints']) == 1)
        or np.asarray(parameters['npoints']) < 1
        or np.mod(parameters['npoints'], 1) != 0
    ):
        raise ValueError("parameters['npoints'] must be a positive real integer.")
