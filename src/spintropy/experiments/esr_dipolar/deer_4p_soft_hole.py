"""
Pulse diagnostics for the four-pulse DEER/PELDOR pulse sequence.
This function shows how soft pulses affect the magnetisation of the
sample. It is a hypothetical experiment where a soft pulse specified
by the user is performed, immediately followed by an ideal pi/2 pulse
on all spins followed by infinite-bandwidth time-domain detection.

Syntax:

    fids = deer_4p_soft_hole(spin_system, parameters, H, R, K)

Parameters:

    parameters['pulse_frq']  - frequencies for the four pulses, Hz
    parameters['pulse_pwr']  - power levels for the four pulses, rad/s
    parameters['pulse_dur']  - durations for the four pulses, seconds
    parameters['pulse_phi']  - initial phases for the four pulses, radians
    parameters['pulse_rnk']  - Fokker-Planck ranks for the four pulses
    parameters['offset']     - receiver offset for time domain detection, Hz
    parameters['sweep']      - sweep width for time domain detection, Hz
    parameters['npoints']    - number of points in the free induction decay
    parameters['rho0']       - initial state
    parameters['coil']       - detection state
    parameters['method']     - soft pulse propagation method

    H  - Hamiltonian matrix, received from context function
    R  - relaxation superoperator, received from context function
    K  - kinetics superoperator, received from context function

Outputs:

    fids  - four free induction decays that should be apodised
            and Fourier transformed

Translated from deer_4p_soft_hole.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=deer_4p_soft_hole.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import acquire, operator, shaped_pulse_af, sim2liouv, spin, step


def deer_4p_soft_hole(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Pulse diagnostics for the four-pulse DEER/PELDOR sequence."""

    # Move into adjoint representation if needed
    spin_system, parameters, H, R, K = sim2liouv(spin_system, parameters, H, R, K)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Pulse operators
    Ep = operator(spin_system, 'L+', parameters['spins'][0])
    Ex = (Ep + Ep.conj().T) / 2
    Ey = (Ep - Ep.conj().T) / 2j

    # Frequency offsets
    pulse_frq = (
        -spin_system['inter']['magnet'] * spin('E')[1] / (2 * np.pi)
        - np.array(parameters['pulse_frq'])
        - parameters['offset']
    )

    # Soft pulses
    rho1, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Ex,
        Ey,
        parameters['rho0'],
        pulse_frq[0],
        parameters['pulse_pwr'][0],
        parameters['pulse_dur'][0],
        parameters['pulse_phi'][0],
        parameters['pulse_rnk'][0],
        parameters['method'],
    )
    rho2, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Ex,
        Ey,
        parameters['rho0'],
        pulse_frq[1],
        parameters['pulse_pwr'][1],
        parameters['pulse_dur'][1],
        parameters['pulse_phi'][1],
        parameters['pulse_rnk'][1],
        parameters['method'],
    )
    rho3, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Ex,
        Ey,
        parameters['rho0'],
        pulse_frq[2],
        parameters['pulse_pwr'][2],
        parameters['pulse_dur'][2],
        parameters['pulse_phi'][2],
        parameters['pulse_rnk'][2],
        parameters['method'],
    )
    rho4, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Ex,
        Ey,
        parameters['rho0'],
        pulse_frq[3],
        parameters['pulse_pwr'][3],
        parameters['pulse_dur'][3],
        parameters['pulse_phi'][3],
        parameters['pulse_rnk'][3],
        parameters['method'],
    )

    # Hard pulse: stack [rho1, rho2, rho3, rho4] and apply pi/2
    rho_stack = np.column_stack([rho1, rho2, rho3, rho4])
    parameters['rho0'] = step(spin_system, Ey, rho_stack, np.pi / 2)

    # Acquisition
    fids = acquire(spin_system, parameters, H, R, K)

    return fids


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""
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
        raise ValueError("pulse frequencies must be specified in parameters['pulse_frq'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_frq']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_frq'])
        or np.size(parameters['pulse_frq']) != 4
    ):
        raise ValueError("parameters['pulse_frq'] must have four real elements.")
    if 'offset' not in parameters:
        raise ValueError("receiver offset must be specified in parameters['offset'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['offset']).dtype, np.number)
        or not np.isrealobj(parameters['offset'])
        or not (np.size(parameters['offset']) == 1)
        or not np.isfinite(parameters['offset'])
    ):
        raise ValueError("parameters['offset'] must be a finite real scalar.")
    if 'pulse_pwr' not in parameters:
        raise ValueError("pulse powers must be specified in parameters['pulse_pwr'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_pwr'])
        or np.size(parameters['pulse_pwr']) != 4
        or np.any(np.asarray(parameters['pulse_pwr']) <= 0)
    ):
        raise ValueError("parameters['pulse_pwr'] must have four positive real elements.")
    if 'pulse_dur' not in parameters:
        raise ValueError("pulse durations must be specified in parameters['pulse_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_dur']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_dur'])
        or np.size(parameters['pulse_dur']) != 4
        or np.any(np.asarray(parameters['pulse_dur']) <= 0)
    ):
        raise ValueError("parameters['pulse_dur'] must have four positive real elements.")
    if 'pulse_phi' not in parameters:
        raise ValueError("pulse phases must be specified in parameters['pulse_phi'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_phi']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_phi'])
        or np.size(parameters['pulse_phi']) != 4
    ):
        raise ValueError("parameters['pulse_phi'] must have four real elements.")
    if 'pulse_rnk' not in parameters:
        raise ValueError("pulse grid ranks must be specified in parameters['pulse_rnk'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_rnk']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_rnk'])
        or np.size(parameters['pulse_rnk']) != 4
        or np.any(np.mod(parameters['pulse_rnk'], 1) != 0)
    ):
        raise ValueError("parameters['pulse_rnk'] must have four integer real elements.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'spins' not in parameters:
        raise ValueError("irradiated spins must be specified in parameters['spins'] field.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 1
        or not isinstance(parameters['spins'][0], str)
    ):
        raise ValueError("parameters['spins'] must be a one-element list of character strings.")
    if 'method' not in parameters:
        raise ValueError("shaped pulse simulation method must be specified in parameters['method'] field.")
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
