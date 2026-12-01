"""
Three-pulse DEER/PELDOR pulse sequence. The sequence uses soft
pulses computed with the Fokker-Planck formalism.

Syntax:

    echo_stack = deer_3p_soft_deer(spin_system, parameters, H, R, K)

Parameters:

    parameters['pulse_frq']  - frequencies for the three pulses, Hz

    parameters['pulse_pwr']  - power levels for the three pulses, rad/s

    parameters['pulse_dur']  - durations for the three pulses, seconds

    parameters['pulse_phi']  - initial phases for the three pulses, radians

    parameters['pulse_rnk']  - Fokker-Planck ranks for the three pulses

    parameters['p1_p3_gap']  - time between the first and the third
                               pulses, seconds

    parameters['p2_nsteps']  - number of second pulse positions in the
                               interval between the first and the third
                               pulse

    parameters['echo_time']  - time to sample around the expected echo
                               position

    parameters['echo_npts']  - number of points in the echo
                               discretization

    parameters['rho0']       - initial state

    parameters['coil']       - detection state

    parameters['method']     - soft pulse propagation method, 'expv'
                               for Krylov propagation, 'expm' for
                               exponential propagation, 'evolution'
                               for Spinach evolution function

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    echo_stack  - DEER echo stack, a matrix with p2_nsteps echoes
                  with echo_npts points each

Note: for the method, start with 'expm', change to 'expv' if the
      calculation runs out of memory, and use 'evolution' as the
      last resort.

Note: simulated echoes tend to be sharp and hard to catch because
      simulation does not have distributions in experimental
      parameters. Fourier transforming the echo prior to integration
      is recommended.

Note: the time in the DEER trace refers to the second pulse insertion
      point, after end of the first pulse.

Translated from deer_3p_soft_deer.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=deer_3p_soft_deer.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import evolution, operator, shaped_pulse_af, sim2liouv, spin


def deer_3p_soft_deer(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Three-pulse DEER/PELDOR with soft pulses (Fokker-Planck)."""

    # Move into adjoint representation if needed
    spin_system, parameters, H, R, K = sim2liouv(spin_system, parameters, H, R, K)

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Electron pulse operators
    Ep = operator(spin_system, 'L+', parameters['spins'][0])
    Ex = (Ep + Ep.conj().T) / 2
    Ey = (Ep - Ep.conj().T) / 2j

    # Frequency offsets
    pulse_frq = (
        -spin_system['inter']['magnet'] * spin('E')[1] / (2 * np.pi)
        - np.array(parameters['pulse_frq'])
        - parameters['offset']
    )

    # First pulse
    rho, _, _ = shaped_pulse_af(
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

    # Evolution
    stepsize = parameters['p1_p3_gap'] / parameters['p2_nsteps']
    rho_stack = evolution(spin_system, L, None, rho, stepsize, parameters['p2_nsteps'], 'trajectory')

    # Second pulse
    rho_stack, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Ex,
        Ey,
        rho_stack,
        pulse_frq[1],
        parameters['pulse_pwr'][1],
        parameters['pulse_dur'][1],
        parameters['pulse_phi'][1],
        parameters['pulse_rnk'][1],
        parameters['method'],
    )

    # Evolution (refocus)
    rho_refocus = evolution(spin_system, L, None, rho_stack[:, ::-1], stepsize, parameters['p2_nsteps'], 'refocus')

    # A sparse answer assigns into the full stack
    rho_stack[:, ::-1] = rho_refocus.toarray() if sps.issparse(rho_refocus) else rho_refocus

    # Third pulse
    rho_stack, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Ex,
        Ey,
        rho_stack,
        pulse_frq[2],
        parameters['pulse_pwr'][2],
        parameters['pulse_dur'][2],
        parameters['pulse_phi'][2],
        parameters['pulse_rnk'][2],
        parameters['method'],
    )

    # Evolve to the edge of the echo window
    echo_location = (
        parameters['p1_p3_gap']
        + parameters['pulse_dur'][0] / 2
        + parameters['pulse_dur'][1]
        - parameters['echo_time'] / 2
    )
    rho_stack = evolution(spin_system, L, None, rho_stack, echo_location, 1, 'final')

    # Detect the echo
    echo_stepsize = parameters['echo_time'] / parameters['echo_npts']
    echo_stack = evolution(
        spin_system, L, parameters['coil'], rho_stack, echo_stepsize, parameters['echo_npts'], 'observable'
    )

    return echo_stack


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
        or np.size(parameters['pulse_frq']) != 3
    ):
        raise ValueError("parameters['pulse_frq'] must have three real elements.")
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
        or np.size(parameters['pulse_pwr']) != 3
        or np.any(np.asarray(parameters['pulse_pwr']) <= 0)
    ):
        raise ValueError("parameters['pulse_pwr'] must have three positive real elements.")
    if 'pulse_dur' not in parameters:
        raise ValueError("pulse durations must be specified in parameters['pulse_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_dur']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_dur'])
        or np.size(parameters['pulse_dur']) != 3
        or np.any(np.asarray(parameters['pulse_dur']) <= 0)
    ):
        raise ValueError("parameters['pulse_dur'] must have three positive real elements.")
    if 'pulse_phi' not in parameters:
        raise ValueError("pulse phases must be specified in parameters['pulse_phi'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_phi']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_phi'])
        or np.size(parameters['pulse_phi']) != 3
    ):
        raise ValueError("parameters['pulse_phi'] must have three real elements.")
    if 'pulse_rnk' not in parameters:
        raise ValueError("pulse grid ranks must be specified in parameters['pulse_rnk'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_rnk']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_rnk'])
        or np.size(parameters['pulse_rnk']) != 3
        or np.any(np.mod(parameters['pulse_rnk'], 1) != 0)
    ):
        raise ValueError("parameters['pulse_rnk'] must have three integer real elements.")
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
    if 'echo_time' not in parameters:
        raise ValueError("width of the echo window must be specified in parameters['echo_time'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['echo_time']).dtype, np.number)
        or not np.isrealobj(parameters['echo_time'])
        or not (np.size(parameters['echo_time']) == 1)
        or np.asarray(parameters['echo_time']) <= 0
    ):
        raise ValueError("parameters['echo_time'] must be a positive real scalar.")
    if 'echo_npts' not in parameters:
        raise ValueError("number of points in the echo must be specified in parameters['echo_npts'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['echo_npts']).dtype, np.number)
        or not np.isrealobj(parameters['echo_npts'])
        or not (np.size(parameters['echo_npts']) == 1)
        or np.asarray(parameters['echo_npts']) < 1
        or np.mod(parameters['echo_npts'], 1) != 0
    ):
        raise ValueError("parameters['echo_npts'] must be a positive real integer.")
    if 'p1_p3_gap' not in parameters:
        raise ValueError("p1-p3 time gap must be specified in parameters['p1_p3_gap'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['p1_p3_gap']).dtype, np.number)
        or not np.isrealobj(parameters['p1_p3_gap'])
        or not (np.size(parameters['p1_p3_gap']) == 1)
        or np.asarray(parameters['p1_p3_gap']) <= 0
    ):
        raise ValueError("parameters['p1_p3_gap'] must be a positive real scalar.")
    if 'p2_nsteps' not in parameters:
        raise ValueError("number of points in the trace must be specified in parameters['p2_nsteps'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['p2_nsteps']).dtype, np.number)
        or not np.isrealobj(parameters['p2_nsteps'])
        or not (np.size(parameters['p2_nsteps']) == 1)
        or np.asarray(parameters['p2_nsteps']) < 1
        or np.mod(parameters['p2_nsteps'], 1) != 0
    ):
        raise ValueError("parameters['p2_nsteps'] must be a positive real integer.")
