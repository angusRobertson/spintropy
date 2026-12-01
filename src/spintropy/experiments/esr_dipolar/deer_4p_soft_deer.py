"""
Four-pulse DEER/PELDOR pulse sequence. The sequence uses soft
pulses computed with the Fokker-Planck formalism. Syntax:

    echo_stack = deer_4p_soft_deer(spin_system, parameters, H, R, K)

Parameters:

    parameters['pulse_frq']  - frequencies for the four
                               pulses, Hz

    parameters['pulse_pwr']  - power levels for the four
                               pulses, rad/s

    parameters['pulse_dur']  - durations for the four
                               pulses, seconds

    parameters['pulse_phi']  - initial phases for the four
                               pulses, radians

    parameters['pulse_rnk']  - Fokker-Planck ranks for the
                               four pulses

    parameters['p1_p2_gap']  - time between the end of the
                               first and the start of the
                               second pulse, seconds

    parameters['p2_p4_gap']  - time between the end of the
                               second the start of the third
                               pulse, seconds

    parameters['p3_nsteps']  - number of third pulse posi-
                               tions in the interval between
                               the first echo and the fourth
                               pulse

    parameters['echo_time']  - time to sample around the ex-
                               pected second echo position

    parameters['echo_npts']  - number of points in the second
                               echo discretization

    parameters['rho0']       - initial state

    parameters['coil']       - detection state

    parameters['spins']      - irradiated spins, normally ['E']

    parameters['method']     - soft puse propagation method,
                               'expv' for Krylov propagation,
                               'expm' for exponential propa-
                               gation, 'evolution' for Spin-
                               ach evolution function

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    echo_stack  - DEER echo stack, a matrix with p3_nsteps echoes
                  with echo_npts points each

Note: for the method, start with 'expm', change to 'expv' if the
      calculation runs out of memory, and use 'evolution' as the
      last resort.

Note: simulated echoes tend to be sharp and hard to catch becau-
      se simulation does not have distributions in experimental
      parameters. Fourier transforming the echo prior to integ-
      ration is recommended.

Note: the time in the DEER trace refers to the third pulse inser-
      tion point, after end of the second pulse.

Translated from deer_4p_soft_deer.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=deer_4p_soft_deer.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import evolution, operator, shaped_pulse_af, sim2liouv, spin


def deer_4p_soft_deer(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Four-pulse DEER/PELDOR with soft pulses (Fokker-Planck)."""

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
    rho = evolution(
        spin_system,
        L,
        None,
        rho,
        parameters['p1_p2_gap'],
        1,
        'final',
    )

    # Second pulse
    rho, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Ex,
        Ey,
        rho,
        pulse_frq[1],
        parameters['pulse_pwr'][1],
        parameters['pulse_dur'][1],
        parameters['pulse_phi'][1],
        parameters['pulse_rnk'][1],
        parameters['method'],
    )

    # Evolution
    rho = evolution(
        spin_system,
        L,
        None,
        rho,
        parameters['p1_p2_gap'] + parameters['pulse_dur'][0] / 2,
        1,
        'final',
    )

    # Evolution (trajectory for pump pulse scanning)
    stepsize = (parameters['p2_p4_gap'] - parameters['p1_p2_gap']) / parameters['p3_nsteps']
    rho = evolution(
        spin_system,
        L,
        None,
        rho,
        stepsize,
        parameters['p3_nsteps'],
        'trajectory',
    )

    # Third pulse
    rho, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Ex,
        Ey,
        rho,
        pulse_frq[2],
        parameters['pulse_pwr'][2],
        parameters['pulse_dur'][2],
        parameters['pulse_phi'][2],
        parameters['pulse_rnk'][2],
        parameters['method'],
    )

    # Evolution (refocus)
    rho_refocus = evolution(spin_system, L, None, rho[:, ::-1], stepsize, parameters['p3_nsteps'], 'refocus')

    # A sparse answer assigns into the full stack
    rho[:, ::-1] = rho_refocus.toarray() if sps.issparse(rho_refocus) else rho_refocus

    # Fourth pulse
    rho, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Ex,
        Ey,
        rho,
        pulse_frq[3],
        parameters['pulse_pwr'][3],
        parameters['pulse_dur'][3],
        parameters['pulse_phi'][3],
        parameters['pulse_rnk'][3],
        parameters['method'],
    )

    # Evolve to the start of the echo
    echo_location = (
        (parameters['p2_p4_gap'] - parameters['p1_p2_gap']) + parameters['pulse_dur'][2] - parameters['echo_time'] / 2
    )
    rho = evolution(
        spin_system,
        L,
        None,
        rho,
        echo_location,
        1,
        'final',
    )

    # Sample the echo
    echo_stepsize = parameters['echo_time'] / parameters['echo_npts']
    echo_stack = evolution(
        spin_system, L, parameters['coil'], rho, echo_stepsize, parameters['echo_npts'], 'observable'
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

    for mat in [H, R, K]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
    if H.shape != R.shape or R.shape != K.shape:
        raise ValueError('H, R and K matrices must have the same dimension.')
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available in Liouville space.')

    if 'pulse_frq' not in parameters:
        raise ValueError("pulse frequencies must be specified in parameters['pulse_frq'] field.")
    pf = np.asarray(parameters['pulse_frq'])
    if not np.isrealobj(pf) or pf.size != 4:
        raise ValueError("parameters['pulse_frq'] must have four real elements.")

    if 'pulse_pwr' not in parameters:
        raise ValueError("pulse powers must be specified in parameters['pulse_pwr'] field.")
    pp = np.asarray(parameters['pulse_pwr'])
    if not np.isrealobj(pp) or pp.size != 4 or np.any(pp <= 0):
        raise ValueError("parameters['pulse_pwr'] must have four positive real elements.")

    if 'pulse_dur' not in parameters:
        raise ValueError("pulse durations must be specified in parameters['pulse_dur'] field.")
    pd = np.asarray(parameters['pulse_dur'])
    if not np.isrealobj(pd) or pd.size != 4 or np.any(pd <= 0):
        raise ValueError("parameters['pulse_dur'] must have four positive real elements.")

    if 'pulse_phi' not in parameters:
        raise ValueError("pulse phases must be specified in parameters['pulse_phi'] field.")
    pphi = np.asarray(parameters['pulse_phi'])
    if not np.isrealobj(pphi) or pphi.size != 4:
        raise ValueError("parameters['pulse_phi'] must have four real elements.")

    if 'pulse_rnk' not in parameters:
        raise ValueError("pulse grid ranks must be specified in parameters['pulse_rnk'] field.")
    pr = np.asarray(parameters['pulse_rnk'])
    if not np.isrealobj(pr) or pr.size != 4 or np.any(pr % 1 != 0):
        raise ValueError("parameters['pulse_rnk'] must have four integer real elements.")

    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'method' not in parameters:
        raise ValueError("shaped pulse simulation method must be specified in parameters['method'] field.")

    if 'offset' not in parameters:
        raise ValueError("receiver offset must be specified in parameters['offset'] field.")
    off = parameters['offset']
    if not np.isreal(off) or not np.isscalar(off) or not np.isfinite(off):
        raise ValueError("parameters['offset'] must be a finite real scalar.")

    if 'spins' not in parameters:
        raise ValueError("irradiated spins must be specified in parameters['spins'] field.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 1
        or not isinstance(parameters['spins'][0], str)
    ):
        raise ValueError("parameters['spins'] must be a one-element list of character strings.")

    if 'echo_time' not in parameters:
        raise ValueError("width of the echo window must be specified in parameters['echo_time'] field.")
    et = parameters['echo_time']
    if not np.isreal(et) or not np.isscalar(et) or not np.isfinite(et) or et <= 0:
        raise ValueError("parameters['echo_time'] must be a finite positive real scalar.")

    if 'echo_npts' not in parameters:
        raise ValueError("number of points in the echo must be specified in parameters['echo_npts'] field.")
    en = parameters['echo_npts']
    if not np.isreal(en) or not np.isscalar(en) or en < 1 or en % 1 != 0:
        raise ValueError("parameters['echo_npts'] must be a positive real integer.")

    if 'p1_p2_gap' not in parameters:
        raise ValueError("p1-p2 time gap must be specified in parameters['p1_p2_gap'] field.")
    pg12 = parameters['p1_p2_gap']
    if not np.isreal(pg12) or not np.isscalar(pg12) or not np.isfinite(pg12) or pg12 <= 0:
        raise ValueError("parameters['p1_p2_gap'] must be a finite positive real scalar.")

    if 'p2_p4_gap' not in parameters:
        raise ValueError("p2-p4 time gap must be specified in parameters['p2_p4_gap'] field.")
    pg24 = parameters['p2_p4_gap']
    if not np.isreal(pg24) or not np.isscalar(pg24) or not np.isfinite(pg24) or pg24 <= 0:
        raise ValueError("parameters['p2_p4_gap'] must be a finite positive real scalar.")

    if pg24 <= pg12:
        raise ValueError("parameters['p2_p4_gap'] must exceed parameters['p1_p2_gap'].")

    echo_start = (pg24 - pg12) + np.asarray(parameters['pulse_dur']).ravel()[2] - et / 2
    if not np.isfinite(echo_start) or echo_start < 0:
        raise ValueError('the echo window must start at a non-negative finite time.')

    if 'p3_nsteps' not in parameters:
        raise ValueError("number of points in the trace must be specified in parameters['p3_nsteps'] field.")
    pn = parameters['p3_nsteps']
    if not np.isreal(pn) or not np.isscalar(pn) or pn < 1 or pn % 1 != 0:
        raise ValueError("parameters['p3_nsteps'] must be a positive real integer.")
