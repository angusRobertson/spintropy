"""
One nutation frequency of the RLC-circuit robustness benchmark: the parfor
loop body of the inner power level loop in distortions_figure_4_top.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The loop item is k, the power level. n is the index of the OUTER Q-factor
loop, which stays a serial for loop, and it crosses as a broadcast argument
because the body reads Q_bench[n].

This body is deliberately NOT shared with sat_scan_infidelity, which is
line-for-line parallel to this one outside the distortion: there the
distortion is one amp_tanh call taking a saturation factor, here it is two
RLC poles applied through spf twice in series and the free variables are
omega and Q. Neither example parameterises its distortion, so a shared body
would have to invent an argument.

Syntax:

    infidelity_k = rlc_scan_infidelity(k, pwr_levels, xy_profile, omega,
                                       control, Q_bench, n, spin_system,
                                       H, Lx, Ly, rho_init_multi,
                                       rho_targ_multi)

Parameters:

    k                - index of the power level
                       in pwr_levels, the parfor
                       loop item

    pwr_levels       - benchmark nutation frequen-
                       cy array, rad/s

    xy_profile       - optimised waveform returned
                       by fmaxnewton

    omega            - carrier frequency, rad/s,
                       -magnet*gamma of the nucleus

    control          - control structure, read for
                       control['pulse_dt']

    Q_bench          - benchmark RLC quality factor
                       array

    n                - index of the OUTER serial
                       Q-factor loop

    spin_system      - spin system object with the
                       optimcon control structure

    H                - drift Hamiltonian

    Lx, Ly           - control operators

    rho_init_multi   - initial states as one multi-
                       column matrix

    rho_targ_multi   - target states as one multi-
                       column matrix

Outputs:

    infidelity_k     - one element of the infidelity
                       map, for Q-factor n and power
                       level k

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import DistortionOutputs, shaped_pulse_xy, spf


def rlc_scan_infidelity(
    k, pwr_levels, xy_profile, omega, control, Q_bench, n, spin_system, H, Lx, Ly, rho_init_multi, rho_targ_multi
):
    """
    Infidelity of the optimised waveform at one power level.

    Parameters
    ----------
    k : int
        Index of the power level in ``pwr_levels``; the loop item.

    pwr_levels : ndarray
        Benchmark nutation frequency array, rad/s.

    xy_profile : ndarray
        Optimised waveform, one time slice per column, rows
        arranged as X then Y.

    omega : float
        Carrier frequency in rad/s, ``-magnet * gamma`` of the
        nucleus.

    control : dict
        Control structure; only ``control['pulse_dt']`` is read.

    Q_bench : ndarray
        Benchmark RLC quality factor array.

    n : int
        Index of the outer, serial Q-factor loop.

    spin_system : dict
        Spin system object carrying the optimcon control
        structure.

    H : sparse matrix
        Drift Hamiltonian.

    Lx : sparse matrix
        Control operator, X channel.

    Ly : sparse matrix
        Control operator, Y channel.

    rho_init_multi : sparse matrix
        Initial states as one multi-column matrix.

    rho_targ_multi : sparse matrix
        Target states as one multi-column matrix.

    Returns
    -------
    infidelity_k : float
        The infidelity at Q-factor ``n`` and power level ``k``.
    """

    # Apply the power level
    xy_profile_pwr = pwr_levels[k] * xy_profile

    # Apply RLC distortion
    # KEEP: fd56ef67eaabc717cdf087
    p1 = np.exp(-abs(omega) * control['pulse_dt'][0] / (2 * Q_bench[n]))
    p2 = np.exp(-abs(omega) * control['pulse_dt'][0] / (2 * Q_bench[n]))
    # DIV: ee7e6bff64fc93460f1ca1
    # KEEP: 280d935a73b17fb61131ad
    xy_profile_dist, _ = spf(xy_profile_pwr, p1, n_outputs=DistortionOutputs.JACOBIAN)
    xy_profile_dist, _ = spf(xy_profile_dist, p2, n_outputs=DistortionOutputs.JACOBIAN)

    # Split the channels
    CLx = xy_profile_dist[0, :]
    CLy = xy_profile_dist[1, :]

    # Simulate the pulse
    rho, _, _ = shaped_pulse_xy(spin_system, H, [Lx, Ly], [CLx, CLy], control['pulse_dt'], rho_init_multi, 'expv-pwc')

    # Get the fidelity
    overlap = np.real(np.sum((rho_targ_multi.conj().T @ rho).diagonal())) / 3
    return 1 - overlap
