"""
One transmitter-offset ensemble member of a pattern pulse replay: the parfor
loop body of the offset loop in pattern_pulse_2.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The ensemble dimension here is the TRANSMITTER OFFSET, and it enters the
generator rather than the waveform: the body hands shaped_pulse_xy the
perturbed drift H + 2*pi*toff_range[n]*control['off_ops'][0]. The amplitude
profile is item-independent, because control['pwr_levels'] is the scalar
2*pi*2000 -- yet the body still rebuilds amp_profile and calls
polar2cartesian at every item.

Both of those are what separate this body from pattern_pulse_pwr_replay,
which subscripts control['pwr_levels'][n] and passes a bare H. Its trip
count is len(control['pwr_levels']) where this one is len(toff_range).
A single merged body could not do both.

Syntax:

    x_n, z_n = pattern_pulse_offset_replay(n, control, phi_profile,
                                           spin_system, H, toff_range,
                                           Lx, Ly, Sx, Sz)

Parameters:

    n           - index of the offset in
                  toff_range

    control     - the example's own control
                  structure, which optimcon()
                  leaves intact. Supplies the
                  scalar power level, the
                  amplitude profile, the offset
                  operator, the starting states
                  and the slice duration grid

    phi_profile - the optimised phase waveform
                  returned by fmaxnewton()

    spin_system - the spin system, as returned
                  by optimcon()

    H           - unperturbed drift Hamiltonian

    toff_range  - the transmitter offset grid,
                  which both fixes the trip
                  count and supplies the per
                  item offset

    Lx          - x control operator

    Ly          - y control operator

    Sx          - x detection state

    Sz          - z detection state

Outputs:

    x_n         - real part of the projection
                  of the final state onto Sx,
                  a scalar

    z_n         - real part of the projection
                  of the final state onto Sz,
                  a scalar

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import polar2cartesian, shaped_pulse_xy


def pattern_pulse_offset_replay(n, control, phi_profile, spin_system, H, toff_range, Lx, Ly, Sx, Sz):
    """
    One transmitter offset's replay of an optimised phase-modulated pulse.

    Parameters
    ----------
    n : int
        Index of the offset in ``toff_range``.

    control : dict
        The example's own control structure. ``optimcon()`` works on a
        deep copy, so ``control['pwr_levels']``,
        ``control['amplitudes']``, ``control['off_ops']``,
        ``control['rho_init']`` and ``control['pulse_dt']`` are all
        still present here. ``control['pwr_levels']`` is a scalar.

    phi_profile : ndarray
        The optimised phase waveform returned by ``fmaxnewton()``.

    spin_system : dict
        The spin system returned by ``optimcon()``.

    H : sparse matrix
        The unperturbed drift Hamiltonian.

    toff_range : ndarray
        The transmitter offset grid. It both fixes the trip count and
        supplies the offset that perturbs the drift at this item.

    Lx : sparse matrix
        The x control operator.

    Ly : sparse matrix
        The y control operator.

    Sx : sparse matrix
        The x detection state.

    Sz : sparse matrix
        The z detection state.

    Returns
    -------
    x_n : float
        Real part of the projection of the final state onto ``Sx``, a scalar.

    z_n : float
        Real part of the projection of the final state onto ``Sz``, a scalar.
    """

    # Get Cartesian components of the pulse
    # KEEP: 4472eab75a88520f659cc1
    amp_profile = control['pwr_levels'] * control['amplitudes']
    CLx, CLy, _, _, _, _, _, _ = polar2cartesian(amp_profile, phi_profile)

    # Simulate the optimised pulse
    rho_init = control['rho_init'][n]
    # KEEP: 42873b1c36f606b37b57e0
    rho, _, _ = shaped_pulse_xy(
        spin_system,
        H + 2 * np.pi * toff_range[n] * control['off_ops'][0],
        [Lx, Ly],
        [CLx, CLy],
        control['pulse_dt'],
        rho_init,
        'expv-pwc',
    )

    # Project out the destination states
    return np.real(Sx.conj().T @ rho).item(), np.real(Sz.conj().T @ rho).item()
