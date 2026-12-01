"""
One nutation-frequency ensemble member of a pattern pulse replay: the parfor
loop body of the power-level loop in pattern_pulse_1.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The ensemble dimension here is the CONTROL POWER: the body forms
amp_profile = control['pwr_levels'][n] * control['amplitudes'], so the
amplitude profile -- and therefore the Cartesian waveform -- is rebuilt per
item from the n-th power level. The drift Hamiltonian is fixed and is
broadcast.

That indexing is what separates this body from pattern_pulse_offset_replay,
which writes the same line WITHOUT the subscript because its
control['pwr_levels'] is a scalar. The two bodies also
disagree on the generator handed to shaped_pulse_xy -- bare H here,
H plus an offset term there -- and on the array their trip count comes from.
A single merged body could not do both.

Syntax:

    x_n, z_n = pattern_pulse_pwr_replay(n, control, phi_profile,
                                       spin_system, H, Lx, Ly, Sx, Sz)

Parameters:

    n           - index of the power level in
                  control['pwr_levels']

    control     - the example's own control
                  structure, which optimcon()
                  leaves intact. Supplies the
                  power levels, the amplitude
                  profile, the starting states
                  and the slice duration grid

    phi_profile - the optimised phase waveform
                  returned by fmaxnewton()

    spin_system - the spin system, as returned
                  by optimcon()

    H           - drift Hamiltonian, fixed for
                  the whole loop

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


def pattern_pulse_pwr_replay(n, control, phi_profile, spin_system, H, Lx, Ly, Sx, Sz):
    """
    One power level's replay of an optimised phase-modulated pulse.

    Parameters
    ----------
    n : int
        Index of the power level in ``control['pwr_levels']``.

    control : dict
        The example's own control structure. ``optimcon()`` works on a
        deep copy, so ``control['pwr_levels']``,
        ``control['amplitudes']``, ``control['rho_init']`` and
        ``control['pulse_dt']`` are all still present here.

    phi_profile : ndarray
        The optimised phase waveform returned by ``fmaxnewton()``.

    spin_system : dict
        The spin system returned by ``optimcon()``.

    H : sparse matrix
        Drift Hamiltonian, fixed for the whole loop.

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
    # KEEP: 227717a14d5ab1fbdbb7b6
    amp_profile = control['pwr_levels'][n] * control['amplitudes']
    CLx, CLy, _, _, _, _, _, _ = polar2cartesian(amp_profile, phi_profile)

    # Simulate the optimised pulse
    rho_init = control['rho_init'][n]
    rho, _, _ = shaped_pulse_xy(spin_system, H, [Lx, Ly], [CLx, CLy], control['pulse_dt'], rho_init, 'expv-pwc')

    # Project out the destination states
    return np.real(Sx.conj().T @ rho).item(), np.real(Sz.conj().T @ rho).item()
