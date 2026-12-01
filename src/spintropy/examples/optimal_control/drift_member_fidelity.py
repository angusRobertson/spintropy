"""
One drift-generator ensemble member of a magic-angle-spinning optimal
control fidelity average: the parfor loop body of the ensemble averaging
loop in mas_powder_control.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The waveform is fixed for the whole loop and arrives as the pair of
broadcast arguments pulse_x, pulse_y: mas_powder_control builds
np.mean(control['pwr_levels']) times np.cos(pulse) and np.sin(pulse)
OUTSIDE the parfor, and the body reads them unchanged. Only the drift
generator varies per item, which is the ensemble dimension of this loop.

The control operators are read from control['operators']. Its sibling
drift_member_echo takes the same two operators as the separate arguments
Dx, Dy; that, and the fact that this body projects out one scalar where
drift_member_echo returns two evolution() trajectories, is why the two
bodies are separate files.

Syntax:

    fid_n = drift_member_fidelity(n, spin_system, control, pulse_x,
                                  pulse_y, rho_init, rho_targ)

Parameters:

    n           - index of the drift generator
                  in control['drifts']

    spin_system - the spin system, as returned
                  by optimcon()

    control     - the example's own control
                  structure, which optimcon()
                  leaves intact. Supplies the
                  drift ensemble, the control
                  operators and the slice
                  duration grid

    pulse_x     - x component of the Cartesian
                  waveform, built once before
                  the loop

    pulse_y     - y component of the Cartesian
                  waveform

    rho_init    - initial state

    rho_targ    - target state

Outputs:

    fid_n       - this ensemble member's
                  fidelity, a real scalar

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import shaped_pulse_xy


def drift_member_fidelity(n, spin_system, control, pulse_x, pulse_y, rho_init, rho_targ):
    """
    One drift ensemble member's fidelity under a fixed Cartesian waveform.

    Parameters
    ----------
    n : int
        Index of the drift generator in ``control['drifts']``.

    spin_system : dict
        The spin system returned by ``optimcon()``.

    control : dict
        The example's own control structure. ``optimcon()`` works on a
        deep copy, so ``control['drifts']``, ``control['operators']``
        and ``control['pulse_dt']`` are all still present here.

    pulse_x : ndarray
        The x component of the Cartesian waveform, built once before
        the loop and identical at every item.

    pulse_y : ndarray
        The y component of the Cartesian waveform.

    rho_init : sparse matrix
        Initial state.

    rho_targ : sparse matrix
        Target state.

    Returns
    -------
    fid_n : float
        This ensemble member's fidelity, a scalar.
    """

    # Run the pulse
    # KEEP: e8d562273e95a023d237a9
    rho, _, _ = shaped_pulse_xy(
        spin_system,
        control['drifts'][n][0],
        control['operators'],
        [pulse_x, pulse_y],
        control['pulse_dt'],
        rho_init,
        'expv-pwc',
    )
    return np.real(rho_targ.conj().T @ rho).item()
