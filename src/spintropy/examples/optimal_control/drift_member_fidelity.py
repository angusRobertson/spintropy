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
generator varies per item, which is the ensemble dimension of this loop,
so each member's entry of control['drifts'] is the item itself.

The control operators are read from control['operators']. Its sibling
drift_member_echo takes the same two operators as the separate arguments
Dx, Dy; that, and the fact that this body projects out one scalar where
drift_member_echo returns two evolution() trajectories, is why the two
bodies are separate files.

Syntax:

    fid_n = drift_member_fidelity(member_drifts, spin_system, control,
                                  pulse_x, pulse_y, rho_init, rho_targ)

Parameters:

    member_drifts - this ensemble member's entry
                    of control['drifts'], a list
                    whose first element is the
                    drift generator

    spin_system   - the spin system returned by
                    optimcon(), which the example
                    hands over without the ensemble
                    that optimcon() froze for the
                    optimiser: the body and what it
                    calls read none of it

    control       - the fields of the example's
                    control structure that every
                    member reads: 'operators',
                    the control operators, and
                    'pulse_dt', the slice
                    duration grid

    pulse_x       - x component of the Cartesian
                    waveform, built once before
                    the loop

    pulse_y       - y component of the Cartesian
                    waveform

    rho_init      - initial state

    rho_targ      - target state

Outputs:

    fid_n         - this ensemble member's
                    fidelity, a real scalar

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import shaped_pulse_xy


def drift_member_fidelity(member_drifts, spin_system, control, pulse_x, pulse_y, rho_init, rho_targ):
    """
    One drift ensemble member's fidelity under a fixed Cartesian waveform.

    Parameters
    ----------
    member_drifts : list
        This ensemble member's entry of ``control['drifts']``, whose
        first element is the drift generator.

    spin_system : dict
        The spin system returned by ``optimcon()``, which the example
        hands over without the ensemble that ``optimcon()`` froze for
        the optimiser.

    control : dict
        The fields of the example's control structure that every
        member reads: ``control['operators']`` and
        ``control['pulse_dt']``.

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

    # This member's drift generator
    # DIV: 2136796084e231b421c5c6
    drift = member_drifts[0]

    # Run the pulse
    # KEEP: e8d562273e95a023d237a9
    rho, _, _ = shaped_pulse_xy(
        spin_system,
        drift,
        control['operators'],
        [pulse_x, pulse_y],
        control['pulse_dt'],
        rho_init,
        'expv-pwc',
    )
    return np.real(rho_targ.conj().T @ rho).item()
