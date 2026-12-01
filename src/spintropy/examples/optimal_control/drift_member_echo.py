"""
One drift-generator ensemble member of a static-powder optimal control echo
test: the parfor loop body of the ensemble averaging loop in
static_powder_control.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

Two things per item, not one: static_powder_control accumulates the
optimised-pulse trajectory and the ideal one into two separate 500-point
accumulators, and never combines them. The body therefore returns the pair
of this member's contributions and the call site folds both.

The control operators arrive as the separate arguments Dx, Dy and the
waveform as CLx, CLy, as static_powder_control names them. Its sibling
drift_member_fidelity reads the same two operators from control['operators']
instead; that difference, and the fact that this body runs evolution()
twice where drift_member_fidelity projects one scalar, is why the two
bodies are separate files.

Syntax:

    fid_optim_n, fid_ideal_n = drift_member_echo(n, spin_system, control,
                                                Dx, Dy, CLx, CLy,
                                                rho_init, rho_targ)

Parameters:

    n           - index of the drift generator
                  in control['drifts']

    spin_system - the spin system, as returned
                  by optimcon()

    control     - the example's own control
                  structure, which optimcon()
                  leaves intact. Supplies the
                  drift ensemble and the slice
                  duration grid

    Dx          - deuterium x control operator

    Dy          - deuterium y control operator

    CLx         - x component of the Cartesian
                  waveform, built once before
                  the loop

    CLy         - y component of the Cartesian
                  waveform

    rho_init    - initial state

    rho_targ    - target state, which is also
                  the detection state of both
                  evolution() calls

Outputs:

    fid_optim_n - this member's contribution to
                  the optimised-pulse echo

    fid_ideal_n - this member's contribution to
                  the ideal free induction decay

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from spintropy import evolution, shaped_pulse_xy


def drift_member_echo(n, spin_system, control, Dx, Dy, CLx, CLy, rho_init, rho_targ):
    """
    One drift ensemble member's optimised and ideal echo contributions.

    Parameters
    ----------
    n : int
        Index of the drift generator in ``control['drifts']``.

    spin_system : dict
        The spin system returned by ``optimcon()``.

    control : dict
        The example's own control structure. ``optimcon()`` works on a
        deep copy, so ``control['drifts']`` and ``control['pulse_dt']``
        are both still present here.

    Dx : sparse matrix
        Deuterium x control operator.

    Dy : sparse matrix
        Deuterium y control operator.

    CLx : ndarray
        The x component of the Cartesian waveform, built once before
        the loop and identical at every item.

    CLy : ndarray
        The y component of the Cartesian waveform.

    rho_init : sparse matrix
        Initial state.

    rho_targ : sparse matrix
        Target state. It is also the detection state of both
        ``evolution()`` calls.

    Returns
    -------
    fid_optim_n : ndarray
        This member's contribution to the optimised-pulse echo,
        of 500 points.

    fid_ideal_n : ndarray
        This member's contribution to the ideal free induction
        decay, of 500 points.
    """

    # Run the pulse
    # KEEP: 4f1ca308afbd4bcd16f52b
    rho, _, _ = shaped_pulse_xy(
        spin_system, control['drifts'][n][0], [Dx, Dy], [CLx, CLy], control['pulse_dt'], rho_init, 'expv-pwc'
    )

    # Run the evolution
    # KEEP: 1873d91cead72cb0bfa70a
    fid_optim_n = evolution(spin_system, control['drifts'][n][0], rho_targ, rho, 0.5e-6, 499, 'observable')
    fid_ideal_n = evolution(spin_system, control['drifts'][n][0], rho_targ, rho_targ, 0.5e-6, 499, 'observable')

    return fid_optim_n, fid_ideal_n
