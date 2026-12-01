"""
One offset of the broadband refocusing pulse robustness test: the parfor loop
body of the offset sweep in bb_refocusing_pulse.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The ensemble dimension here is the RESONANCE OFFSET: the drift generator is
rebuilt per item from the k-th offset, Hk = H + 2*pi*offs_hz[k]*Lz. The
waveform, the control operators, the slice duration grid
and the two state matrices are fixed for the whole loop and are broadcast.

Syntax:

    fidelity_k = refoc_offset_fidelity(k, offs_hz, H, Lz, spin_system,
                                       control, CLx, CLy, rho_init_multi,
                                       rho_targ_multi)

Parameters:

    k              - index of the offset in
                     offs_hz, the parfor loop
                     item

    offs_hz        - resonance offset grid, Hz

    H              - drift Hamiltonian at zero
                     offset, fixed for the whole
                     loop

    Lz             - offset operator

    spin_system    - the spin system, as returned
                     by optimcon()

    control        - the example's own control
                     structure, which optimcon()
                     leaves intact. Supplies the
                     control operators and the
                     slice duration grid

    CLx            - x channel of the physical
                     rad/s waveform

    CLy            - y channel of the physical
                     rad/s waveform

    rho_init_multi - the three initial states as
                     one three-column matrix

    rho_targ_multi - the three target states as
                     one three-column matrix

Outputs:

    fidelity_k     - this offset's fidelity, the
                     mean of the three state
                     overlaps

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import shaped_pulse_xy


def refoc_offset_fidelity(k, offs_hz, H, Lz, spin_system, control, CLx, CLy, rho_init_multi, rho_targ_multi):
    """
    One resonance offset's fidelity under a fixed Cartesian waveform.

    Parameters
    ----------
    k : int
        Index of the offset in ``offs_hz``; the loop item.

    offs_hz : ndarray
        Resonance offset grid, Hz.

    H : sparse matrix
        Drift Hamiltonian at zero offset, fixed for the whole loop.

    Lz : sparse matrix
        Offset operator.

    spin_system : dict
        The spin system returned by ``optimcon()``.

    control : dict
        The example's own control structure. ``optimcon()`` works on a
        deep copy, so ``control['operators']`` and
        ``control['pulse_dt']`` are both still present here.

    CLx : ndarray
        The x channel of the physical rad/s waveform.

    CLy : ndarray
        The y channel of the physical rad/s waveform.

    rho_init_multi : sparse matrix
        The three initial states as one three-column matrix.

    rho_targ_multi : sparse matrix
        The three target states as one three-column matrix.

    Returns
    -------
    fidelity_k : float
        This offset's fidelity, the mean of the three state overlaps.
    """

    # Get drift Hamiltonian
    # DIV: 2f45305b4f05ff6bb39eb1
    Hk = H + 2 * np.pi * offs_hz[k] * Lz

    # Apply the pulse
    rho_k, _, _ = shaped_pulse_xy(
        spin_system, Hk, control['operators'], [CLx, CLy], control['pulse_dt'], rho_init_multi, 'expv-pwc'
    )

    # Calculate the fidelity
    # KEEP: caffd2ea66566d20a6a6fc
    return np.real(np.sum((rho_targ_multi.conj().T @ rho_k).diagonal())) / 3
