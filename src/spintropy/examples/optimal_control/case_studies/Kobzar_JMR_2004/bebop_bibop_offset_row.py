"""
One resonance offset of the BEBOP and BIBOP response map: the parfor loop
body of the offset loop in bebop_bibop_profiles.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

One item is one resonance offset. The body adds the offset to the drift
Hamiltonian, runs the deposited waveform at every RF scale from the same
initial state, and returns the transfer efficiencies as a row, one number
for each RF scale, in the order of rf_scales. The call site assigns the
row into the preallocated offset by RF-scale array.

Syntax:

    row = bebop_bibop_offset_row(n_offset, H, offset_hz, lz, rf_scales,
                                 xy_rad, spin_system, lx, ly, pulse_dt,
                                 rho_z, targets, pulse_index)

Parameters:

    n_offset    - zero-based index into offset_hz,
                  the loop item

    H           - drift Hamiltonian

    offset_hz   - resonance offsets, Hz

    lz          - offset operator

    rf_scales   - relative RF amplitudes

    xy_rad      - deposited Cartesian waveform in
                  rad/s, x in the first row and y
                  in the second, one column for
                  each slice

    spin_system - spin system description

    lx, ly      - control operators

    pulse_dt    - slice durations, seconds

    rho_z       - initial state

    targets     - target states, one for each
                  pulse

    pulse_index - zero-based index of the pulse
                  being simulated, into targets

Outputs:

    row         - transfer efficiency at this off-
                  set, one element for each RF
                  scale

Translated from bebop_bibop_profiles.m

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import shaped_pulse_xy


def bebop_bibop_offset_row(
    n_offset, H, offset_hz, lz, rf_scales, xy_rad, spin_system, lx, ly, pulse_dt, rho_z, targets, pulse_index
):
    """
    Transfer efficiency of one deposited pulse at one resonance offset.

    Parameters
    ----------
    n_offset : int
        Zero-based index into ``offset_hz``; the loop item.

    H : ndarray or sparse matrix
        Drift Hamiltonian.

    offset_hz : ndarray
        Resonance offsets in Hz.

    lz : ndarray or sparse matrix
        Offset operator.

    rf_scales : ndarray
        Relative RF amplitudes.

    xy_rad : ndarray
        Deposited Cartesian waveform in rad/s, x in the first row
        and y in the second, one column for each slice.

    spin_system : dict
        Spin system description.

    lx : ndarray or sparse matrix
        Control operator, X channel.

    ly : ndarray or sparse matrix
        Control operator, Y channel.

    pulse_dt : ndarray
        Slice durations in seconds.

    rho_z : ndarray or sparse matrix
        Initial state.

    targets : list
        Target states, one for each pulse.

    pulse_index : int
        Zero-based index of the pulse being simulated, into
        ``targets``.

    Returns
    -------
    row : ndarray
        Transfer efficiency at this offset, one element for each
        RF scale.
    """

    # Offset Hamiltonian and response row
    drift = H + 2 * np.pi * offset_hz[n_offset] * lz
    row = np.zeros(np.size(rf_scales))

    # Loop over RF scalings
    for n_scale in range(np.size(rf_scales)):
        # Scale the deposited waveform
        rf_x = rf_scales[n_scale] * xy_rad[0, :]
        rf_y = rf_scales[n_scale] * xy_rad[1, :]

        # Propagate the initial state
        final_state, _, _ = shaped_pulse_xy(spin_system, drift, [lx, ly], [rf_x, rf_y], pulse_dt, rho_z, 'expv-pwc')

        # Score the excitation or inversion transfer
        # DIV: 0b3d667b19a741b4422005
        row[n_scale] = np.real((targets[pulse_index].conj().T @ final_state)[0, 0])

    return row
