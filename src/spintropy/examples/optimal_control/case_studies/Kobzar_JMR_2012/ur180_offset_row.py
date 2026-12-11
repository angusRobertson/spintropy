"""
One resonance offset of the universal 180 degree pulse response map: the
parfor loop body of the offset loop in ur180_profiles.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

One item is one resonance offset. The body adds the offset to the drift
Hamiltonian, runs the deposited waveform at every RF scale on the three
Cartesian states at once, and returns the three-state rotation scores as
a row, one number for each RF scale, in the order of rf_scales. The call
site assigns the row into the preallocated offset by RF-scale array.

Syntax:

    row = ur180_offset_row(n_offset, H, offset_hz, lz, rf_scales, xy_rad,
                           spin_system, lx, ly, pulse_dt, initial, target)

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

    initial     - the three initial states, one
                  in each column

    target      - the three target states, one
                  in each column, in the order
                  of initial

Outputs:

    row         - three-state rotation score at
                  this offset, one element for
                  each RF scale

Translated from ur180_profiles.m

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import shaped_pulse_xy


def ur180_offset_row(n_offset, H, offset_hz, lz, rf_scales, xy_rad, spin_system, lx, ly, pulse_dt, initial, target):
    """
    Three-state rotation score of the deposited pulse at one resonance offset.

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

    initial : ndarray or sparse matrix
        The three initial states, one in each column.

    target : ndarray or sparse matrix
        The three target states, one in each column, in the order
        of ``initial``.

    Returns
    -------
    row : ndarray
        Three-state rotation score at this offset, one element for
        each RF scale.
    """

    # Offset Hamiltonian and response row
    drift = H + 2 * np.pi * offset_hz[n_offset] * lz
    row = np.zeros(np.size(rf_scales))

    # Loop over RF scalings
    for n_scale in range(np.size(rf_scales)):
        # Scale the deposited waveform
        rf_x = rf_scales[n_scale] * xy_rad[0, :]
        rf_y = rf_scales[n_scale] * xy_rad[1, :]

        # Propagate all three Cartesian states
        final_state, _, _ = shaped_pulse_xy(spin_system, drift, [lx, ly], [rf_x, rf_y], pulse_dt, initial, 'expv-pwc')

        # Score the three-state rotation
        # DIV: 9c217b2e17fcd05345daad
        row[n_scale] = np.real(np.sum((target.conj().T @ final_state).diagonal())) / 3

    return row
