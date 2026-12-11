"""
One resonance offset of the toroid radius-offset response map: the parfor
loop body of the offset loop in toroid_response_map.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

One item is one resonance offset. The body adds the offset to the drift
Hamiltonian, runs the waveform at every sample radius, where the RF field
is the outer-radius field times the inverse-radius scale, and returns the
detected x magnetisation as a column, one number for each radius, in the
order of radii_m. The call site assigns the column into the preallocated
radius by offset array.

Syntax:

    column = toroid_offset_column(n_offset, H, offset_hz, lz, radii_m,
                                  rf_scale, rf_hz, spin_system, lx, ly,
                                  pulse_dt, rho_z, rho_x)

Parameters:

    n_offset    - zero-based index into offset_hz,
                  the loop item

    H           - drift Hamiltonian

    offset_hz   - resonance offsets, Hz

    lz          - offset operator

    radii_m     - sample radii, metres

    rf_scale    - RF scaling at each radius, re-
                  lative to the outer radius

    rf_hz       - two-row Cartesian waveform in
                  Hz at the outer radius, one
                  column for each slice

    spin_system - spin system description

    lx, ly      - control operators

    pulse_dt    - slice durations, seconds

    rho_z       - initial state

    rho_x       - detection state

Outputs:

    column      - x magnetisation at this offset,
                  one element for each radius

Translated from toroid_response_map.m

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import shaped_pulse_xy


def toroid_offset_column(
    n_offset, H, offset_hz, lz, radii_m, rf_scale, rf_hz, spin_system, lx, ly, pulse_dt, rho_z, rho_x
):
    """
    Detected x magnetisation across the sample radii at one resonance offset.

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

    radii_m : ndarray
        Sample radii in metres.

    rf_scale : ndarray
        RF scaling at each radius, relative to the outer radius.

    rf_hz : ndarray
        Two-row Cartesian waveform in Hz at the outer radius, one
        column for each slice.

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

    rho_x : ndarray or sparse matrix
        Detection state.

    Returns
    -------
    column : ndarray
        The x magnetisation at this offset, one element for each
        radius.
    """

    # Offset Hamiltonian and response column
    drift = H + 2 * np.pi * offset_hz[n_offset] * lz
    column = np.zeros(np.size(radii_m))

    # Loop over sample radii
    for n_radius in range(np.size(radii_m)):
        # Scale the waveform at this radius
        rf_x = 2 * np.pi * rf_scale[n_radius] * rf_hz[0, :]
        rf_y = 2 * np.pi * rf_scale[n_radius] * rf_hz[1, :]

        # Propagate the initial state
        final_state, _, _ = shaped_pulse_xy(spin_system, drift, [lx, ly], [rf_x, rf_y], pulse_dt, rho_z, 'expv-pwc')

        # Detect transverse x magnetisation
        # DIV: b9893dd46799b7ccf3a55a
        column[n_radius] = np.real((rho_x.conj().T @ final_state)[0, 0])

    return column
