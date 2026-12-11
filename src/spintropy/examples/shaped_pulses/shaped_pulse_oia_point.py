"""
One offset of the inversion profile in shaped_pulse_oia: the parfor loop
body of the loop over offsets.

The example cannot hold this function itself. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it
has no importable qualified name, and parfor() cannot pickle it out to
a worker.

One item is one offset. The body runs the pulse at that offset from the
normalised initial state and returns the projection of the final state
on the initial state, the longitudinal magnetisation in units of its
starting value. The call site stores it into the preallocated profile.

Syntax:

    mz_k = shaped_pulse_oia_point(k, spin_system, offsets, Lz, Lx, Ly,
                                  Cx, Cy, durs, rho0)

Parameters:

    k           - zero-based index into offsets,
                  the loop item

    spin_system - Spinach spin system object

    offsets     - offset grid, Hz

    Lz          - offset operator

    Lx, Ly      - control operators

    Cx, Cy      - Cartesian waveform, rad/s

    durs        - slice durations, seconds

    rho0        - normalised initial state

Outputs:

    mz_k        - real part of the projection of
                  the final state on the initial
                  state at this offset

Translated from shaped_pulse_oia.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import shaped_pulse_xy


def shaped_pulse_oia_point(k, spin_system, offsets, Lz, Lx, Ly, Cx, Cy, durs, rho0):
    """
    Inversion profile of one pulse at one offset.

    Parameters
    ----------
    k : int
        Zero-based index into ``offsets``; the loop item.

    spin_system : dict
        Spinach spin system object.

    offsets : ndarray
        Offset grid in Hz.

    Lz : sparse matrix
        Offset operator.

    Lx, Ly : sparse matrix
        Control operators, X and Y channels.

    Cx, Cy : ndarray
        Cartesian waveform in rad/s.

    durs : ndarray
        Slice durations in seconds.

    rho0 : sparse matrix
        Normalised initial state.

    Returns
    -------
    mz_k : float
        Real part of the projection of the final state on the
        initial state.
    """

    # Run the pulse at this offset
    rho, _, _ = shaped_pulse_xy(spin_system, 2 * np.pi * offsets[k] * Lz, [Lx, Ly], [Cx, Cy], durs, rho0, 'expv-pwc')

    # Project on the initial state
    # DIV: cb8e38802be2df2c01960c
    return np.real((rho0.conj().T @ rho)[0, 0])
