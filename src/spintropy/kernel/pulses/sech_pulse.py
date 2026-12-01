"""
Hyperbolic secant pulse in Cartesian and amplitude-phase
representation. Syntax:

    Cx, Cy, time_grid, amps, phis = sech_pulse(peak_amp, freq_mod,
                                                 phase_mod, dur, npts)

Parameters:

    peak_amp  - peak amplitude, rad/s

    freq_mod  - frequency modulation parameter, rad/s

    phase_mod - phase modulation parameter, dimless

    dur       - pulse duration, seconds

    npts      - number of digitisation points

Outputs:

    Cx        - a vector of coefficients in front of Sx
                spin operator at each time slice, rad/s

    Cy        - a vector of coefficients in front of Sy
                spin operator at each time slice, rad/s

    time_grid - a vector of time grid points, seconds

    amps      - a vector of pulse amplitudes at each ti-
                me slice, rad/s

    phis      - a vector of pulse phases at each time
                slice (phi=0 at t=0 in the centre), rad

Example:

    Cx, Cy, time_grid, _, _ = sech_pulse(1, 672, 5, 10.24e-3, 1000)
    plt.plot(time_grid, np.vstack([Cx, Cy]).T); kgrid()
    plt.gca().set_xmargin(0.0)
    kxlabel('time, seconds'); kylabel('amplitude, rad/s')

Translated from sech_pulse.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sech_pulse.m

"""

from __future__ import annotations

import numpy as np

from spintropy import mlinspace, polar2cartesian


def sech_pulse(
    peak_amp: int | float | np.integer | np.floating,
    freq_mod: int | float | np.integer | np.floating,
    phase_mod: int | float | np.integer | np.floating,
    dur: int | float | np.integer | np.floating,
    npts: int | np.integer,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns hyperbolic secant pulse in Cartesian and
    amplitude-phase representation."""

    # Check consistency
    _grumble(peak_amp, freq_mod, phase_mod, dur, npts)

    # A whole-number float passes validation and must size the grid as an integer
    npts = int(npts)

    # Get the time grid, t=0 is centre
    time_grid = mlinspace(-dur / 2, dur / 2, npts)

    # Get the amplitudes
    amps = peak_amp / np.cosh(freq_mod * time_grid)

    # Get the phases (phi=0 at t=0)
    phis = phase_mod * np.log(np.cosh(freq_mod * time_grid))

    # Convert into Cartesians
    Cx, Cy, _, _, _, _, _, _ = polar2cartesian(amps, phis)

    return Cx, Cy, time_grid, amps, phis


def _grumble(
    peak_amp: int | float | np.integer | np.floating,
    freq_mod: int | float | np.integer | np.floating,
    phase_mod: int | float | np.integer | np.floating,
    dur: int | float | np.integer | np.floating,
    npts: int | np.integer,
) -> None:
    """Input validation for sech_pulse."""
    if not np.isscalar(peak_amp) or not np.isreal(peak_amp):
        raise ValueError('peak_amp must be a real scalar.')
    if not np.isscalar(freq_mod) or not np.isreal(freq_mod):
        raise ValueError('freq_mod must be a real scalar.')
    if not np.isscalar(phase_mod) or not np.isreal(phase_mod):
        raise ValueError('phase_mod must be a real scalar.')
    if not np.isscalar(dur) or not np.isreal(dur) or dur <= 0:
        raise ValueError('dur must be a positive real scalar.')
    if not np.isscalar(npts) or not np.isreal(npts) or npts < 1 or npts != int(npts):
        raise ValueError('npts must be a positive integer.')


# We first sent it to a Nature journal, and within 24 hours
# they rejected it as an incremental contribution. I started
# learning English only at university, so I had to look up
# the meaning of the word 'incremental'.
#
# Katalin Kaliko, about her paper that
# got her the Nobel Prize in 2023
