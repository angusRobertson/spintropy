"""
Converts a freq-ampl-phase-time specification of a pulse sequence
into the corresponding single frequency origin waveform that is
compatible with GRAPE optimisations.

Syntax:

        wave, dt, time_grid = fapt2sfo(fapt, time_grid=None)

Parameters:

   fapt  - a list of 5-element lists/arrays with the following
           structure: [frequency (Hz), amplitude (rad/s), phase
           at t=0 (radians), start time (seconds), end time
           (seconds)]

   time_grid - optional array of time grid ticks; when not
               provided, the grid is made at twice the Nyquist-
               Shannon minimum sampling rate of the highest
               frequency present

Output:

   wave  - pulse sequence as a single waveform, a 2D array
           with two rows, corresponding to X and Y components

   dt    - step duration of the time grid, seconds

   time_grid - 1D array of time grid ticks

Note: the rotation sense is anticlockwise - the effective RF
      field of an event points at the angle 2*pi*freq*t+phi from
      the X axis. Spinach places a spin with a Larmor frequency
      offset of f Hz into a drift of 2*pi*f*Lz rad/s, under which
      transverse magnetisation also rotates anticlockwise; an
      event at frequency f is therefore on resonance with such a
      spin and nutates it about the axis at the angle phi from X.
      The opposite sign of the Y row puts the field at the angle
      phi-2*pi*freq*t, off-resonance by 2*f; its effect on the
      spin averages out to the extent that 2*f exceeds the nuta-
      tion frequency. At f=0 both signs give a static field, and
      differ only in reflecting the nutation axis into -phi.

Translated from fapt2sfo.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fapt2sfo.m

"""

from __future__ import annotations

import numpy as np


def fapt2sfo(
    fapt: list,
    time_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, float | None, np.ndarray]:
    """Convert freq-ampl-phase-time specification to a single-frequency
    origin waveform.

    Parameters
    ----------
    fapt : list
        List of 5-element arrays [freq_Hz, ampl_rad_s, phase_rad,
        start_time_s, end_time_s].
    time_grid : np.ndarray, optional
        Time grid ticks. If None, automatically computed.

    Returns
    -------
    wave : np.ndarray
        Waveform array of shape (2, npts).
    dt : float or None
        Step duration (None if time_grid was user-supplied).
    time_grid : np.ndarray
        Time grid ticks.
    """
    # Check consistency
    _grumble(fapt, time_grid is not None)

    # Make time grid if not provided
    if time_grid is None:
        # Find the highest frequency in the sequence
        max_freq = max(abs(event[0]) for event in fapt)

        # Find the end time of the sequence
        end_time = max(event[4] for event in fapt)

        # Get the time grid with dt < half Nyquist
        dt_hN = 1 / (4 * max_freq)
        npts = int(np.ceil(end_time / dt_hN)) + 1
        time_grid = np.linspace(0, end_time, npts)
        dt = time_grid[1]

    else:
        # Make sure time grid is a real row vector
        if not np.isrealobj(time_grid) or time_grid.ndim != 1:
            raise ValueError('time_grid must be a real 1D array.')

        # Accept what is provided
        npts = len(time_grid)
        dt = None

    # Preallocate waveform
    wave = np.zeros((2, npts))

    # Loop over events
    for n in range(len(fapt)):
        # Pull the parameters out
        freq = fapt[n][0]
        ampl = fapt[n][1]
        phi = fapt[n][2]
        start_time = fapt[n][3]
        end_time = fapt[n][4]

        # Get the time interval mask
        time_mask = (time_grid >= start_time) & (time_grid <= end_time)

        # Add event to the waveform, anticlockwise rotation sense
        wave[0, :] += ampl * np.cos(2 * np.pi * freq * time_grid + phi) * time_mask
        wave[1, :] += ampl * np.sin(2 * np.pi * freq * time_grid + phi) * time_mask

    return wave, dt, time_grid


def _grumble(fapt: list, have_grid: bool) -> None:
    """Consistency enforcement."""
    if not isinstance(fapt, list):
        raise ValueError('fapt must be a list of five-element arrays.')
    for n in range(len(fapt)):
        event = np.asarray(fapt[n])
        if not np.isrealobj(event) or event.size != 5:
            raise ValueError('fapt must be a list of real five-element arrays.')
        if event[1] < 0:
            raise ValueError('negative amplitude found in fapt.')
        if event[3] >= event[4]:
            raise ValueError('end time precedes start time in fapt.')
    if (not have_grid) and max(abs(item[0]) for item in fapt) == 0:
        raise ValueError('all frequencies in fapt are zero, an explicit time_grid must be supplied.')
