"""
Chirp pulse waveform with a sine bell power or a quarter-sine
amplitude fade-in and fade-out. Generates unidirectional chirps
or saltire chirps which are super-positions of two counter-
sweeping chirps.

Syntax:

    Cx, Cy, durs, ints, amps, phis, frqs = chirp_pulse(npts, dur,
                                                         bwidth, smp,
                                                         pulse_type,
                                                         cartesian_only)

Parameters:

    npts        - number of discretization points in
                  the waveform

    dur         - pulse duration, seconds

    bwidth      - chirp sweep bandwidth around
                  zero frequency, Hz

    pulse_type  - 'wurst', 'smoothed', or 'saltire'; the
                   default is uniform time grid, to get
                   adaptive sampling, add '-adaptive'

    smp         - smoothing parameter; for 'wurst', this
                  is the power in

                               1-|sin(x)^smp|

                  as x approaches pi/2 at either the edge
                  of the pulse. For 'smoothed' and 'salti-
                  re', this is the fraction of the pulse
                  duration (in percent) that is affected
                  by a sine bell fade-in and fade-out: 0
                  means square amplitude envelope and 50
                  means sine bell envelope.

    cartesian_only - when True, the default, sampling too coarse
                  for the Cartesian (Cx, Cy) representation is
                  an error; when False, it is a warning, because
                  the amplitude-frequency outputs stay valid at
                  that sampling.

Outputs:

    Cx      - real part of the waveform, calibrated to
              produce an inversion pulse, rad/s

    Cy      - imag part of the waveform, calibrated to
              produce an inversion pulse, rad/s

    durs    - slice durations for piecewise-constant
              approximation, seconds

    ints    - interval durations for piecewise-linear
              approximation, seconds

    amps    - waveform amplitudes, rad/s

    phis    - waveform phases, rad

    frqs    - waveform frequencies, Hz, or None for
              the saltire pulse, which is not mono-
              chromatic

Note: Cy is zero for the saltire pulse, this radically changes
      its phase and amplitude profiles.

Translated from chirp_pulse.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    jeannicolas.dumez@cnrs.fr
    ludmilla.guduff@cnrs.fr
    mariagrazia.concilio@sjtu.edu.cn
    mohammadali.foroozandeh@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=chirp_pulse.m

"""

from __future__ import annotations

import warnings

import numpy as np
from spintropy import mlinspace, polar2cartesian


def chirp_pulse(
    npts: int | np.integer,
    dur: int | float | np.integer | np.floating,
    bwidth: int | float | np.integer | np.floating,
    smp: int | float | np.integer | np.floating,
    pulse_type: str,
    cartesian_only: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Chirp pulse waveform generator with smoothing options.

    Returns 7 outputs on every path: Cx, Cy, durs, ints, amps, phis,
    frqs. Use tuple unpacking for the outputs you need. `frqs` is
    None for the saltire pulse, which is not monochromatic and for
    which no frequency sequence is defined.

    Parameters
    ----------
    cartesian_only : bool, optional
        When True, the default, sampling too coarse for the Cartesian
        (Cx, Cy) representation raises. When False, it warns, because
        the amplitude-frequency outputs (amps, frqs) stay valid at
        that sampling.
    """

    # Check consistency
    _grumble(npts, dur, bwidth, smp, pulse_type, cartesian_only)

    # A whole-number float passes validation and must size grids and arrays as an integer
    npts = int(npts)

    # Recursive call for saltire
    if 'saltire' in pulse_type:
        # Request a smoothed chirp
        smooth_type = pulse_type.replace('saltire', 'smoothed')
        # DIV: d8c5e5ac7367cb3fbe4416
        Cx, Cy, durs, ints, _, _, _ = chirp_pulse(npts, dur, bwidth, smp, smooth_type, cartesian_only=True)

        # Zero out Y component and update parameters
        Cy = np.zeros_like(Cy)
        amps = np.abs(Cx)
        phis = np.pi * (Cx < 0)

        # Saltire pulses are not monochromatic
        # DIV: 294262dda3d235c862fe04
        frqs = None

        return Cx, Cy, durs, ints, amps, phis, frqs

    # Decide the time grid
    if '-adaptive' in pulse_type:
        # Adaptive normalised time grid
        time_grid = mlinspace(-1.0, 1.0, npts)
        time_grid = np.sign(time_grid) * np.abs(time_grid) ** 0.75
        time_grid = time_grid / 2.0

        # For PWL: interval durations
        ints = dur * np.diff(time_grid)

        # For PWC: slice durations
        aux_grid = mlinspace(-1.0, 1.0, npts + 1)
        aux_grid = np.sign(aux_grid) * np.abs(aux_grid) ** 0.75
        aux_grid = aux_grid / 2.0
        durs = dur * np.diff(aux_grid)

    else:
        # Uniform normalised time grid
        time_grid = mlinspace(-0.5, 0.5, npts)

        # For PWL: interval durations
        ints = dur * np.diff(time_grid)

        # For PWC: slice durations
        durs = (dur / npts) * np.ones(npts)

    # Phase and frequency sequence
    phis = np.pi * dur * bwidth * (time_grid**2)
    frqs = bwidth * time_grid

    # Sampling adequacy check
    # DIV: e94e1f31247a2b1af0e141
    freq_grid = mlinspace(-bwidth / 2.0, bwidth / 2.0, npts - 1)
    phi_jumps = 2.0 * np.pi * np.abs(freq_grid) * ints
    if np.any(np.abs(phi_jumps) > np.pi):
        if cartesian_only:
            raise ValueError('insufficient number of points to sample the pulse.')
        else:
            warnings.warn(
                'insufficient number of points for Nyquist-adequate '
                'Cartesian sampling; amplitude-frequency outputs are '
                'still valid.',
                stacklevel=2,
            )

    # Amplitude sequence
    if pulse_type in ('wurst', 'wurst-adaptive'):
        # Pulse amplitude envelope
        # DIV: ee1625dc356ca90bde83e4
        amps = 1.0 - np.abs(np.sin(np.pi * time_grid)) ** smp

    elif pulse_type in ('smoothed', 'smoothed-adaptive'):
        # Number of points to fade either side
        np_do_smooth = int(np.sum(time_grid > (50.0 - smp) / 100.0))

        # Number of points to leave intact
        np_no_smooth = npts - 2 * np_do_smooth

        # Compute the amplitude envelope
        fade_in = np.sin(mlinspace(0, np.pi / 2.0, np_do_smooth))
        fade_out = fade_in[::-1]
        amps = np.concatenate([fade_in, np.ones(np_no_smooth), fade_out])

    else:
        # Complain and bomb out
        raise ValueError('unknown pulse type.')

    # Calibrate pulse amplitudes
    amps = 2.0 * np.pi * np.sqrt(bwidth / dur) * amps

    # Transform into Cartesian representation
    Cx, Cy, _, _, _, _, _, _ = polar2cartesian(amps, phis)

    return Cx, Cy, durs, ints, amps, phis, frqs


def _grumble(
    npts: int | np.integer,
    dur: int | float | np.integer | np.floating,
    bwidth: int | float | np.integer | np.floating,
    smp: int | float | np.integer | np.floating,
    pulse_type: str,
    cartesian_only: bool,
) -> None:
    """Input validation for chirp_pulse."""

    if not np.isscalar(dur) or not np.isreal(dur) or not np.isfinite(dur) or dur <= 0:
        raise ValueError('dur must be a finite positive real number.')

    if not np.isscalar(bwidth) or not np.isreal(bwidth) or not np.isfinite(bwidth) or bwidth <= 0:
        raise ValueError('bwidth must be a finite positive real number.')

    if not np.isscalar(npts) or not np.isreal(npts) or not np.isfinite(npts) or npts < 1 or npts != int(npts):
        raise ValueError('npts must be a finite positive real integer.')

    if not isinstance(pulse_type, str) or pulse_type not in (
        'wurst',
        'wurst-adaptive',
        'smoothed',
        'smoothed-adaptive',
        'saltire',
        'saltire-adaptive',
    ):
        raise ValueError('type must be a supported chirp pulse type.')

    if not np.isscalar(smp) or not np.isreal(smp) or not np.isfinite(smp):
        raise ValueError('smp must be a finite real scalar.')

    if 'wurst' in pulse_type and smp < 1:
        raise ValueError("smp for 'wurst' pulse must be greater than 1.")

    if 'smoothed' in pulse_type and (smp < 0 or smp > 50):
        raise ValueError("smp for 'smoothed' must be between 0 and 50.")

    if 'saltire' in pulse_type and (smp < 0 or smp > 50):
        raise ValueError("smp for 'saltire' must be between 0 and 50.")

    if not isinstance(cartesian_only, (bool, np.bool_)):
        raise ValueError('cartesian_only must be True or False.')
