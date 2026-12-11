"""
Frequency-swept inversion pulse with offset-independent adiabati-
city (Tannus and Garwood, JMR A 120, 133 (1996)). The user supp-
lies an amplitude modulation function; the frequency sweep that
makes the adiabaticity factor the same for every offset inside
the sweep bandwidth is obtained by integrating the square of that
amplitude function. Syntax:

    Cx, Cy, durs, ints, amps, phis, frqs = oia_pulse(npts, dur, bwidth,
                                                       am_fun,
                                                       cartesian_only)

Parameters:

    npts    - number of discretisation points in
              the waveform, a scalar integer not
              smaller than 2

    dur     - pulse duration, seconds, a positive
              scalar

    bwidth  - sweep bandwidth around zero frequ-
              ency, Hz, a positive scalar

    am_fun  - amplitude modulation function, F1(tau)
              in Table 1 of the paper, a callable that
              accepts a vector of normalised times in
              the [-1,1] interval and returns a vector
              of non-negative floating-point amplitu-
              des that are positive at all interior
              points, the scale of which does not mat-
              ter because the envelope is normalised
              to unit peak amplitude internally

    cartesian_only - when True, the default, sampling too coarse
              for the Cartesian (Cx, Cy) representation is
              an error; when False, it is a warning, because
              the amplitude-frequency outputs stay valid at
              that sampling.

Outputs:

    Cx      - real part of the waveform, calibrated to
              the same adiabaticity factor as the
              inversion pulse in chirp_pulse, rad/s,
              a vector with npts elements

    Cy      - imag part of the waveform, calibrated to
              the same adiabaticity factor as the
              inversion pulse in chirp_pulse, rad/s,
              a vector with npts elements

    durs    - slice durations for piecewise-constant
              approximation, seconds, a vector with
              npts elements

    ints    - interval durations for piecewise-linear
              approximation, seconds, a vector with
              npts-1 elements

    amps    - waveform amplitudes, rad/s, a vector
              with npts elements

    phis    - waveform phases, radians, zero at the
              centre of the pulse, a vector with
              npts elements

    frqs    - waveform frequencies, Hz, a vector
              with npts elements

Note: the amplitude functions in Table 1 of the paper, written
      with the 1% edge truncation used there, are

          Lorentz    lambda tau: 1 / (1 + 99 * tau**2)
          HS         lambda tau: 1 / np.cosh(np.arccosh(1 / 0.01) * tau)
          Gauss      lambda tau: np.exp(-np.log(100) * tau**2)
          Hanning    lambda tau: (1 + np.cos(np.pi * tau)) / 2
          HSn        lambda tau: 1 / np.cosh(np.arccosh(1 / 0.01) * tau**n)
          Sin^n      lambda tau: 1 - np.abs(np.sin(np.pi * tau / 2)) ** n

      and the hand drawn pulse in Figure 3 of the paper is any
      smooth function that is positive inside the pulse and
      may vanish only at its two ends.

Note: the frequency sweep runs from -bwidth/2 to +bwidth/2; for
      a chirp pulse, which has a constant amplitude function, the
      output of this function coincides with chirp_pulse.

Translated from oia_pulse.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=oia_pulse.m

"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline

from spintropy import mlinspace, polar2cartesian


def oia_pulse(
    npts: int | float | np.integer | np.floating,
    dur: int | float | np.integer | np.floating,
    bwidth: int | float | np.integer | np.floating,
    am_fun: Callable[[np.ndarray], np.ndarray],
    cartesian_only: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Offset-independent adiabaticity pulse for a user-supplied amplitude envelope.

    Returns 7 outputs on every path: Cx, Cy, durs, ints, amps, phis,
    frqs. Use tuple unpacking for the outputs you need.

    Parameters
    ----------
    cartesian_only : bool, optional
        When True, the default, sampling too coarse for the Cartesian
        (Cx, Cy) representation raises. When False, it warns, because
        the amplitude-frequency outputs (amps, frqs) stay valid at
        that sampling.
    """

    # Check consistency
    _grumble(npts, dur, bwidth, am_fun, cartesian_only)

    # A whole-number float passes validation and must size grids and arrays as an integer
    npts = int(npts)

    # Normalised time grid
    time_grid = mlinspace(-0.5, 0.5, npts)
    ints = dur * np.diff(time_grid)
    durs = (dur / npts) * np.ones(npts)

    # Amplitude function on the [-1,1] interval, unit peak
    am_vals = am_fun(2 * time_grid)
    # DIV: 2611cdb5f3c1a8277ece8a
    if (
        not isinstance(am_vals, np.ndarray)
        or am_vals.dtype.kind != 'f'
        or am_vals.ndim != 1
        or am_vals.size != npts
        or not np.all(np.isfinite(am_vals))
        or np.any(am_vals < 0)
        or np.all(am_vals == 0)
        or np.any(am_vals[1:-1] == 0)
    ):
        raise ValueError(
            'am_fun must return a row of non-negative finite floating-point numbers, positive inside the pulse.'
        )
    am_vals = am_vals / np.max(am_vals)

    # Sweep rate proportional to the amplitude squared, Eq. 6 in the paper
    sweep_cdf = cumulative_trapezoid(am_vals**2, time_grid, initial=0)
    sweep_cdf = sweep_cdf / sweep_cdf[-1]

    # Frequencies and phases, zero phase at the centre of the pulse
    frqs = bwidth * (sweep_cdf - 0.5)
    phis = 2 * np.pi * dur * cumulative_trapezoid(frqs, time_grid, initial=0)
    phis = phis - CubicSpline(time_grid, phis)(0.0)

    # Check sampling adequacy
    # DIV: 2d82ba138aa004d0455602
    phi_jumps = 2 * np.pi * np.maximum(np.abs(frqs[:-1]), np.abs(frqs[1:])) * ints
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

    # Amplitude with the same adiabaticity factor as chirp_pulse
    amps = 2 * np.pi * np.sqrt(bwidth / (dur * np.trapezoid(am_vals**2, time_grid))) * am_vals

    # Convert into Cartesian coordinates
    Cx, Cy, _, _, _, _, _, _ = polar2cartesian(amps, phis)

    return Cx, Cy, durs, ints, amps, phis, frqs


def _grumble(
    npts: int | float | np.integer | np.floating,
    dur: int | float | np.integer | np.floating,
    bwidth: int | float | np.integer | np.floating,
    am_fun: Callable[[np.ndarray], np.ndarray],
    cartesian_only: bool,
) -> None:
    """Consistency enforcement for oia_pulse."""

    # DIV: 0ac847126b380be5fc4a56
    if not _is_real_scalar(npts) or not np.isfinite(npts) or npts < 2 or npts % 1 != 0:
        raise ValueError('npts must be a finite real floating-point integer greater than 1.')
    if not _is_real_scalar(dur) or not np.isfinite(dur) or dur <= 0:
        raise ValueError('dur must be a finite positive real floating-point number.')
    if not _is_real_scalar(bwidth) or not np.isfinite(bwidth) or bwidth <= 0:
        raise ValueError('bwidth must be a finite positive real floating-point number.')
    if not callable(am_fun):
        raise ValueError('am_fun must be a function handle.')
    if not isinstance(cartesian_only, (bool, np.bool_)):
        raise ValueError('cartesian_only must be True or False.')


def _is_real_scalar(value: object) -> bool:
    """True for a Python or NumPy real number that is not a boolean."""

    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


# One of the authors (A.T.) asked his 11-year-old son to hand
# draw an arbitrary F1(t) function. He was instructed to start
# and end at amplitude zero and to keep the shape relatively
# smooth avoiding steep changes.
#
# Alberto Tannus and Michael Garwood,
# J. Magn. Reson. A 120, 133 (1996)
