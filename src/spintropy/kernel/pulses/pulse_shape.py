"""
Amplitude envelopes of pulse waveforms.

Syntax:

    waveform = pulse_shape(pulse_name, npoints)

Parameters:

    pulse_name - the name of the pulse (see function text)

    npoints    - number of points in the pulse

Output:

    waveform - normalised waveform as a vector

Translated from pulse_shape.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=pulse_shape.m

"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def pulse_shape(pulse_name: str, npoints: int) -> np.ndarray:
    """Returns the amplitude envelope of a named pulse waveform."""

    # Check consistency
    _grumble(pulse_name, npoints)

    # A whole-number float passes validation and must size arrays as an integer
    npoints = int(npoints)

    # Choose the shape
    if pulse_name == 'gaussian':
        time_grid = np.linspace(-2, 2, npoints)
        waveform = norm.pdf(time_grid) / np.sqrt(2)

    elif pulse_name == 'sinc5':
        time_grid = np.linspace(-5, 5, npoints)
        waveform = np.pi * np.sinc(time_grid)

    elif pulse_name == 'sinc3':
        time_grid = np.linspace(-3, 3, npoints)
        waveform = np.pi * np.sinc(time_grid)

    elif pulse_name == 'rectangular':
        waveform = np.ones(npoints)

    else:
        # Complain and bomb out
        raise ValueError('unknown pulse name.')

    return waveform


def _grumble(pulse_name: str, npoints: int) -> None:
    """Input validation for pulse_shape."""

    if not isinstance(pulse_name, str):
        raise ValueError('pulse_name parameter must be a character string.')

    if not np.isscalar(npoints) or not np.isreal(npoints) or npoints < 1 or npoints != int(npoints):
        raise ValueError('npoints parameter must be a positive real integer greater than 1.')
