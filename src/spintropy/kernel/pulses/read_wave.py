"""
Reads JCAMP-DX pulse waveform files (a few examples are distri-
buted with Spinach, see /kernel/pulses/pk_files).

Syntax:

    A, phi, Cx, Cy, scaling_factor = read_wave(filename, npoints,
                                               compute_cartesian=True)

Parameters:

    filename          -   a string containing the name of the file

    npoints           -   waveform upsampling or downsampling is
                          performed to this number of points

    compute_cartesian -   keyword, whether to compute Cx and Cy,
                          True by default

Outputs:

    A              -   polar amplitude at each slice

    phi            -   polar phase at each slice, radians

    Cx             -   Cartesian amplitude in X at each slice,
                       None when compute_cartesian is False

    Cy             -   Cartesian amplitude in Y at each slice,
                       None when compute_cartesian is False

    scaling_factor -   scaling factor for a given pulse shape

Note: put your own pulses into /kernel/pulses/pk_files; please
      also consider sending them to us.

Translated from read_wave.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    kpervushin@ntu.edu.sg
    mariagrazia.concilio@sjtu.edu.cn

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=read_wave.m

"""

from __future__ import annotations

import os
import numpy as np
from scipy.interpolate import PchipInterpolator
from spintropy import mlinspace, polar2cartesian


def read_wave(
    filename: str,
    npoints: int,
    *,
    compute_cartesian: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, float]:
    """Reads JCAMP-DX pulse waveform files and resamples them.

    Returns (A, phi, Cx, Cy, scaling_factor), with None in Cx and Cy
    when compute_cartesian is False.
    """

    # Check consistency
    _grumble(filename, npoints, compute_cartesian)

    # A whole-number float passes validation and must size the grid as an integer
    npoints = int(npoints)

    # Locate the pk_files directory relative to this module
    module_dir = os.path.dirname(os.path.abspath(__file__))
    pk_path = os.path.join(module_dir, 'pk_files', filename)

    # Read the waveform file
    with open(pk_path, 'r') as fh:
        raw_lines = fh.readlines()

    # Parse numeric data and scaling factor
    waveform_data = []
    scaling_factor = None

    for line in raw_lines:
        stripped = line.strip()

        # Check for scaling factor header
        if len(stripped) > 17 and stripped[:17] == '##$SHAPE_INTEGFAC':
            try:
                scaling_factor = float(stripped[18:].strip().lstrip('=').strip())
            except ValueError:
                pass
            continue

        # Skip comment/header lines
        if stripped.startswith('##') or stripped == '':
            continue

        # Try to parse as numeric data (amplitude, phase)
        parts = stripped.replace(',', ' ').split()
        if len(parts) >= 2:
            try:
                amp_val = float(parts[0])
                phi_val = float(parts[1])
                waveform_data.append([amp_val, phi_val])
            except ValueError:
                continue

    if scaling_factor is None or np.isnan(scaling_factor):
        raise ValueError("the scaling factor string '##$SHAPE_INTEGFAC= ' must be present in the pk_file.")

    waveform = np.array(waveform_data)

    # Get amplitude and phase
    A = waveform[:, 0] / 100.0
    phi = np.unwrap(np.pi * waveform[:, 1] / 180.0)

    # Resample amplitude and phase using PCHIP interpolation
    npts_orig = A.size
    x_orig = mlinspace(0, 1, npts_orig)
    x_new = mlinspace(0, 1, npoints)

    A = PchipInterpolator(x_orig, A)(x_new)
    phi = PchipInterpolator(x_orig, phi)(x_new)

    # Convert into Cartesian coordinates, if required
    Cx: np.ndarray | None = None
    Cy: np.ndarray | None = None
    if compute_cartesian:
        Cx, Cy, _, _, _, _, _, _ = polar2cartesian(A, phi)

    return A, phi, Cx, Cy, scaling_factor


def _grumble(filename: str, npoints: int, compute_cartesian: bool) -> None:
    """Input validation for read_wave."""

    if not isinstance(filename, str):
        raise ValueError('filename must be a character string.')

    if (
        not np.isscalar(npoints)
        or not np.isreal(npoints)
        or not np.isfinite(npoints)
        or npoints < 1
        or npoints != int(npoints)
    ):
        raise ValueError('npoints must be a positive real integer.')

    if not isinstance(compute_cartesian, bool):
        raise ValueError('compute_cartesian must be True or False.')
