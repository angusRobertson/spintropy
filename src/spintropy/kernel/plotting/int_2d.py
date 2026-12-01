"""
Contour plotting utility with non-linear adaptive contour spacing and
2D integration using mouse or an interval file. Syntax:

    int_2d(spin_system, spectrum, parameters, ncont,
           delta, k, ncol, m, signs, filename)

Parameters:

    spectrum - a real matrix containing the 2D NMR spectrum

    parameters['sweep']       - one or two sweep widths, Hz

    parameters['spins']       - list with one or two character
                                strings specifying the working spins

    parameters['offset']      - one or two transmitter offsets, Hz

    parameters['axis_units']  - axis units ('ppm', 'Hz', 'Gauss')

    ncont     - the number of contours, a reasonable value is 20

    delta     - minimum and maximum elevation (as a fraction of the
                total intensity) of the contours above the baseline.
                A good starting value is [0.02, 0.2, 0.02, 0.2]. The
                first pair of numbers refers to the positive conto-
                urs and the second pair to the negative ones.

    k    - a coefficient that controls the curvature of the contour
           spacing function: k=1 corresponds to linear spacing and
           k>1 bends the spacing curve to increase the sampling den-
           sity near the baseline. A reasonable value is 2.

    ncol - number of colours in the colour map; around 256 is fine

    m    - the curvature of the colour map: m=1 corresponds to a li-
           near colour ramp into the red for positive contours, and
           into the blue for negative contours. A reasonable value
           for high-contrast plotting is 6.

    signs   - can be set to 'positive', 'negative' or 'both' - this
              will cause the corresponding contours to be plotted.

    filename  - the name of the interval file. If this file does not
                exist, the integration intervals are saved into this
                file. If it does exist, the function prints the in-
                tegrals over the intervals found in this file.

Outputs:

    this function creates a figure and writes the interval file

Note: the following functions are used to compute contour levels:

 cont_levs_pos = (delta[1]-delta[0])*smax*linspace(0,1,ncont)**k + smax*delta[0]
 cont_levs_neg = (delta[3]-delta[2])*smin*linspace(0,1,ncont)**k + smin*delta[2]

where smin and smax are computed from the spectrum matrix.

Translated from int_2d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=int_2d.m

"""

from __future__ import annotations

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import NdBSpline, make_interp_spline
from scipy.integrate import dblquad
from spintropy import num2str, plot_2d, report


def int_2d(
    spin_system: dict,
    spectrum: np.ndarray,
    parameters: dict,
    ncont: int,
    delta: list,
    k: int | float | np.integer | np.floating,
    ncol: int,
    m: int | float | np.integer | np.floating,
    signs: str,
    filename: str,
) -> None:
    """Contour plotting and 2D integration of NMR spectra.

    Parameters
    ----------
    spin_system : dict
        Primary Spinach data structure.
    spectrum : np.ndarray
        A real matrix containing the 2D NMR spectrum.
    parameters : dict
        Must contain 'sweep', 'spins', 'offset', 'axis_units'.
    ncont : int
        Number of contours.
    delta : list
        Four-element list [pos_min, pos_max, neg_min, neg_max].
    k : float
        Curvature coefficient for contour spacing.
    ncol : int
        Number of colours in the colour map.
    m : float
        Curvature of the colour map.
    signs : str
        'positive', 'negative', or 'both'.
    filename : str
        Name of the interval file.
    """

    # Check consistency
    _grumble(filename)

    # Do contour plotting (a detailed grumbler inside)
    f2, f1, S = plot_2d(spin_system, spectrum, parameters, ncont, delta, k, ncol, m, signs)

    # Create the interpolant
    # KEEP: 2673050559a2cb7a4017da
    interpolator = _spline_interpolant(f1, f2, S.T)

    # Check if the file exists
    if not os.path.isfile(filename):
        # Get the counter going
        n = 0

        # Report to the user
        report(spin_system, 'define the box by clicking on its opposite corners.')
        report(spin_system, f'saving integration ranges into {filename} ...')

        # Storage for ranges
        ranges = []

        # Proceed with interactive integration
        try:
            while True:
                # Get mouse input (two clicks)
                pts = plt.ginput(2)
                if len(pts) < 2:
                    break

                x_range = [pts[0][0], pts[1][0]]
                y_range = [pts[0][1], pts[1][1]]
                ranges.append({'x': x_range, 'y': y_range})

                # Write the file
                with open(filename, 'w') as fh:
                    json.dump(ranges, fh)

                # Define integration function handle
                def fhandle(y_val, x_val):
                    return interpolator((x_val, y_val))

                # Compute the integral
                # KEEP: c52fca0f050941a55495d7
                I_val, _ = dblquad(fhandle, x_range[0], x_range[1], y_range[0], y_range[1], epsabs=1e-3, epsrel=1e-3)

                # Report to the user
                report(spin_system, f'recorded X range: {num2str(min(x_range))} to {num2str(max(x_range))}')
                report(spin_system, f'recorded Y range: {num2str(min(y_range))} to {num2str(max(y_range))}')
                report(spin_system, f'integral: {num2str(I_val)}')

                # Increment counter
                n += 1

        except KeyboardInterrupt:
            pass

    else:
        # Load ranges from file
        report(spin_system, 'found the ranges file, integrals:')
        with open(filename, 'r') as fh:
            ranges = json.load(fh)

        # Perform automatic integration
        for n in range(len(ranges)):
            # Define integration function handle
            def fhandle(y_val, x_val):
                return interpolator((x_val, y_val))

            # Compute the integral
            x_range = ranges[n]['x']
            y_range = ranges[n]['y']
            # KEEP: 5d2491598b712bba9bc354
            I_val, _ = dblquad(fhandle, x_range[0], x_range[1], y_range[0], y_range[1], epsabs=1e-3, epsrel=1e-3)

            # Report to the user
            report(spin_system, num2str(I_val))


def _spline_interpolant(f1: np.ndarray, f2: np.ndarray, values: np.ndarray) -> NdBSpline:
    """griddedInterpolant(F1,F2,values,'spline'), which extrapolates with the spline by default."""

    # Solve for the not-a-knot coefficients one direction at a time
    spline_f1 = make_interp_spline(f1, values, k=3, axis=0)
    spline_f2 = make_interp_spline(f2, spline_f1.c, k=3, axis=1)

    # The second spline's coefficients come with its own direction first
    return NdBSpline((spline_f1.t, spline_f2.t), np.moveaxis(spline_f2.c, 0, 1), 3, extrapolate=True)


def _grumble(filename: str) -> None:
    """Consistency enforcement for int_2d inputs."""
    if not isinstance(filename, str):
        raise ValueError('filename argument must be a character string.')
