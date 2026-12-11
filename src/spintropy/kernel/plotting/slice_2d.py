"""
Contour plotting utility with non-linear adaptive contour spacing and
1D slice extraction using mouse. Syntax:

    slice_2d(spin_system, spectrum, parameters, ncont, delta, k, ncol, m, signs)

Parameters:

    spectrum - a real matrix containing the 2D NMR spectrum

    parameters['sweep']       -  one or two sweep widths, Hz

    parameters['spins']       -  list with one or two character
                                  strings specifying the working spins

    parameters['offset']      -  one or two transmitter offsets, Hz

    parameters['zerofill']    -  one or two point counts in F1 and F2

    parameters['axis_units']  -  axis units ('ppm', 'Hz', 'Gauss')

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

Outputs:

    this function creates a figure with interactive slice extraction

Note: the following functions are used to compute contour levels:

 cont_levs_pos=delta[1]*smax*linspace(0,1,ncont)**k+smax*delta[0]
 cont_levs_neg=delta[1]*smin*linspace(0,1,ncont)**k+smin*delta[0]

where smin and smax are computed from the spectrum matrix.

Translated from slice_2d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=slice_2d.m

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import report
from spintropy.kernel.plotting.int_2d import _spline_interpolant


def slice_2d(
    spin_system: dict,
    spectrum: np.ndarray,
    parameters: dict,
    ncont: int,
    delta: np.ndarray | list[float],
    k: int,
    ncol: int,
    m: int,
    signs: str,
) -> None:
    """Interactive 2D contour plot with 1D slice extraction via mouse clicks.

    Creates a three-panel figure: left panel shows the 2D contour plot,
    middle and right panels show F1 and F2 slices extracted at the
    clicked position. The slicing loop runs until the figure is closed.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    spectrum : ndarray
        2D real spectrum matrix.
    parameters : dict
        Dictionary with 'sweep', 'spins', 'offset', 'zerofill', 'axis_units' keys.
    ncont : int
        Number of contour levels.
    delta : array_like
        Four-element array [pos_min, pos_max, neg_min, neg_max] as
        fractions of total intensity.
    k : int
        Contour spacing curvature (1 = linear, >1 = denser near baseline).
    ncol : int
        Number of colours in the colour map.
    m : int
        Colour map curvature parameter.
    signs : str
        Which contours to plot: 'positive', 'negative', or 'both'.
    """

    # Set common defaults
    parameters = _defaults(spin_system, parameters)

    # Check consistency
    _grumble(spin_system, spectrum, parameters, ncont, delta, k, ncol, m, signs)

    # Accommodate homonuclear 2D sequences
    if len(parameters['spins']) == 1:
        parameters['spins'] = [parameters['spins'][0], parameters['spins'][0]]
    if np.size(parameters['offset']) == 1:
        parameters['offset'] = [np.ravel(parameters['offset'])[0]] * 2
    if np.size(parameters['sweep']) == 1:
        parameters['sweep'] = [np.ravel(parameters['sweep'])[0]] * 2
    if np.size(parameters['zerofill']) == 1:
        parameters['zerofill'] = [np.ravel(parameters['zerofill'])[0]] * 2

    # Import plot_2d for contour plotting
    from spintropy import plot_2d, plot_1d

    # Do contour plotting
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    plt.sca(axes[0])
    f2, f1, S = plot_2d(spin_system, spectrum, parameters, ncont, delta, k, ncol, m, signs)
    axes[0].set_title('2D spectrum')

    # Get the spectrum extents
    spec_min = np.min(spectrum)
    spec_max = np.max(spectrum)

    # Create the interpolant
    # KEEP: f8ec4e017d0ad177c6f3b2
    interp = _spline_interpolant(f1, f2, S.T)

    def _on_click(event):
        """Handle mouse click events for slice extraction."""
        if event.inaxes != axes[0]:
            return

        x, y = event.xdata, event.ydata

        # Compute the traces
        trace_f1 = np.array([interp((x, f2_val)) for f2_val in f2])
        trace_f2 = np.array([interp((f1_val, y)) for f1_val in f1])

        # Plot F1 slice
        axes[1].clear()
        parameters_f1 = dict(parameters)
        parameters_f1['spins'] = [parameters['spins'][0]]
        parameters_f1['offset'] = [parameters['offset'][0]]
        parameters_f1['sweep'] = [parameters['sweep'][0]]
        if 'zerofill' in parameters:
            parameters_f1['zerofill'] = [parameters['zerofill'][0]]
        plt.sca(axes[1])
        plot_1d(spin_system, trace_f1, parameters_f1)
        axes[1].set_ylim([spec_min, spec_max])
        axes[1].set_title('F1 slice')

        # Plot F2 slice
        axes[2].clear()
        parameters_f2 = dict(parameters)
        if len(parameters['spins']) >= 2:
            parameters_f2['spins'] = [parameters['spins'][1]]
        if len(parameters['offset']) >= 2:
            parameters_f2['offset'] = [parameters['offset'][1]]
        parameters_f2['sweep'] = [parameters['sweep'][1]]
        if 'zerofill' in parameters:
            parameters_f2['zerofill'] = [parameters['zerofill'][1]]
        plt.sca(axes[2])
        plot_1d(spin_system, trace_f2, parameters_f2)
        axes[2].set_ylim([spec_min, spec_max])
        axes[2].set_title('F2 slice')

        fig.canvas.draw_idle()

    # Connect the click handler
    fig.canvas.mpl_connect('button_press_event', _on_click)

    plt.tight_layout()


def _defaults(spin_system: dict, parameters: dict) -> dict:
    """Set default parameters for slice_2d."""
    if 'offset' not in parameters:
        report(spin_system, 'parameters.offset field not set, assuming zero offsets.')
        parameters['offset'] = [0.0] * len(parameters['spins'])
    if 'axis_units' not in parameters:
        report(spin_system, 'parameters.axis_units field not set, assuming ppm.')
        parameters['axis_units'] = 'ppm'
    return parameters


def _grumble(
    spin_system: dict,
    spectrum: np.ndarray,
    parameters: dict,
    ncont: int,
    delta: np.ndarray | list[float],
    k: int,
    ncol: int,
    m: int,
    signs: str,
) -> None:
    """Input validation for slice_2d."""

    spectrum = np.asarray(spectrum)
    if spectrum.ndim != 2:
        raise ValueError('spectrum must be a matrix.')

    if 'offset' not in parameters:
        raise ValueError('offsets should be specified in parameters["offset"].')
    if np.size(parameters['offset']) not in (1, 2):
        raise ValueError('parameters["offset"] should have one or two elements.')

    if 'sweep' not in parameters:
        raise ValueError('sweep widths should be specified in parameters["sweep"].')
    if np.size(parameters['sweep']) not in (1, 2):
        raise ValueError('parameters["sweep"] should have one or two elements.')

    if 'axis_units' not in parameters:
        raise ValueError('axis units must be specified in parameters["axis_units"].')
    if not isinstance(parameters['axis_units'], str):
        raise ValueError('parameters["axis_units"] must be a string.')

    if 'zerofill' not in parameters:
        raise ValueError('point counts should be specified in parameters["zerofill"].')
    zf = np.atleast_1d(np.asarray(parameters['zerofill']))
    if not np.isrealobj(zf) or np.any(zf < 1) or np.any(np.mod(zf, 1) != 0) or zf.size not in (1, 2):
        raise ValueError('parameters["zerofill"] must have one or two positive integer elements.')

    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"].')
    if not parameters['spins']:
        raise ValueError('parameters["spins"] variable cannot be empty.')
    if not isinstance(parameters['spins'], list):
        raise ValueError('parameters["spins"] should be a list of strings.')
    if len(parameters['spins']) not in (1, 2):
        raise ValueError('parameters["spins"] list should have one or two elements.')
    for s in parameters['spins']:
        if not isinstance(s, str):
            raise ValueError('elements of parameters["spins"] must be strings.')
        if s not in spin_system['comp']['isotopes']:
            raise ValueError('one of the isotopes in parameters["spins"] is not present in the system.')

    if not isinstance(ncont, int) or ncont < 1:
        raise ValueError('ncont parameter must be a positive integer.')

    delta = np.asarray(delta)
    if delta.size != 4 or not np.isrealobj(delta) or np.any(delta > 1) or np.any(delta < 0):
        raise ValueError('delta parameter must be a list with four real elements between 0 and 1.')

    if not isinstance(k, int) or k < 1:
        raise ValueError('k parameter must be a positive integer.')
    if not isinstance(ncol, int) or ncol < 1:
        raise ValueError('ncol parameter must be a positive integer.')
    if not isinstance(m, int) or m < 1:
        raise ValueError('m parameter must be a positive integer.')
    if not isinstance(signs, str):
        raise ValueError('signs parameter must be a string.')
