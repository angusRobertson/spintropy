"""
Stack plotting utility for 2D NMR spectra. Syntax:

    stack_2d(spin_system, spectrum, parameters, stack_dim, alpha_fun=None)

Parameters:

    spectrum - a real matrix containing the 2D NMR spectrum

    parameters['sweep']       -  one or two sweep widths, Hz

    parameters['spins']       -  list with one or two character
                                  strings specifying the working spins

    parameters['offset']      -  one or two transmitter offsets, Hz

    parameters['axis_units']  -  axis units ('ppm', 'Hz', 'Gauss')

    stack_dim              -  stacking dimension, 1 or 2

    alpha_fun              -  optional callable that takes a spectral
                              slice and returns the alpha value that
                              regulates stack line opacity

Outputs:

    this function updates the current figure

Translated from stack_2d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=stack_2d.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from spintropy import kxlabel, kylabel, report, spin

# The width of the stack lines, in points
_LINE_WIDTH_POINTS = 0.5


def stack_2d(
    spin_system: dict,
    spectrum: np.ndarray,
    parameters: dict,
    stack_dim: int,
    alpha_fun: Callable[..., Any] | None = None,
) -> None:
    """Creates a 3D stack plot of a 2D NMR spectrum.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    spectrum : ndarray
        2D real spectrum matrix.
    parameters : dict
        Dictionary with 'sweep', 'spins', 'offset', 'axis_units' keys.
    stack_dim : int
        Stacking dimension, 1 or 2.
    alpha_fun : callable, optional
        Function that takes a 1D slice and returns an alpha (opacity)
        value. Default is sqrt(norm(x, 2)).
    """

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Set common defaults
    parameters = _defaults(spin_system, parameters)

    # Default measure of stack line opacity
    if alpha_fun is None:
        alpha_fun = lambda x: np.sqrt(np.linalg.norm(x, 2))

    # Check consistency
    _grumble(spectrum, parameters, stack_dim)

    # Convert to real array
    spectrum = np.asarray(spectrum)

    # If a complex spectrum is received, plot both components
    if np.any(np.imag(spectrum) != 0):
        stack_2d(spin_system, np.real(spectrum), parameters, stack_dim, alpha_fun)
        stack_2d(spin_system, np.imag(spectrum), parameters, stack_dim, alpha_fun)
        return

    # Inform the user
    report(spin_system, 'plotting...')

    # Accommodate homonuclear 2D sequences
    if len(parameters['spins']) == 1:
        parameters['spins'] = [parameters['spins'][0], parameters['spins'][0]]
    if np.size(parameters['offset']) == 1:
        parameters['offset'] = [np.ravel(parameters['offset'])[0]] * 2
    if np.size(parameters['sweep']) == 1:
        parameters['sweep'] = [np.ravel(parameters['sweep'])[0]] * 2

    # Build axes using ft_axis
    from spintropy import ft_axis

    axis_f1 = ft_axis(parameters['offset'][0], parameters['sweep'][0], spectrum.shape[1])
    axis_f2 = ft_axis(parameters['offset'][1], parameters['sweep'][1], spectrum.shape[0])

    # Convert the units
    axis_units = parameters['axis_units']
    if axis_units == 'ppm':
        _, gamma_f1, _ = spin(parameters['spins'][0])
        _, gamma_f2, _ = spin(parameters['spins'][1])
        axis_f1 = 1e6 * (2 * np.pi) * axis_f1 / (gamma_f1 * spin_system['inter']['magnet'])
        axis_f2 = 1e6 * (2 * np.pi) * axis_f2 / (gamma_f2 * spin_system['inter']['magnet'])
        axis_f1_label = f'F1: {parameters["spins"][0]} chemical shift / ppm'
        axis_f2_label = f'F2: {parameters["spins"][1]} chemical shift / ppm'
    elif axis_units == 'Gauss':
        _, gamma_e, _ = spin('E')
        axis_f1 = 10000 * (spin_system['inter']['magnet'] - 2 * np.pi * axis_f1 / gamma_e)
        axis_f2 = 10000 * (spin_system['inter']['magnet'] - 2 * np.pi * axis_f2 / gamma_e)
        axis_f1_label = 'F1: magnetic induction / Gauss'
        axis_f2_label = 'F2: magnetic induction / Gauss'
    elif axis_units == 'Hz':
        axis_f1_label = f'F1: {parameters["spins"][0]} linear frequency / Hz'
        axis_f2_label = f'F2: {parameters["spins"][1]} linear frequency / Hz'
    elif axis_units == 'kHz':
        axis_f1 = 0.001 * axis_f1
        axis_f2 = 0.001 * axis_f2
        axis_f1_label = f'F1: {parameters["spins"][0]} linear frequency / kHz'
        axis_f2_label = f'F2: {parameters["spins"][1]} linear frequency / kHz'
    elif axis_units == 'MHz':
        axis_f1 = 1e-6 * axis_f1
        axis_f2 = 1e-6 * axis_f2
        axis_f1_label = f'F1: {parameters["spins"][0]} linear frequency / MHz'
        axis_f2_label = f'F2: {parameters["spins"][1]} linear frequency / MHz'
    elif axis_units == 'points':
        axis_f1 = np.arange(1, spectrum.shape[1] + 1)
        axis_f2 = np.arange(1, spectrum.shape[0] + 1)
        axis_f1_label = f'F1: {parameters["spins"][0]} linear frequency / points'
        axis_f2_label = f'F2: {parameters["spins"][1]} linear frequency / points'
    else:
        raise ValueError('unknown axis units.')

    # Get Cartesian arrays of points in 3D
    X, Y = np.meshgrid(axis_f2, axis_f1)
    Z = spectrum.T

    # Build patch lines based on stacking dimension
    if stack_dim == 1:
        # Build patch lines along dimension 1
        n_lines = Z.shape[1]
        alpha = np.zeros(n_lines)
        lines_x = []
        lines_y = []
        lines_z = []
        for n in range(n_lines):
            # Close up patch lines
            lines_x.append(np.append(X[:, n], np.nan))
            lines_y.append(np.append(Y[:, n], np.nan))
            lines_z.append(np.append(Z[:, n], np.nan))

            # Get the transparency
            alpha[n] = alpha_fun(Z[:, n])

    elif stack_dim == 2:
        # Build patch lines along dimension 2
        n_lines = Z.shape[0]
        alpha = np.zeros(n_lines)
        lines_x = []
        lines_y = []
        lines_z = []
        for n in range(n_lines):
            # Close up patch lines
            lines_x.append(np.append(X[n, :], np.nan))
            lines_y.append(np.append(Y[n, :], np.nan))
            lines_z.append(np.append(Z[n, :], np.nan))

            # Get the transparency
            alpha[n] = alpha_fun(Z[n, :])

    # Normalise transparency
    max_alpha = np.max(alpha)
    if max_alpha > 0:
        alpha = alpha / max_alpha
    alpha[alpha < 0.01] = 0.01

    # Choose the axes that take the stack plot
    figure = plt.gcf()
    current_axes = figure.gca() if figure.axes else None
    if current_axes is not None and current_axes.name == '3d':
        ax = current_axes
    elif current_axes is not None and current_axes.get_subplotspec() is not None:
        # DIV: e2c74c18e8a124de12e173
        panel_spec = current_axes.get_subplotspec()
        current_axes.remove()
        ax = figure.add_subplot(panel_spec, projection='3d')
    else:
        ax = figure.add_subplot(111, projection='3d')

    # Draw the stack lines
    # DIV: 4af053ef02782e74870585
    for n in range(n_lines):
        ax.plot(lines_x[n], lines_y[n], lines_z[n], alpha=alpha[n], color='black', linewidth=_LINE_WIDTH_POINTS)

    # The X and Y axes tight to the data, refitted before the reversal below fixes the limits
    ax.set_xmargin(0.0)
    ax.set_ymargin(0.0)
    ax.autoscale_view()

    # Miscellaneous cosmetics
    ax.view_init(elev=60, azim=-45)
    ax.xaxis.set_inverted(True)
    ax.yaxis.set_inverted(True)

    # Label the axes
    kxlabel(axis_f2_label, ax=ax)
    kylabel(axis_f1_label, ax=ax)


def _defaults(spin_system: dict, parameters: dict) -> dict:
    """Set default parameters for stack_2d."""
    if 'offset' not in parameters:
        report(spin_system, 'parameters.offset field not set, assuming zero offsets.')
        parameters['offset'] = [0.0] * len(parameters['spins'])
    if 'axis_units' not in parameters:
        report(spin_system, 'parameters.axis_units field not set, assuming ppm.')
        parameters['axis_units'] = 'ppm'
    return parameters


def _grumble(spectrum: np.ndarray, parameters: dict, stack_dim: int) -> None:
    """Input validation for stack_2d."""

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

    if not isinstance(stack_dim, int) or stack_dim not in (1, 2):
        raise ValueError('stack_dim must be either 1 or 2.')
