"""
1D plotting utility. Syntax:

    plot_1d(spin_system, spectrum, parameters, *args, **kwargs)

Parameters:

    spectrum                      a column vector containing the
                                  spectrum, or a matrix with one
                                  spectrum per column, each drawn
                                  as a line of its own

    parameters['sweep']           sweep width, Hz

    parameters['spins']           spin species, e.g. ['1H']

    parameters['offset']          transmitter offset, Hz

    parameters['axis_units']      axis units ('ppm','Gauss',
                                  'mT','Hz','kHz','MHz',
                                  'MHz-labframe','GHz','GHz-labframe',
                                  'gtensor','points')

    parameters['derivative']      if set to 1, the spectrum is
                                  differentiated before plotting

    parameters['invert_axis']     if set to 1, the frequency axis
                                  is inverted before plotting

    *args                         any number of any other positional
                                  parameters, such as a line spec
                                  ('r-'); these will be passed to
                                  matplotlib's plot() function

    **kwargs                      any number of keyword parameters
                                  (color='k'); these will be passed
                                  to matplotlib's plot() function;
                                  the lines are 0.5 pt wide unless
                                  linewidth (or lw) is given

Outputs:

    this function produces a figure

Translated from plot_1d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=plot_1d.m

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import report, axis_1d, fdvec, kgrid, kxlabel

# The width of the spectrum's lines, in points
_LINE_WIDTH_POINTS = 0.5


def plot_1d(spin_system: dict, spectrum: np.ndarray, parameters: dict, *args, **kwargs) -> None:
    """1D spectrum plotting utility.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    spectrum : numpy.ndarray
        Column vector containing the spectrum, or a matrix with one
        spectrum per column.
    parameters : dict
        Plotting parameters including sweep, spins, offset, axis_units.
    *args
        Additional positional arguments, such as a line spec, passed to
        plt.plot() after the axis and the spectrum.
    **kwargs
        Additional keyword arguments passed to plt.plot().
    """

    # Make the spectrum an array without singleton dimensions
    # DIV: fae7990ff6f4c2bdbecef9
    spectrum = np.asarray(spectrum).squeeze()

    # Set common defaults
    parameters = _defaults(spin_system, parameters)

    # Check consistency
    _grumble(spin_system, spectrum, parameters)

    # If a complex spectrum is received, plot both components
    # DIV: b9cf1c655f9f00ceca7595
    if not np.isrealobj(spectrum) and np.any(np.imag(spectrum) != 0):
        # Recursively plot the real and imaginary components
        plot_1d(spin_system, np.real(spectrum), parameters, *args, **kwargs)
        plot_1d(spin_system, np.imag(spectrum), parameters, *args, **kwargs)
        plt.legend(['real', 'imag'], loc='best')
        return

    # Get the real part if complex with zero imaginary
    spectrum = np.real(spectrum)

    # Get the axis
    ax, ax_label = axis_1d(spin_system, parameters)

    # Compute the derivative if necessary
    if parameters.get('derivative', 0):
        spectrum = fdvec(spectrum, 5, 1)

    # The lines are 0.5 pt wide unless the caller names a width
    # DIV: 9265768fed6875ca9083d0
    if ('linewidth' not in kwargs) and ('lw' not in kwargs):
        kwargs['linewidth'] = _LINE_WIDTH_POINTS

    # Plot the spectrum
    # DIV: 2b03f03775522cfcdbc668
    plt.plot(ax, spectrum, *args, **kwargs)
    ax_obj = plt.gca()

    # Fit the x axis to the data and pad the y axis around it
    # DIV: f28fe50968494768935bd6
    ax_obj.set_xmargin(0.0)
    ax_obj.set_ymargin(0.07)

    # The box, and the house style's grid
    plt.box(True)
    kgrid()

    # Label the axis
    kxlabel(ax_label)

    # Invert the axis if necessary
    if parameters.get('invert_axis', 0):
        ax_obj.xaxis.set_inverted(True)


def _defaults(spin_system: dict, parameters: dict) -> dict:
    """Set default parameters for plot_1d."""

    # Make a copy to avoid mutating the input
    parameters = dict(parameters)

    # A sweep of one element, in any container, takes zero offsets
    # DIV: b09ed055aa12147195e82b
    if 'offset' not in parameters and 'sweep' in parameters and np.size(parameters['sweep']) == 1:
        report(spin_system, "parameters['offset'] field not set, assuming zero offsets.")
        parameters['offset'] = [0.0] * len(parameters['spins'])

    if 'axis_units' not in parameters:
        report(spin_system, "parameters['axis_units'] field not set, assuming ppm.")
        parameters['axis_units'] = 'ppm'

    if 'invert_axis' not in parameters:
        report(spin_system, "parameters['invert_axis'] field not set, assuming NMR tradition.")
        parameters['invert_axis'] = 1

    if 'zerofill' not in parameters and 'npoints' in parameters:
        parameters['zerofill'] = parameters['npoints']

    return parameters


def _grumble(spin_system: dict, spectrum: np.ndarray, parameters: dict) -> None:
    """Consistency enforcement for plot_1d inputs."""

    if not isinstance(spectrum, np.ndarray):
        raise ValueError('spectrum must be a numeric array.')

    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")

    sweep = parameters['sweep']
    if not np.issubdtype(np.asarray(sweep).dtype, np.number):
        raise ValueError("elements of parameters['sweep'] must be real numbers.")
    if isinstance(sweep, (list, np.ndarray)):
        sweep_arr = np.asarray(sweep).ravel()
        if not np.isrealobj(sweep_arr):
            raise ValueError("elements of parameters['sweep'] must be real numbers.")
        if sweep_arr.size > 2:
            raise ValueError("parameters['sweep'] should have one or two elements.")
        if sweep_arr.size == 2:
            if sweep_arr[0] >= sweep_arr[1]:
                raise ValueError("the first element of parameters['sweep'] must be smaller than the second.")
            if 'offset' in parameters:
                raise ValueError("offset should not be specified when parameters['sweep'] has two elements.")
        else:
            if 'offset' not in parameters:
                raise ValueError("offset should be specified in parameters['offset'] variable.")
            if np.size(parameters['offset']) != 1:
                raise ValueError("parameters['offset'] vector should have exactly one element.")
    elif np.isscalar(sweep):
        if not np.isreal(sweep):
            raise ValueError("elements of parameters['sweep'] must be real numbers.")
        if 'offset' not in parameters:
            raise ValueError("offset should be specified in parameters['offset'] variable.")
        if np.size(parameters['offset']) != 1:
            raise ValueError("parameters['offset'] vector should have exactly one element.")

    if 'axis_units' not in parameters:
        raise ValueError("axis units must be specified in parameters['axis_units'] variable.")
    if not isinstance(parameters['axis_units'], str):
        raise ValueError("parameters['axis_units'] must be a character string.")

    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    elif np.size(parameters['spins']) == 0:
        raise ValueError("parameters['spins'] variable cannot be empty.")
    if not isinstance(parameters['spins'], list) or len(parameters['spins']) != 1:
        raise ValueError("parameters['spins'] must be a list with exactly one element.")
    if not isinstance(parameters['spins'][0], str):
        raise ValueError("elements of parameters['spins'] must be character strings.")
    if parameters['spins'][0] not in spin_system['comp']['isotopes']:
        raise ValueError("the isotope in parameters['spins'] is not present in the system.")

    # DIV: ae58f9933322255c0719d5
    if 'zerofill' in parameters:
        spec = np.asarray(spectrum)
        # The row count is the length of the first dimension, or the size of a 1-D spectrum
        if spec.ndim == 1:
            nrows = spec.size
        else:
            nrows = spec.shape[0]
        zerofill = parameters['zerofill']
        # Accept scalar or single-element array zerofill values
        zerofill = int(np.asarray(zerofill).ravel()[0])
        if nrows != zerofill:
            raise ValueError(
                'the number of rows in spectrum must be equal to '
                f"parameters['zerofill'] (got {nrows} rows, "
                f'expected {zerofill})'
            )


# The only sin on earth is to do things badly.
#
# Ayn Rand
