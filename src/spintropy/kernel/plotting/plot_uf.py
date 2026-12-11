"""
Plotting utility for ultrafast constant-time 2D pulse sequences. Syntax:

    plot_uf(spin_system, spectrum_uf, parameters)

Parameters:

    spectrum_uf               - a real matrix containing the 2D UF NMR
                                spectrum

    parameters['spins']       - list with one or two character
                                strings specifying the working spins

    parameters['dims']        - sample dimension, m

    parameters['deltat']      - time step for the acquisition gradient, s

    parameters['npoints']     - number of points in the acquisition
                                gradient

    parameters['Ga']          - amplitude of the acquisition gradient, T/m

    parameters['offset']      - two transmitter offsets for the
                                conventional and uf dimension, Hz

    parameters['axis_units']  - axis units ('ppm' or 'Hz')

    parameters['offset_uf_cov'] - offset between chemical shifts of a MQ
                                  along the F1 dimension of a conventional
                                  and an UF spectra ('ppm' or 'Hz').

Output:

    a figure with correct axis ticks axes in the UF and conventional
    dimension

Translated from plot_uf.m

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=plot_uf.m

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import add_citation, kgrid, kxlabel, kylabel, spin

# The width of the contour lines, in points
_LINE_WIDTH_POINTS = 0.5


@add_citation('Tal2010', 'Ultrafast dimension axis scaling constant')
def plot_uf(spin_system: dict, spectrum_uf: np.ndarray, parameters: dict) -> None:
    """Plots an ultrafast 2D NMR spectrum with correct axes.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object.
    spectrum_uf : numpy.ndarray
        A real 2D matrix containing the UF NMR spectrum.
    parameters : dict
        Dictionary with fields: 'spins', 'dims', 'deltat', 'npoints',
        'Ga', 'offset', 'axis_units', 'offset_uf_cov', 'nloops', 'Te'.
    """

    # Check consistency
    _grumble(spectrum_uf, parameters)

    # Accommodate homonuclear sequences
    if len(parameters['spins']) == 1:
        parameters['spins'] = [parameters['spins'][0], parameters['spins'][0]]

    # Get Ta (duration of one single acquisition gradient), s
    Ta = parameters['deltat'] * parameters['npoints']

    # Get sweep width conventional dimension, Hz
    sweep_conv = 1.0 / (2.0 * Ta)

    # Get axis in the conventional dimension
    axis_f2 = (
        sweep_conv
        * np.arange(-np.floor(parameters['nloops'] / 2), np.ceil(parameters['nloops'] / 2))
        / parameters['nloops']
        + parameters['offset'][1]
    )

    # Get the magnetogyric ratio, rad/(s*T)
    _, gamma, _ = spin(parameters['spins'][0])

    # Get kmax (maximal k-value), m^-1
    k_max = gamma * parameters['Ga'] * Ta / (2.0 * np.pi)

    # Get constant c
    # (in according to Prog.Nucl.Magn.Reson.Spectrosc. 57, 2010, 241)
    t_max = 2.0 * parameters['Te']
    constant_c = (-2.0 * t_max) / parameters['dims']

    # Get resolution uf dimension, Hz
    res_uf = abs(1.0 / (constant_c * parameters['dims']))

    # Get sweep width uf dimension, Hz
    sweep_uf = abs(k_max / constant_c)

    # Calculate the number of points of the Ga
    ga_points_number = parameters['dims'] * k_max
    ga_points_number = round(ga_points_number)

    # Get size of the uf dimension
    uf_dim_size = spectrum_uf.shape[0]

    # A safety check
    if uf_dim_size != ga_points_number:
        raise ValueError(
            'the size of the uf dimension must be equal to the product of the maximal k-value and the sample dimension.'
        )

    # Get axis in the uf dimension
    axis_f1 = -sweep_uf / 2 + res_uf * np.arange(uf_dim_size) + parameters['offset'][0]

    # Get the units
    if parameters['axis_units'] == 'ppm':
        _, gamma1, _ = spin(parameters['spins'][0])
        _, gamma2, _ = spin(parameters['spins'][1])
        axis_f1 = 1e6 * (2.0 * np.pi) * axis_f1 / (gamma1 * spin_system['inter']['magnet'])
        axis_f2 = 1e6 * (2.0 * np.pi) * axis_f2 / (gamma2 * spin_system['inter']['magnet'])

        # Add offset between uf and conventional F1 axes
        axis_f1 = axis_f1 + parameters['offset_uf_cov']

    elif parameters['axis_units'] == 'Hz':
        # Add offset between uf and conventional F1 axes
        axis_f1 = axis_f1 + parameters['offset_uf_cov']

    else:
        # Complain and bomb out
        raise ValueError('unknown axis units.')

    # Plot the spectrum
    # DIV: 409847b017f9a37fbff33d
    ax = plt.gca()
    ax.contour(axis_f2, axis_f1, np.flipud(spectrum_uf), linewidths=_LINE_WIDTH_POINTS)
    kgrid(ax)

    # Get labels
    kxlabel('1Q / ppm', ax=ax)
    kylabel('MQ / ppm', ax=ax)

    # Invert the axes
    ax.xaxis.set_inverted(True)
    ax.yaxis.set_inverted(True)


def _grumble(spectrum_uf: np.ndarray, parameters: dict) -> None:
    """Consistency enforcement for plot_uf inputs."""

    if not isinstance(spectrum_uf, np.ndarray) or not np.isrealobj(spectrum_uf) or spectrum_uf.ndim != 2:
        raise ValueError('the uf spectrum must be a real matrix.')
    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    if 'offset' not in parameters:
        raise ValueError("offsets should be specified in parameters['offset'] variable.")
    if 'offset_uf_cov' not in parameters:
        raise ValueError(
            'offset along the F1 dimension between two peaks in a conventional '
            "and UF spectra should be specified in parameters['offset_uf_cov'] variable."
        )
    if len(parameters['offset']) != 2:
        raise ValueError("parameters['offset'] array should have two elements.")
    if 'deltat' not in parameters:
        raise ValueError(
            "the time step of the acquisition gradient should be specified in the parameters['deltat'] variable."
        )
    if 'npoints' not in parameters:
        raise ValueError(
            'the number of points in the acquisition gradient should be specified '
            "in the parameters['npoints'] variable."
        )
    if 'nloops' not in parameters:
        raise ValueError("the number of acquisition loops should be specified in the parameters['nloops'] variable.")
    if 'Te' not in parameters:
        raise ValueError("the echo time should be specified in the parameters['Te'] variable.")
    if 'axis_units' not in parameters:
        raise ValueError("axis units should be specified in the parameters['axis_units'] variable.")
    if 'Ga' not in parameters:
        raise ValueError(
            "the amplitude of the acquisition gradient should be specified in the parameters['Ga'] variable."
        )
    if 'dims' not in parameters:
        raise ValueError("the sample dimension should be specified in the parameters['dims'] variable.")

    if (
        not isinstance(parameters['nloops'], (int, float, np.integer, np.floating))
        or not np.isreal(parameters['nloops'])
        or not np.isscalar(parameters['nloops'])
        or not np.isfinite(parameters['nloops'])
        or parameters['nloops'] < 1
        or parameters['nloops'] % 1 != 0
    ):
        raise ValueError("parameters['nloops'] must be a finite positive real integer.")

    if (
        not isinstance(parameters['Te'], (int, float, np.integer, np.floating))
        or not np.isreal(parameters['Te'])
        or not np.isscalar(parameters['Te'])
        or not np.isfinite(parameters['Te'])
        or parameters['Te'] <= 0
    ):
        raise ValueError("parameters['Te'] must be a finite positive real scalar.")

    if not isinstance(parameters['axis_units'], str) or parameters['axis_units'] not in ('ppm', 'Hz'):
        raise ValueError("parameters['axis_units'] must be 'ppm' or 'Hz'.")
