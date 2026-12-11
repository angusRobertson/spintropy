"""
Generates axis ticks for plotting 1D spectra. Syntax:

    ax, ax_label = axis_1d(spin_system, parameters)

Parameters:

    parameters['sweep']  -  either a one-element array giving the sweep width
                            in Hz, or a two-element array giving the spectral
                            extents in Hz around the offset.

    parameters['zerofill'] - the number of points in the NMR spectrum after
                             zerofilling and Fourier transform

    parameters['offset']   - offset of the spectrum centre point relative to
                             the magnet frequency, Hz

    parameters['axis_units'] - a character string with the units in which the
                               axis ticks should be returned: 'ppm', 'Gauss',
                               'mT', 'Hz', 'kHz', 'MHz', 'MHz-labframe', 'GHz',
                               'GHz-labframe', 'gtensor', 'points'

    parameters['spins']      - the spin involved, e.g. ['1H']

Outputs:

    ax                  - a 1D array of axis tick values

    ax_label            - axis label for displaying on the plot;
                          the isotope prefix is LaTeX markup, so
                          the string must be rendered as matplotlib
                          mathtext, e.g. by kxlabel or kylabel

Note: magnetic field units use the free electron g-tensor for conversion.

Translated from axis_1d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=axis_1d.m

"""

from __future__ import annotations

import re

import numpy as np

from spintropy import ft_axis, isnumeric, mlinspace, num2str, report, spin


def axis_1d(spin_system: dict, parameters: dict) -> tuple[np.ndarray, str]:
    """Generates axis ticks for plotting 1D spectra.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object.

    parameters : dict
        Dictionary containing 'sweep', 'zerofill', 'offset',
        'axis_units', and 'spins' keys.

    Returns
    -------
    ax : np.ndarray
        1D array of axis tick values.

    ax_label : str
        Axis label for plot display.
    """

    # Check consistency
    _grumble(spin_system, parameters)

    # Normalize scalar-in-array parameters to plain scalars
    zerofill = int(np.atleast_1d(parameters['zerofill']).ravel()[0])
    if 'offset' in parameters:
        offset = float(np.atleast_1d(parameters['offset']).ravel()[0])
    else:
        offset = None

    # Build the axis
    sweep = np.atleast_1d(parameters['sweep']).ravel()

    if sweep.size == 1:
        # Offset + sweep specification
        ax = ft_axis(offset, float(sweep[0]), zerofill)

        # Report to the user
        report(spin_system, 'offset + sweep frequency axis specification:')
        report(spin_system, num2str(zerofill) + '-point axis from ' + num2str(ax[0]) + ' to ' + num2str(ax[-1]) + ' Hz')

    else:
        # Two-element sweep specification
        ax = mlinspace(sweep[0], sweep[1], zerofill)

        # Report to the user
        report(spin_system, 'two-element sweep frequency axis specification:')
        report(spin_system, num2str(zerofill) + '-point axis from ' + num2str(ax[0]) + ' to ' + num2str(ax[-1]) + ' Hz')

    # Carrier frequency of the spin in Hz
    _mult, gamma, _ = spin(parameters['spins'][0])
    basefrq = -gamma * spin_system['inter']['magnet'] / (2 * np.pi)

    # Make the isotope mass number an upper index
    spin_name = parameters['spins'][0]
    letter_match = re.search('[A-Za-z]', spin_name)
    letter_idx = letter_match.start() if letter_match else 0

    # For things like '195Pt' but not 'E8'
    if letter_idx > 0:
        iso_label = f'$^{{{spin_name[:letter_idx]}}}${spin_name[letter_idx:]}'
    else:
        iso_label = spin_name

    # Convert the units if necessary
    axis_units = parameters['axis_units']

    if axis_units == 'ppm':
        # NMR-style ppm scale with respect to the carrier frequency
        ax_label = iso_label + ' chemical shift / ppm'
        ax = -1e6 * ax / basefrq

    elif axis_units == 'Gauss':
        # Pulsed FFT EPR style Gauss axis for rotating frame simulations
        ax_label = 'Magnetic induction / Gauss'
        _mult_e, gamma_e, _ = spin('E')
        ax = 1e4 * (spin_system['inter']['magnet'] - 2 * np.pi * ax / gamma_e)

    elif axis_units == 'mT':
        # Pulsed FFT EPR style mT axis for rotating frame simulations
        ax_label = 'Magnetic induction / mT'
        _mult_e, gamma_e, _ = spin('E')
        ax = 1e3 * (spin_system['inter']['magnet'] - 2 * np.pi * ax / gamma_e)

    elif axis_units == 'Hz':
        # Raw Hz axis for rotating frame simulations
        ax_label = iso_label + ' offset frequency / Hz'

    elif axis_units == 'kHz':
        # Raw kHz axis for rotating frame simulations
        ax_label = iso_label + ' offset frequency / kHz'
        ax = 1e-3 * ax

    elif axis_units == 'MHz':
        # Raw MHz axis for rotating frame simulations
        ax_label = iso_label + ' offset frequency / MHz'
        ax = 1e-6 * ax

    elif axis_units == 'MHz-labframe':
        # Raw MHz axis for lab frame simulations
        ax_label = iso_label + ' frequency / MHz'
        ax = -1e-6 * (ax - basefrq)

    elif axis_units == 'GHz':
        # Raw GHz axis for rotating frame simulations
        ax_label = iso_label + ' offset frequency / GHz'
        ax = 1e-9 * ax

    elif axis_units == 'GHz-labframe':
        # Raw GHz axis for lab frame simulations
        ax_label = iso_label + ' frequency / GHz'
        ax = -1e-9 * (ax - basefrq)

    elif axis_units == 'gtensor':
        # Raw g-tensor axis for EPR simulations
        ax_label = iso_label + r' g-tensor / $\mu_B$'
        ax = -spin_system['tols']['freeg'] * (ax - basefrq) / basefrq

    elif axis_units == 'points':
        # Raw point count, numbered from one
        ax_label = 'digitisation points'
        ax = np.arange(1, zerofill + 1)

    else:
        # Complain and bomb out
        raise ValueError('unknown axis units.')

    return ax, ax_label


def _grumble(spin_system: dict, parameters: dict) -> None:
    """Consistency enforcement for axis_1d inputs."""

    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")

    sweep = np.atleast_1d(parameters['sweep']).ravel()

    if not np.issubdtype(sweep.dtype, np.number) or not np.isrealobj(sweep):
        raise ValueError("elements of parameters['sweep'] must be real numbers.")

    if sweep.size > 2:
        raise ValueError("parameters['sweep'] should have one or two elements.")

    if sweep.size == 2:
        if sweep[0] >= sweep[1]:
            raise ValueError("the first element of parameters['sweep'] must be smaller than the second.")
        if 'offset' in parameters:
            raise ValueError("offset should not be specified when parameters['sweep'] has two elements.")
    else:
        if 'offset' not in parameters:
            raise ValueError("offset should be specified in parameters['offset'] variable.")
        if np.atleast_1d(parameters['offset']).size != 1:
            raise ValueError("parameters['offset'] vector should have exactly one element.")

    if 'zerofill' not in parameters:
        raise ValueError("zerofill should be specified in parameters['zerofill'] variable.")

    zerofill = parameters['zerofill']

    if (
        not isnumeric(zerofill)
        or np.any(np.imag(np.asarray(zerofill)) != 0)
        or np.size(zerofill) != 1
        or np.any(np.asarray(zerofill) < 1)
        or np.any(np.mod(np.real(np.asarray(zerofill)), 1) != 0)
    ):
        raise ValueError("parameters['zerofill'] must be a positive integer.")

    if 'axis_units' not in parameters:
        raise ValueError("axis units must be specified in parameters['axis_units'] variable.")

    if not isinstance(parameters['axis_units'], str):
        raise ValueError("parameters['axis_units'] must be a character string.")

    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")

    if not isinstance(parameters['spins'], list) or len(parameters['spins']) != 1:
        raise ValueError("parameters['spins'] must be a list with exactly one element.")

    if not isinstance(parameters['spins'][0], str):
        raise ValueError("elements of parameters['spins'] must be character strings.")

    if parameters['spins'][0] not in spin_system['comp']['isotopes']:
        raise ValueError("the isotope in parameters['spins'] is not present in the system.")

    if (
        'inter' not in spin_system
        or 'magnet' not in spin_system.get('inter', {})
        or spin_system['inter']['magnet'] == 0
    ):
        if parameters['axis_units'] == 'ppm':
            raise ValueError('ppm scale is not available when magnet field is zero.')


# The God of the Old Testament is arguably the most unpleasant character in
# all fiction: jealous and proud of it; a petty, unjust, unforgiving control
# freak; a vindictive, bloodthirsty ethnic cleanser; a misogynistic, homopho-
# bic, racist, infanticidal, genocidal, filicidal, pestilential, megalomania-
# cal, sadomasochistic, capriciously malevolent bully.
#
# Richard Dawkins, "The God Delusion"
