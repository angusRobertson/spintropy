"""
Contour plotting utility with non-linear adaptive contour spacing. The
function is useful for NMR data where small cross-peaks must be adequa-
tely contoured next to large diagonal peaks. Syntax:

    axis_f1, axis_f2, spectrum = plot_2d(spin_system, spectrum,
                                         parameters, ncont, delta,
                                         k, ncol, m, signs)

Parameters:

    spectrum - a real matrix containing the 2D NMR spectrum

    parameters['sweep']       -  one or two sweep widths, Hz

    parameters['spins']       -  list with one or two character
                                 strings specifying the working spins

    parameters['offset']      -  one or two transmitter offsets, Hz

    parameters['axis_units']  -  axis units ('ppm','Hz','Gauss')

    ncont     - the number of contours, a reasonable value is 20

    delta     - minimum and maximum elevation (as a fraction of the
                total intensity) of the contours above the baseline.
                A good starting value is [0.02, 0.2, 0.02, 0.2]. The
                first pair of numbers refers to the positive contours
                and the second pair to the negative ones.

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

    a figure is drawn and the following parameters returned

       axis_f1, axis_f2 - F1 and F2 axis ticks for external
                          plotting utilities

       spectrum         - 2D spectrum array for external
                          plotting utilities

An all-zero spectrum has no contours; an empty set of axes with the
correct ranges is drawn instead, carrying the words "all-zero spec-
trum" in the centre. This also covers the real part of a purely im-
aginary spectrum, both parts of which are plotted side by side.

Note: the following functions are used to compute contour levels:

 cont_levs_pos=delta[1]*smax*linspace(0,1,ncont)**k+smax*delta[0]
 cont_levs_neg=delta[1]*smin*linspace(0,1,ncont)**k+smin*delta[0]

where smin and smax are computed from the spectrum matrix.

Translated from plot_2d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=plot_2d.m

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.transforms import Bbox

from spintropy import report, contspacing, ft_axis, kgrid, kxlabel, kylabel, mlinspace, spin

# The width of the contour lines, in points
_LINE_WIDTH_POINTS = 0.5

# A southoutside colour bar's thickness and its distance below the x axis' labels: 33 and 18 pixels at 150 dpi
_BAR_THICKNESS_POINTS = 33 * 72 / 150
_BAR_SPACING_POINTS = 18 * 72 / 150


def plot_2d(
    spin_system: dict,
    spectrum: np.ndarray,
    parameters: dict,
    ncont: int,
    delta: list[float],
    k: int,
    ncol: int,
    m: int,
    signs: str,
    ax=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D contour plotting utility with non-linear adaptive contour spacing.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    spectrum : numpy.ndarray
        2D real matrix containing the spectrum.
    parameters : dict
        Plotting parameters.
    ncont : int
        Number of contours.
    delta : list of float
        Four-element list [pos_min, pos_max, neg_min, neg_max].
    k : int
        Contour spacing curvature coefficient.
    ncol : int
        Number of colours in the colour map.
    m : int
        Colour map curvature parameter.
    signs : str
        'positive', 'negative', or 'both'.
    ax : matplotlib.axes.Axes, optional
        Axes to plot into. If None, uses plt.gca().

    Returns
    -------
    tuple of (ndarray, ndarray, ndarray)
        (axis_f1, axis_f2, spectrum) for external use, where spectrum is the
        transposed matrix that was contoured.
    """

    # If an axes object was supplied, make it current
    if ax is not None:
        plt.sca(ax)

    # Set common defaults
    parameters = _defaults(spin_system, parameters)

    # Check consistency
    _grumble(spin_system, spectrum, parameters, ncont, delta, k, ncol, m, signs)

    # Inform the user
    report(spin_system, 'plotting...')

    # If a complex spectrum is received, plot both components
    if np.any(np.imag(spectrum) != 0):
        # Recursively plot the real part
        real_panel = plt.subplot(1, 2, 1)
        axis_f1, axis_f2, _ = plot_2d(spin_system, np.real(spectrum), parameters, ncont, delta, k, ncol, m, signs)
        real_panel.set_title('Real part of the complex spectrum.')

        # Recursively plot the imaginary part
        imag_panel = plt.subplot(1, 2, 2)
        plot_2d(spin_system, np.imag(spectrum), parameters, ncont, delta, k, ncol, m, signs)
        imag_panel.set_title('Imaginary part of the complex spectrum.')

        # Return the transposed plotting matrix
        return axis_f1, axis_f2, np.transpose(spectrum)

    # Ensure real
    spectrum = np.real(spectrum)

    # Determine data extents and get contour levels
    smax = np.nanmax(spectrum)
    smin = np.nanmin(spectrum)
    contours, positive_contours, negative_contours = contspacing(smax, smin, delta, k, signs, ncont)

    # Accommodate homonuclear 2D sequences
    spins = list(parameters['spins'])
    offset = list(np.atleast_1d(parameters['offset']))
    sweep = list(np.atleast_1d(parameters['sweep']))
    if len(spins) == 1:
        spins = [spins[0], spins[0]]
    if len(offset) == 1:
        offset = [offset[0], offset[0]]
    if len(sweep) == 1:
        sweep = [sweep[0], sweep[0]]

    # Build axes and apply offsets
    axis_f1 = ft_axis(offset[0], sweep[0], spectrum.shape[1])
    axis_f2 = ft_axis(offset[1], sweep[1], spectrum.shape[0])

    # Convert the units
    axis_units = parameters['axis_units']
    magnet = spin_system['inter']['magnet']

    if axis_units == 'ppm':
        _, gamma_f1, _ = spin(spins[0])
        _, gamma_f2, _ = spin(spins[1])
        axis_f1 = 1e6 * (2 * np.pi) * axis_f1 / (gamma_f1 * magnet)
        axis_f2 = 1e6 * (2 * np.pi) * axis_f2 / (gamma_f2 * magnet)
        axis_f1_label = f'F1: {spins[0]} chemical shift / ppm'
        axis_f2_label = f'F2: {spins[1]} chemical shift / ppm'

    elif axis_units == 'Gauss':
        _, gamma_e, _ = spin('E')
        axis_f1 = 10000 * (magnet - 2 * np.pi * axis_f1 / gamma_e)
        axis_f2 = 10000 * (magnet - 2 * np.pi * axis_f2 / gamma_e)
        axis_f1_label = 'F1: magnetic induction / Gauss'
        axis_f2_label = 'F2: magnetic induction / Gauss'

    elif axis_units == 'Hz':
        axis_f1_label = f'F1: {spins[0]} linear frequency / Hz'
        axis_f2_label = f'F2: {spins[1]} linear frequency / Hz'

    elif axis_units == 'kHz':
        axis_f1 = 0.001 * axis_f1
        axis_f2 = 0.001 * axis_f2
        axis_f1_label = f'F1: {spins[0]} linear frequency / kHz'
        axis_f2_label = f'F2: {spins[1]} linear frequency / kHz'

    elif axis_units == 'MHz':
        axis_f1 = 1e-6 * axis_f1
        axis_f2 = 1e-6 * axis_f2
        axis_f1_label = f'F1: {spins[0]} linear frequency / MHz'
        axis_f2_label = f'F2: {spins[1]} linear frequency / MHz'

    elif axis_units == 'points':
        axis_f1 = np.arange(1, spectrum.shape[1] + 1)
        axis_f2 = np.arange(1, spectrum.shape[0] + 1)
        axis_f1_label = f'F1: {spins[0]} linear frequency / points'
        axis_f2_label = f'F2: {spins[1]} linear frequency / points'

    else:
        raise ValueError('unknown axis units.')

    # Plot the spectrum, or say that there is nothing to plot
    spectrum = np.transpose(spectrum)
    ax = plt.gca()
    if np.any(spectrum):
        # DIV: e9f454babeb8b606d81dac
        ax.contour(axis_f2, axis_f1, spectrum, levels=contours, corner_mask=False, linewidths=_LINE_WIDTH_POINTS)
    else:
        # Clearing the axes does not remove a colour bar left over from axes reuse
        # DIV: f9701693a6ee2a21c81b2b
        existing = getattr(ax, '_spintropy_colorbar', None)
        if existing is not None:
            existing.remove()
            ax._spintropy_colorbar = None
        ax.cla()
        ax.set_xlim(np.min(axis_f2), np.max(axis_f2))
        ax.set_ylim(np.min(axis_f1), np.max(axis_f1))
        ax.text(
            np.mean(axis_f2),
            np.mean(axis_f1),
            'all-zero spectrum',
            horizontalalignment='center',
            verticalalignment='center',
        )

    # A square plot box, and the house style's grid
    ax.set_box_aspect(1)
    kgrid()

    # Invert the axes
    ax.xaxis.set_inverted(True)
    ax.yaxis.set_inverted(True)

    # Label the axes
    kxlabel(axis_f2_label)
    kylabel(axis_f1_label)

    # An all-zero spectrum has no contours to colour
    if not np.any(spectrum):
        return axis_f1, axis_f2, spectrum

    # Colour the contours
    positive_contours = np.asarray(positive_contours)
    negative_contours = np.asarray(negative_contours)

    if np.any(positive_contours) and np.any(negative_contours):
        plot_range = np.max(np.abs(positive_contours)) + np.max(np.abs(negative_contours))
        nredcont = int(np.ceil(ncol * np.max(np.abs(positive_contours)) / plot_range))
        nbluecont = int(np.ceil(ncol * np.max(np.abs(negative_contours)) / plot_range))
    elif np.any(positive_contours):
        nbluecont = 0
        nredcont = ncol
    elif np.any(negative_contours):
        nredcont = 0
        nbluecont = ncol
    else:
        report(
            spin_system, 'WARNING - spectrum contouring produced no contours, the spectrum appears to be empty or zero.'
        )
        return axis_f1, axis_f2, spectrum

    # Build the colour map
    if nbluecont > 0:
        blue_ramp = mlinspace(1, 0, nbluecont)
        blue_colors = 0.9 * (1 - np.column_stack([blue_ramp, blue_ramp, np.zeros(nbluecont)])) ** m
    else:
        blue_colors = np.empty((0, 3))

    if nredcont > 0:
        red_ramp = mlinspace(0, 1, nredcont)
        red_colors = 0.9 * (1 - np.column_stack([np.zeros(nredcont), red_ramp, red_ramp])) ** m
    else:
        red_colors = np.empty((0, 3))

    colors = np.vstack([blue_colors, red_colors]) if (nbluecont + nredcont) > 0 else None
    if colors is not None:
        cmap = ListedColormap(colors)
        # Re-plot with colormap
        ax.cla()
        # DIV: e9f454babeb8b606d81dac
        cs = ax.contour(
            axis_f2, axis_f1, spectrum, levels=contours, corner_mask=False, cmap=cmap, linewidths=_LINE_WIDTH_POINTS
        )
        ax.set_box_aspect(1)
        kgrid()
        ax.xaxis.set_inverted(True)
        ax.yaxis.set_inverted(True)
        kxlabel(axis_f2_label)
        kylabel(axis_f1_label)

    # Draw the color bar
    # DIV: 3c81f0d5a9e64b27d10e58
    disable_list = spin_system.get('sys', {}).get('disable', [])
    existing = getattr(ax, '_spintropy_colorbar', None)
    if ('colorbar' not in disable_list) and (existing is None):
        # The bar shows the whole colour map over the contours' colour limits
        colour_scale = ScalarMappable(norm=Normalize(*cs.get_clim()), cmap=cmap)

        # Colorbar.remove() gives the room back to the axes it reads from the mappable
        colour_scale.axes = ax

        # The bar goes under the plot box and its labels, as long as the box is wide
        ax._spintropy_colorbar = _colour_bar_below(ax, colour_scale)

    elif 'colorbar' not in disable_list:
        # Reuse the colour bar the axes already has, so that redrawing never takes more room
        existing.mappable.set_cmap(cmap)
        existing.mappable.set_clim(*cs.get_clim())

    elif existing is not None:
        # Remove the colour bar left by an earlier call, since none is to be drawn
        existing.remove()
        ax._spintropy_colorbar = None

    # The contour set names the bar that shows its colour map, if there is one
    cs.colorbar = getattr(ax, '_spintropy_colorbar', None)

    return axis_f1, axis_f2, spectrum


def _colour_bar_below(ax, colour_scale: ScalarMappable) -> Colorbar:
    """The southoutside colour bar of an axes: room taken from the axes' slot, and a bar placed at every drawing."""

    # The bar's thickness and its distance below the x axis' labels, in inches
    # DIV: d832551b2bf94ec5322fbe
    fig = ax.get_figure()
    thickness = _BAR_THICKNESS_POINTS / 72
    spacing = _BAR_SPACING_POINTS / 72

    # Constrained layout puts the bar below the labels itself, at fractions of the plot box's height
    if isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine):
        box_height = ax.get_position(original=True).height * fig.get_figheight()
        fraction = thickness / box_height
        return plt.colorbar(
            colour_scale, ax=ax, location='bottom', pad=spacing / box_height, fraction=fraction, aspect=1 / fraction
        )

    # The height of the slot the bar's room is cut from, in inches
    grid_cell = ax.get_subplotspec()
    slot = grid_cell.get_position(fig) if grid_cell is not None else ax.get_position(original=True)
    slot_height = slot.height * fig.get_figheight()

    # The labels, the space under them and the bar take their share of the slot at its present size
    ax.apply_aspect()
    pad = (_labels_below_box(ax, None) + spacing) / slot_height
    fraction = thickness / slot_height

    # A slot too small to hold them keeps matplotlib's default pad and aspect, and a bar as long as the box
    if pad + fraction >= 1:
        return plt.colorbar(colour_scale, ax=ax, location='bottom', aspect=20, pad=0.15, fraction=(1 - 0.15) / (20 + 1))

    # The room is taken, and the bar is placed under the drawn box at every drawing
    bar = plt.colorbar(
        colour_scale, ax=ax, location='bottom', pad=pad, fraction=fraction, aspect=(1 - pad - fraction) / fraction
    )
    bar.ax.set_box_aspect(None)
    bar.ax.set_axes_locator(_BarBelowLabels(ax, bar.ax, spacing, thickness))
    return bar


class _BarBelowLabels:
    """Axes locator of a southoutside colour bar: under the plot box as drawn, below the x axis' labels."""

    def __init__(self, parent_ax, bar_ax, spacing: float, thickness: float) -> None:
        # The axes the bar belongs to, the bar's own axes, and the two lengths in inches
        self._parent_ax = parent_ax
        self._bar_ax = bar_ax
        self._spacing = spacing
        self._thickness = thickness

    def __call__(self, bar_ax, renderer) -> Bbox:
        # The plot box as drawn, and the depth of the labels under it
        box = self._parent_ax.get_position()
        labels_depth = _labels_below_box(self._parent_ax, renderer)

        # As long as the box is wide, the spacing below the labels, and the thickness, in figure fractions
        fig_height = bar_ax.get_figure().get_figheight()
        bar_top = box.y0 - (labels_depth + self._spacing) / fig_height
        return Bbox.from_extents(box.x0, bar_top - self._thickness / fig_height, box.x1, bar_top)

    def get_subplotspec(self):
        # Tight layout finds the bar's grid cell through its locator
        return self._bar_ax.get_subplotspec()


def _labels_below_box(ax, renderer) -> float:
    """How far, in inches, the x axis' tick labels and label reach below the plot box."""

    # The x axis draws nothing when it is hidden
    labels = ax.xaxis.get_tightbbox(renderer)
    if labels is None:
        return 0.0

    # Display pixels to inches
    return max(ax.bbox.y0 - labels.y0, 0.0) / ax.get_figure().dpi


def _defaults(spin_system: dict, parameters: dict) -> dict:
    """Set default parameters for plot_2d."""

    parameters = dict(parameters)

    if 'offset' not in parameters:
        report(spin_system, "parameters['offset'] field not set, assuming zero offsets.")
        parameters['offset'] = [0.0] * len(parameters['spins'])

    if 'axis_units' not in parameters:
        report(spin_system, "parameters['axis_units'] field not set, assuming ppm.")
        parameters['axis_units'] = 'ppm'

    return parameters


def _grumble(
    spin_system: dict,
    spectrum: np.ndarray,
    parameters: dict,
    ncont: int,
    delta: list[float],
    k: int,
    ncol: int,
    m: int,
    signs: str,
) -> None:
    """Consistency enforcement for plot_2d inputs."""

    if not isinstance(spectrum, np.ndarray) or spectrum.ndim != 2:
        raise ValueError('spectrum must be a matrix.')

    if 'offset' not in parameters:
        raise ValueError("offsets should be specified in parameters['offset'] variable.")
    offset = np.atleast_1d(parameters['offset'])
    if offset.size not in (1, 2):
        raise ValueError("parameters['offset'] array should have one or two elements.")

    if 'sweep' not in parameters:
        raise ValueError("sweep widths should be specified in parameters['sweep'] variable.")
    sweep = np.atleast_1d(parameters['sweep'])
    if sweep.size not in (1, 2):
        raise ValueError("parameters['sweep'] array should have one or two elements.")

    if 'axis_units' not in parameters:
        raise ValueError("axis units must be specified in parameters['axis_units'] variable.")
    if not isinstance(parameters['axis_units'], str):
        raise ValueError("parameters['axis_units'] must be a character string.")

    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    if not parameters['spins']:
        raise ValueError("parameters['spins'] variable cannot be empty.")
    if not isinstance(parameters['spins'], list):
        raise ValueError("parameters['spins'] should be a list of character strings.")
    if len(parameters['spins']) not in (1, 2):
        raise ValueError("parameters['spins'] list should have one or two elements.")
    for s in parameters['spins']:
        if not isinstance(s, str):
            raise ValueError("elements of parameters['spins'] must be character strings.")

    if not (isinstance(ncont, (int, np.integer)) and ncont >= 1):
        raise ValueError('ncont parameter must be a positive integer.')

    delta_arr = np.asarray(delta)
    if delta_arr.size != 4 or not np.isrealobj(delta_arr):
        raise ValueError('delta parameter must be a vector with four real elements between 0 and 1.')
    if np.any(delta_arr > 1) or np.any(delta_arr < 0):
        raise ValueError('delta parameter must be a vector with four real elements between 0 and 1.')

    if not (isinstance(k, (int, np.integer)) and k >= 1):
        raise ValueError('k parameter must be a positive integer.')

    if not (isinstance(ncol, (int, np.integer)) and ncol >= 1):
        raise ValueError('ncol parameter must be a positive integer.')

    if not (isinstance(m, (int, np.integer)) and m >= 1):
        raise ValueError('m parameter must be a positive integer.')

    if not isinstance(signs, str):
        raise ValueError('signs parameter must be a character string.')


# After all, every murderer when he kills runs the risk of the most
# dreadful of deaths, whereas those who kill him risk nothing except
# promotion.
#
# Albert Camus
