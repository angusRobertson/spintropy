"""
2D microfluidic mesh plotting function. Draws the mesh, its Vo-
ronoi tessellation, and a quiver plot of velocities. Syntax:

    ax = mesh_plot(spin_system, qscale=0.0, nodelabels=False, ax=None)

Parameters:

    spin_system - Spinach spin system object containing
                  mesh information

    qscale      - scaling multiplier for the quiver plot
                  of flow velocities, zero turns veloci-
                  ty plotting off

    nodelabels  - 1 causes vertex numbers (counted from
                  0) to be displayed, 0 turns that off

    ax          - optional matplotlib axes object; defaults
                  to the current axes (plt.gca())

Outputs:

    ax          - the axes the figure was drawn into

Translated from mesh_plot.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mesh_plot.m

"""

from __future__ import annotations


import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.axes3d import Axes3D

from spintropy import kxlabel, kylabel


def _grumble(spin_system: dict, qscale: int | float | np.integer | np.floating, nodelabels: bool) -> None:
    """Consistency enforcement."""
    if 'mesh' not in spin_system:
        raise ValueError('mesh information is missing from the spin_system structure.')
    if 'plot' not in spin_system['mesh']:
        raise ValueError('preplot information is missing from the spin_system structure.')
    if not isinstance(qscale, (int, float)) or not np.isreal(qscale) or qscale < 0:
        raise ValueError('qscale must be a non-negative real scalar.')
    if nodelabels not in (0, 1, True, False):
        raise ValueError('nodelabels must be 1 or 0.')


def mesh_plot(
    spin_system: dict,
    qscale: int | float | np.integer | np.floating = 0.0,
    nodelabels: bool = False,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot a 2D microfluidic mesh with optional velocity quiver.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system object containing mesh information.
    qscale : float
        Scaling multiplier for the quiver plot of flow velocities.
        Zero turns velocity plotting off.
    nodelabels : bool
        If True, display vertex numbers on the plot.
    ax : matplotlib.axes.Axes or None
        Axes to draw on. If None, the current axes are used.

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes with the drawn mesh.
    """

    # Check consistency
    _grumble(spin_system, qscale, nodelabels)

    mesh = spin_system['mesh']

    if ax is None:
        ax = plt.gca()

    # Draw the triangles
    ax.plot(mesh['plot']['tri_a'], mesh['plot']['tri_b'], color=(0.8, 0.5, 0.5), linewidth=0.5)

    # Draw the rectangles
    ax.plot(mesh['plot']['rec_a'], mesh['plot']['rec_b'], color=(0.5, 0.5, 0.5), linewidth=0.5)

    # Draw Voronoi cells
    ax.plot(mesh['plot']['vor_a'], mesh['plot']['vor_b'], color=(0.5, 0.8, 0.5), linewidth=0.5)

    # Set up the figure: a three-dimensional axes fits its x and y limits tightly around what is drawn
    ax.grid(True)
    if isinstance(ax, Axes3D):
        # DIV: 4eea606af0a89d08289aea
        ax.set_xlim(*ax.xy_dataLim.intervalx, view_margin=0.0)
        ax.set_ylim(*ax.xy_dataLim.intervaly, view_margin=0.0)
    ax.set_aspect('equal')

    # Axis labels
    kxlabel('X position, mm', ax=ax)
    kylabel('Y position, mm', ax=ax)

    # Draw quiver plot of velocities
    if abs(qscale) > 0:
        # Arrow length in data units: the longest arrow is qscale * sqrt((ptp(x)^2 + ptp(y)^2) / npoints)
        quiver_x = np.asarray(mesh['x'], dtype=float).ravel()
        quiver_y = np.asarray(mesh['y'], dtype=float).ravel()
        longest_vector = np.max(np.hypot(mesh['u'], mesh['v']))
        point_spacing = np.sqrt((np.ptp(quiver_x) ** 2 + np.ptp(quiver_y) ** 2) / quiver_x.size)
        if longest_vector > 0 and point_spacing > 0:
            arrow_factor = qscale * point_spacing / longest_vector
        else:
            arrow_factor = qscale
        ax.quiver(
            mesh['x'],
            mesh['y'],
            mesh['u'],
            mesh['v'],
            angles='xy',
            scale_units='xy',
            scale=1.0 / arrow_factor,
            color=(0, 0.4470, 0.7410),
        )

    # Assign labels to mesh points
    if nodelabels:
        for n in range(len(mesh['x'])):
            ax.text(mesh['x'][n], mesh['y'][n], str(n), fontsize=8, clip_on=True)

    return ax
