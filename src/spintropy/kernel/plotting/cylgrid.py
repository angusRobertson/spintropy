"""
Draws a cylindrical grid with 10% spacing added around the indicated
data extent values. Syntax:

    cylgrid(zmin, zmax, rmax)

Parameters:

    zmin - lower bound on the Z axis

    zmax - upper bound on the Z axis

    rmax - upper bound on the radius

Outputs:

    this function updates the current figure

Translated from cylgrid.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    emile.ottoy@ugent.be

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cylgrid.m

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from spintropy import num2str


def cylgrid(
    zmin: int | float | np.integer | np.floating,
    zmax: int | float | np.integer | np.floating,
    rmax: int | float | np.integer | np.floating,
    ax: object | None = None,
) -> None:
    """Draws a cylindrical grid with 10% spacing around the data extents.

    Parameters
    ----------
    zmin : float
        Lower bound on the Z axis.
    zmax : float
        Upper bound on the Z axis.
    rmax : float
        Upper bound on the radius.
    ax : matplotlib 3D Axes, optional
        Axes object to draw on. If None, uses current axes or creates one.
    """

    # Check consistency
    _grumble(zmin, zmax, rmax)

    # Get or create 3D axes
    if ax is None:
        fig = plt.gcf()
        if not fig.axes:
            ax = fig.add_subplot(111, projection='3d')
        else:
            ax = fig.gca()

    # Get the extent gaps
    rgap = 0.1 * rmax
    zgap = 0.1 * (zmax - zmin)

    # Draw the spokes
    for angle_deg in range(0, 360, 30):
        angle_rad = np.radians(angle_deg)

        # Bottom spoke
        ax.plot(
            [0, (rmax + rgap) * np.cos(angle_rad)],
            [0, (rmax + rgap) * np.sin(angle_rad)],
            [zmin - zgap, zmin - zgap],
            color=[0.8, 0.8, 0.8],
        )

        # Bottom angle label
        ax.text(
            (rmax + 2 * rgap) * np.cos(angle_rad),
            (rmax + 2 * rgap) * np.sin(angle_rad),
            zmin - zgap,
            str(angle_deg),
            ha='center',
            va='center',
        )

        # Top spoke
        ax.plot(
            [0, (rmax + rgap) * np.cos(angle_rad)],
            [0, (rmax + rgap) * np.sin(angle_rad)],
            [zmax + zgap, zmax + zgap],
            color=[0.8, 0.8, 0.8],
        )

        # Vertical spoke
        ax.plot(
            [
                (rmax + rgap) * np.cos(angle_rad),
                (rmax + rgap) * np.cos(angle_rad),
            ],
            [(rmax + rgap) * np.sin(angle_rad), (rmax + rgap) * np.sin(angle_rad)],
            [zmin - zgap, zmax + zgap],
            color=[0.8, 0.8, 0.8],
        )

    # Draw the circles
    phi_grid = np.linspace(0, 2 * np.pi, 360)
    for r in np.linspace(0, rmax + rgap, 7):
        # Bottom circle
        ax.plot(
            r * np.cos(phi_grid),
            r * np.sin(phi_grid),
            (zmin - zgap) * np.ones(360),
            color=[0.8, 0.8, 0.8],
        )
        # Top circle
        ax.plot(
            r * np.cos(phi_grid),
            r * np.sin(phi_grid),
            (zmax + zgap) * np.ones(360),
            color=[0.8, 0.8, 0.8],
        )

    # Set axis extents
    ax.set_xlim([-(rmax + 2 * rgap), rmax + 2 * rgap])
    ax.set_ylim([-(rmax + 2 * rgap), rmax + 2 * rgap])
    ax.set_zlim([zmin - 2 * zgap, zmax + 2 * zgap])

    # Draw vertical tick labels
    tick_vals = np.linspace(zmin - zgap, zmax + zgap, 7)
    for tv in tick_vals:
        ax.plot(
            [rmax + rgap, rmax + rgap],
            [-rmax / 50, rmax / 50],
            [tv, tv],
            color=[0.8, 0.8, 0.8],
        )
        ax.text(
            rmax + rgap,
            0,
            tv,
            ' ' + num2str(tv),
            ha='left',
            va='center',
        )

    # Switch off default axes, set white background
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_axis_off()
    ax.figure.set_facecolor('white')


def _grumble(
    zmin: int | float | np.integer | np.floating,
    zmax: int | float | np.integer | np.floating,
    rmax: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for cylgrid inputs."""
    if not isinstance(zmin, (int, float, np.integer, np.floating)) or not np.isreal(zmin) or not np.isfinite(zmin):
        raise ValueError('zmin must be a real number.')
    if not isinstance(zmax, (int, float, np.integer, np.floating)) or not np.isreal(zmax) or not np.isfinite(zmax):
        raise ValueError('zmax must be a real number.')
    if zmin >= zmax:
        raise ValueError('zmin must be smaller than zmax.')
    if (
        not isinstance(rmax, (int, float, np.integer, np.floating))
        or not np.isreal(rmax)
        or not np.isfinite(rmax)
        or rmax <= 0
    ):
        raise ValueError('rmax must be a positive real number.')
