"""
Spherical quadrature grid plotter. Takes a cloud of points
on a sphere and plots its Voronoi tessellation. Syntax:

    grid_plot(x, y, z, vorn=None, c=None, options=None, ax=None)

Parameters:

    x, y, z         - 1D arrays containing Cartesian
                      coordinates of grid points

    c               - values to be mapped into the colour
                      of each tessellation face, white if
                      this input is None

    vorn            - Voronoi tessellation (list of (3, p)
                      arrays); if this is not provided, it
                      will be computed

    options['dots'] - the default (True) puts black
                      dots at centres of tessellati-
                      on faces

    ax              - 3D axes to plot into; if None, the
                      current figure's 3D axes are used,
                      and one is added if it has none

Outputs:

    this function plots a figure

Translated from grid_plot.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grid_plot.m

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.path import Path
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull

from spintropy import voronoisphere


def grid_plot(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    vorn: list[np.ndarray] | None = None,
    c: str | np.ndarray | list | None = None,
    options: dict | None = None,
    ax: object = None,
) -> None:
    """Plots a spherical quadrature grid with its Voronoi tessellation.

    Parameters
    ----------
    x : numpy.ndarray
        1D array of x-coordinates of grid points.

    y : numpy.ndarray
        1D array of y-coordinates of grid points.

    z : numpy.ndarray
        1D array of z-coordinates of grid points.

    vorn : list of numpy.ndarray or None, optional
        Voronoi tessellation polygons. Each element is a (3, p)
        array. If None, it will be computed from x, y, z.

    c : str or array-like or None, optional
        Tessellation face colour. A colour name paints every face
        the same; a numeric array with one entry per Voronoi cell
        colours each face by its value. The default is white.

    ax : matplotlib Axes3D or None, optional
        3D axes to plot into. If None, a new figure and axes
        are created.

    options : dict or None, optional
        Dictionary with the field 'dots' — set False to suppress
        the black grid-point markers. The default is to draw them.
    """

    # Run the tessellation if not provided
    if vorn is None or len(vorn) == 0:
        _, _, vorn, _ = voronoisphere(np.vstack([x, y, z]), compute_sangles=False)

    # Default tessellation face colour is white
    if c is None:
        c = 'white'

    # Default is to draw centre dots
    if options is None or 'dots' not in options:
        options = {**(options or {}), 'dots': True}

    # Check consistency
    _grumble(x, y, z, vorn)

    # Draw into the current figure's 3D axes, adding one if it has none
    # DIV: 1b93f7c0a54e26d8fb3071
    if ax is None:
        fig = plt.gcf()
        ax = next((axes_obj for axes_obj in fig.axes if hasattr(axes_obj, 'plot_surface')), None)
        if ax is None:
            ax = fig.add_subplot(111, projection='3d')

    # Plot the points, marking those the camera sees in front of the tessera
    # DIV: 76dd4e9750b02d41033700
    if options['dots']:
        vertices = np.hstack(vorn)
        outline = Path(vertices[:2, ConvexHull(vertices[:2, :].T).vertices].T)
        behind_outline = outline.contains_points(np.column_stack([x, y]))
        seen = (np.asarray(z) >= 0) | ~behind_outline
        ax.plot(x, y, z, 'k.', markersize=3, markevery=seen, zorder=np.inf)

    # Numeric face colours are mapped through the colourmap
    if not isinstance(c, str):
        c_vals = np.asarray(c, dtype=float).ravel()
        norm = Normalize(vmin=float(np.min(c_vals)), vmax=float(np.max(c_vals)))
        cmap = plt.get_cmap()

    # Plot the tessera, each as a (p, 3) array of vertices
    for k in range(len(vorn)):
        verts = vorn[k].T
        if isinstance(c, str):
            poly = Poly3DCollection([verts], alpha=1.0, facecolor=c, edgecolor='black', linewidth=0.5)
        else:
            # DIV: 6e2af80d13c95b4471ea6c
            poly = Poly3DCollection([verts], alpha=1.0, edgecolor='black', linewidth=0.5, cmap=cmap, norm=norm)
            poly.set_array(np.asarray([c_vals[k]]))
        ax.add_collection3d(poly)

    # Residual cosmetics
    ax.set_xlim([-1.1, 1.1])
    ax.set_ylim([-1.1, 1.1])
    ax.set_zlim([-1.1, 1.1])
    ax.set_box_aspect([1, 1, 1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])

    # Camera on the z axis, x to the right and y up, orthographic
    ax.set_proj_type('ortho')
    ax.view_init(elev=90, azim=-90)


def _grumble(x: np.ndarray, y: np.ndarray, z: np.ndarray, vorn: list) -> None:
    """Consistency enforcement for grid_plot."""
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)
    if (
        not np.all(np.isfinite(x))
        or not np.all(np.isreal(x))
        or not np.all(np.isfinite(y))
        or not np.all(np.isreal(y))
        or not np.all(np.isfinite(z))
        or not np.all(np.isreal(z))
    ):
        raise ValueError('all elements of x, y, z must be numeric, real, and finite.')
    if x.ndim != 1 or y.ndim != 1 or z.ndim != 1 or x.shape != y.shape or y.shape != z.shape:
        raise ValueError('x, y, z must be 1D arrays of the same size.')
    if not isinstance(vorn, list):
        raise ValueError('vorn must be a list of Voronoi tessera.')
