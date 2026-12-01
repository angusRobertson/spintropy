"""
Triangular spherical quadrature grids, as per Appendix A.6 of
(http://dx.doi.org/10.1016/j.jmr.2014.05.009). Syntax:

       alps, bets, gams, whts, vorn = grid_trian(grid_type, n)

Parameters:

     grid_type - 'asg', 'sophe', or 'stoll'

     n         - point count parameter

Outputs:

     alps - alpha Euler angles of the grid (radians),
            zeros because these are two-angle grids

     bets - beta Euler angles of the grid (radians)

     gams - gamma Euler angles of the grid (radians)

     whts - Voronoi tessellation body angle weights

     vorn - a list of arrays containing the coordinates
            of the vertices of the Voronoi polyhedra

If plot=True, a schematic is drawn.

Translated from grid_trian.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grid_trian.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, voronoisphere, grid_plot


@add_citation('Stoll2003', 'Solid-state EPR spectral simulation')
@add_citation('Craciun2014', 'Spherical grid homogeneity metrics')
def grid_trian(
    grid_type: str,
    n: int,
    compute_weights: bool = True,
    plot: bool = False,
    ax: object = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, list | None]:
    """Triangular spherical quadrature grids.

    Parameters
    ----------
    grid_type : str
        Grid type: 'asg', 'sophe', or 'stoll'.

    n : int
        Point count parameter.

    compute_weights : bool, optional
        If True, compute Voronoi weights. Default True.

    plot : bool, optional
        If True, plot the grid. Default False.

    Returns
    -------
    alps : numpy.ndarray
        Alpha Euler angles (radians), all zeros.

    bets : numpy.ndarray
        Beta Euler angles (radians).

    gams : numpy.ndarray
        Gamma Euler angles (radians).

    whts : numpy.ndarray or None
        Voronoi tessellation weights (if compute_weights is True).

    vorn : list or None
        Voronoi polygons (if compute_weights is True).
    """

    # Check consistency
    _grumble(grid_type, n)

    # The grumble admits a whole-number float, but range needs an integer
    n = int(n)

    if grid_type == 'asg':
        # Build the first octant
        bets_list = []
        gams_list = []
        for k in range(n + 1):
            for j in range(n - k + 1):
                r = np.sqrt(k**2 + j**2 + (n - k - j) ** 2)
                bets_list.append(np.arccos((n - k - j) / r))
                gams_list.append(np.arctan2(j, k))

        bets = np.array(bets_list)
        gams = np.array(gams_list)

        # Get point coordinates
        x = np.sin(bets) * np.cos(gams)
        y = np.sin(bets) * np.sin(gams)
        z = np.cos(bets)

        # Clean up numerics
        mask = np.isnan(x) | np.isnan(y) | np.isnan(z)
        x = x[~mask]
        x[np.abs(x) < np.sqrt(np.finfo(float).eps)] = 0.0
        y = y[~mask]
        y[np.abs(y) < np.sqrt(np.finfo(float).eps)] = 0.0
        z = z[~mask]
        z[np.abs(z) < np.sqrt(np.finfo(float).eps)] = 0.0

        # Extend to first quadrant
        pos_x = x > 0
        z = np.concatenate([z, z[pos_x]])
        y = np.concatenate([y, y[pos_x]])
        x = np.concatenate([x, -x[pos_x]])

        # Extend to top hemisphere
        pos_y = y > 0
        z = np.concatenate([z, z[pos_y]])
        x = np.concatenate([x, x[pos_y]])
        y = np.concatenate([y, -y[pos_y]])

        # Extend to full sphere
        pos_z = z > 0
        x = np.concatenate([x, x[pos_z]])
        y = np.concatenate([y, y[pos_z]])
        z = np.concatenate([z, -z[pos_z]])

        # Convert into spherical coordinates
        gams = np.arctan2(y, x)
        elev = np.arctan2(z, np.sqrt(x**2 + y**2))
        bets = np.pi / 2.0 - elev

        # Alphas are all zero
        alps = np.zeros_like(gams)

    elif grid_type == 'sophe':
        # Build the first octant
        bets_list = []
        gams_list = []
        for k in range(n + 1):
            for j in range(k + 1):
                bets_list.append((np.pi / 2.0) * (k / n))
                gams_list.append(np.nan if k == 0 else (np.pi / 2.0) * (j / k))

        bets = np.array(bets_list)
        gams = np.array(gams_list)

        # Get point coordinates
        x = np.sin(bets) * np.cos(gams)
        y = np.sin(bets) * np.sin(gams)
        z = np.cos(bets)

        # Clean up numerics
        mask = np.isnan(x) | np.isnan(y) | np.isnan(z)
        x = x[~mask]
        x[np.abs(x) < np.sqrt(np.finfo(float).eps)] = 0.0
        y = y[~mask]
        y[np.abs(y) < np.sqrt(np.finfo(float).eps)] = 0.0
        z = z[~mask]
        z[np.abs(z) < np.sqrt(np.finfo(float).eps)] = 0.0

        # Extend to first quadrant
        pos_x = x > 0
        z = np.concatenate([z, z[pos_x]])
        y = np.concatenate([y, y[pos_x]])
        x = np.concatenate([x, -x[pos_x]])

        # Extend to top hemisphere
        pos_y = y > 0
        z = np.concatenate([z, z[pos_y]])
        x = np.concatenate([x, x[pos_y]])
        y = np.concatenate([y, -y[pos_y]])

        # Extend to full sphere
        pos_z = z > 0
        x = np.concatenate([x, x[pos_z]])
        y = np.concatenate([y, y[pos_z]])
        z = np.concatenate([z, -z[pos_z]])

        # Convert into spherical coordinates
        gams = np.arctan2(y, x)
        elev = np.arctan2(z, np.sqrt(x**2 + y**2))
        bets = np.pi / 2.0 - elev

        # Cap north and south poles
        bets = np.concatenate([bets, [0.0, np.pi]])
        gams = np.concatenate([gams, [0.0, 0.0]])

        # Alphas are all zero
        alps = np.zeros_like(gams)

    elif grid_type == 'stoll':
        # Build three SOPHE octants
        bets_a_list = []
        bets_b_list = []
        bets_c_list = []
        gams_a_list = []
        gams_b_list = []
        gams_c_list = []
        for k in range(n + 1):
            # Typo in Stoll's Eq 4.25
            for j in range(k + 1):
                bets_a_list.append((np.pi / 2.0) * (k / n))
                gams_a_list.append(np.nan if k == 0 else (np.pi / 2.0) * (j / k))
                bets_b_list.append((np.pi / 2.0) * ((n - j) / n))
                gams_b_list.append(np.nan if n - j == 0 else (np.pi / 2.0) * ((k - j) / (n - j)))
                bets_c_list.append((np.pi / 2.0) * ((n - k + j) / n))
                gams_c_list.append(np.nan if n - k + j == 0 else (np.pi / 2.0) * ((n - k) / (n - k + j)))

        bets_a = np.array(bets_a_list)
        bets_b = np.array(bets_b_list)
        bets_c = np.array(bets_c_list)
        gams_a = np.array(gams_a_list)
        gams_b = np.array(gams_b_list)
        gams_c = np.array(gams_c_list)

        # Averaging process from Stefan Stoll's thesis
        xa = np.sin(bets_a) * np.cos(gams_a)
        ya = np.sin(bets_a) * np.sin(gams_a)
        za = np.cos(bets_a)
        xb = np.sin(bets_b) * np.cos(gams_b)
        yb = np.sin(bets_b) * np.sin(gams_b)
        zb = np.cos(bets_b)
        xc = np.sin(bets_c) * np.cos(gams_c)
        yc = np.sin(bets_c) * np.sin(gams_c)
        zc = np.cos(bets_c)
        x = xa + yb + zc
        y = ya + zb + xc
        z = za + xb + yc

        # Clean up numerics
        mask = np.isnan(x) | np.isnan(y) | np.isnan(z)
        x = x[~mask]
        x[np.abs(x) < np.sqrt(np.finfo(float).eps)] = 0.0
        y = y[~mask]
        y[np.abs(y) < np.sqrt(np.finfo(float).eps)] = 0.0
        z = z[~mask]
        z[np.abs(z) < np.sqrt(np.finfo(float).eps)] = 0.0

        # Extend to first quadrant
        pos_x = x > 0
        z = np.concatenate([z, z[pos_x]])
        y = np.concatenate([y, y[pos_x]])
        x = np.concatenate([x, -x[pos_x]])

        # Extend to top hemisphere
        pos_y = y > 0
        z = np.concatenate([z, z[pos_y]])
        x = np.concatenate([x, x[pos_y]])
        y = np.concatenate([y, -y[pos_y]])

        # Extend to full sphere
        pos_z = z > 0
        x = np.concatenate([x, x[pos_z]])
        y = np.concatenate([y, y[pos_z]])
        z = np.concatenate([z, -z[pos_z]])

        # Convert into spherical coordinates
        gams = np.arctan2(y, x)
        elev = np.arctan2(z, np.sqrt(x**2 + y**2))
        bets = np.pi / 2.0 - elev

        # Cap all six poles
        bets = np.concatenate([bets, [0.0, np.pi, np.pi / 2.0, np.pi / 2.0, np.pi / 2.0, np.pi / 2.0]])
        gams = np.concatenate([gams, [0.0, 0.0, 0.0, np.pi, np.pi / 2.0, 3.0 * np.pi / 2.0]])

        # Alphas are all zero
        alps = np.zeros_like(gams)

    else:
        # Complain and bomb out
        raise ValueError('unknown grid type')

    # Weights are expensive
    whts = None
    vorn = None
    if compute_weights or plot:
        # Get point coordinates
        x = np.sin(bets) * np.cos(gams)
        y = np.sin(bets) * np.sin(gams)
        z = np.cos(bets)

        # Run Voronoi tessellation
        _, _, vorn, whts = voronoisphere(np.vstack([x, y, z]))

        # Get weights
        whts = whts / (4.0 * np.pi)

    # If plot requested, plot the grid
    if plot:
        x = np.sin(bets) * np.cos(gams)
        y = np.sin(bets) * np.sin(gams)
        z = np.cos(bets)
        grid_plot(x, y, z, vorn, ax=ax)

    return alps, bets, gams, whts, vorn


def _grumble(grid_type: str, n: int) -> None:
    """Consistency enforcement for grid_trian."""
    if not isinstance(grid_type, str):
        raise ValueError('grid_type must be a character string.')
    if not isinstance(n, (int, float, np.integer, np.floating)) or not np.isreal(n) or n < 1 or n != int(n):
        raise ValueError('n must be a positive real integer.')
