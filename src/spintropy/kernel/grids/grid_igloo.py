"""
Igloo grid, as per Appendix A2 of

     http://dx.doi.org/10.1016/j.jmr.2014.05.009

Syntax:

    alps, bets, gams, whts, vorn = grid_igloo(n_long)

Parameters:

   n_long - number of longitudes in the grid

Outputs:

     alps - alpha Euler angles of the grid (radians),
            zeros because these are two-angle grids

     bets - beta Euler angles of the grid (radians)

     gams - gamma Euler angles of the grid (radians)

     whts - Voronoi tessellation body angle weights

     vorn - a list of arrays containing the coordinates
            of the vertices of the Voronoi polyhedra

If plot=True, a schematic is drawn.

Translated from grid_igloo.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grid_igloo.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, mlinspace, voronoisphere, grid_plot


@add_citation('Craciun2014', 'Spherical grid homogeneity metrics')
def grid_igloo(
    n_long: int,
    compute_weights: bool = True,
    plot: bool = False,
    ax: object = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, list | None]:
    """Igloo spherical quadrature grid.

    Parameters
    ----------
    n_long : int
        Number of longitudes in the grid.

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
    _grumble(n_long)

    # The grumble admits a whole-number float, but mlinspace and range need an integer
    n_long = int(n_long)

    # Betas equispaced by longitude
    bets_long = mlinspace(0, np.pi, n_long)

    # Preallocate three-angle blocks
    alps_list = []
    bets_list = []
    gams_list = []

    # Loop over longitudes
    for k in range(n_long):
        # Compute the number of latitudes
        n_latt = int(np.floor(2.0 * (n_long - 1) * np.sin(bets_long[k]) + 0.5))
        n_latt = max(1, n_latt)

        # Get the gamma angles of latitudes
        gams_k = np.linspace(0, 2.0 * np.pi, n_latt + 1)[:-1]

        # Fill the angle block
        alps_list.append(np.zeros(n_latt))
        bets_list.append(bets_long[k] * np.ones(n_latt))
        gams_list.append(gams_k)

    # Concatenate angle blocks
    alps = np.concatenate(alps_list)
    bets = np.concatenate(bets_list)
    gams = np.concatenate(gams_list)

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


def _grumble(n_long: int) -> None:
    """Consistency enforcement for grid_igloo."""
    if (
        not isinstance(n_long, (int, float, np.integer, np.floating))
        or not np.isreal(n_long)
        or n_long < 1
        or n_long != int(n_long)
    ):
        raise ValueError('n_long must be a positive real integer.')
