"""
Fibonacci type spherical quadrature grids, as per Appendix
A.5 of http://dx.doi.org/10.1016/j.jmr.2014.05.009 Syntax:

     alps, bets, gams, whts, vorn = grid_fibon(grid_type, parm)

Parameters:

     grid_type - 'fib', 'zcw', or 'zcwn'

     parm      - point count parameter, the resulting
                 grid will have 2*n+1 points ('fib'),
                 fibonacci(n+2) points ('zcw'), or n
                 points ('zcwn').

Outputs:

     alps - alpha Euler angles of the grid (radians),
            zeros because these are two-angle grids

     bets - beta Euler angles of the grid (radians)

     gams - gamma Euler angles of the grid (radians)

     whts - Voronoi tessellation body angle weights

     vorn - a list of arrays containing the coordinates
            of the vertices of the Voronoi polyhedra

Note: if called with compute_weights=True (default when all five
      outputs are needed), weights and Voronoi tessellation are
      computed. If called with plot=True, a schematic is drawn.

Translated from grid_fibon.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grid_fibon.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, voronoisphere, grid_plot


@add_citation('Craciun2014', 'Spherical grid homogeneity metrics')
def grid_fibon(
    grid_type: str,
    parm: int,
    compute_weights: bool = True,
    plot: bool = False,
    ax: object = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, list | None]:
    """Fibonacci type spherical quadrature grids.

    Parameters
    ----------
    grid_type : str
        Grid type: 'fib', 'zcw', or 'zcwn'.

    parm : int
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
    _grumble(grid_type, parm)

    # The grumble admits a whole-number float, but the Fibonacci loop needs an integer
    parm = int(parm)

    if grid_type == 'fib':
        # Golden ratio
        phi = (1.0 + np.sqrt(5.0)) / 2.0

        # Point index
        k = np.arange(-parm, parm + 1, dtype=float)

        # Fibonacci angles
        bets = np.arccos(2.0 * k / (2 * parm + 1))
        gams = 2.0 * np.pi * k / phi
        alps = np.zeros_like(gams)

    elif grid_type == 'zcw':
        # Fibonacci numbers
        Fmp2 = _fibonacci(parm + 2)
        Fm = _fibonacci(parm)

        # Point index
        k = np.arange(Fmp2, dtype=float)

        # Zaremba's grid
        bets = np.arccos(2.0 * k / Fmp2 - 1.0)
        gams = 2.0 * np.pi * k * Fm / Fmp2
        alps = np.zeros_like(gams)

    elif grid_type == 'zcwn':
        # Golden ratio
        phi = (1.0 + np.sqrt(5.0)) / 2.0

        # Craciun's grid
        k = np.arange(parm, dtype=float)
        bets = np.arccos(2.0 * (k / parm) - 1.0)
        gams = 2.0 * np.pi * k / phi**2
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


def _fibonacci(n: int) -> int:
    """Compute the n-th Fibonacci number (matching MATLAB's fibonacci).

    Parameters
    ----------
    n : int
        Non-negative integer index.

    Returns
    -------
    int
        The n-th Fibonacci number (F(1)=1, F(2)=1, F(3)=2, ...).
    """
    if n <= 0:
        return 0
    elif n == 1:
        return 1
    elif n == 2:
        return 1
    a, b = 1, 1
    for _ in range(2, n):
        a, b = b, a + b
    return b


def _grumble(grid_type: str, parm: int) -> None:
    """Consistency enforcement for grid_fibon."""
    if not isinstance(grid_type, str):
        raise ValueError('grid_type must be a character string.')
    if (
        not isinstance(parm, (int, float, np.integer, np.floating))
        or not np.isreal(parm)
        or parm < 1
        or parm != int(parm)
    ):
        raise ValueError('parm must be a positive real integer.')
