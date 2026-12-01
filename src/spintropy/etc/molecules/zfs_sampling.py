"""
Gadolinium ZFS probability distribution function for DOTA-type
ligand complexes in cryogenic water-methanol glasses. The para-
meters match those given in Figure 5 of

               https://doi.org/10.1007/BF03166762

Syntax:

    D, E, W = zfs_sampling(npoints_d, npoints_e, tol)

Parameters:

    npoints_d - number of Gauss-Legendre quadrature
                points in D

    npoints_e - number of Gauss-Legendre quadrature
                points in E

    tol       - tolerance for integration weights
                below which grid points are dropped

Outputs:

    D - a vector of D values at each integration
        grid point

    E - a vector of E values at each integration
        grid point

    W - a vector of weights for each integration
        grid point

Notes: the function also creates a figure with the distributi-
       ons it has used for D and E parameters.

Translated from zfs_sampling.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=zfs_sampling.m

"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from spintropy import add_citation, gaussleg, isnumeric, kfigure, kxlabel, kylabel, scale_figure


def _grumble(npoints_d: int, npoints_e: int, tol: int | float | np.integer | np.floating) -> None:
    """Consistency enforcement."""
    if not isinstance(npoints_d, (int, np.integer)) or not np.isreal(npoints_d) or npoints_d < 5:
        raise ValueError('npoints_d must be a finite real integer at least 5.')
    if not isinstance(npoints_e, (int, np.integer)) or not np.isreal(npoints_e) or npoints_e < 5:
        raise ValueError('npoints_e must be a finite real integer at least 5.')
    if (
        not isnumeric(tol)
        or not np.isrealobj(tol)
        or np.size(tol) != 1
        or not np.isfinite(np.asarray(tol).ravel()[0])
        or np.asarray(tol).ravel()[0] < 0
    ):
        raise ValueError('tol must be a finite non-negative real scalar.')


@add_citation('Raitsimring2005', 'Gd3+ complex zero-field splitting parameters')
def zfs_sampling(
    npoints_d: int, npoints_e: int, tol: int | float | np.integer | np.floating
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gadolinium ZFS probability distribution function for DOTA-type
    ligand complexes in cryogenic water-methanol glasses.

    The parameters match those given in Figure 5 of
    https://doi.org/10.1007/BF03166762

    Parameters
    ----------
    npoints_d : int
        Number of Gauss-Legendre quadrature points in D.
    npoints_e : int
        Number of Gauss-Legendre quadrature points in E.
    tol : float
        Tolerance for integration weights below which grid points
        are dropped.

    Returns
    -------
    D : np.ndarray
        A vector of D values at each integration grid point.
    E : np.ndarray
        A vector of E values at each integration grid point.
    W : np.ndarray
        A vector of weights for each integration grid point.

    Notes
    -----
    The function also creates a figure with the distributions it has
    used for D and E parameters.

    References
    ----------
    ilya.kuprov@weizmann.ac.il
    https://spindynamics.org/wiki/index.php?title=zfs_sampling.m
    """
    # Check consistency
    _grumble(npoints_d, npoints_e, tol)

    # Generate Gauss-Legendre point set for D/D1
    X, WX = gaussleg(-2, 2, npoints_d)

    # Get the standard deviation for unit FWHM
    sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    # Refract weights through a double Gaussian
    WX = WX * (norm.pdf(X, -1, sigma) + norm.pdf(X, +1, sigma))
    WX = WX / np.sum(WX)

    # Plot the double Gaussian
    # TODO: f2c503810f188bfabd330b
    fig = kfigure()
    scale_figure(np.array([1.50, 0.75]))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(X, norm.pdf(X, -1, sigma) + norm.pdf(X, +1, sigma), 'r-')
    ax1.set_title(r'$D/D_0$ distribution')
    kxlabel(r'$D/D_0$', ax=ax1)
    kylabel('probability density', ax=ax1)
    ax1.set_xmargin(0.0)
    ax1.grid(True)

    # Generate Gauss-Legendre point set for E/D
    Y, WY = gaussleg(0, 1.0 / 3.0, npoints_e)

    # Refract weights through a quadratic function
    WY = WY * (-((Y - 0.25) ** 2) + 0.0625)
    WY = WY / np.sum(WY)

    # Plot the quadratic function
    # TODO: 799e9cc863924476c48b6d
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(Y, -((Y - 0.25) ** 2) + 0.0625, 'r-')
    ax2.set_title(r'$E/D$ distribution')
    kxlabel(r'$E/D$', ax=ax2)
    kylabel('probability density', ax=ax2)
    ax2.set_xmargin(0.0)
    ax2.grid(True)

    # Kron the weights
    D = np.kron(X, np.ones_like(Y))
    E = D * np.kron(np.ones_like(X), Y)
    W = np.kron(WX, WY)
    W = W / np.sum(W)

    # Ignore small weights
    keep = W >= np.asarray(tol).ravel()[0]
    D = D[keep]
    E = E[keep]
    W = W[keep]

    # Renormalise the retained weights
    W = W / np.sum(W)

    return D, E, W
