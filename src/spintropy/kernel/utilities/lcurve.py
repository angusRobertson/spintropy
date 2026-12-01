"""
L-curve analysis function. Syntax:

    lam_opt = lcurve(lam, err, reg, mode)

Parameters:

    lam  - 1D array of regularisation parameters, must
           be positive and in ascending order

    err  - 1D array of least squares errors, must be
           positive and increasing with lam

    reg  - 1D array of regularisation functional values,
           must be positive and decreasing with lam. This
           is the regularisation functional itself, not the
           penalty term of the error functional: when the
           optimiser reports lam*||L*x||^2, divide it by lam
           once before calling this function

    mode - 'log' for logarithmic coordinates and 'linear'
           for linear ones; 'log' is recommended

Outputs:

    lam_opt - the regularisation parameter at the point
              of the maximum curvature of the L-curve

Notes: the corner is the point of the greatest curvature, which for a
       smooth asymmetric bend is not the intersection of the asymptotes;
       the criterion locates the regularisation parameter to within a
       factor of a few and is not convergent in the zero noise limit
       (Vogel, SIAM J. Numer. Anal. 34, 1996). Treat the answer as an
       order of magnitude estimate and inspect the plotted curve.

       The curvature maximum must fall inside the sampled interval; if
       it falls on either end, the corner is outside the range and this
       function refuses to return the endpoint as an answer.

Translated from lcurve.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lcurve.m

"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline
import matplotlib.pyplot as plt

from spintropy import add_citation, fdvec, kfigure, kgrid, kxlabel, kylabel


@add_citation('Vogel1996', 'L-curve criterion non-convergence')
@add_citation('DeBoor1977', 'Newton iteration for optimal spline knots')
def lcurve(lam: np.ndarray, err: np.ndarray, reg: np.ndarray, mode: str) -> float:
    """Performs L-curve analysis and returns the optimal
    regularisation parameter.

    Parameters
    ----------
    lam : np.ndarray
        1D array of regularisation parameters, positive and
        in ascending order.
    err : np.ndarray
        1D array of least squares errors, positive and
        increasing with lam.
    reg : np.ndarray
        1D array of regularisation functional values, positive
        and decreasing with lam.
    mode : str
        'log' for logarithmic coordinates, 'linear' for
        linear ones.

    Returns
    -------
    float
        The optimal regularisation parameter at the point
        of maximum L-curve curvature.
    """

    # Check consistency
    _grumble(lam, err, reg, mode)

    lam = np.asarray(lam, dtype=float).ravel()
    err = np.asarray(err, dtype=float).ravel()
    reg = np.asarray(reg, dtype=float).ravel()

    # Warn about a sweep that is not a trade-off curve, but do not bomb out
    if np.any(np.diff(err) <= 0) or np.any(np.diff(reg) >= 0):
        warnings.warn('err should increase and reg should decrease with lam, inspect the sweep.', stacklevel=2)

    # Move to logarithmic coordinates
    log_lam = np.log10(lam)
    log_err = np.log10(err)
    log_reg = np.log10(reg)

    # Resample using an order 5 spline on optimal knots
    sp_err = make_interp_spline(log_lam, log_err, k=4, t=_optknt(log_lam, 5))
    sp_reg = make_interp_spline(log_lam, log_reg, k=4, t=_optknt(log_lam, 5))
    log_err = sp_err(np.linspace(log_lam.min(), log_lam.max(), 1000))
    log_reg = sp_reg(np.linspace(log_lam.min(), log_lam.max(), 1000))
    log_lam = np.linspace(log_lam.min(), log_lam.max(), 1000)

    # Return to linear coordinates
    err_fine = 10.0**log_err
    reg_fine = 10.0**log_reg
    lam_fine = 10.0**log_lam

    # With no figure open, open one laid out as the figure MATLAB's subplot opens
    # DIV: 9d93a7712996c4847f4e31
    if not plt.get_fignums():
        kfigure()

    # Plot the L-curve in the left panel of the current figure
    ax1 = plt.subplot(1, 2, 1)
    ax1.plot(err_fine, reg_fine, 'b-')
    ax1.set_xmargin(0.0)
    ax1.set_ymargin(0.0)
    kgrid(ax1)
    kxlabel('least squares error', ax=ax1)
    kylabel('regularisation error', ax=ax1)

    # Get the derivatives
    if mode == 'log':
        # Derivatives in logarithmic coordinates
        xp = fdvec(log_err, 5, 1)
        xpp = fdvec(log_err, 5, 2)
        yp = fdvec(log_reg, 5, 1)
        ypp = fdvec(log_reg, 5, 2)

        # Plot in logarithmic coordinates
        ax1.set_xscale('log')
        ax1.set_yscale('log')

    elif mode == 'linear':
        # Derivatives in linear coordinates
        xp = fdvec(err_fine, 5, 1)
        xpp = fdvec(err_fine, 5, 2)
        yp = fdvec(reg_fine, 5, 1)
        ypp = fdvec(reg_fine, 5, 2)

    else:
        # Complain and bomb out
        raise ValueError('unknown differentiation mode.')

    # Get the signed curvature
    kappa = (xp * ypp - yp * xpp) / ((xp**2 + yp**2) ** 1.5)

    # Plot the curvature in the right panel
    ax2 = plt.subplot(1, 2, 2)
    ax2.plot(lam_fine, kappa)
    ax2.set_xscale('log')
    kxlabel('regularisation parameter', ax=ax2)
    kylabel('L-curve curvature', ax=ax2)
    ax2.set_xmargin(0.0)
    ax2.set_ymargin(0.0)
    kgrid(ax2)

    # Find the maximum curvature away from the unreliable stencil ends
    margin = int(np.ceil(kappa.size / 40))
    # DIV: 79a72ccdd43def76112318
    # BUG: 4cc58b87283da7a6060b9c
    index = int(np.argmax(kappa[margin : kappa.size - margin])) + margin

    # A corner at the edge means it is outside the sampled interval
    if (index < 2 * margin) or (index >= kappa.size - 2 * margin - 1):
        raise ValueError('L-curve corner is outside the regularisation parameter range, widen it.')

    # Report the optimum point
    lam_opt = lam_fine[index]
    ax1.plot(err_fine[index], reg_fine[index], 'ro')
    ax2.plot(lam_fine[index], kappa[index], 'ro')

    return lam_opt


def _optknt(tau: np.ndarray, k: int) -> np.ndarray:
    """Optimal knot sequence for interpolation at the increasing sites
    tau by splines of order k, as Curve Fitting Toolbox optknt(tau,k)."""

    # Initial guess from the knot averages
    n = tau.size
    nmk = n - k
    signs = 1 - 2 * np.remainder(np.arange(nmk - 1, -1, -1), 2)
    tauext = np.concatenate([tau, np.full(k, tau[-1])])
    xi = _aveknt(tau, k)

    # No interior knots when there are only k sites
    if xi.size == 0:
        return np.concatenate([np.full(k, tau[0]), np.full(k, tau[-1])])

    # Convergence tolerance and iteration cap
    tol = 1e-7 * (tau[-1] - tau[0]) / nmk
    maxiter = 10

    # Newton iteration, a la Computational aspects of optimal recovery
    for _ in range(maxiter):
        # Partial sums of the a_i coefficients
        ais = np.append(signs @ _spcol(tauext, k + 1, xi), -0.5)
        cumais = np.cumsum(ais[::-1])[::-1]

        # Solve for the changes in the interior knots
        rhs = -cumais[:nmk] * (tau[k:n] - tau[:nmk]) / k
        dx = signs * np.linalg.solve(_spcol(tau, k, xi).T, rhs)
        maxdx = np.max(np.abs(dx))
        xi = xi + dx

        # Damp the change until it keeps the order and the Schoenberg-Whitney conditions
        for _ in range(20):
            if np.all(np.diff(xi) > 0) and np.all(xi > tau[:nmk]) and np.all(xi < tau[k:n]):
                break
            dx = dx / 2
            xi = xi - dx
        else:
            raise ValueError('Damped Newton iteration failed to converge.')

        # Return k-fold end knots around the converged interior knots
        if maxdx < tol:
            return np.concatenate([np.full(k, tau[0]), xi, np.full(k, tau[-1])])

    # Complain and bomb out
    raise ValueError(f'Newton iteration failed to converge in {maxiter} steps.')


def _aveknt(t: np.ndarray, k: int) -> np.ndarray:
    """Knot averages (t(i+1)+...+t(i+k-1))/(k-1), as Curve
    Fitting Toolbox aveknt(t,k)."""

    # Sum k-1 consecutive knots at each position
    n = t.size - k
    tstar = np.zeros(n)
    for c in range(k - 1):
        tstar = tstar + t[1 + c : 1 + c + n]
    return tstar / (k - 1)


def _spcol(knots: np.ndarray, k: int, sites: np.ndarray) -> np.ndarray:
    """Values of the order k B-splines for the knot sequence knots
    at the distinct sites, as Curve Fitting Toolbox spcol(knots,k,
    sites), for a first knot of multiplicity at most k."""

    # Augment to k-fold end knots, so that every site is in the basic interval
    rises = np.flatnonzero(np.diff(knots) > 0)
    augknot = np.concatenate([np.full(k, knots[0]), knots[rises[0] + 1 : rises[-1] + 1], np.full(k, knots[-1])])
    addl = k - 1 - rises[0]

    # Drop the B-splines that the augmentation added
    colloc = BSpline.design_matrix(sites, augknot, k - 1).toarray()
    return colloc[:, addl : addl + knots.size - k]


def _grumble(lam: np.ndarray, err: np.ndarray, reg: np.ndarray, mode: str) -> None:
    """Consistency enforcement for lcurve inputs."""
    lam_arr = np.asarray(lam, dtype=float)
    if lam_arr.ndim != 1 or not np.all(np.isfinite(lam_arr)) or np.any(lam_arr <= 0):
        raise ValueError('lam must be a 1D array of positive real numbers.')
    err_arr = np.asarray(err, dtype=float)
    if err_arr.ndim != 1 or not np.all(np.isfinite(err_arr)) or np.any(err_arr <= 0):
        raise ValueError('err must be a 1D array of positive real numbers.')
    reg_arr = np.asarray(reg, dtype=float)
    if reg_arr.ndim != 1 or not np.all(np.isfinite(reg_arr)) or np.any(reg_arr <= 0):
        raise ValueError('reg must be a 1D array of positive real numbers.')
    if len(lam_arr) != len(err_arr) or len(err_arr) != len(reg_arr):
        raise ValueError('lam, err and reg must have the same number of elements.')
    if len(lam_arr) < 6:
        raise ValueError('at least six regularisation parameter values are required.')
    if np.any(np.diff(lam_arr) <= 0):
        raise ValueError('lam must be in ascending order.')
    if not isinstance(mode, str) or mode not in ('log', 'linear'):
        raise ValueError("mode must be either 'log' or 'linear'.")
