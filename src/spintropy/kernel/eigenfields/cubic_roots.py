"""
Real roots of a cubic polynomial in the unit interval. Syntax:

           root_list = cubic_roots(poly_coeffs, root_tol)

Parameters:

     poly_coeffs - four real coefficients [a b c d] of
                   a*x^3+b*x^2+c*x+d

        root_tol - positive real root filtering tolerance

Outputs:

     root_list   - sorted 1D array of real roots in [0,1]

Translated from cubic_roots.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cubic_roots.m

"""

from __future__ import annotations

import numpy as np


def cubic_roots(poly_coeffs: np.ndarray | list, root_tol: int | float | np.integer | np.floating) -> np.ndarray:
    """Returns the real roots of a cubic polynomial inside the unit interval.

    Parameters
    ----------
    poly_coeffs : array-like
        Four real coefficients [a, b, c, d] of a*x^3 + b*x^2 + c*x + d.

    root_tol : float
        Positive root filtering tolerance. Used to decide which
        leading coefficients count as zero, which complex roots
        count as real, how far outside [0, 1] a root may stray,
        and which roots count as coincident.

    Returns
    -------
    numpy.ndarray
        Sorted 1D array of the distinct real roots in [0, 1].
    """

    # Check consistency
    _grumble(poly_coeffs, root_tol)

    # Take the tolerance as a float, since a size-one array would broadcast to a 2D mask
    root_tol = float(np.asarray(root_tol).ravel()[0])

    # Normalise polynomial coefficients
    poly_coeffs = np.asarray(poly_coeffs, dtype=float).ravel(order='F')
    poly_scale = np.max(np.abs(poly_coeffs))
    if poly_scale == 0:
        return np.zeros(0)
    poly_coeffs = poly_coeffs / poly_scale

    # Drop leading numerical zeros
    lead_idx = np.flatnonzero(np.abs(poly_coeffs) > root_tol)
    if lead_idx.size == 0:
        return np.zeros(0)
    poly_coeffs = poly_coeffs[lead_idx[0] :]

    # Find real roots inside the unit interval
    # DIV: b5d76eaa675fac6bb52ab3
    root_list = np.roots(poly_coeffs)
    root_list = root_list[np.abs(np.imag(root_list)) < root_tol]
    root_list = np.real(root_list)
    root_list = root_list[(root_list >= -root_tol) & (root_list <= 1 + root_tol)]
    root_list = np.clip(root_list, 0.0, 1.0)
    root_list = np.sort(root_list.ravel())

    # Merge numerically coincident roots
    if root_list.size > 0:
        keep = np.concatenate(([True], np.abs(np.diff(root_list)) > root_tol))
        root_list = root_list[keep]

    return root_list


def _grumble(poly_coeffs: np.ndarray | list, root_tol: int | float | np.integer | np.floating) -> None:
    """Consistency enforcement for cubic_roots."""

    coeffs = np.asarray(poly_coeffs)
    if not _is_real_numeric(coeffs) or coeffs.size != 4 or not np.all(np.isfinite(coeffs)):
        raise ValueError('poly_coeffs must be a finite real vector with four elements.')
    if not _is_finite_positive_scalar(root_tol):
        raise ValueError('root_tol must be a finite positive real scalar.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)


def _is_finite_positive_scalar(x: object) -> bool:
    """True for a finite positive real scalar.

    A size-one array qualifies as readily as a bare number does.
    """

    array = np.asarray(x)
    if not _is_real_numeric(array) or array.size != 1:
        return False
    value = array.ravel()[0]
    return bool(np.isfinite(value)) and bool(value > 0)
