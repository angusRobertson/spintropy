"""
Truncates SVD decomposition to the user-specified threshold
in the Frobenius norm. Syntax:

    r = frob_chop(s, tol)

Parameters:

    s   - a vector of singular values for a matrix,
          in descending order

    tol - truncation threshold

Outputs:

    r   - the number of singular values to keep

Note: singular values below numel(s)*eps*max(s), the standard
      numerical rank threshold, are set to zero because the
      SVD that produced them does not resolve them; above that
      threshold the requested tolerance is honoured exactly.

Translated from frob_chop.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=frob_chop.m

"""

from __future__ import annotations

import numpy as np


def frob_chop(
    s: np.ndarray,
    tol: int | float | np.integer | np.floating,
) -> int:
    """Determine how many singular values to keep for a given tolerance.

    Given a vector of singular values in descending order, computes the
    cumulative sum of squares starting from the smallest value. Returns
    the number of singular values to retain such that the Frobenius norm
    of the discarded part stays below ``tol``.

    Parameters
    ----------
    s : array_like
        A 1-D array of non-negative singular values in descending order.
    tol : float
        Non-negative truncation threshold in the Frobenius norm.

    Returns
    -------
    int
        The number of singular values to keep.
    """

    # Check consistency
    _grumble(s, tol)

    # Remove round-off artefacts below the numerical rank threshold
    s = np.real(np.asarray(s)).ravel(order='F').astype(float)
    if s.size:
        s = np.where(np.abs(s) < s.size * np.finfo(float).eps * np.max(np.abs(s)), 0.0, s)
    s = np.maximum(s, 0.0)

    # Find the cutting point: cumulative sum of squares from smallest
    x = np.cumsum(s[::-1] ** 2)

    # Find first index where cumulative sum reaches tol^2
    mask = x >= tol**2
    if not np.any(mask):
        # All singular values would be chopped
        r = 0
    else:
        # Keep the largest len(s)-k values, so the chopped tail stays below tol^2
        k = np.argmax(mask)
        r = len(s) - k

    return r


def _grumble(
    s: np.ndarray,
    tol: int | float | np.integer | np.floating,
) -> None:
    """Input validation for frob_chop.

    Parameters
    ----------
    s : array_like
        Must be a vector of non-negative real numbers.
    tol : float
        Must be a non-negative real scalar.
    """

    # Validate tolerance
    tol_arr = np.asarray(tol)
    if (
        isinstance(tol, bool)
        or tol_arr.dtype == bool
        or not np.issubdtype(tol_arr.dtype, np.number)
        or np.issubdtype(tol_arr.dtype, np.complexfloating)
        or tol_arr.size != 1
        or tol_arr.ravel()[0] < 0
    ):
        raise ValueError('tol must be a non-negative real scalar.')

    # Validate the shape of the singular value vector, which may be the empty literal
    s_arr = np.asarray(s)
    is_vector = s_arr.ndim <= 1 or (s_arr.ndim == 2 and 1 in s_arr.shape)
    if s_arr.dtype == bool or not np.issubdtype(s_arr.dtype, np.number) or (not is_vector and s_arr.size != 0):
        raise ValueError('s must be a vector of non-negative real numbers.')

    # Validate the raw values, with the imaginary and negative bands taken
    # relative to the largest singular value rather than absolutely
    flat = s_arr.ravel(order='F')
    if flat.size:
        scale = float(np.max(np.abs(flat)))
        if (
            not np.all(np.isfinite(flat))
            or np.any(np.abs(np.imag(flat)) > 1e-10 * scale)
            or np.any(np.real(flat) < -1e-10 * scale)
        ):
            raise ValueError('s must be a vector of non-negative real numbers.')
