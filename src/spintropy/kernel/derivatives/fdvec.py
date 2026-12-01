"""
Performs arbitrary-order finite-difference differentiation of a
user-supplied row or column vector. Uses central finite-difference
stencils in the middle and sided stencils of the same order of accuracy
on the sides.

Syntax:

    dx = fdvec(x, npoints, order)

Parameters:

    x       - column or row vector to be differentiated

    npoints - number of points in the finite difference
              stencil

    order   - order of the derivative required

Outputs:

    dx      - vector with the derivative (same shape as x)

Translated from fdvec.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fdvec.m

"""

from __future__ import annotations

import numpy as np

from spintropy import fdweights


def fdvec(
    x: np.ndarray,
    npoints: int,
    order: int,
) -> np.ndarray:
    """Performs arbitrary-order finite-difference differentiation of a vector."""

    # Check consistency
    _grumble(x, npoints, order)

    # The grumble admits whole-number floats, but ranges need integers
    npoints = int(npoints)
    order = int(order)

    # Convert to a double-precision array, real or complex, and flatten
    x = np.asarray(x)
    x = x.astype(np.result_type(x, np.float64))
    input_shape = x.shape
    x_flat = x.ravel()
    n_elem = len(x_flat)

    # Preallocate the answer
    dx = np.zeros(n_elem, dtype=x_flat.dtype)

    # Compute edges with sided schemes
    half = (npoints - 1) // 2
    for n in range(half):
        # Weights at point n+1 of the grid 1..npoints
        w = fdweights(n + 1, np.arange(1, npoints + 1), order)
        dx[n] = w[-1, :] @ x_flat[0:npoints]

        # Symmetric fill at the end
        dx[n_elem - n - 1] = ((-1) ** order) * (w[-1, ::-1] @ x_flat[(n_elem - npoints) : n_elem])

    # Fill in the middle with centered schemes
    stencil = np.arange((1 - npoints) // 2, (npoints - 1) // 2 + 1)
    w = fdweights(0, stencil, order)
    for n in range(half, n_elem - half):
        dx[n] = w[-1, :] @ x_flat[stencil + n]

    # Reshape to match original input shape
    dx = dx.reshape(input_shape)

    return dx


def _grumble(
    x: np.ndarray,
    npoints: int,
    order: int,
) -> None:
    """Input validation for fdvec."""

    x = np.asarray(x)

    if not np.issubdtype(x.dtype, np.number) or x.ndim != 1:
        raise ValueError('x argument must be a vector.')

    if npoints < 1 or order < 1 or npoints != int(npoints) or order != int(order):
        raise ValueError('stencil size and derivative order must be positive integers.')

    if len(x) < 3:
        raise ValueError('x must have more than three elements.')

    if npoints % 2 != 1:
        raise ValueError('the number of stencil points must be odd.')

    if order >= npoints:
        raise ValueError('derivative order must be smaller than the stencil size.')


# So whereas back then I wrote about the tyranny of the majority, today
# I'd combine that with the tyranny of the minorities.


# [...] I say to
# both bunches, whether you're a majority or minority, bug off! To hell
# with anybody who wants to tell me what to write.
#
# Ray Bradbury
