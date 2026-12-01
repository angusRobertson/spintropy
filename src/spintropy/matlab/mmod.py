"""
Remainder after division with MATLAB's round-off compensation. Syntax:

    r = mmod(x, y)

Parameters:

    x - dividend, a finite real scalar or array

    y - divisor, a positive finite real scalar

Outputs:

    r - remainder of the floored division, with the shape of x, in
        [0, y] for the divisors this function accepts

MATLAB's mod is not numpy's. MATLAB's mod documentation says that mod
"attempts to compensate for floating-point round-off effects to produce
exact integer results when possible". np.mod does not. Measured in
MATLAB R2025b, mod(2*pi*(1-eps/2), 2*pi) is 0, where np.mod gives
6.283185307179585, one whole turn away. This function is np.mod
followed by a compensation that zeroes the remainder wherever y is not
an integer and

    |q - floor(q + 0.5)| <= eps*q,    q = |x/y|

For the doubles it accepts, it reproduced every remainder measured in
R2025b to the bit.

The arithmetic is single precision only when both operands are single, and
the result is single when either of them is. An integer array is computed
in double precision, as a numeric literal of the same value would be.

MATLAB also defines mod for a zero, negative, infinite or NaN divisor and
for a non-finite dividend. Nothing in this package needs those cases,
and this function refuses such inputs.

This function has no MATLAB counterpart of its own - it is the one obvious
way to reproduce MATLAB's mod.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://www.mathworks.com/help/matlab/ref/double.mod.html

"""

from __future__ import annotations

import numpy as np


def mmod(
    x: int | float | np.integer | np.floating | np.ndarray, y: int | float | np.integer | np.floating
) -> np.floating | np.ndarray:
    """Returns the remainder of x divided by y, MATLAB style.

    Identical to ``np.mod(x, y)`` except where y is not an integer and x/y is
    within round-off of an integer, where it returns exactly zero.

    Parameters
    ----------
    x : float or ndarray
        Dividend, finite and real.
    y : float
        Divisor, a positive finite real scalar.

    Returns
    -------
    float or ndarray
        The remainder, a scalar for a scalar x and an array of the shape of
        x otherwise.
    """

    # Check consistency
    _grumble(x, y)

    # Single precision arithmetic only when both operands are single
    x = np.asarray(x)
    y_class = np.asarray(y).dtype
    work_class = np.float32 if (x.dtype == np.float32 and y_class == np.float32) else np.float64
    dividend = x.astype(work_class)
    divisor = np.asarray(y).astype(work_class)

    # Floored remainder
    remainder = np.mod(dividend, divisor)

    # Zero the remainder where x/y is within round-off of an integer
    if divisor > np.floor(divisor):
        # A quotient too large to hold compares false below, so its remainder is zeroed too
        with np.errstate(over='ignore', invalid='ignore'):
            quotient = np.abs(dividend / divisor)
            far_from_integer = np.abs(quotient - np.floor(quotient + 0.5)) > np.finfo(work_class).eps * quotient
            remainder = np.where(far_from_integer, remainder, 0.0)

    # Single precision result when either operand is single
    if x.dtype == np.float32 or y_class == np.float32:
        remainder = remainder.astype(np.float32)

    # A scalar goes back as a scalar, and an array as itself
    return remainder[()]


def _grumble(x: int | float | np.integer | np.floating | np.ndarray, y: int | float | np.integer | np.floating) -> None:
    """Input validation for mmod.

    Parameters
    ----------
    x : float or ndarray
        Dividend, must be a finite real scalar or array.
    y : float
        Divisor, must be a positive finite real scalar.
    """

    # The dividend must be a real number or a real numeric array
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('x must be a real number or a real numeric array.')
    if not np.issubdtype(np.asarray(x).dtype, np.number) or np.iscomplexobj(x):
        raise ValueError('x must be a real number or a real numeric array.')

    # The dividend must be finite, since MATLAB's answers for NaN and Inf are not reproduced
    if not np.all(np.isfinite(x)):
        raise ValueError('x must not contain NaN or Inf elements.')

    # The divisor must be a positive finite real scalar
    if isinstance(y, (bool, np.bool_)) or not isinstance(y, (int, float, np.integer, np.floating)):
        raise ValueError('y must be a real scalar.')
    if not (np.isfinite(y) and y > 0):
        raise ValueError('y must be positive and finite.')
