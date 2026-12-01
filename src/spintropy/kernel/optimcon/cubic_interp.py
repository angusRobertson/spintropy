"""
Finds the extremum of a cubic interpolant built from function values and
directional derivatives at two points and returns the best point inside the
interpolation interval.

Syntax:

    alpha, fx = cubic_interp(end_a, end_b, alpha_a, alpha_b,
                             f_a, dir_der_a, f_b, dir_der_b)

Parameters:

    end_a      - first interpolation boundary in alpha space

    end_b      - second interpolation boundary in alpha space

    alpha_a    - first interpolation anchor point

    alpha_b    - second interpolation anchor point

    f_a        - function value at alpha_a

    dir_der_a  - directional derivative at alpha_a

    f_b        - function value at alpha_b

    dir_der_b  - directional derivative at alpha_b

Outputs:

    alpha      - selected maximiser of the cubic model

    fx         - cubic model value at alpha

Translated from cubic_interp.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cubic_interp.m

"""

from __future__ import annotations

import numpy as np


def cubic_interp(
    end_a: int | float | np.integer | np.floating,
    end_b: int | float | np.integer | np.floating,
    alpha_a: int | float | np.integer | np.floating,
    alpha_b: int | float | np.integer | np.floating,
    f_a: int | float | np.integer | np.floating,
    dir_der_a: int | float | np.integer | np.floating,
    f_b: int | float | np.integer | np.floating,
    dir_der_b: int | float | np.integer | np.floating,
) -> tuple[float, float]:
    """Maximise a Hermite cubic model inside the interpolation bounds.

    Parameters
    ----------
    end_a, end_b : float
        Interpolation boundaries in alpha space.
    alpha_a, alpha_b : float
        Interpolation anchor points; must differ.
    f_a, f_b : float
        Function values at the anchor points.
    dir_der_a, dir_der_b : float
        Directional derivatives at the anchor points.

    Returns
    -------
    alpha : float
        Selected maximiser of the cubic model.
    fx : float
        Cubic model value at alpha.
    """
    # Check consistency
    _grumble(end_a, end_b, alpha_a, alpha_b, f_a, dir_der_a, f_b, dir_der_b)

    # Take every argument as a plain float, since np.polyval's coefficient list
    # cannot hold a one-element array
    # DIV: 9ade2cac6cd9d73f8146ce
    end_a, end_b, alpha_a, alpha_b, f_a, dir_der_a, f_b, dir_der_b = (
        float(np.asarray(value).item()) for value in (end_a, end_b, alpha_a, alpha_b, f_a, dir_der_a, f_b, dir_der_b)
    )

    # Build the cubic coefficients in normalised coordinates
    c1 = -2 * (f_b - f_a) + (dir_der_a + dir_der_b) * (alpha_b - alpha_a)
    c2 = 3 * (f_b - f_a) - (2 * dir_der_a + dir_der_b) * (alpha_b - alpha_a)
    c3 = (alpha_b - alpha_a) * dir_der_a
    c4 = f_a

    # Transform interpolation bounds to normalised coordinates
    bounds = (np.array([end_a, end_b], dtype=float) - alpha_a) / (alpha_b - alpha_a)

    # Compute derivative roots
    # KEEP: d7b2d159fb145ee38a5773
    s_points = np.roots([3 * c1, 2 * c2, c3])

    # Remove complex roots
    s_points = s_points[np.isreal(s_points)].real

    # Interpolation bounds, skipping NaN
    # DIV: 4cc8e78505705b37851d6b
    lower_bound = float(np.nanmin(bounds))
    upper_bound = float(np.nanmax(bounds))

    # Remove roots outside interpolation bounds
    s_points = s_points[~(s_points < lower_bound)]
    s_points = s_points[~(s_points > upper_bound)]

    # Include interpolation boundaries in candidate set
    s_points = np.concatenate(([lower_bound], s_points, [upper_bound]))

    # Evaluate the cubic model on the candidate set
    f_vals = np.polyval([c1, c2, c3, c4], s_points)

    # Select the candidate with maximal cubic value, skipping NaN
    # DIV: e0071bdb8a6246ec1e241c
    k = 0 if bool(np.all(np.isnan(f_vals))) else int(np.nanargmax(f_vals))
    fx = float(f_vals[k])

    # Transform selected point back to alpha coordinates
    alpha = float(alpha_a + s_points[k] * (alpha_b - alpha_a))

    return alpha, fx


def _grumble(
    end_a: int | float | np.integer | np.floating,
    end_b: int | float | np.integer | np.floating,
    alpha_a: int | float | np.integer | np.floating,
    alpha_b: int | float | np.integer | np.floating,
    f_a: int | float | np.integer | np.floating,
    dir_der_a: int | float | np.integer | np.floating,
    f_b: int | float | np.integer | np.floating,
    dir_der_b: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement."""

    # A finite real scalar, a one-element array included
    def is_finite_real_scalar(value: object) -> bool:
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, np.integer)):
            return True
        if isinstance(value, (float, np.floating)):
            return bool(np.isfinite(value))
        if isinstance(value, np.ndarray):
            return bool(value.size == 1 and np.isrealobj(value) and np.isfinite(value).all())
        return False

    # Every argument is a finite real scalar, and the anchors must be distinct
    if not is_finite_real_scalar(end_a):
        raise ValueError('end_A must be a finite real scalar.')
    if not is_finite_real_scalar(end_b):
        raise ValueError('end_B must be a finite real scalar.')
    if not is_finite_real_scalar(alpha_a):
        raise ValueError('alpha_A must be a finite real scalar.')
    if not is_finite_real_scalar(alpha_b):
        raise ValueError('alpha_B must be a finite real scalar.')
    if alpha_a == alpha_b:
        raise ValueError('alpha_A and alpha_B must be different.')
    if not is_finite_real_scalar(f_a):
        raise ValueError('f_A must be a finite real scalar.')
    if not is_finite_real_scalar(dir_der_a):
        raise ValueError('dir_deriv_A must be a finite real scalar.')
    if not is_finite_real_scalar(f_b):
        raise ValueError('f_B must be a finite real scalar.')
    if not is_finite_real_scalar(dir_der_b):
        raise ValueError('dir_deriv_B must be a finite real scalar.')
