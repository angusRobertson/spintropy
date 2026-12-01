"""
Applies one of the line search acceptance tests used by the bracketing and
sectioning routines in constrained optimisation and returns true when the
chosen condition is satisfied.

Syntax:

    test = alpha_conds(test_type, alpha, fx_0, fx_1, gfx_0, gfx_1,
                       direction, spin_system)

Parameters:

    test_type    - condition selector:

                   0 for monotonic increase test
                   1 for Armijo sufficient increase test
                   2 for strong Wolfe curvature test
                   3 for ascent direction test

    alpha        - trial step length

    fx_0         - objective value at the initial point

    fx_1         - objective value at the trial point

    gfx_0        - gradient at the initial point

    gfx_1        - gradient at the trial point

    direction    - search direction vector

    spin_system  - Spinach data structure with line
                   search settings in control

Outputs:

    test         - True if the selected condition is satisfied

Translated from alpha_conds.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=alpha_conds.m

"""

from __future__ import annotations

import numpy as np


def alpha_conds(
    test_type: int | float | np.integer | np.floating,
    alpha: int | float | np.integer | np.floating | None,
    fx_0: int | float | np.integer | np.floating | None,
    fx_1: int | float | np.integer | np.floating | None,
    gfx_0: np.ndarray | None,
    gfx_1: np.ndarray | None,
    direction: np.ndarray | None,
    spin_system: dict,
) -> bool:
    """Apply one line search acceptance test.

    Parameters
    ----------
    test_type : int
        Condition selector: 0 monotonic, 1 Armijo, 2 strong Wolfe, 3 ascent.
    alpha : float or None
        Trial step length, used by test type 1 only.
    fx_0 : float or None
        Objective value at the initial point, used by test types 0 and 1.
    fx_1 : float or None
        Objective value at the trial point, used by test types 0 and 1.
    gfx_0 : np.ndarray or None
        Gradient at the initial point, used by test types 1 and 2.
    gfx_1 : np.ndarray or None
        Gradient at the trial point, used by test types 2 and 3.
    direction : np.ndarray or None
        Search direction vector, used by test types 1, 2 and 3.
    spin_system : dict
        Spinach data object carrying the line search settings.

    Returns
    -------
    bool
        True if the selected condition is satisfied.
    """
    # Check consistency
    _grumble(test_type, alpha, fx_0, fx_1, gfx_0, gfx_1, direction)

    # Monotonic increase
    if test_type == 0:
        return bool(fx_1 > fx_0)

    # Armijo sufficient increase condition
    if test_type == 1:
        return bool(fx_1 >= fx_0 + spin_system['control']['ls_c1'] * alpha * (gfx_0 @ direction))

    # Strong Wolfe curvature condition
    if test_type == 2:
        return bool(abs(gfx_1 @ direction) <= spin_system['control']['ls_c2'] * abs(gfx_0 @ direction))

    # Positive derivative in ascent direction
    if test_type == 3:
        return bool((gfx_1 @ direction) > 0)

    # Unreachable while the grumble above is in force
    raise ValueError('test_type must be 0, 1, 2, or 3.')


def _grumble(
    test_type: int | float | np.integer | np.floating,
    alpha: int | float | np.integer | np.floating | None,
    fx_0: int | float | np.integer | np.floating | None,
    fx_1: int | float | np.integer | np.floating | None,
    gfx_0: np.ndarray | None,
    gfx_1: np.ndarray | None,
    direction: np.ndarray | None,
) -> None:
    """Consistency enforcement."""

    # A real scalar, a one-element array included
    def is_real_scalar(value: object) -> bool:
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, float, np.integer, np.floating)):
            return True
        if isinstance(value, np.ndarray):
            return bool(value.size == 1 and np.isrealobj(value))
        return False

    # A real column vector, which is a non-empty one-dimensional array
    def is_real_column(value: object) -> bool:
        if not isinstance(value, np.ndarray):
            return False
        return bool(value.ndim == 1 and value.size > 0 and np.isrealobj(value))

    # Test selector must be one of the four documented values
    # KEEP: fb45bf04cc8364020f9faf
    if isinstance(test_type, bool) or not is_real_scalar(test_type) or test_type not in (0, 1, 2, 3):
        raise ValueError('test_type must be 0, 1, 2, or 3.')

    # Objective values are read by the monotonic and Armijo tests
    if test_type in (0, 1):
        if not is_real_scalar(fx_0):
            raise ValueError('fx_0 must be a real scalar for test types 0 and 1.')
        if not is_real_scalar(fx_1):
            raise ValueError('fx_1 must be a real scalar for test types 0 and 1.')

    # The step length is read by the Armijo test alone
    if test_type == 1:
        if not is_real_scalar(alpha):
            raise ValueError('alpha must be a real scalar for test type 1.')

    # The initial gradient is read by the Armijo and curvature tests
    if test_type in (1, 2):
        if not is_real_column(gfx_0):
            raise ValueError('gfx_0 must be a real column vector for test types 1 and 2.')

    # The trial gradient is read by the curvature and ascent tests
    if test_type in (2, 3):
        if not is_real_column(gfx_1):
            raise ValueError('gfx_1 must be a real column vector for test types 2 and 3.')

    # The search direction is read by every gradient test
    if test_type in (1, 2, 3):
        if not is_real_column(direction):
            raise ValueError('dir must be a real column vector for test types 1, 2, and 3.')

    # Gradients must be conformable with the search direction
    if (test_type in (1, 2) and gfx_0.shape != direction.shape) or (
        test_type in (2, 3) and gfx_1.shape != direction.shape
    ):
        raise ValueError('dir and gradient vectors must have matching dimensions.')
