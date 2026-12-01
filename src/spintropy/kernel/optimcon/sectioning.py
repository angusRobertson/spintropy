"""
Refines a previously found step bracket by repeated cubic interpolation until
a step satisfying Wolfe tests is found or the bracket collapses below
numerical accuracy.

Syntax:

    alpha, fx_1, gfx_1, exitflag, data = sectioning(
        cost_function, a, b, x_0, fx_0, gfx_0, direction, data, spin_system)

Parameters:

    cost_function - objective function handle

    a             - lower bracket record with
                    keys alpha, fx and gfx

    b             - upper bracket record with
                    keys alpha, fx and gfx

    x_0           - current optimisation vector

    fx_0          - objective value at x_0

    gfx_0         - gradient at x_0

    direction     - search direction vector

    data          - optimisation workspace structure

    spin_system   - Spinach data structure with
                    sectioning settings

Outputs:

    alpha         - accepted step length

    fx_1          - objective value at alpha

    gfx_1         - gradient at alpha

    exitflag      - 0 on success, -2 on failure

    data          - updated optimisation workspace

Translated from sectioning.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sectioning.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from spintropy.kernel.optimcon.alpha_conds import alpha_conds
from spintropy.kernel.optimcon.cubic_interp import cubic_interp
from spintropy.kernel.optimcon.objeval import objeval
from spintropy.kernel.optimcon.output_levels import GrapeOutputs


def sectioning(
    cost_function: Callable[..., Any],
    a: dict,
    b: dict,
    x_0: np.ndarray,
    fx_0: int | float | np.integer | np.floating,
    gfx_0: np.ndarray,
    direction: np.ndarray,
    data: dict,
    spin_system: dict,
) -> tuple[
    int | float | np.integer | np.floating,
    int | float | np.integer | np.floating,
    np.ndarray,
    int,
    dict,
]:
    """Refine a step bracket until the Wolfe tests pass or it collapses.

    Parameters
    ----------
    cost_function : callable
        Objective function handle passed on to objeval().
    a : dict
        Lower bracket record with keys 'alpha', 'fx' and 'gfx'.
    b : dict
        Upper bracket record with keys 'alpha', 'fx' and 'gfx'.
    x_0 : np.ndarray
        Current optimisation vector, shape (n_vars,).
    fx_0 : float
        Objective value at x_0.
    gfx_0 : np.ndarray
        Gradient at x_0, shape (n_vars,).
    direction : np.ndarray
        Search direction vector, shape (n_vars,).
    data : dict
        Optimisation workspace structure.
    spin_system : dict
        Spinach data object carrying the sectioning settings.

    Returns
    -------
    alpha : float
        Accepted step length.
    fx_1 : float
        Objective value at alpha.
    gfx_1 : np.ndarray
        Gradient at alpha.
    exitflag : int
        0 on success, -2 on failure.
    data : dict
        Updated optimisation workspace.
    """
    # Check consistency
    _grumble(cost_function, a, b, x_0, fx_0, gfx_0, direction)

    # Copy the bracket records, so that the caller's survive the rewrites below
    # KEEP: dd3c80927fae46f55bd396
    bracket_a = dict(a)
    bracket_b = dict(b)

    # Apply coordinate freezing mask when requested
    freeze = spin_system['control']['freeze']
    keep = None
    if freeze is not None and np.size(freeze) > 0:
        # Flatten the mask column-major, as the waveform is flattened
        # KEEP: ebfdb64d5e139c7c245c20
        keep = (~np.asarray(freeze, dtype=bool)).ravel(order='F')
        direction = direction * keep
        gfx_0 = gfx_0 * keep

    # Iterate until Wolfe conditions pass or bracket collapses
    while True:
        # Build reduced interpolation bounds inside the bracket
        end_a = bracket_a['alpha'] + spin_system['control']['ls_tau2'] * (bracket_b['alpha'] - bracket_a['alpha'])
        end_b = bracket_b['alpha'] - spin_system['control']['ls_tau3'] * (bracket_b['alpha'] - bracket_a['alpha'])

        # Maximise cubic model inside reduced interpolation bounds
        alpha, _ = cubic_interp(
            end_a,
            end_b,
            bracket_a['alpha'],
            bracket_b['alpha'],
            bracket_a['fx'],
            bracket_a['gfx'] @ direction,
            bracket_b['fx'],
            bracket_b['gfx'] @ direction,
        )

        # Stop when interpolation displacement is numerically unresolved
        if abs((alpha - bracket_a['alpha']) * (bracket_a['gfx'] @ direction)) < np.spacing(
            max(1.0, abs(bracket_a['fx']))
        ):
            return bracket_a['alpha'], bracket_a['fx'], bracket_a['gfx'], -2, data

        # Evaluate objective and gradient at current trial step
        data, fx_1, gfx_1, _ = objeval(
            x_0 + alpha * direction, cost_function, data, spin_system, n_outputs=GrapeOutputs.GRADIENT
        )

        # Apply coordinate freezing mask to the new gradient
        if keep is not None:
            gfx_1 = gfx_1 * keep

        # Store current lower bracket endpoint before updates
        tmp = dict(bracket_a)

        # Update bracket based on Armijo and monotonicity tests
        if (not alpha_conds(1, alpha, fx_0, fx_1, gfx_0, gfx_1, direction, spin_system)) or (
            not alpha_conds(0, alpha, bracket_a['fx'], fx_1, bracket_a['gfx'], gfx_1, direction, spin_system)
        ):
            # Move upper bracket endpoint to current trial step
            bracket_b = {'alpha': alpha, 'fx': fx_1, 'gfx': gfx_1}

        else:
            # Accept trial step if curvature condition is satisfied
            if alpha_conds(2, alpha, fx_0, fx_1, gfx_0, gfx_1, direction, spin_system):
                return alpha, fx_1, gfx_1, 0, data

            # Move lower bracket endpoint to current trial step
            bracket_a = {'alpha': alpha, 'fx': fx_1, 'gfx': gfx_1}

            # Swap upper endpoint when derivative sign condition fails
            if (bracket_a['alpha'] - bracket_b['alpha']) * (gfx_1 @ direction) >= 0:
                bracket_b = tmp

        # Terminate when bracket width is numerically unresolved
        if abs((bracket_b['alpha'] - bracket_a['alpha']) * (bracket_a['gfx'] @ direction)) < np.spacing(
            max(1.0, abs(bracket_a['fx']))
        ):
            return bracket_a['alpha'], bracket_a['fx'], bracket_a['gfx'], -2, data


def _grumble(
    cost_function: Callable[..., Any],
    a: dict,
    b: dict,
    x_0: np.ndarray,
    fx_0: int | float | np.integer | np.floating,
    gfx_0: np.ndarray,
    direction: np.ndarray,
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

    if not callable(cost_function):
        raise ValueError('cost_function must be a callable.')
    if not isinstance(a, dict):
        raise ValueError('A must be a structure.')
    if not isinstance(b, dict):
        raise ValueError('B must be a structure.')
    if not all(field in a for field in ('alpha', 'fx', 'gfx')):
        raise ValueError('A must contain alpha, fx, and gfx fields.')
    if not all(field in b for field in ('alpha', 'fx', 'gfx')):
        raise ValueError('B must contain alpha, fx, and gfx fields.')
    if not is_real_scalar(a['alpha']):
        raise ValueError('A.alpha must be a real scalar.')
    if not is_real_scalar(b['alpha']):
        raise ValueError('B.alpha must be a real scalar.')
    if not is_real_scalar(a['fx']):
        raise ValueError('A.fx must be a real scalar.')
    if not is_real_scalar(b['fx']):
        raise ValueError('B.fx must be a real scalar.')
    if not is_real_column(a['gfx']):
        raise ValueError('A.gfx must be a real column vector.')
    if not is_real_column(b['gfx']):
        raise ValueError('B.gfx must be a real column vector.')
    if not is_real_column(x_0):
        raise ValueError('x_0 must be a real column vector.')
    if not is_real_scalar(fx_0):
        raise ValueError('fx_0 must be a real scalar.')
    if not is_real_column(gfx_0):
        raise ValueError('gfx_0 must be a real column vector.')
    if not is_real_column(direction):
        raise ValueError('dir must be a real column vector.')
    if not (direction.shape == x_0.shape == gfx_0.shape == a['gfx'].shape == b['gfx'].shape):
        raise ValueError('all vectors must have matching dimensions.')
