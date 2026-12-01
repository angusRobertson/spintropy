"""
Expands a trial step into a bracket that contains an acceptable line search
point, or accepts the step directly if the Wolfe tests are met before
sectioning becomes necessary.

Syntax:

    a, b, alpha, fx, gfx, next_act, data = bracketing(
        cost_function, alpha, direction, x_0, fx_0, gfx_0, data, spin_system)

Parameters:

    cost_function - objective function handle

    alpha         - initial trial step length

    direction     - search direction vector

    x_0           - current optimisation vector

    fx_0          - objective value at x_0

    gfx_0         - gradient at x_0

    data          - optimisation workspace structure

    spin_system   - Spinach data structure with
                    line search settings

Outputs:

    a             - lower bracket point record

    b             - upper bracket point record

    alpha         - accepted step length when found

    fx            - objective value at accepted step

    gfx           - gradient at accepted step

    next_act      - continuation tag, either
                    'sectioning' or 'none'

    data          - updated optimisation workspace

Translated from bracketing.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=bracketing.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from spintropy.kernel.optimcon.alpha_conds import alpha_conds
from spintropy.kernel.optimcon.cubic_interp import cubic_interp
from spintropy.kernel.optimcon.objeval import objeval
from spintropy.kernel.optimcon.output_levels import GrapeOutputs


def bracketing(
    cost_function: Callable[..., Any],
    alpha: int | float | np.integer | np.floating,
    direction: np.ndarray,
    x_0: np.ndarray,
    fx_0: int | float | np.integer | np.floating,
    gfx_0: np.ndarray,
    data: dict,
    spin_system: dict,
) -> tuple[
    dict,
    dict,
    int | float | np.integer | np.floating,
    int | float | np.integer | np.floating,
    np.ndarray,
    str,
    dict,
]:
    """Expand a trial step until the Wolfe tests pass or a bracket is captured.

    Parameters
    ----------
    cost_function : callable
        Objective function handle passed on to objeval().
    alpha : float
        Initial trial step length.
    direction : np.ndarray
        Search direction vector, shape (n_vars,).
    x_0 : np.ndarray
        Current optimisation vector, shape (n_vars,).
    fx_0 : float
        Objective value at x_0.
    gfx_0 : np.ndarray
        Gradient at x_0, shape (n_vars,).
    data : dict
        Optimisation workspace structure.
    spin_system : dict
        Spinach data object carrying the line search settings.

    Returns
    -------
    a : dict
        Lower bracket record with keys 'alpha', 'fx' and 'gfx'.
    b : dict
        Upper bracket record with keys 'alpha', 'fx' and 'gfx'.
    alpha : float
        Accepted step length when found, the input step otherwise.
    fx : float
        Objective value at the accepted step, fx_0 otherwise.
    gfx : np.ndarray
        Gradient at the accepted step, gfx_0 otherwise.
    next_act : str
        Continuation tag, either 'sectioning' or 'none'.
    data : dict
        Updated optimisation workspace.
    """
    # Check consistency
    _grumble(cost_function, alpha, direction, x_0, fx_0, gfx_0)

    # Apply coordinate freezing mask when requested
    freeze = spin_system['control']['freeze']
    keep = None
    if freeze is not None and np.size(freeze) > 0:
        # Flatten the mask column-major, as the waveform is flattened
        # KEEP: 67891256e67e7fbe9962e3
        keep = (~np.asarray(freeze, dtype=bool)).ravel(order='F')
        direction = direction * keep
        gfx_0 = gfx_0 * keep

    # Evaluate objective and gradient at the first trial point
    data, fx_2, gfx_2, _ = objeval(
        x_0 + alpha * direction, cost_function, data, spin_system, n_outputs=GrapeOutputs.GRADIENT
    )

    # Apply coordinate freezing mask when requested
    if keep is not None:
        gfx_2 = gfx_2 * keep

    # Initialise empty bracket records
    bracket_a: dict = {'alpha': None, 'fx': None, 'gfx': None}
    bracket_b: dict = {'alpha': None, 'fx': None, 'gfx': None}

    # Initialise bracketing history variables
    fx = fx_0
    fx_1 = fx_0
    gfx = gfx_0
    gfx_1 = gfx_0
    alpha_1: int | float | np.integer | np.floating = 0.0
    alpha_2 = alpha

    # Expand bracket until acceptance or interval capture
    while True:
        # Capture bracket when Armijo or monotonicity fails
        if (not alpha_conds(1, alpha_2, fx_0, fx_2, gfx_0, None, direction, spin_system)) or (
            not alpha_conds(0, None, fx_0, fx_2, None, None, None, spin_system)
        ):
            # Store current interval endpoints
            bracket_a = {'alpha': alpha_1, 'fx': fx_1, 'gfx': gfx_1}
            bracket_b = {'alpha': alpha_2, 'fx': fx_2, 'gfx': gfx_2}

            # Hand over to sectioning stage
            return bracket_a, bracket_b, alpha, fx, gfx, 'sectioning', data

        # Accept step immediately if curvature condition passes
        if alpha_conds(2, None, None, None, gfx_0, gfx_2, direction, spin_system):
            # No further line search steps are required
            return bracket_a, bracket_b, alpha_2, fx_2, gfx_2, 'none', data

        # Capture bracket when directional derivative changes sign
        if not alpha_conds(3, None, None, None, None, gfx_2, direction, spin_system):
            # Store current interval endpoints
            bracket_a = {'alpha': alpha_2, 'fx': fx_2, 'gfx': gfx_2}
            bracket_b = {'alpha': alpha_1, 'fx': fx_1, 'gfx': gfx_1}

            # Hand over to sectioning stage
            return bracket_a, bracket_b, alpha, fx, gfx, 'sectioning', data

        # Build interpolation window ahead of current trial point
        br_end_pt_a = 2 * alpha_2 - alpha_1
        br_end_pt_b = alpha_2 + spin_system['control']['ls_tau1'] * (alpha_2 - alpha_1)

        # Stop if the expansion has escaped to non-finite values
        if not np.all(np.isfinite([br_end_pt_a, br_end_pt_b, fx_2, gfx_2 @ direction])):
            raise ValueError('line search expansion diverged, objective appears unbounded above.')

        # Maximise the cubic model inside interpolation bounds
        alpha_new, _ = cubic_interp(
            br_end_pt_a, br_end_pt_b, alpha_1, alpha_2, fx_1, gfx_1 @ direction, fx_2, gfx_2 @ direction
        )

        # Shift history to the new trial point
        alpha_1 = alpha_2
        alpha_2 = alpha_new
        fx_1 = fx_2
        gfx_1 = gfx_2
        x_1 = x_0 + alpha_2 * direction

        # Evaluate objective and gradient at the new trial point
        data, fx_2, gfx_2, _ = objeval(x_1, cost_function, data, spin_system, n_outputs=GrapeOutputs.GRADIENT)

        # Apply coordinate freezing mask to the new gradient
        if keep is not None:
            gfx_2 = gfx_2 * keep


def _grumble(
    cost_function: Callable[..., Any],
    alpha: int | float | np.integer | np.floating,
    direction: np.ndarray,
    x_0: np.ndarray,
    fx_0: int | float | np.integer | np.floating,
    gfx_0: np.ndarray,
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
    if not is_real_scalar(alpha):
        raise ValueError('alpha must be a real scalar.')
    if not is_real_column(direction):
        raise ValueError('dir must be a real column vector.')
    if not is_real_column(x_0):
        raise ValueError('x_0 must be a real column vector.')
    if not is_real_scalar(fx_0):
        raise ValueError('fx_0 must be a real scalar.')
    if not is_real_column(gfx_0):
        raise ValueError('gfx_0 must be a real column vector.')
    if not (direction.shape == x_0.shape == gfx_0.shape):
        raise ValueError('dir, x_0, and gfx_0 must have matching dimensions.')
