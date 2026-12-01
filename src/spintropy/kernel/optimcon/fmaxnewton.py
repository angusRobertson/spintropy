"""
Finds a local maximum of a function of several variables using Newton
and quasi-Newton algorithms.

Syntax:

         x, data = fmaxnewton(spin_system, cost_function, guess)

Parameters:

    spin_system   - Spinach data object that has been
                    through optimcon function

    cost_function - a callable that takes the input
                    the size of guess

    guess         - the initial point of the optimisation

Outputs:

    x               - the final point of the optimisation

    data.count.iter - iteration counter

    data.count.fx   - function evaluation counter

    data.count.gfx  - gradient evaluation counter

    data.count.hfx  - Hessian evaluation counter

    data.count.rfo  - RFO iteration counter

    data.x_shape    - output of guess.shape, with a 1-D guess
                      counted as a row

Note: all methods reject an initial assembled gradient whose unfrozen
      part has norm below 1e-6. Zero-iteration calls only evaluate
      the objective.

Translated from fmaxnewton.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fmaxnewton.m

"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import numpy as np

from spintropy.kernel.optimcon.output_levels import GrapeOutputs


def fmaxnewton(
    spin_system: dict,
    cost_function: Callable[..., Any],
    guess: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Newton/quasi-Newton maximiser for optimal control.

    Parameters
    ----------
    spin_system : dict
        Spinach data object with control parameters.
    cost_function : callable
        Objective function handle.
    guess : np.ndarray
        Initial point of the optimisation.

    Returns
    -------
    x : np.ndarray
        Final point of the optimisation (reshaped to guess shape).
    data : dict
        Diagnostic data structure.
    """
    # Remember the shape of the guess supplied by user
    guess_shape = np.shape(guess)

    # Ensure guess is at least two-dimensional
    guess = np.atleast_2d(guess)

    # Check consistency
    _grumble(spin_system, cost_function, guess)

    # Lazy imports
    from spintropy import bfgs, bracketing, hessreg, lbfgs, objeval, report, sectioning

    # Initialise counters
    data = {'count': {'iter': 0, 'fx': 0, 'gfx': 0, 'hfx': 0, 'rfo': 0}}

    # Look for checkpoint file
    checkpoint = spin_system['control'].get('checkpoint')
    scratch = spin_system.get('sys', {}).get('scratch', '')
    if checkpoint and scratch:
        ckpt_path = os.path.join(scratch, checkpoint)
        if os.path.isfile(ckpt_path):
            report(spin_system, 'WARNING: optimisation restarted from the checkpoint file')
            with np.load(ckpt_path) as ckpt_data:
                x = ckpt_data['x']
            if x.size != guess.size:
                raise ValueError('waveform size mismatch between guess and checkpoint.')
            data['x_shape'] = guess.shape
        else:
            data['x_shape'] = guess.shape
            x = guess.ravel(order='F').copy()
    else:
        # Stretch the guess supplied by user, column-major so that controls vary fastest
        data['x_shape'] = guess.shape
        x = guess.ravel(order='F').copy()

    # Prepare the freeze mask
    freeze = spin_system['control'].get('freeze')
    if freeze is not None and len(freeze) > 0:
        # Validate freeze mask
        freeze = np.asarray(freeze)
        if freeze.shape != tuple(data['x_shape']):
            raise ValueError(f'freeze mask must have dimensions {data["x_shape"]}')

        # Stretch freeze mask to match x
        frozen = freeze.ravel(order='F').astype(bool)

    else:
        # Do not freeze anything
        frozen = np.zeros(x.shape, dtype=bool)

    # Print the header
    _header(spin_system, report)

    # Get the video writer going (use VLC to play)
    # GAP: aac9d19e51837aa7551da5

    # Zero iterations display graphics and return fidelity and procedural data
    fx: Any = None
    if spin_system['control']['max_iter'] == 0:
        data, fx, _, _ = objeval(x, cost_function, data, spin_system, n_outputs=GrapeOutputs.FIDELITY)

    # Exit flag stays unset until an iteration assigns one
    exitflag: int | None = None

    # Start the iteration loop
    for n in range(1, spin_system['control']['max_iter'] + 1):
        # Default exit flag
        exitflag = 0

        # Update iteration counter
        data['count']['iter'] += 1

        # Evaluate derivatives not retained from the previous line search
        method = spin_system['control']['method']
        if method in ('newton', 'goodwin'):
            data, fx, g, H = objeval(x, cost_function, data, spin_system, n_outputs=GrapeOutputs.HESSIAN)
        elif n == 1:
            data, fx, g, _ = objeval(x, cost_function, data, spin_system, n_outputs=GrapeOutputs.GRADIENT)

        # Reject a negligible initial gradient on unfrozen coordinates
        if n == 1 and np.linalg.norm(g[~frozen], 2) < 1e-6:
            raise ValueError('gradient too small at iter 1, find a better guess.')

        # Get the search direction
        if method in ('lbfgs', 'rbfgs'):
            if n == 1:
                # Start history arrays
                old_x = x[~frozen].copy()
                dx_hist = np.empty((int(np.sum(~frozen)), 0))
                old_g = g[~frozen].copy()
                dg_hist = np.empty((int(np.sum(~frozen)), 0))

                # Take a conservative step at first iteration
                direction = g * (~frozen).astype(float)
                direction = 0.01 * direction / np.max(np.abs(direction))

            else:
                # Update the history of dx and dg
                dx_new = (x[~frozen] - old_x).reshape(-1, 1)
                dg_new = (g[~frozen] - old_g).reshape(-1, 1)
                old_x = x[~frozen].copy()
                old_g = g[~frozen].copy()

                dx_hist = np.column_stack([dx_new, dx_hist]) if dx_hist.size > 0 else dx_new
                dg_hist = np.column_stack([dg_new, dg_hist]) if dg_hist.size > 0 else dg_new

                # Truncate the history
                n_grads = spin_system['control']['n_grads']
                if dx_hist.shape[1] > n_grads:
                    dx_hist = dx_hist[:, :n_grads]
                if dg_hist.shape[1] > n_grads:
                    dg_hist = dg_hist[:, :n_grads]

                # Get ascent direction
                if method == 'lbfgs':
                    # LBFGS with no possibility of regularisation
                    unfrozen_direction = lbfgs(dx_hist, dg_hist, g[~frozen])

                else:
                    # Full BFGS pseudo-Hessian
                    H = bfgs(dx_hist, dg_hist, g[~frozen])

                    # Regularise the pseudo-Hessian
                    H, data = hessreg(spin_system, H, g[~frozen], data)

                    # Get the search direction
                    unfrozen_direction = np.linalg.solve(H, g[~frozen])

                # Preallocate in a type that holds the unfrozen direction, real or complex
                # KEEP: a7f2cc4f795d3823551ab7
                direction = np.zeros_like(frozen, dtype=np.result_type(float, unfrozen_direction))
                direction[~frozen] = unfrozen_direction

        elif method in ('newton', 'goodwin'):
            # Tidy up the inputs
            H = np.real(H + H.T) / 2
            g = np.real(g)

            # Apply freeze mask
            H = H[np.ix_(~frozen, ~frozen)]

            # Regularise the Hessian
            H, data = hessreg(spin_system, -H, g[~frozen], data)

            # Get the search direction
            direction = np.zeros_like(frozen, dtype=float)
            direction[~frozen] = np.linalg.solve(H, g[~frozen])

        else:
            raise ValueError(f'unknown optimisation method: {method}')

        # Refuse a non-finite search direction
        if np.any(~np.isfinite(direction)):
            raise ValueError('search direction contains Inf or NaN, check gradients and Hessians.')

        # Fall back to projected steepest ascent for non-ascent directions
        if np.vdot(g[~frozen], direction[~frozen]).real <= 0:
            direction = g * (~frozen).astype(float)

        # Store the reference point
        g_ref = g[~frozen]
        dir_ref = direction[~frozen]

        # If line search would be worthwhile, get a bracket [A B] of acceptable points
        A, B, alpha, fx_new, g_new, next_act, data = bracketing(
            cost_function, 1, direction, x, fx, g * (~frozen).astype(float), data, spin_system
        )

        # Run sectioning if necessary
        if next_act == 'sectioning':
            # Find an acceptable point within the [A B] bracket
            alpha, fx, g, exitflag, data = sectioning(
                cost_function, A, B, x, fx, g * (~frozen).astype(float), direction, data, spin_system
            )

        else:
            # History update
            fx = fx_new
            g = g_new

        # Report reference point diagnostics to user
        _itrep(spin_system, fx, g_ref, dir_ref, alpha, data, report)

        # If all good
        if exitflag != -2:
            # Update x
            x = x + alpha * direction

            # Save checkpoint through a handle, so that the file gets exactly the name the load looks for
            if checkpoint and scratch:
                with open(os.path.join(scratch, checkpoint), 'wb') as ckpt_file:
                    np.savez(ckpt_file, x=x)

        # If all good
        if exitflag == 0:
            # Check termination conditions
            if np.linalg.norm(alpha * direction, 1) < spin_system['control']['tol_x']:
                # Step size
                exitflag = 2

            elif np.linalg.norm(g[~frozen], 2) < spin_system['control']['tol_g']:
                # Grad norm
                exitflag = 1

        # Grab the frame
        # GAP: aac9d19e51837aa7551da5

        # Exit if necessary
        if exitflag:
            break

    # When no iterations were taken
    if exitflag is None:
        exitflag = 0

    # Fold back the waveform into the shape of the guess (F-order to match the F-order ravel used above)
    # KEEP: b8864406f1de9acf368673
    x = x.reshape(guess_shape, order='F')

    # Print the footer
    _footer(spin_system, exitflag, data, report)

    return x, data


def _header(spin_system: dict, report: Callable[..., Any]) -> None:
    """Header printing function."""
    report(spin_system, '=' * 94)
    report(
        spin_system,
        'Iter  #f   #g   #H   #R    fidelity      penalties     total        alpha     |grad|     SDGA ',
    )
    report(spin_system, '-' * 94)


def _footer(spin_system: dict, exitflag: int | None, data: dict, report: Callable[..., Any]) -> None:
    """Footer printing function."""
    report(spin_system, '-' * 94)

    # Name the algorithm
    method = spin_system['control']['method']
    if method == 'lbfgs':
        algorithm = 'Low-memory unregularised BFGS method'
    elif method == 'rbfgs':
        algorithm = 'Regularised BFGS method'
    elif method == 'newton':
        algorithm = 'Regularised Newton-Raphson method'
    elif method == 'goodwin':
        algorithm = 'Regularised Newton-Raphson method with Goodwin acceleration'
    else:
        algorithm = method

    # Explain the exit condition
    if exitflag == 1:
        message = 'norm(gradient,2) < tol_gfx'
    elif exitflag == 2:
        message = 'norm(step,1) < tol_x'
    elif exitflag == 0:
        message = 'number of iterations exceeded'
    elif exitflag == -2:
        message = 'line search found no maximum'
    else:
        message = 'unknown exit condition'

    # Print the summary
    report(spin_system, f'    Algorithm Used     : {algorithm}')
    report(spin_system, f'    Exit message       : {message}')
    report(spin_system, f'    Iterations         : {data["count"]["iter"]}')
    report(spin_system, f'    Function Count     : {data["count"]["fx"]}')
    report(spin_system, f'    Gradient Count     : {data["count"]["gfx"]}')
    report(spin_system, f'    Hessian Count      : {data["count"]["hfx"]}')
    report(spin_system, '=' * 94)


def _itrep(
    spin_system: dict,
    fx: int | float | np.integer | np.floating,
    g: np.ndarray,
    direction: np.ndarray,
    alpha: int | float | np.integer | np.floating,
    data: dict,
    report: Callable[..., Any],
) -> None:
    """Iteration report function."""
    # Performance figures
    fid = data['fx_sep_pen'][0]
    pens = np.sum(data['fx_sep_pen'][1:])

    # Angle between search direction and gradient in degrees, through the complex arccos
    cosine = np.vdot(g, direction) / (np.linalg.norm(g, 2) * np.linalg.norm(direction, 2))
    dga = abs(np.arccos(complex(cosine)) * 180 / np.pi)

    # Print iteration data, each field trimmed and padded to its column width
    report(
        spin_system,
        _padded(data['count']['iter'], '%4.0f', 6)
        + _padded(data['count']['fx'], '%4.0f', 5)
        + _padded(data['count']['gfx'], '%4.0f', 5)
        + _padded(data['count']['hfx'], '%4.0f', 5)
        + _padded(data['count']['rfo'], '%4.0f', 5)
        + _padded(fid, '%+9.6f', 11)
        + '   '
        + _padded(pens, '%+9.6f', 11)
        + '   '
        + _padded(fx, '%+9.6f', 11)
        + '   '
        + _padded(alpha, '%4.0e', 9)
        + _padded(np.linalg.norm(g, 2), '%0.2e', 12)
        + _padded(dga, '%9.1f', 10),
    )


def _padded(value: int | float | np.integer | np.floating, number_format: str, width: int) -> str:
    """The value formatted by number_format, trimmed, then padded on the right to width."""

    # Check consistency
    if not isinstance(number_format, str):
        raise ValueError('number_format must be a character string.')
    if not isinstance(width, int) or width < 0:
        raise ValueError('width must be a non-negative integer.')

    # Format, trim and pad
    return (number_format % value).strip().ljust(width)


def _grumble(spin_system: dict, cost_function: Callable[..., Any], guess: np.ndarray) -> None:
    """Consistency enforcement."""
    if not callable(cost_function):
        raise ValueError('cost_function must be a callable.')
    if 'control' not in spin_system:
        raise ValueError('control field is missing from spin_system structure, run optimcon() first.')
    if not np.isrealobj(guess):
        raise ValueError('guess must be an array of real numbers.')

    integrator = spin_system['control']['integrator']
    basis = spin_system['control'].get('basis')

    if integrator == 'rectangle':
        if basis is None or (hasattr(basis, '__len__') and len(basis) == 0):
            if guess.shape[1] != spin_system['control']['pulse_nsteps']:
                raise ValueError('the number of columns in guess must be equal to the number of time steps.')
        else:
            if np.asarray(basis).shape[1] != spin_system['control']['pulse_nsteps']:
                raise ValueError('the number of columns in waveform basis must be equal to the number of time steps.')
            if guess.shape[1] != np.asarray(basis).shape[0]:
                raise ValueError('the number of columns in guess must be equal to the number of basis functions.')
    elif integrator == 'trapezium':
        if basis is None or (hasattr(basis, '__len__') and len(basis) == 0):
            if guess.shape[1] != spin_system['control']['pulse_nsteps'] + 1:
                raise ValueError('the number of columns in guess must be (number of time steps)+1.')
        else:
            if np.asarray(basis).shape[1] != spin_system['control']['pulse_nsteps'] + 1:
                raise ValueError('the number of columns in waveform basis must be (number of time steps)+1.')
            if guess.shape[1] != np.asarray(basis).shape[0]:
                raise ValueError('the number of columns in guess must be equal to the number of basis functions.')
    else:
        raise ValueError('unknown time propagation algorithm.')
