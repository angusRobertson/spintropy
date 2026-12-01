"""
Calls and collects the correct amount of outputs from an objective
function - used by optimisation routines.

Syntax:

 data, fx, grad, hess = objeval(x, objfun_handle, data, spin_system,
                                n_outputs=GrapeOutputs.FIDELITY)

Parameters:

   x                  - objective function argument

   objfun_handle      - callable objective function

   data               - data structure inherited from
                        fmaxnewton

   spin_system        - Spinach data object

   n_outputs          - a GrapeOutputs level: FIDELITY,
                        GRADIENT or HESSIAN

Outputs:

   data               - modified data structure with
                        diagnostics from the objective

   fx                 - objective function value at x

   grad               - gradient of the objective function
                        at x, None below GRADIENT

   hess               - Hessian of the objective function
                        at x, None below HESSIAN

Translated from objeval.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=objeval.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from spintropy.kernel.optimcon.output_levels import GrapeOutputs


def objeval(
    x: np.ndarray,
    objfun_handle: Callable[..., Any],
    data: dict,
    spin_system: dict,
    n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY,
) -> tuple[dict, float, np.ndarray | None, np.ndarray | None]:
    """Evaluate the objective function and collect outputs.

    Parameters
    ----------
    x : np.ndarray
        Objective function argument (flattened).
    objfun_handle : callable
        Handle to the objective function.
    data : dict
        Data structure inherited from fmaxnewton.
    spin_system : dict
        Spinach data object.
    n_outputs : GrapeOutputs
        FIDELITY, GRADIENT (+gradient) or HESSIAN (+Hessian).

    Returns
    -------
    data : dict
        Updated data structure.
    fx : float
        Total objective function value.
    grad : np.ndarray or None
        Total gradient; None below GrapeOutputs.GRADIENT.
    hess : np.ndarray or None
        Total Hessian; None below GrapeOutputs.HESSIAN.
    """
    # Check consistency
    _grumble(objfun_handle, x)

    # Reshape x to the original waveform shape (F-order to match
    # the F-order ravel in fmaxnewton)
    x_reshaped = x.reshape(data['x_shape'], order='F')

    # Slots the requested level does not fill
    grad = None
    hess = None

    # Switch between function/gradient/Hessian calls
    if n_outputs == 2:
        # Run the objective function for the fidelity
        traj_data, fidelity, _, _ = objfun_handle(
            x_reshaped,
            spin_system,
            n_outputs=GrapeOutputs.FIDELITY,
        )

        # Assign the data structure
        data['fx_sep_pen'] = fidelity
        data['traj_data'] = traj_data

        # Compute total error functional
        fx = fidelity[0] - np.sum(fidelity[1:])

        # Increment counters
        data['count']['fx'] += 1

    elif n_outputs == 3:
        # Run the objective function for the fidelity and gradient
        traj_data, fidelity, grad, _ = objfun_handle(
            x_reshaped,
            spin_system,
            n_outputs=GrapeOutputs.GRADIENT,
        )

        # Assign the data structure
        data['fx_sep_pen'] = fidelity
        data['traj_data'] = traj_data

        # Compute total error functional
        fx = fidelity[0] - np.sum(fidelity[1:])

        # Compute the total gradient, raveled column-major so that controls vary fastest
        grad = grad[:, :, 0] - np.sum(grad[:, :, 1:], axis=2)
        grad = grad.ravel(order='F')

        # Increment counters
        data['count']['fx'] += 1
        data['count']['gfx'] += 1

    elif n_outputs == 4:
        # Run the objective function for the fidelity, gradient, and Hessian
        traj_data, fidelity, grad, hess = objfun_handle(
            x_reshaped,
            spin_system,
            n_outputs=GrapeOutputs.HESSIAN,
        )

        # Assign the data structure
        data['fx_sep_pen'] = fidelity
        data['traj_data'] = traj_data

        # Compute total error functional
        fx = fidelity[0] - np.sum(fidelity[1:])

        # Compute the total gradient, raveled column-major so that controls vary fastest
        grad = grad[:, :, 0] - np.sum(grad[:, :, 1:], axis=2)
        grad = grad.ravel(order='F')

        # Compute the total Hessian
        hess = hess[:, :, 0] - np.sum(hess[:, :, 1:], axis=2)

        # Increment counters
        data['count']['fx'] += 1
        data['count']['gfx'] += 1
        data['count']['hfx'] += 1

    else:
        # Complain and bomb out
        raise ValueError('must have 2, 3, or 4 outputs.')

    # Hand the fixed-arity answer back to the client
    return data, fx, grad, hess


def _grumble(objfun_handle: Callable[..., Any], x: np.ndarray) -> None:
    """Consistency enforcement."""
    if not callable(objfun_handle):
        raise ValueError('objfun_handle must be a callable.')
    if x.size == 0 or not np.isrealobj(x):
        raise ValueError('x must be a vector of real numbers.')
