"""
Returns a list of drift Liouvillians suitable for the control.drifts
variable in ensemble control optimisations.

Syntax:

 drift_list, spc_dim = drifts(spin_system, context, parameters,
                              assumptions)

Parameters:

    context     - a callable (function) responsible for handling
                  the ensemble (powder, singlerot, etc.)

    parameters  - parameters required by the context

    assumptions - assumptions required by the context

Outputs:

    drift_list  - a list of Liouvillians formatted as
                  [[La], [Lb], ...], one per ensemble member

    spc_dim     - dimension of the classical dynamics
                  subspace (e.g. rotor grid in MAS)

Translated from drifts.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=drifts.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def drifts(
    spin_system: dict,
    context: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> tuple[list, int]:
    """Generate drift Liouvillians for ensemble optimal control.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    context : callable
        Context function handle (powder, singlerot, etc.).
    parameters : dict
        Parameters required by the context.
    assumptions : str
        Assumptions required by the context.

    Returns
    -------
    drift_list : list
        List of lists, each containing a drift Liouvillian.
    spc_dim : int
        Dimension of the classical dynamics subspace.
    """
    # Check consistency
    _grumble(context, assumptions)

    # Localise the parameters structure before writing into it
    parameters = dict(parameters)

    # Disable ensemble summation
    parameters['sum_up'] = 0

    # Capture evolution generators
    # Call the user-specified context
    systems = context(spin_system, _gen_cap, parameters, assumptions)

    # Pull drift Liouvillians
    drift_list = [None] * len(systems)
    for n in range(len(systems)):
        # Get Liouvillian components
        H = systems[n][0]
        R = systems[n][1]
        K = systems[n][2]

        # Assign drift Liouvillians
        drift_list[n] = [H + 1j * R + 1j * K]

        # Get hydrodynamics if present
        if len(systems[n]) == 5:
            drift_list[n][0] = drift_list[n][0] + 1j * systems[n][4]

    # Return classical subspace dimension
    spc_dim = H.shape[0] // spin_system['bas']['basis'].shape[0]

    return drift_list, spc_dim


def _grumble(context: Callable[..., Any], assumptions: str) -> None:
    """Consistency enforcement."""
    if not callable(context):
        raise ValueError('context must be a callable.')
    if not isinstance(assumptions, str):
        raise ValueError('assumptions must be a character string.')


def _gen_cap(*args):
    """Generator capture: every argument after the first two, as a list.

    It is defined at module level because `powder()` puts it straight into
    `parfor`'s broadcast tuple, and `pickle` cannot reach a closure by name.
    """

    return list(args[2:])
