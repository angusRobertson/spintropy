"""
Cost function for optimal control using the GRAPE algorithm. Returns
fidelity and gradient for a given waveform, specified in arbitrary
curvilinear coordinates.

Syntax:

    traj_data, fidelity, df_du, _ = grape_curv(
        waveform_u, u2x, dx_du, spin_system, n_outputs=GrapeOutputs.FIDELITY)

Parameters:

    waveform_u   - pulse waveform in curvilinear coordinates with
                   individual coordinates in rows and time in columns.

    u2x          - a callable that takes a column of curvilinear
                   coordinates and returns a column of coefficients
                   in front of the control operators.

    dx_du        - a callable that takes a column of curvilinear
                   coordinates and returns the Jacobian matrix
                   with the following structure:

                       [[dx(1)_du(1), dx(2)_du(1), dx(3)_du(1), ...],
                        [dx(1)_du(2), dx(2)_du(2), dx(3)_du(2), ...],
                        [ ...          ...          ...         ...]]

Outputs:

    traj_data    - system trajectory data structure used for
                   visualisation and progress reports.

    fidelity     - figure of merit for the overlap of the current
                   state of the system and the desired state(s).
                   When penalty methods are specified, fidelity is
                   returned as an array separating the penalties
                   from the simulation fidelity.

    df_du        - gradient of the fidelity with respect to the
                   control sequence. When penalty methods are
                   specified, gradient is returned as an array
                   separating penalty gradients from the fidelity
                   gradient. None below GRADIENT.

Note: penalties are computed using the rectilinear representation.
      control.freeze must match waveform_u; frozen gradient entries
      are zeroed after the coordinate pullback, including penalties.

Note: the fourth output slot exists only so that every GRAPE objective
      handle returns the same width. This function offers no Hessian
      and rejects a HESSIAN request outright, so that slot is always
      None.

Translated from grape_curv.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grape_curv.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from spintropy.kernel.optimcon.output_levels import GrapeOutputs


def grape_curv(
    waveform_u: np.ndarray,
    u2x: Callable[..., Any],
    dx_du: Callable[..., Any],
    spin_system: dict,
    n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY,
) -> tuple[list, np.ndarray, np.ndarray | None, None]:
    """Curvilinear coordinate GRAPE cost function.

    Parameters
    ----------
    waveform_u : np.ndarray
        Waveform in curvilinear coordinates, shape (size_u, n_time_pts).
    u2x : callable
        Function mapping curvilinear column to rectilinear column.
    dx_du : callable
        Function mapping curvilinear column to Jacobian matrix.
    spin_system : dict
        Spinach data object with control parameters.
    n_outputs : GrapeOutputs
        FIDELITY for traj_data+fidelity, GRADIENT for +gradient.
        HESSIAN is rejected: this function offers no Hessian.

    Returns
    -------
    traj_data : dict or list
        Trajectory data.
    fidelity : np.ndarray
        Fidelity array, shape (npenterms+1,).
    df_du_out : np.ndarray or None
        Gradient in curvilinear coordinates,
        shape (size_u, n_time_pts, npenterms+1);
        None below GrapeOutputs.GRADIENT.
    hessian : None
        Always None; kept so that every GRAPE handle is arity 4.
    """
    # Check consistency
    _grumble(waveform_u, u2x, dx_du, spin_system, n_outputs)

    # Lazy imports
    from spintropy import grape_xy

    # Reserve the curvilinear mask for the outer coordinate pullback
    # DIV: 54b63a2add59300dd3a58c
    freeze = spin_system['control'].get('freeze')
    spin_system = dict(spin_system)
    spin_system['control'] = dict(spin_system['control'])
    spin_system['control']['freeze'] = np.array([], dtype=bool)
    if freeze is None or np.size(freeze) == 0:
        freeze = np.zeros(waveform_u.shape, dtype=bool)
    freeze = np.asarray(freeze, dtype=bool)

    # Count rectilinear and curvilinear coordinates
    size_x = spin_system['control']['ncontrols']
    n_time_pts = waveform_u.shape[1]
    size_u = waveform_u.shape[0]

    # Transform into rectilinear coordinates
    waveform_x = np.zeros((size_x, n_time_pts))
    for n in range(n_time_pts):
        waveform_x[:, n] = u2x(waveform_u[:, n])

    # Slots the requested level does not fill
    df_du_out = None

    # Decide the output
    if n_outputs == 2:
        # Call rectilinear coordinate GRAPE
        traj_data, fidelity, _, _ = grape_xy(waveform_x, spin_system, n_outputs=GrapeOutputs.FIDELITY)

    elif n_outputs == 3:
        # Call rectilinear coordinate GRAPE
        traj_data, fidelity, df_dx, _ = grape_xy(waveform_x, spin_system, n_outputs=GrapeOutputs.GRADIENT)

        # Preallocate curvilinear gradients
        df_du_out = np.zeros((size_u, n_time_pts, df_dx.shape[2]))

        # Fidelity and penalties
        for n in range(df_dx.shape[2]):
            # Loop over time points
            for k in range(n_time_pts):
                # Translate gradients into curvilinear coordinates
                df_du_out[:, k, n] = dx_du(waveform_u[:, k]) @ df_dx[:, k, n]

            # Freeze only after all Cartesian contributions have been collected
            grad_u = df_du_out[:, :, n].copy()
            grad_u[freeze] = 0
            df_du_out[:, :, n] = grad_u

    else:
        raise ValueError('n_outputs must be 2 or 3.')

    # Hand the fixed-arity answer back to the client
    return traj_data, fidelity, df_du_out, None


def _grumble(
    waveform_u: np.ndarray,
    u2x: Callable[..., Any],
    dx_du: Callable[..., Any],
    spin_system: dict,
    n_outputs: GrapeOutputs,
) -> None:
    """Consistency enforcement."""
    if 'control' not in spin_system:
        raise ValueError('spin_system object lacks control information, run optimcon() first.')
    if not callable(u2x) or not callable(dx_du):
        raise ValueError('u2x and dx_du must be callables.')
    if not np.isrealobj(waveform_u):
        raise ValueError('waveform_u must be an array of real numbers.')
    freeze = spin_system['control'].get('freeze')
    if freeze is not None and np.size(freeze) > 0:
        if np.shape(freeze) != np.shape(waveform_u):
            raise ValueError('control.freeze must have the same dimensions as waveform_u.')
        basis = spin_system['control'].get('basis')
        if basis is not None and np.size(basis) > 0:
            raise ValueError('control.freeze cannot be combined with control.basis.')

    # The fourth output slot is structural, not a Hessian on offer
    # DIV: 3a5190e83b8c6852df6cdb
    if n_outputs >= GrapeOutputs.HESSIAN:
        raise ValueError('grape_curv does not provide a Hessian: n_outputs must be FIDELITY or GRADIENT.')
