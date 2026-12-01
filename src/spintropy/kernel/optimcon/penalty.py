"""
Penalty terms for the Optimal Control module. Returns the penalty
function and its gradient for the waveform, which should be sup-
plied as row vector or a horizontal stack thereof. Syntax:

    pen_term, pen_grad, pen_hess = penalty(wf, pen_type, fb, cb)
    pen_term, pen_grad, pen_hess = penalty(wf, pen_type, fb, cb, n_outputs=DistortionOutputs.HESSIAN)

Parameters:

    wf                          -  control sequence waveform

    pen_type='none'             -  no waveform penalty.

    pen_type='NS'               -  norm square, designed to favour
                                   low-power waveforms over high-
                                   power ones.

    pen_type='DNS'              -  derivative norm square, desig-
                                   ned to favour smooth waveforms
                                   over jagged ones.

    pen_type='SNS'              -  spillout norm square, NS appli-
                                   ed to the part of the waveform
                                   with values outside the floor
                                   and ceiling bounds.

    pen_type='SNSA'             -  SNS applied after a transform to
                                   amplitude-phase representation.
                                   Penalises amplitude values outs-
                                   ide the ceiling bound. Requires
                                   even number of control channels
                                   with waveform rows ordered as:
                                   [Xa Ya Xb Yb ... Xn Yn]

    fb                          -  floor bound, a scalar or an array
                                   with the same dimensions as the
                                   waveform used in the SNS penalty
                                   function.

    cb                          -  ceiling bound, a scalar or an ar-
                                   ray with the same dimensions as
                                   the waveform used in the SNS pen-
                                   alty function, scalar only for
                                   the SNSA penalty function.

    n_outputs                   -  how much of the answer to compute:
                                   WAVEFORM is the value alone (the
                                   default), JACOBIAN adds the gradi-
                                   ent, HESSIAN adds the Hessian

Outputs:

    pen_term                    -  value of the penalty term

    pen_grad                    -  gradient of the penalty term with
                                   respect to the waveform vector,
                                   None when n_outputs is WAVEFORM

    pen_hess                    -  Hessian of the penalty term with
                                   respect to the waveform vector,
                                   None below HESSIAN

The waveforms on different channels are assumed to be stored in the
rows of the input array. The Hessian elements correspond to the ele-
ments of the waveform array ordered as:

                 [X1 Y1 Z1 X2 Y2 Z2 ... Xn Yn Zn]

where X,Y,Z are different control channels and the index enumerates
the time discretization points. Gradient dimensions and element or-
der are the same as the input waveform dimensions and element order.

Translated from penalty.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    david.goodwin@inano.au.dk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=penalty.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import isnumeric
from spintropy.kernel.optimcon.output_levels import DistortionOutputs


def penalty(
    wf: np.ndarray,
    pen_type: str,
    fb: float | np.ndarray,
    cb: float | np.ndarray,
    n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """Compute penalty term, gradient and Hessian for optimal control.

    Parameters
    ----------
    wf : np.ndarray
        Control sequence waveform, 2D array.
    pen_type : str
        Penalty type: 'none', 'NS', 'DNS', 'SNS', or 'SNSA'.
    fb : float or np.ndarray
        Floor bound (lower bound on waveform).
    cb : float or np.ndarray
        Ceiling bound (upper bound on waveform).
    n_outputs : DistortionOutputs, optional
        How much of the answer to compute. WAVEFORM is the value
        alone, JACOBIAN adds the gradient, HESSIAN adds the Hessian.
        The member names read as the distortion family they were
        minted for; here the three slots are value, gradient and
        Hessian.

    Returns
    -------
    pen_term : float
        Value of the penalty term.
    pen_grad : np.ndarray or None
        Gradient, None when n_outputs is WAVEFORM.
    pen_hess : np.ndarray or None
        Hessian, None below HESSIAN.
    """
    # Check consistency
    _grumble(wf, pen_type, fb, cb)

    # A bound with one element is a scalar, whatever its rank, so it must not broadcast the waveform
    if np.size(fb) == 1:
        fb = np.asarray(fb).ravel()[0]
    if np.size(cb) == 1:
        cb = np.asarray(cb).ravel()[0]

    # Take an integer waveform as a double
    # DIV: 9d281326481d2778113d88
    if np.issubdtype(wf.dtype, np.integer):
        wf = wf.astype(np.float64)

    # Preallocate the results
    pen_term = 0.0
    pen_grad = np.zeros_like(wf, dtype=np.float64) if n_outputs > 1 else None
    pen_hess = np.zeros((wf.size, wf.size)) if n_outputs > 2 else None

    # Decide penalty type
    if pen_type == 'none':
        # Nothing to do
        pass

    elif pen_type == 'NS':
        # Compute the penalty
        pen_term = np.sum(wf**2) / wf.shape[1]

        # Compute the gradient
        if n_outputs > 1:
            pen_grad = 2 * wf / wf.shape[1]

        # Compute the Hessian
        if n_outputs > 2:
            pen_hess = 2 * np.eye(wf.size) / wf.shape[1]

    elif pen_type == 'DNS':
        # Five-point second derivative matrix
        from spintropy import fdmat

        D = fdmat(wf.shape[1], 5, 2, 'wall')

        # Compute the penalty
        dwf = wf @ D.T
        pen_term = np.sum(dwf**2) / dwf.shape[1]

        # Compute the gradient
        if n_outputs > 1:
            pen_grad = 2 * dwf @ D / dwf.shape[1]

        # Compute the Hessian
        if n_outputs > 2:
            # DIV: 3a7f10c62ebd4859b1ce07
            dtd = D.T @ D
            if sps.issparse(dtd):
                dtd = dtd.toarray()
            pen_hess = 2 * np.kron(dtd, np.eye(wf.shape[0])) / wf.shape[1]

    elif pen_type == 'SNS':
        # Build ceiling hole inventory
        ch_map = wf > cb
        ch_actual = wf * ch_map
        ch_wanted = cb * ch_map

        # Build floor hole inventory
        fh_map = wf < fb
        fh_actual = wf * fh_map
        fh_wanted = fb * fh_map

        # Compute the penalty
        pen_term = (np.sum((ch_actual - ch_wanted) ** 2) + np.sum((fh_actual - fh_wanted) ** 2)) / wf.shape[1]

        # Compute the gradient
        if n_outputs > 1:
            pen_grad = (2 * (ch_actual - ch_wanted) + 2 * (fh_actual - fh_wanted)) / wf.shape[1]

        # Compute the Hessian, raveled column-major so that controls vary fastest, as in grape_liouv
        if n_outputs > 2:
            diag_vals = (2.0 * ch_map.astype(float) + 2.0 * fh_map.astype(float)).ravel(order='F')
            pen_hess = np.diag(diag_vals) / wf.shape[1]

    elif pen_type == 'SNSA':
        # Lazy imports to avoid circular dependencies
        from spintropy import cartesian2polar, polar2cartesian

        # Preallocate amplitude and phase vectors
        n_channels = wf.shape[0] // 2
        amp = np.zeros((n_channels, wf.shape[1]))
        phi = np.zeros((n_channels, wf.shape[1]))

        # Calculate amplitude and phase
        for n in range(n_channels):
            amp[n, :], phi[n, :], _, _, _, _, _, _ = cartesian2polar(wf[2 * n, :], wf[2 * n + 1, :])

        # Build the amplitude hole inventory
        ch_map = amp > cb
        ch_actual = amp * ch_map
        ch_wanted = cb * ch_map

        # Keep inactive amplitudes away from the polar singularity
        amp_safe = amp.copy()
        amp_safe[~ch_map] = 1

        # Compute the penalty
        pen_term = np.sum((ch_actual - ch_wanted) ** 2) / wf.shape[1]

        # Compute the gradient
        if n_outputs > 1:
            pen_dr = 2 * (ch_actual - ch_wanted) / wf.shape[1]
            pen_dp = np.zeros(amp.shape)
            for n in range(n_channels):
                _, _, pen_grad[2 * n, :], pen_grad[2 * n + 1, :], _, _, _, _ = polar2cartesian(
                    amp_safe[n, :], phi[n, :], pen_dr[n, :], pen_dp[n, :]
                )

        # Compute the Hessian
        if n_outputs > 2:
            pen_dp = np.zeros(amp.shape)
            pen_drp = np.zeros((wf.shape[1], wf.shape[1]))
            pen_dpr = np.zeros((wf.shape[1], wf.shape[1]))
            pen_dpp = np.zeros((wf.shape[1], wf.shape[1]))
            for n in range(n_channels):
                pen_drr = np.diag(2 * ch_map[n, :].astype(float) / wf.shape[1])
                _, _, _, _, Dxx, Dxy, Dyx, Dyy = polar2cartesian(
                    amp_safe[n, :], phi[n, :], pen_dr[n, :], pen_dp[n, :], pen_drr, pen_drp, pen_dpr, pen_dpp
                )

                # Column-major linear indices of this channel's X and Y rows
                # DIV: 93f68d7f2cbd6c7d4df0d6
                x_idx = np.arange(2 * n, wf.size, wf.shape[0])
                y_idx = np.arange(2 * n + 1, wf.size, wf.shape[0])
                pen_hess[np.ix_(x_idx, x_idx)] = Dxx
                pen_hess[np.ix_(x_idx, y_idx)] = Dxy
                pen_hess[np.ix_(y_idx, x_idx)] = Dyx
                pen_hess[np.ix_(y_idx, y_idx)] = Dyy

    else:
        # Complain and bomb out
        raise ValueError('unknown penalty function type.')

    # The slots the requested level did not fill are None
    return pen_term, pen_grad, pen_hess


def _grumble(
    wf: np.ndarray,
    pen_type: str,
    fb: float | np.ndarray,
    cb: float | np.ndarray,
) -> None:
    """Consistency enforcement."""
    if not np.isrealobj(wf):
        raise ValueError('wf must be a real numeric array.')
    if not np.isrealobj(np.asarray(fb)):
        raise ValueError('fb must be a real numeric array.')
    if not np.isrealobj(np.asarray(cb)):
        raise ValueError('cb must be a real numeric array.')
    if not (np.isscalar(fb) or (isnumeric(fb) and np.size(fb) == 1) or (hasattr(fb, 'shape') and fb.shape == wf.shape)):
        raise ValueError('floor bound must be a scalar or a numeric array matching wf shape.')
    if not (np.isscalar(cb) or (isnumeric(cb) and np.size(cb) == 1) or (hasattr(cb, 'shape') and cb.shape == wf.shape)):
        raise ValueError('ceiling bound must be a scalar or a numeric array matching wf shape.')
    if np.any(np.asarray(cb) < np.asarray(fb)):
        raise ValueError('ceiling bound should be above the floor bound.')
    if not isinstance(pen_type, str):
        raise ValueError('type must be a character string.')
    if pen_type == 'DNS' and wf.shape[1] < 5:
        raise ValueError('DNS penalty needs at least five waveform time points.')
    if pen_type == 'SNSA' and wf.shape[0] % 2 != 0:
        raise ValueError('waveform must have an even number of rows.')
