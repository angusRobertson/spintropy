"""
Amplifier compression distortion model. Applies a saturating
hyperbolic tangent distortion to the user-supplied waveform:

                        y=a*tanh(x/a)

Treats odd channels of multi-channel waveform as X and even
ones as Y components; the Jacobian is returned for the
vectorisation of the input array.

Syntax:

                 w, J = amp_tanh(w, sat_lvls)

Parameters:

   w         - waveform in rad/s nutation frequency units,
               one time slice per column, and rows arranged
               as XYXY... with respect to in-phase and
               quadrature parts on each control channel

   sat_lvls  - saturation levels beyond which the amplifier
               cannot go, one value per X,Y pair in w,
               giving the maximum output sqrt(X^2+Y^2)

Outputs:

   w         - distorted waveform in the same units and
               layout as the input

   J         - distortion Jacobian matrix with respect to
               the vectorisation of the input, sparse

Translated from amp_tanh.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=amp_tanh.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.optimcon.output_levels import DistortionOutputs


def amp_tanh(
    w: np.ndarray,
    sat_lvls: np.ndarray,
    n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM,
) -> tuple[np.ndarray, sps.spmatrix | None]:
    """Apply hyperbolic tangent amplitude distortion.

    Parameters
    ----------
    w : np.ndarray
        Waveform array, shape (nrows, ncols).
    sat_lvls : np.ndarray
        Saturation levels, one per XY channel pair.
    n_outputs : DistortionOutputs
        WAVEFORM for the distorted waveform alone, JACOBIAN to have
        the Jacobian computed as well.

    Returns
    -------
    w_dist : np.ndarray
        Distorted waveform.
    J : sparse matrix or None
        Jacobian, None when n_outputs is WAVEFORM.
    """
    # Check consistency
    _grumble(w, sat_lvls)

    # Apply distortion
    w_dist = _distort(w, sat_lvls)

    # Compute analytical Jacobian, an expense the caller has to ask for
    J: sps.spmatrix | None = None
    if n_outputs >= 2:
        J = _compute_jacobian(w, sat_lvls)

    return w_dist, J


def _distort(w: np.ndarray, sat_lvls: np.ndarray) -> np.ndarray:
    """Actual distortion function."""
    sat_lvls = np.atleast_1d(np.asarray(sat_lvls))
    w_dist = np.zeros_like(w)

    # Loop over channels
    n_channels = w.shape[0] // 2
    for n in range(n_channels):
        # Get amplitude and phase
        amp = np.sqrt(w[2 * n, :] ** 2 + w[2 * n + 1, :] ** 2)
        phi = np.arctan2(w[2 * n + 1, :], w[2 * n, :])

        # Distort the amplitude
        amp_dist = sat_lvls[n] * np.tanh(amp / sat_lvls[n])

        # Get X and Y components back
        w_dist[2 * n, :] = amp_dist * np.cos(phi)
        w_dist[2 * n + 1, :] = amp_dist * np.sin(phi)

    return w_dist


def _compute_jacobian(w: np.ndarray, sat_lvls: np.ndarray) -> sps.spmatrix:
    """Compute the analytical Jacobian, exploiting the block-diagonal
    structure. The distortion is pointwise in time, so the Jacobian
    is block-diagonal with 2x2 blocks (one per channel per time step).

    For each channel with saturation level a:
        f(r) = a * tanh(r/a)
        f'(r) = sech^2(r/a) = 1 - tanh^2(r/a)

    The Jacobian of [y_x, y_y] = [f(r)*cos(phi), f(r)*sin(phi)]
    with respect to [w_x, w_y] is:

        [[f'*c^2 + g*s_^2,  (f'-g)*s_*c],
         [(f'-g)*s_*c,       f'*s_^2 + g*c^2]]

    where c = cos(phi), s_ = sin(phi), g = f(r)/r."""
    sat_lvls = np.atleast_1d(np.asarray(sat_lvls, dtype=float))
    nrows, ncols = w.shape
    n_channels = nrows // 2

    # Build block-diagonal Jacobian: one block per time step
    blocks = []
    for t in range(ncols):
        block = np.zeros((nrows, nrows))
        for n in range(n_channels):
            wx = w[2 * n, t]
            wy = w[2 * n + 1, t]
            r = np.sqrt(wx**2 + wy**2)

            if r < 1e-300:
                # At zero amplitude, f(r)/r -> 1, f'(r) -> 1
                block[2 * n, 2 * n] = 1.0
                block[2 * n + 1, 2 * n + 1] = 1.0
            else:
                a = sat_lvls[n]
                t_val = np.tanh(r / a)
                # Derivative f'(r) = sech^2(r/a) and radial factor g = f(r)/r
                fp = 1.0 - t_val**2
                g = a * t_val / r

                # Cosine and sine of the phase
                c = wx / r
                sn = wy / r

                # Difference f'(r) - f(r)/r
                d = fp - g

                # Fill the 2x2 block of this channel
                block[2 * n, 2 * n] = fp * c * c + g * sn * sn
                block[2 * n, 2 * n + 1] = d * sn * c
                block[2 * n + 1, 2 * n] = d * sn * c
                block[2 * n + 1, 2 * n + 1] = fp * sn * sn + g * c * c

        blocks.append(sps.csc_matrix(block))

    return sps.block_diag(blocks, format='csc')


def _grumble(w: np.ndarray, sat_lvls: np.ndarray) -> None:
    """Consistency enforcement."""
    if not np.isrealobj(w) or w.shape[0] % 2 != 0:
        raise ValueError('w must be an array of reals with an even number of rows.')
    sat_lvls = np.asarray(sat_lvls)
    if (
        not np.isrealobj(sat_lvls)
        or sat_lvls.size != w.shape[0] // 2
        or np.any(~np.isfinite(sat_lvls))
        or np.any(sat_lvls <= 0)
    ):
        raise ValueError('sat_lvls must be a finite positive real array with one element per XY channel pair.')
