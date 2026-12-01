"""
Amplifier compression distortion model. Applies a saturating
root-sigmoidal distortion to the waveform amplitude:

                    y=x/(1+(x/a)^s)^(1/s)

Treats odd channels of multi-channel waveform as X and even
ones as Y components; the Jacobian is returned for the
vectorisation of the input array.

Syntax:

                w, J = amp_root(w, sat_lvls, s)

Parameters:

   w         - waveform in rad/s nutation frequency units,
               one time slice per column, and rows arranged
               as XYXY... with respect to in-phase and
               quadrature parts on each control channel

   sat_lvls  - saturation levels beyond which the amplifier
               cannot go, one value per X,Y pair in w,
               giving the maximum output sqrt(X^2+Y^2)

   s         - a vector of positive integers (one value per
               X,Y pair in w) regulating the sharpness of
               the transition from linear to saturating
               behaviour, a good starting choice is 4

Outputs:

   w         - distorted waveform in the same units and
               layout as the input

   J         - distortion Jacobian matrix with respect to
               the vectorisation of the input, sparse

Translated from amp_root.m

MATLAB implementation author(s):

    u.rasulov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=amp_root.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.optimcon.output_levels import DistortionOutputs


def amp_root(
    w: np.ndarray,
    sat_lvls: np.ndarray,
    s: np.ndarray,
    n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM,
) -> tuple[np.ndarray, sps.spmatrix | None]:
    """Apply root-sigmoidal amplitude distortion.

    Parameters
    ----------
    w : np.ndarray
        Waveform array, shape (nrows, ncols).
    sat_lvls : np.ndarray
        Saturation levels, one per XY channel pair.
    s : np.ndarray
        Sharpness parameters, one per XY channel pair.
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
    _grumble(w, sat_lvls, s)

    # Apply distortion
    w_dist = _distort(w, sat_lvls, s)

    # Compute analytical Jacobian, an expense the caller has to ask for
    J: sps.spmatrix | None = None
    if n_outputs >= 2:
        J = _compute_jacobian(w, sat_lvls, s)

    return w_dist, J


def _distort(w: np.ndarray, sat_lvls: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Actual distortion function."""
    sat_lvls = np.atleast_1d(np.asarray(sat_lvls))
    s = np.atleast_1d(np.asarray(s))
    w_dist = np.zeros_like(w)

    # Loop over channels
    n_channels = w.shape[0] // 2
    for n in range(n_channels):
        # Get amplitude and phase
        amp = np.sqrt(w[2 * n, :] ** 2 + w[2 * n + 1, :] ** 2)
        phi = np.arctan2(w[2 * n + 1, :], w[2 * n, :])

        # Distort the amplitude
        amp_dist = amp / (1 + (amp / sat_lvls[n]) ** s[n]) ** (1 / s[n])

        # Get X and Y components back
        w_dist[2 * n, :] = amp_dist * np.cos(phi)
        w_dist[2 * n + 1, :] = amp_dist * np.sin(phi)

    return w_dist


def _compute_jacobian(w: np.ndarray, sat_lvls: np.ndarray, s: np.ndarray) -> sps.spmatrix:
    """Compute the analytical Jacobian, exploiting the block-diagonal
    structure. The distortion is pointwise in time, so the Jacobian
    is block-diagonal with 2x2 blocks (one per channel per time step).

    For each channel with saturation level a and sharpness s:
        f(r) = r / (1 + (r/a)^s)^(1/s)
        f'(r) = (1 + (r/a)^s)^(-1/s - 1)

    The Jacobian of [y_x, y_y] = [f(r)*cos(phi), f(r)*sin(phi)]
    with respect to [w_x, w_y] is:

        [[f'*c^2 + g*s_^2,  (f'-g)*s_*c],
         [(f'-g)*s_*c,       f'*s_^2 + g*c^2]]

    where c = cos(phi), s_ = sin(phi), g = f(r)/r."""
    sat_lvls = np.atleast_1d(np.asarray(sat_lvls, dtype=float))
    s = np.atleast_1d(np.asarray(s, dtype=float))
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
                ss = s[n]
                u = (r / a) ** ss
                # Radial factor g = f(r)/r and the derivative f'(r)
                g = (1 + u) ** (-1.0 / ss)
                fp = (1 + u) ** (-1.0 / ss - 1)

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


def _grumble(w: np.ndarray, sat_lvls: np.ndarray, s: np.ndarray) -> None:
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
    s = np.asarray(s)
    if not np.isrealobj(s) or s.size != w.shape[0] // 2 or np.any(s % 1 != 0) or np.any(s < 1):
        raise ValueError('s must be an array of positive integers with one element per XY channel pair.')
