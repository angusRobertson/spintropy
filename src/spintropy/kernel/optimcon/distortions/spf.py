"""
Applies a discrete single-pole filter:

                Y(n)=(1-p)*X(n)+p*Y(n-1)

to a Spinach optimal control module waveform. Treats odd rows
of multi-row waveform arrays as real, and even rows as imaginary,
components of a complex signal.

Syntax:

                     w, J = spf(w, p)

Parameters:

   w   - waveform, one time slice per column, and rows
         arranged as XYXY... with respect to in-phase and
         quadrature parts on each control channel

   p   - a vector (one element per XY control pair)
         containing the filter coefficient:

            p=exp(-r*dt+1i*(omega-omega_rf)*dt)

         where r is the damping rate, omega is the pole
         frequency, omega_rf is the rotating frame
         frequency, and dt is the time discretisation step.

Outputs:

   w   - distorted waveform, same dimension as the input
         waveform

   J   - Jacobian matrix with respect to vectorisations
         of the output and the input arrays

Translated from spf.m

MATLAB implementation author(s):

    u.rasulov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spf.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.optimcon.output_levels import DistortionOutputs


def spf(
    w: np.ndarray,
    p: np.ndarray | list,
    n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM,
) -> tuple[np.ndarray, sps.spmatrix | None]:
    """Apply a discrete single-pole filter to the waveform.

    Parameters
    ----------
    w : np.ndarray
        Waveform array, shape (nrows, ncols).
    p : np.ndarray or list
        Filter coefficients, one per XY control pair.
    n_outputs : DistortionOutputs
        WAVEFORM for the distorted waveform alone, JACOBIAN to have
        the Jacobian computed as well.

    Returns
    -------
    w_out : np.ndarray
        Distorted waveform.
    J : sparse matrix or None
        Jacobian, None when n_outputs is WAVEFORM.
    """
    # Check consistency
    _grumble(w, p)

    p = np.asarray(p)
    p = np.atleast_1d(p)
    dims = w.shape
    nrows = dims[0]
    ncols = dims[1]
    n_channels = nrows // 2

    # Apply the filter
    w_dist = np.zeros_like(w)

    for n in range(n_channels):
        # Build complex input signal
        x = w[2 * n, :] + 1j * w[2 * n + 1, :]

        # Build the filter matrix
        I_idx, J_idx = np.meshgrid(np.arange(ncols), np.arange(ncols), indexing='ij')
        A = (J_idx == 0) * p[n] ** I_idx
        B = ((J_idx >= 1) & (I_idx >= J_idx)) * (1 - p[n]) * p[n] ** (I_idx - J_idx)

        # Apply the filter
        y = (A + B) @ x

        # Assign back to w_dist
        w_dist[2 * n, :] = np.real(y)
        w_dist[2 * n + 1, :] = np.imag(y)

    # Compute analytical Jacobian, an expense the caller has to ask for
    J: sps.spmatrix | None = None
    if n_outputs >= 2:
        J = _compute_jacobian(w, p)

    return w_dist, J


# DIV: 203f24f725a6e56fc08ad5
def _compute_jacobian(w: np.ndarray, p: np.ndarray) -> sps.spmatrix:
    """Compute the analytical Jacobian for F-order vectorisation.

    The complex filter y = F @ x is linear, so the Jacobian is constant.
    For each channel, the complex filter matrix F gives the real-valued
    Jacobian block via the Wirtinger decomposition:

        d[re(y)]/d[re(x)] =  re(F)
        d[re(y)]/d[im(x)] = -im(F)
        d[im(y)]/d[re(x)] =  im(F)
        d[im(y)]/d[im(x)] =  re(F)

    The blocks are assembled into the full Jacobian respecting F-order
    (column-major) vectorisation of the (nrows, ncols) waveform array."""
    p = np.atleast_1d(np.asarray(p))
    nrows, ncols = w.shape
    n_channels = nrows // 2
    n_elem = nrows * ncols

    # Build the Jacobian in COO format
    rows = []
    cols = []
    vals = []

    for n in range(n_channels):
        # Build the complex filter matrix for this channel
        I_idx, J_idx = np.meshgrid(np.arange(ncols), np.arange(ncols), indexing='ij')
        A = (J_idx == 0) * p[n] ** I_idx
        B = ((J_idx >= 1) & (I_idx >= J_idx)) * (1 - p[n]) * p[n] ** (I_idx - J_idx)
        F = (A + B).astype(complex)

        reF = np.real(F)
        imF = np.imag(F)

        # Fill in the Jacobian entries
        for i in range(ncols):
            for j in range(ncols):
                # Skip negligible entries
                if abs(reF[i, j]) < 1e-300 and abs(imF[i, j]) < 1e-300:
                    continue

                # F-order positions of re(y_i), im(y_i), re(x_j) and im(x_j) for channel n,
                # the element at row r, column c sitting at c*nrows + r
                re_out = i * nrows + 2 * n
                im_out = i * nrows + 2 * n + 1
                re_in = j * nrows + 2 * n
                im_in = j * nrows + 2 * n + 1

                # d[re(y_i)] / d[re(x_j)] = re(F[i,j])
                if abs(reF[i, j]) > 1e-300:
                    rows.append(re_out)
                    cols.append(re_in)
                    vals.append(reF[i, j])

                # d[re(y_i)] / d[im(x_j)] = -im(F[i,j])
                if abs(imF[i, j]) > 1e-300:
                    rows.append(re_out)
                    cols.append(im_in)
                    vals.append(-imF[i, j])

                # d[im(y_i)] / d[re(x_j)] = im(F[i,j])
                if abs(imF[i, j]) > 1e-300:
                    rows.append(im_out)
                    cols.append(re_in)
                    vals.append(imF[i, j])

                # d[im(y_i)] / d[im(x_j)] = re(F[i,j])
                if abs(reF[i, j]) > 1e-300:
                    rows.append(im_out)
                    cols.append(im_in)
                    vals.append(reF[i, j])

    J = sps.csc_matrix((vals, (rows, cols)), shape=(n_elem, n_elem))
    return J


def _grumble(w: np.ndarray, p: np.ndarray | list) -> None:
    """Consistency enforcement."""
    if not np.isrealobj(w):
        raise ValueError('w must be an array of real numbers.')
    if w.shape[0] % 2 != 0:
        raise ValueError('the number of rows in w must be even.')
    p = np.asarray(p)
    if p.ndim == 0:
        p = p.reshape(1)
    if p.size != w.shape[0] // 2:
        raise ValueError('p must have one element per X,Y control pair.')
    if np.any(~np.isfinite(p)) or np.any(np.abs(p) >= 1):
        raise ValueError('p elements must be finite with |p(k)|<1 for causal stability.')
