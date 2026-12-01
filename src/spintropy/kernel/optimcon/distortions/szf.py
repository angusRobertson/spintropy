"""
Applies a discrete single-zero filter:

             Y(k)=X(k)/(1-z)-z*X(k-1)/(1-z);

to a Spinach optimal control module waveform. Treats odd rows
of multi-row waveform arrays as real, and even rows as imaginary,
components of a complex signal.

Syntax:

                     w, J = szf(w, z)

Parameters:

   w   - waveform, one time slice per column, and rows
         arranged as XYXY... with respect to in-phase and
         quadrature parts on each control channel

   z   - a vector (one element per XY control pair)
         containing the filter coefficient

Outputs:

   w   - distorted waveform, same dimension as the input

   J   - Jacobian matrix with respect to vectorisations
         of the output and the input arrays

Translated from szf.m

MATLAB implementation author(s):

    u.rasulov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=szf.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.optimcon.output_levels import DistortionOutputs


def szf(
    w: np.ndarray,
    z: np.ndarray | list,
    n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM,
) -> tuple[np.ndarray, sps.spmatrix | None]:
    """Apply a discrete single-zero filter to the waveform.

    Parameters
    ----------
    w : np.ndarray
        Waveform array, shape (nrows, ncols).
    z : np.ndarray or list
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
    _grumble(w, z)

    z = np.atleast_1d(np.asarray(z))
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
        A = ((I_idx == 0) & (J_idx == 0)).astype(complex)
        B = ((I_idx > 0) & (I_idx == J_idx)) * (1.0 / (1 - z[n]))
        C = ((I_idx > 0) & (I_idx == (J_idx + 1))) * (-z[n] / (1 - z[n]))

        # Apply the filter
        y = (A + B + C) @ x

        # Assign back to w_dist
        w_dist[2 * n, :] = np.real(y)
        w_dist[2 * n + 1, :] = np.imag(y)

    # Compute analytical Jacobian, an expense the caller has to ask for
    J: sps.spmatrix | None = None
    if n_outputs >= 2:
        J = _compute_jacobian(w, z)

    return w_dist, J


# DIV: 0c1ea6f2014d6833e88713
def _compute_jacobian(w: np.ndarray, z: np.ndarray) -> sps.spmatrix:
    """Compute the analytical Jacobian for F-order vectorisation.

    The complex filter y = M @ x is linear, so the Jacobian is constant.
    For each channel, the complex filter matrix M gives the real-valued
    Jacobian block via the Wirtinger decomposition:

        d[re(y)]/d[re(x)] =  re(M)
        d[re(y)]/d[im(x)] = -im(M)
        d[im(y)]/d[re(x)] =  im(M)
        d[im(y)]/d[im(x)] =  re(M)

    The blocks are assembled into the full Jacobian respecting F-order
    (column-major) vectorisation of the (nrows, ncols) waveform array."""
    z = np.atleast_1d(np.asarray(z))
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
        A = ((I_idx == 0) & (J_idx == 0)).astype(complex)
        B = ((I_idx > 0) & (I_idx == J_idx)) * (1.0 / (1 - z[n]))
        C = ((I_idx > 0) & (I_idx == (J_idx + 1))) * (-z[n] / (1 - z[n]))
        M = A + B + C

        reM = np.real(M)
        imM = np.imag(M)

        # Fill in the Jacobian entries
        for i in range(ncols):
            for j in range(ncols):
                # Skip negligible entries
                if abs(reM[i, j]) < 1e-300 and abs(imM[i, j]) < 1e-300:
                    continue

                # F-order positions of re(y_i), im(y_i), re(x_j) and im(x_j) for channel n,
                # the element at row r, column c sitting at c*nrows + r
                re_out = i * nrows + 2 * n
                im_out = i * nrows + 2 * n + 1
                re_in = j * nrows + 2 * n
                im_in = j * nrows + 2 * n + 1

                # d[re(y_i)] / d[re(x_j)] = re(M[i,j])
                if abs(reM[i, j]) > 1e-300:
                    rows.append(re_out)
                    cols.append(re_in)
                    vals.append(reM[i, j])

                # d[re(y_i)] / d[im(x_j)] = -im(M[i,j])
                if abs(imM[i, j]) > 1e-300:
                    rows.append(re_out)
                    cols.append(im_in)
                    vals.append(-imM[i, j])

                # d[im(y_i)] / d[re(x_j)] = im(M[i,j])
                if abs(imM[i, j]) > 1e-300:
                    rows.append(im_out)
                    cols.append(re_in)
                    vals.append(imM[i, j])

                # d[im(y_i)] / d[im(x_j)] = re(M[i,j])
                if abs(reM[i, j]) > 1e-300:
                    rows.append(im_out)
                    cols.append(im_in)
                    vals.append(reM[i, j])

    J = sps.csc_matrix((vals, (rows, cols)), shape=(n_elem, n_elem))
    return J


def _grumble(w: np.ndarray, z: np.ndarray | list) -> None:
    """Consistency enforcement."""
    if not np.isrealobj(w):
        raise ValueError('w must be an array of real numbers.')
    if w.shape[0] % 2 != 0:
        raise ValueError('the number of rows in w must be even.')
    z = np.asarray(z)
    if z.ndim == 0:
        z = z.reshape(1)
    if z.size != w.shape[0] // 2:
        raise ValueError('z must have one element per X,Y control pair.')
    if np.any(~np.isfinite(z)) or np.any(z == 1):
        raise ValueError('z elements must be finite and different from 1.')
