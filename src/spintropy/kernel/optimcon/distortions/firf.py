"""
Applies an FIR convolution filter to a Spinach optimal control
module waveform. Treats odd rows of multi-row waveform arrays
as real, and even rows as imaginary, components of a complex
signal. The distal end of the convolution is truncated so the
output has the same number of samples as the input.

Syntax:

                     w, J = firf(w, ker)
                     w, J = firf(w, ker, n_outputs=DistortionOutputs.JACOBIAN)

Parameters:

   w     - waveform, one time slice per column, and
           rows arranged as XYXY... with respect to
           in-phase and quadrature parts on each
           control channel

   ker   - a vector of FIR filter coefficients

Outputs:

   w     - distorted waveform, same dimension as the
           input waveform; leaving sufficient ring-
           down margin is the user's responsibility

   J     - Jacobian matrix with respect to vectorisa-
           tions of the output and the input arrays

Translated from firf.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=firf.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy.kernel.optimcon.output_levels import DistortionOutputs


def firf(
    w: np.ndarray,
    ker: np.ndarray | list | int | float | complex | np.number,
    n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM,
) -> tuple[np.ndarray, sps.spmatrix | None]:
    """Apply an FIR convolution filter to an optimal control waveform.

    Parameters
    ----------
    w : np.ndarray
        Waveform array of shape (nrows, ncols), one time slice per
        column, rows arranged as XYXY... over the control channels.
    ker : np.ndarray or list or scalar
        Vector of FIR filter coefficients, real or complex.
    n_outputs : DistortionOutputs
        WAVEFORM for the distorted waveform alone, JACOBIAN to have
        the Jacobian computed as well.

    Returns
    -------
    w_dist : np.ndarray
        Distorted waveform, the same shape as the input.
    J : scipy.sparse.csc_matrix or None
        Jacobian with respect to the column-major vectorisations of
        the output and the input arrays, None when n_outputs is
        WAVEFORM.
    """

    # Check consistency
    _grumble(w, ker)

    # Take the waveform as an array
    w = np.asarray(w)

    # Force coefficients into a column
    ker = np.asarray(ker).ravel(order='F')

    # Fold into physical dimensions
    dims = w.shape
    nrows = dims[0]
    ncols = dims[1]
    nchannels = nrows // 2

    # Build the convolution matrix
    if ncols >= ker.size:
        ker_col = np.concatenate([ker, np.zeros(ncols - ker.size, dtype=ker.dtype)])
    else:
        ker_col = ker[:ncols]
    ker_row = np.concatenate([ker[:1], np.zeros(ncols - 1, dtype=ker.dtype)])
    conv_mat = sps.csc_matrix(sla.toeplitz(ker_col, ker_row))

    # Preallocate the output
    w_dist = np.zeros_like(w)

    # Precompute Jacobian components
    jacobian: sps.spmatrix | None = None
    if n_outputs > 1:
        # Build sparse identity matrix
        id_cols = sps.eye(ncols, format='csc')

        # Separate real and imaginary parts
        a_mat = conv_mat.real
        b_mat = conv_mat.imag

        # Preallocate Jacobian matrix
        jacobian = sps.csc_matrix((w.size, w.size))

    # Loop over channels
    for n in range(nchannels):
        # Build complex input signal
        x = w[2 * n, :] + 1j * w[2 * n + 1, :]

        # Apply the filter
        y = conv_mat @ x

        # Assign back to w_dist
        w_dist[2 * n, :] = np.real(y)
        w_dist[2 * n + 1, :] = np.imag(y)

        # Compute Jacobian block
        if n_outputs > 1:
            # Build row selectors
            row_re = 2 * n
            row_im = 2 * n + 1
            unit_row_re = sps.csc_matrix(([1.0], ([0], [row_re])), shape=(1, nrows))
            unit_row_im = sps.csc_matrix(([1.0], ([0], [row_im])), shape=(1, nrows))
            sel_re = sps.kron(id_cols, unit_row_re, format='csc')
            sel_im = sps.kron(id_cols, unit_row_im, format='csc')

            # Build row inserters
            unit_col_re = sps.csc_matrix(([1.0], ([row_re], [0])), shape=(nrows, 1))
            unit_col_im = sps.csc_matrix(([1.0], ([row_im], [0])), shape=(nrows, 1))
            ins_re = sps.kron(id_cols, unit_col_re, format='csc')
            ins_im = sps.kron(id_cols, unit_col_im, format='csc')

            # Accumulate Jacobian contribution
            jacobian = (
                jacobian + ins_re @ (a_mat @ sel_re - b_mat @ sel_im) + ins_im @ (b_mat @ sel_re + a_mat @ sel_im)
            )

    # Tidy the Jacobian if one was built
    if n_outputs > 1:
        # Drop the explicitly stored zeros
        # DIV: 047fcfbd0281962920ba6b
        jacobian.eliminate_zeros()

    return w_dist, jacobian


def _grumble(w: np.ndarray, ker: np.ndarray | list | int | float | complex | np.number) -> None:
    """Consistency enforcement."""

    # Numeric and real are properties of the TYPE, not of the value
    w_arr = np.asarray(w)
    if not np.issubdtype(w_arr.dtype, np.number) or np.iscomplexobj(w_arr):
        raise ValueError('w must be an array of real numbers.')

    # A scalar and a one-dimensional array count as one row
    # DIV: cf56c8ec3ff8d72cd7bfe6
    if np.atleast_2d(w_arr).shape[0] % 2 != 0:
        raise ValueError('the number of rows in w must be even.')

    # The kernel must be a vector: one-dimensional, 1xN, Nx1 or a scalar
    ker_arr = np.asarray(ker)
    is_vector = ker_arr.ndim <= 1 or (ker_arr.ndim == 2 and 1 in ker_arr.shape)
    if not np.issubdtype(ker_arr.dtype, np.number) or not is_vector:
        raise ValueError('ker must be a vector.')

    # An empty kernel has nothing to convolve with
    if ker_arr.size == 0:
        raise ValueError('ker must have at least one element.')
