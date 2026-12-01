"""
FIR convolution kernel estimation from input and output signal
samples. Syntax:

    h = kernelest(x, y, ker_len, method, align, lam)

Parameters:

    x        - input samples on a uniform grid

    y        - output samples on the same grid

    ker_len  - kernel length (number of taps)

    method   - 'backslash' (default) | 'pinv' | 'svd' | 'tikh'

    align    - 'causal' (default) or 'same' output alignment

    lam      - Tikhonov parameter for 'tikh' (optional)

Outputs:

    h        - estimated convolution kernel

Translated from kernelest.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kernelest.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def kernelest(
    x: np.ndarray | list | int | float | complex | np.number,
    y: np.ndarray | list | int | float | complex | np.number,
    ker_len: int | float | np.integer | np.floating | np.ndarray,
    method: str = 'backslash',
    align: str = 'causal',
    lam: int | float | np.integer | np.floating | np.ndarray = 1e-6,
) -> np.ndarray:
    """Estimate an FIR convolution kernel from input and output samples.

    Builds the causal convolution matrix of the input signal and solves the
    resulting linear system for the filter taps, by one of four solver paths.

    Parameters
    ----------
    x : numpy.ndarray
        Input samples on a uniform grid, real or complex; any vector shape is
        accepted and is linearised column-major.
    y : numpy.ndarray
        Output samples on the same grid, with the same element count as x.
    ker_len : int
        Kernel length, that is the number of filter taps; a positive integer.
    method : str
        Solver path: 'backslash', 'pinv', 'svd' or 'tikh'. Case insensitive.
    align : str
        Output alignment: 'causal' or 'same'. Case insensitive.
    lam : float
        Tikhonov regularisation parameter, used by the 'tikh' path only, but
        validated on every call, the default included.

    Returns
    -------
    h : numpy.ndarray
        Estimated convolution kernel, a one-dimensional array of ker_len taps.
    """

    # Check consistency
    _grumble(x, y, ker_len, method, align, lam)

    # Take the tap count as a plain integer, so that it can size and index arrays
    ker_len = int(np.asarray(ker_len).item())

    # Column vectors and sample count
    x = np.asarray(x).ravel(order='F')
    y = np.asarray(y).ravel(order='F')
    npts = x.size

    # Build convolution matrix
    conv_mat = sla.toeplitz(
        np.concatenate([x, np.zeros(ker_len - 1)]),
        np.concatenate([np.atleast_1d(x[0]), np.zeros(ker_len - 1)]),
    )

    # Alignment choice, case insensitive
    align_choice = align.lower()

    if align_choice == 'causal':
        # Select the first npts rows
        sys_mat = conv_mat[0:npts, :]

    elif align_choice == 'same':
        # Select the central npts rows
        # DIV: f0ffd14cc122e0af0e223d
        row_start = ker_len // 2
        sys_mat = conv_mat[row_start : (row_start + npts), :]

    else:
        # Complain and bomb out
        raise ValueError("align must be 'causal' or 'same'.")

    # Compute kernel, the method name being case insensitive
    method_choice = method.lower()

    if method_choice == 'backslash':
        # LLSq
        # DIV: 130f205bad0411bac248d2
        h = np.linalg.lstsq(sys_mat, y, rcond=None)[0]

    elif method_choice == 'pinv':
        # Pseudoinverse
        # DIV: 9401b45c7ce7cade378b66
        h = np.linalg.pinv(sys_mat, rtol=None) @ y

    elif method_choice == 'svd':
        # Truncated-SVD pseudoinverse
        # DIV: d04019fcaac71b419fe681
        u_mat, s_vals, vh_mat = np.linalg.svd(sys_mat, full_matrices=False)
        v_mat = vh_mat.conj().T

        # Invert the singular values that clear the rank tolerance, zero the rest
        s_tol = max(sys_mat.shape) * np.spacing(np.max(s_vals))
        s_inv = np.zeros(s_vals.shape)
        s_inv[s_vals > s_tol] = 1.0 / s_vals[s_vals > s_tol]

        # Apply the truncated pseudoinverse to the output samples
        h = v_mat @ (s_inv * (u_mat.conj().T @ y))

    elif method_choice == 'tikh':
        # Solve Tikhonov-regularised system
        # DIV: faad19f79edc88fa7e9db0
        h = np.linalg.solve(sys_mat.conj().T @ sys_mat + lam * np.eye(ker_len), sys_mat.conj().T @ y)

    else:
        # Complain and bomb out
        raise ValueError(f'Unknown method: {method}')

    return h


def _grumble(
    x: np.ndarray | list | int | float | complex | np.number,
    y: np.ndarray | list | int | float | complex | np.number,
    ker_len: int | float | np.integer | np.floating | np.ndarray,
    method: str,
    align: str,
    lam: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for kernelest inputs.

    Parameters
    ----------
    x : numpy.ndarray
        Must be a numeric vector.
    y : numpy.ndarray
        Must be a numeric vector with the same element count as x.
    ker_len : int
        Must be a real numeric scalar holding a positive whole number.
    method : str
        Must be a character string.
    align : str
        Must be a character string.
    lam : float
        Must be a positive real numeric scalar.
    """

    # The input samples must form a numeric vector
    # DIV: 3ba5692efc2724c4d0b0bd
    x_arr = np.asarray(x)
    if not _is_numeric(x_arr) or not _is_vector(x_arr):
        raise ValueError('x must be a numeric vector.')

    # The output samples must match the input samples element for element
    y_arr = np.asarray(y)
    if not _is_numeric(y_arr) or not _is_vector(y_arr) or y_arr.size != x_arr.size:
        raise ValueError('y must be a numeric vector with the same length as x.')

    # The tap count must be a real numeric scalar, a size-one array included
    ker_arr = np.asarray(ker_len)
    if not _is_numeric(ker_arr) or np.iscomplexobj(ker_arr) or ker_arr.size != 1:
        raise ValueError('ker_len must be a positive integer.')

    # The tap count must be a finite whole number, at least one
    ker_val = ker_arr.ravel()[0]
    if not np.isfinite(ker_val) or ker_val != int(ker_val) or ker_val < 1:
        raise ValueError('ker_len must be a positive integer.')

    # The solver selector must be a string
    if not isinstance(method, str):
        raise ValueError('method must be a character string.')

    # The alignment selector is a string on the same terms
    if not isinstance(align, str):
        raise ValueError('align must be a character string.')

    # The regularisation parameter is checked even when the solver ignores it
    lam_arr = np.asarray(lam)
    if not _is_numeric(lam_arr) or np.iscomplexobj(lam_arr) or lam_arr.size != 1 or lam_arr.ravel()[0] <= 0:
        raise ValueError('lambda must be a positive real scalar.')


def _is_numeric(array: np.ndarray) -> bool:
    """True for an array of a numeric dtype.

    The bool_, str_ and object dtypes are not subtypes of np.number, so none
    of them qualifies.
    """

    return bool(np.issubdtype(array.dtype, np.number))


def _is_vector(array: np.ndarray) -> bool:
    """True for a vector: a 1xN or Nx1 matrix, or an array of at most one dimension."""

    return array.ndim <= 1 or (array.ndim == 2 and 1 in array.shape)
