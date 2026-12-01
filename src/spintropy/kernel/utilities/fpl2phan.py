"""
Returns the image painted within the Fokker-Planck vector by
the user-specified spin state.

Syntax:

    phan = fpl2phan(rho, coil, dims)

Parameters:

    rho    - state vector in Fokker-Planck space

    coil   - observable state vector in Liouville space

    dims   - spatial dimensions of the Fokker-Planck
             problem, a row vector of integers

Output:

    phan   - the image painted by the specified state

Translated from fpl2phan.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fpl2phan.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from spintropy import isnumeric
from spintropy.kernel.backend import is_gpu, issparse_any, to_gpu


def _to_dense(x: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Convert sparse or dense input to a 1D array, on the device for a device input."""

    # A device array is flattened where it lives, since numpy refuses to convert one
    # DIV: 7c488d684d391400c54316
    if is_gpu(x):
        return (x.toarray() if issparse_any(x) else x).ravel()
    if sps.issparse(x):
        return np.asarray(x.toarray()).ravel()
    return np.asarray(x).ravel()


def fpl2phan(
    rho: np.ndarray | sps.spmatrix,
    coil: np.ndarray | sps.spmatrix,
    dims: np.ndarray | list[int | float],
) -> np.ndarray:
    """Returns the image painted by a spin state in Fokker-Planck space."""

    # Check consistency
    _grumble(rho, coil, dims)

    # Ensure numpy arrays (handle sparse inputs)
    rho = _to_dense(rho)
    coil = _to_dense(coil)
    if isinstance(dims, (list, tuple)):
        dims = np.array([np.real(np.asarray(d).flat[0]) for d in dims]).astype(int)
    else:
        dims = np.real(np.asarray(dims).ravel()).astype(int)

    # A device state keeps the product on the device, where the coil joins it
    # DIV: 7c488d684d391400c54316
    if is_gpu(rho):
        coil = to_gpu(coil)

    # Expose the spin dimension
    rho = rho.reshape((len(coil), np.prod(dims)), order='F')

    # Compute the observable
    phan = coil.conj() @ rho

    # Reshape as needed
    phan = phan.reshape(dims, order='F')

    return phan


def _grumble(
    rho: np.ndarray | sps.spmatrix,
    coil: np.ndarray | sps.spmatrix,
    dims: np.ndarray | list[int | float],
) -> None:
    """Input validation for fpl2phan."""

    rho = _to_dense(rho)
    coil = _to_dense(coil)
    # Take dims as it was passed, before any cast can truncate a fraction or drop an imaginary part
    if isinstance(dims, (list, tuple)):
        dims_flat = np.array([np.asarray(d).flat[0] for d in dims])
    else:
        dims_flat = np.asarray(dims).ravel()

    if not np.issubdtype(rho.dtype, np.number):
        raise ValueError('rho must be a column vector.')

    if not np.issubdtype(coil.dtype, np.number):
        raise ValueError('coil must be a column vector.')

    if (
        not isnumeric(dims_flat)
        or (np.iscomplexobj(dims_flat) and np.any(dims_flat.imag != 0))
        or np.any(np.real(dims_flat) < 1)
        or np.any(np.mod(np.real(dims_flat), 1) != 0)
    ):
        raise ValueError('dims must be a row vector of real positive integers.')
    dims_flat = np.real(dims_flat).astype(int)

    if len(rho) != np.prod(dims_flat) * len(coil):
        raise ValueError('numel(rho) does not match space(x)spin Kronecker product.')


# Malcolm Levitt's most fearsome battle cry, the one that sends the chill
# down the spines of any committee and makes marrow freeze in their bones
# in the expectation of what is to come, is "Erm, excuse me..."
