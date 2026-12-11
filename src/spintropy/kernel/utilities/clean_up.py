"""
Array clean-up utility. Drops non-zero elements with magnitude below
the user-specified tolerance and converts between sparse and full
storage depending on the density of non-zeroes in the array. Syntax:

    a = clean_up(spin_system, a, nonzero_tol)

Parameters:

    a            - a numerical array (dense ndarray or scipy sparse),
                   a Polyadic, an Opium, or a list thereof

    nonzero_tol  - nonzero tolerance

Outputs:

    a            - cleaned-up array

Translated from clean_up.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    alex_nevzorov@ncsu.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=clean_up.m

"""

from __future__ import annotations

import copy

import numpy as np
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.backend import get_backend, is_gpu, issparse_any


def _round_half_away(a, xp=np):
    """Round half away from zero, the way MATLAB round() does.

    numpy and cupy round() use banker's rounding (ties to even), so a value
    landing exactly on a half-grid-point of the clean-up tolerance grid would
    be snapped to a DIFFERENT grid point (round(2.5) is 2 in numpy, 3 in
    MATLAB). Complex arrays are rounded component-wise, matching MATLAB.
    Sparse input is rounded through its .data buffer, so sparsity is
    preserved -- implicit zeros round to zero either way.

    Two traps are deliberately avoided here.

    1. np.matrix. `sign(a) * floor(...)` is element-wise on an ndarray but
       MATRIX MULTIPLICATION on a np.matrix, which scipy's .todense()
       returns. Matrices are converted, rounded and converted back.

    2. floor(|x| + 0.5) is NOT exact. round(0.49999999999999994) is 0, but
       0.49999999999999994 + 0.5 rounds up to exactly 1.0, so the floor
       gives 1. This version never adds 0.5: it takes numpy's round, which
       already rounds correctly everywhere except exact ties, and corrects
       only the ties. The tie test is on |a| rather than a, because for
       a = -0.49999999999999994 the expression a - floor(a) evaluates to
       exactly 0.5 and would misclassify it.
    """
    if issparse_any(a):
        out = a.copy()
        out.data = _round_half_away(out.data, xp)
        return out
    if isinstance(a, np.matrix):
        return np.asmatrix(_round_half_away(np.asarray(a), xp))
    if xp.iscomplexobj(a):
        return _round_half_away(a.real, xp) + 1j * _round_half_away(a.imag, xp)
    mag = xp.abs(a)
    flo = xp.floor(mag)
    tie = xp.equal(xp.subtract(mag, flo), 0.5)
    mag = xp.where(tie, xp.add(flo, 1.0), xp.round(mag))
    return xp.copysign(mag, a)


def clean_up(
    spin_system: dict,
    a: np.ndarray | sps.spmatrix | Polyadic | Opium | complex | list,
    nonzero_tol: int | float | np.integer | np.floating,
) -> np.ndarray | sps.spmatrix | Polyadic | Opium | complex | list:
    """Cleans up numerical arrays by dropping small elements and
    converting between sparse and dense storage as appropriate.

    Parameters
    ----------
    spin_system : dict
        Spinach data object containing tolerance and system settings.
    a : ndarray, scipy sparse matrix, CuPy array, Polyadic, Opium, or list thereof
        The array to clean up. An Opium is returned as it is, and a Polyadic
        is returned with its prefixes, suffixes and cores cleaned up.
    nonzero_tol : float
        Elements with magnitude below this tolerance are dropped.

    Returns
    -------
    ndarray, scipy sparse matrix, CuPy array, Polyadic, or Opium
        The cleaned-up array.
    """

    # Skip implicit identities
    if isinstance(a, Opium):
        return a

    # Skip if disabled
    if nonzero_tol == 0 or np.isnan(nonzero_tol):
        return a

    # Process lists recursively
    if isinstance(a, list):
        for n in range(len(a)):
            a[n] = clean_up(spin_system, a[n], nonzero_tol)
        return a

    # Process polyadics recursively
    if isinstance(a, Polyadic):
        a = copy.deepcopy(a)
        for n in range(len(a.prefix)):
            a.prefix[n] = clean_up(spin_system, a.prefix[n], nonzero_tol)
        for n in range(len(a.suffix)):
            a.suffix[n] = clean_up(spin_system, a.suffix[n], nonzero_tol)
        for n in range(len(a.cores)):
            for k in range(len(a.cores[n])):
                if not callable(a.cores[n][k]):
                    a.cores[n][k] = clean_up(spin_system, a.cores[n][k], nonzero_tol)
        return a

    # Check consistency
    _grumble(a, nonzero_tol)

    # GPU path: use CuPy-compatible operations
    if is_gpu(a):
        return _clean_up_gpu(spin_system, a, nonzero_tol)

    # CPU path
    if 'clean-up' not in spin_system.get('sys', {}).get('disable', []):
        # Use the generic method: round to tolerance grid
        a = nonzero_tol * _round_half_away((1.0 / nonzero_tol) * a)

        # Eliminate explicit zeros from sparse matrices
        if sps.issparse(a):
            a.eliminate_zeros()

        # A small non-zero matrix should always be dense
        if sps.issparse(a) and (a.nnz > 0):
            small_matrix = spin_system['tols']['small_matrix']
            if any(d < small_matrix for d in a.shape):
                a = a.toarray()

        # A big sparse matrix with too many non-zeros should be dense
        if sps.issparse(a):
            dense_threshold = spin_system['tols']['dense_matrix']
            if a.nnz / np.prod(a.shape) > dense_threshold:
                a = a.toarray()

        # A big dense matrix with too few non-zeros should be sparse
        if isinstance(a, np.ndarray) and a.ndim == 2:
            small_matrix = spin_system['tols']['small_matrix']
            dense_threshold = spin_system['tols']['dense_matrix']
            nnz_count = np.count_nonzero(a)
            if nnz_count / a.size < dense_threshold and all(d > small_matrix for d in a.shape):
                a = sps.csc_matrix(a)

    return a


def _clean_up_gpu(spin_system: dict, a, nonzero_tol: int | float | np.integer | np.floating):
    """GPU-compatible clean_up using CuPy operations.

    Performs element truncation and sparse cleanup on GPU arrays
    without transferring data to CPU. Sparse-to-dense and dense-to-
    sparse conversions use the auto_densify threshold but do not
    convert to CPU sparse formats.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    a : CuPy array (dense or sparse)
        The array to clean up.
    nonzero_tol : float
        Elements with magnitude below this tolerance are dropped.

    Returns
    -------
    CuPy array (dense or sparse)
        The cleaned-up array.
    """
    bk = get_backend()
    xp = bk.xp

    if 'clean-up' not in spin_system.get('sys', {}).get('disable', []):
        # Round to tolerance grid, half away from zero, in a CuPy-compatible way
        a = nonzero_tol * _round_half_away((1.0 / nonzero_tol) * a, xp)

        # Eliminate explicit zeros from sparse matrices
        if bk.issparse_any(a):
            a.eliminate_zeros()

        # Auto-densify if density exceeds threshold
        dense_threshold = spin_system['tols']['dense_matrix']
        a = bk.auto_densify(a, dense_threshold)

    return a


def _grumble(a: np.ndarray | sps.spmatrix | complex, nonzero_tol: int | float | np.integer | np.floating) -> None:
    """Consistency enforcement for clean_up inputs.

    Parameters
    ----------
    a : ndarray, scipy sparse matrix, CuPy array, or a number
        Must be numeric.
    nonzero_tol : float
        Must be a positive real scalar.
    """
    bk = get_backend()

    # Validate that a is numeric (accept CPU or GPU arrays, and numbers but not logicals)
    is_number = isinstance(a, (int, float, complex, np.number)) and not isinstance(a, bool)
    if not (isinstance(a, np.ndarray) or sps.issparse(a) or bk.is_gpu(a) or is_number):
        raise ValueError('A must be numeric.')

    # Validate nonzero_tol
    if not np.isscalar(nonzero_tol):
        raise ValueError('the tolerance parameter must be numeric.')
    if not np.isreal(nonzero_tol) or np.size(nonzero_tol) != 1 or nonzero_tol <= 0:
        raise ValueError('nonzero_tol parameter must be a positive real number.')
