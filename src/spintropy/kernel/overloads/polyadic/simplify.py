"""
Simplifies the structure of the polyadic object by reordering buffers,
dropping inconsequential terms, and flattening nested polyadics where
possible. Syntax:

    p = simplify(p)

Parameters:

    p   - a Polyadic object

Outputs:

    p   - a Polyadic or a numeric object

Translated from @polyadic/simplify.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/simplify.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps

from spintropy import Opium

if TYPE_CHECKING:
    from spintropy import Polyadic


def simplify(p: Polyadic) -> Polyadic | sps.spmatrix | np.ndarray | complex:
    """Simplify a polyadic by removing zero terms and flattening.

    Parameters
    ----------
    p : Polyadic
        A Polyadic object.

    Returns
    -------
    Polyadic or scipy.sparse.spmatrix
        Simplified representation. May return a sparse zero matrix
        if the polyadic reduces to zero.
    """
    from spintropy import Polyadic
    from spintropy.kernel.overloads.polyadic.mtimes import _as_single, _holds_single, mtimes
    from spintropy.kernel.overloads.polyadic.size import size as psize

    # Check consistency
    if not isinstance(p, Polyadic):
        raise ValueError('p must be a Polyadic.')

    # Get size information
    dims = psize(p)
    nrows, ncols = dims[0], dims[1]

    # Flush trivial polyadics into all-zero sparse matrices
    if len(p.cores) == 0:
        return sps.csc_matrix((nrows, ncols))

    # Loop until static
    changes_made = True
    while changes_made:
        # Default disposition
        changes_made = False

        # Simplify prefixes
        n = 0
        while n < len(p.prefix):
            # Recursive call for polyadics
            if isinstance(p.prefix[n], Polyadic):
                p.prefix[n] = simplify(p.prefix[n])

            # A zero prefix flushes into all-zero sparse matrix
            if _nnz_element(p.prefix[n]) == 0:
                return sps.csc_matrix((nrows, ncols))

            # Drop unit prefixes
            if _check_iseye(p.prefix[n]):
                p.prefix.pop(n)
                changes_made = True
                continue

            # Absorb opium prefixes
            if isinstance(p.prefix[n], Opium):
                coeff = p.prefix[n].coeff
                p.prefix.pop(n)
                return mtimes(coeff, p)

            # Absorb scalar prefixes
            if _is_scalar(p.prefix[n]):
                coeff = _get_scalar(p.prefix[n])
                p.prefix.pop(n)
                return mtimes(coeff, p)

            n += 1

        # Simplify suffixes
        n = 0
        while n < len(p.suffix):
            # Recursive call for polyadics
            if isinstance(p.suffix[n], Polyadic):
                p.suffix[n] = simplify(p.suffix[n])

            # A zero suffix flushes into all-zero sparse matrix
            if _nnz_element(p.suffix[n]) == 0:
                return sps.csc_matrix((nrows, ncols))

            # Drop unit suffixes
            if _check_iseye(p.suffix[n]):
                p.suffix.pop(n)
                changes_made = True
                continue

            # Absorb opium suffixes
            if isinstance(p.suffix[n], Opium):
                coeff = p.suffix[n].coeff
                p.suffix.pop(n)
                return mtimes(coeff, p)

            # Absorb scalar suffixes
            if _is_scalar(p.suffix[n]):
                coeff = _get_scalar(p.suffix[n])
                p.suffix.pop(n)
                return mtimes(coeff, p)

            n += 1

        # Over sum terms
        n = 0
        while n < len(p.cores):
            # Over Kronecker cores
            k = 0
            term_killed = False
            while k < len(p.cores[n]):
                # Recursive call for polyadics
                if isinstance(p.cores[n][k], Polyadic):
                    # First simplify the polyadic
                    p.cores[n][k] = simplify(p.cores[n][k])

                    # Single-core nested polyadics
                    if (
                        isinstance(p.cores[n][k], Polyadic)
                        and len(p.cores[n][k].prefix) == 0
                        and len(p.cores[n][k].suffix) == 0
                        and len(p.cores[n][k].cores) == 1
                    ):
                        # Elevate the singleton core and its metadata
                        nested = p.cores[n][k]
                        p.core_dims[n] = p.core_dims[n][:k] + nested.core_dims[0] + p.core_dims[n][k + 1 :]
                        p.core_adj[n] = p.core_adj[n][:k] + nested.core_adj[0] + p.core_adj[n][k + 1 :]
                        p.cores[n] = p.cores[n][:k] + nested.cores[0] + p.cores[n][k + 1 :]
                        changes_made = True
                        continue

                # Opaque actions cannot be tested for zero or identity
                if callable(p.cores[n][k]):
                    k += 1
                    continue

                # A zero core kills the term
                if _nnz_element(p.cores[n][k]) == 0:
                    p.cores.pop(n)
                    p.core_dims.pop(n)
                    p.core_adj.pop(n)
                    changes_made = True
                    term_killed = True
                    break

                # Replace unit cores by opia
                if not isinstance(p.cores[n][k], Opium) and _check_iseye(p.cores[n][k]):
                    core_dim = p.cores[n][k].shape[0] if np.ndim(p.cores[n][k]) > 0 else 1
                    p.cores[n][k] = Opium(core_dim, 1)
                    changes_made = True

                k += 1

            if term_killed:
                continue
            n += 1

        # Kron up adjacent opia
        for n in range(len(p.cores)):
            k = 0
            while k < len(p.cores[n]) - 1:
                if isinstance(p.cores[n][k], Opium) and isinstance(p.cores[n][k + 1], Opium):
                    # Kronecker product of two opia
                    merged = Opium(
                        p.cores[n][k].dim * p.cores[n][k + 1].dim,
                        p.cores[n][k].coeff * p.cores[n][k + 1].coeff,
                    )

                    # A single-precision coefficient on either side leaves the merged coefficient single precision
                    # KEEP: 45978abd28212bdd6496b8
                    if _holds_single(p.cores[n][k]) or _holds_single(p.cores[n][k + 1]):
                        merged = _as_single(merged)

                    p.cores[n][k] = merged
                    p.cores[n].pop(k + 1)
                    p.core_dims[n].pop(k + 1)
                    p.core_adj[n].pop(k + 1)
                    changes_made = True
                    break
                k += 1

        # If no terms left, into all-zero sparse matrix
        if len(p.cores) == 0:
            return sps.csc_matrix((nrows, ncols))

    # Matricise single-core polyadics
    if (
        isinstance(p, Polyadic)
        and len(p.prefix) == 0
        and len(p.suffix) == 0
        and len(p.cores) == 1
        and len(p.cores[0]) == 1
        and not callable(p.cores[0][0])
    ):
        return p.cores[0][0]

    return p


def _nnz_element(obj: np.ndarray | sps.spmatrix | Polyadic | complex) -> int:
    """Count non-zeros in a single element."""
    from spintropy import Polyadic
    from spintropy.kernel.overloads.polyadic.nnz import _sparse_nonzeros, nnz

    if isinstance(obj, Polyadic):
        return nnz(obj)

    # An opium counts its own non-zeros
    if isinstance(obj, Opium):
        return obj.nnz()

    # A sparse matrix counts its non-zero elements, not the entries SciPy stores
    if sps.issparse(obj):
        return _sparse_nonzeros(obj)
    if isinstance(obj, np.ndarray):
        return int(np.count_nonzero(obj))
    return 0 if obj == 0 else 1


def _check_iseye(obj: np.ndarray | sps.spmatrix | Polyadic | complex) -> bool:
    """Check if an object is an identity matrix."""
    from spintropy import Polyadic

    if isinstance(obj, Polyadic):
        return False

    # An opium answers through its own method
    if isinstance(obj, Opium):
        return obj.iseye()

    # A numeric scalar is the identity when it equals one, a case iseye() itself refuses
    # BUG: 40f6dd56af9393ffdfa9f5
    if np.ndim(obj) == 0 and np.issubdtype(np.asarray(obj).dtype, np.number):
        return bool(obj == 1)

    from spintropy import iseye

    try:
        return iseye(obj)
    except (ValueError, TypeError):
        return False


def _is_scalar(obj: object) -> bool:
    """Check if an object is a scalar: a number, a NumPy number, or a one-element array."""
    from spintropy import Polyadic

    if isinstance(obj, Polyadic):
        return False
    if isinstance(obj, (int, float, complex, np.number)):
        return True
    if isinstance(obj, np.ndarray) and obj.ndim == 0:
        return True
    if isinstance(obj, np.ndarray) and obj.shape == (1, 1):
        return True
    # BUG: 838e654f5a752b19a07976
    return False


def _get_scalar(obj: np.ndarray | complex) -> complex | np.generic:
    """The number a scalar affix holds, a one-element array's in the array's own data type."""

    # A one-element array hands on its number as a NumPy number of the array's type
    # KEEP: cbf880b59098d69b4e7e68
    if isinstance(obj, np.ndarray):
        return obj.reshape(-1)[0]
    return obj
