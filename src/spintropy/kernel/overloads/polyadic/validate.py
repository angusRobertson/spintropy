"""
Checks the internal structure of a polyadic object and raises an
error if the object does not meet expectations. Syntax:

    validate(p)

Parameters:

    p  - a Polyadic object

Translated from @polyadic/validate.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/validate.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps
import warnings

if TYPE_CHECKING:
    from spintropy import Polyadic


def validate(p: Polyadic) -> None:
    """Check the internal structure of a Polyadic object.

    Parameters
    ----------
    p : Polyadic
        A Polyadic object to validate.

    Raises
    ------
    ValueError
        If the object structure is inconsistent.
    """
    from spintropy import Polyadic

    # Check the type
    if not isinstance(p, Polyadic):
        raise ValueError('this object is not a Polyadic.')

    # Check core array, level 1
    if not isinstance(p.cores, list):
        raise ValueError('p.cores must be a list.')

    # Check prefix and suffix arrays, level 1
    if not isinstance(p.prefix, list):
        raise ValueError('p.prefix must be a list.')
    if not isinstance(p.suffix, list):
        raise ValueError('p.suffix must be a list.')

    # Check core array, level 2
    for n in range(len(p.cores)):
        if not isinstance(p.cores[n], list):
            raise ValueError('p.cores structure must be [[numeric,...],...]')
        for k in range(len(p.cores[n])):
            if not _is_numeric(p.cores[n][k]) and not callable(p.cores[n][k]):
                raise ValueError('p.cores structure must be [[numeric,...],...]')
            if isinstance(p.cores[n][k], Polyadic):
                validate(p.cores[n][k])

    # Check prefix and suffix arrays, level 2
    for n in range(len(p.prefix)):
        if not _is_numeric(p.prefix[n]):
            raise ValueError('all elements of p.prefix must be numeric.')
        if isinstance(p.prefix[n], Polyadic):
            validate(p.prefix[n])
    for n in range(len(p.suffix)):
        if not _is_numeric(p.suffix[n]):
            raise ValueError('all elements of p.suffix must be numeric.')
        if isinstance(p.suffix[n], Polyadic):
            validate(p.suffix[n])

    # Check core dimensions
    num_cores = len(p.cores)
    core_dims = np.zeros((num_cores, 2), dtype=int)
    for n in range(num_cores):
        dims = list(p.core_dims[n])
        for k in range(len(dims)):
            if dims[k] is None:
                dims[k] = _get_shape(p.cores[n][k])
        nrows_list = [dims[k][0] for k in range(len(dims))]
        ncols_list = [dims[k][1] for k in range(len(dims))]
        core_dims[n, 0] = int(np.prod(nrows_list))
        core_dims[n, 1] = int(np.prod(ncols_list))
    if not (np.all(core_dims[:, 0] == core_dims[0, 0]) and np.all(core_dims[:, 1] == core_dims[0, 1])):
        raise ValueError('terms in the buffered sum have different dimensions.')

    # Check prefix and suffix dimensions
    if len(p.prefix) > 0 and _get_shape(p.prefix[-1])[1] != core_dims[0, 0]:
        raise ValueError('inconsistent dimensions in prefix-core product.')
    if len(p.suffix) > 0 and _get_shape(p.suffix[0])[0] != core_dims[0, 1]:
        raise ValueError('inconsistent dimensions in core-suffix product.')
    if len(p.prefix) > 1:
        for n in range(len(p.prefix) - 1):
            if _get_shape(p.prefix[n])[1] != _get_shape(p.prefix[n + 1])[0]:
                raise ValueError('inconsistent dimensions in the prefix sequence.')
    if len(p.suffix) > 1:
        for n in range(len(p.suffix) - 1):
            if _get_shape(p.suffix[n])[1] != _get_shape(p.suffix[n + 1])[0]:
                raise ValueError('inconsistent dimensions in the suffix sequence.')

    # Check the number of terms
    if len(p.cores) > 100:
        warnings.warn('WARNING - a polyadic sum with over 100 terms.')
    if len(p.prefix) > 100:
        warnings.warn('WARNING - a prefix sequence with over 100 terms.')
    if len(p.suffix) > 100:
        warnings.warn('WARNING - a suffix sequence with over 100 terms.')


def _is_numeric(obj: object) -> bool:
    """Check if an object is numeric (ndarray, sparse, scalar, Polyadic, or Opium)."""
    from spintropy import Polyadic, Opium

    if isinstance(obj, (Polyadic, Opium)):
        return True
    if isinstance(obj, (np.ndarray, np.generic)):
        return True
    if sps.issparse(obj):
        return True
    if isinstance(obj, (int, float, complex)):
        return True
    return False


def _get_shape(obj: np.ndarray | sps.spmatrix | Polyadic | complex) -> tuple[int, int]:
    """Get the shape of a numeric object or Polyadic."""
    from spintropy import Polyadic

    if isinstance(obj, Polyadic):
        from spintropy.kernel.overloads.polyadic.size import size as psize

        return tuple(psize(obj))
    if len(getattr(obj, 'shape', ())) > 0:
        return obj.shape
    # Scalar
    return (1, 1)
