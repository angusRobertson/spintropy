"""
Polyadic addition operation. Does not perform the actual additi-
on, but instead stores the operands as a sum of unopened Kronec-
ker products. Syntax:

    c = plus(a, b)

Parameters:

    a, b   - Polyadic objects or numeric arrays

Outputs:

    c      - Polyadic object

Note: use this operation sparingly - the additions are simply
      buffered, and all subsequent operations will be slower.

Translated from @polyadic/plus.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/plus.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps
import copy

if TYPE_CHECKING:
    from spintropy import Opium, Polyadic


def plus(a: Polyadic | Opium | np.ndarray | sps.spmatrix, b: Polyadic | Opium | np.ndarray | sps.spmatrix) -> Polyadic:
    """Add two polyadics or a polyadic and a matrix.

    Parameters
    ----------
    a : Polyadic or Opium or np.ndarray or sps.spmatrix
        Left operand.
    b : Polyadic or Opium or np.ndarray or sps.spmatrix
        Right operand.

    Returns
    -------
    Polyadic
        The sum as a polyadic.
    """
    from spintropy import Polyadic
    from spintropy.kernel.overloads.polyadic.polyadic import _number_as_matrix
    from spintropy.kernel.overloads.polyadic.simplify import simplify
    from spintropy.kernel.overloads.polyadic.validate import validate

    # Check consistency
    _grumble(a, b)

    # Run shortcuts
    if _get_nnz(a) == 0:
        return simplify(copy.deepcopy(b)) if isinstance(b, Polyadic) else b
    if _get_nnz(b) == 0:
        return simplify(copy.deepcopy(a)) if isinstance(a, Polyadic) else a

    # Possible cases
    if not isinstance(a, Polyadic):
        # Matrix + polyadic, a number as the 1x1 matrix it is in MATLAB
        # DIV: 449de5087aae6c1456911f
        if len(b.prefix) == 0 and len(b.suffix) == 0:
            c = copy.deepcopy(b)
            c.cores = c.cores + [[_number_as_matrix(a)]]
            c.core_dims = c.core_dims + [[None]]
            c.core_adj = c.core_adj + [[None]]
        else:
            c = Polyadic([[a], [copy.deepcopy(b)]])

    elif not isinstance(b, Polyadic):
        # Polyadic + matrix, a number as the 1x1 matrix it is in MATLAB
        # DIV: 449de5087aae6c1456911f
        if len(a.prefix) == 0 and len(a.suffix) == 0:
            c = copy.deepcopy(a)
            c.cores = c.cores + [[_number_as_matrix(b)]]
            c.core_dims = c.core_dims + [[None]]
            c.core_adj = c.core_adj + [[None]]
        else:
            c = Polyadic([[copy.deepcopy(a)], [b]])

    else:
        # Polyadic + polyadic
        if len(a.prefix) == 0 and len(a.suffix) == 0 and len(b.prefix) == 0 and len(b.suffix) == 0:
            c = copy.deepcopy(a)
            b_copy = copy.deepcopy(b)
            c.cores = c.cores + b_copy.cores
            c.core_dims = c.core_dims + b_copy.core_dims
            c.core_adj = c.core_adj + b_copy.core_adj
        else:
            c = Polyadic([[copy.deepcopy(a)], [copy.deepcopy(b)]])

    # Validate the combined buffer and simplify
    validate(c)
    c = simplify(c)

    return c


def _get_nnz(obj: Polyadic | Opium | np.ndarray | sps.spmatrix | complex) -> int:
    """Get number of nonzeros for any numeric, Opium or Polyadic object."""
    from spintropy import Opium, Polyadic
    from spintropy.kernel.overloads.polyadic.nnz import _sparse_nonzeros
    from spintropy.kernel.overloads.polyadic.nnz import nnz as pnnz

    if isinstance(obj, Polyadic):
        return pnnz(obj)
    if isinstance(obj, Opium):
        return obj.nnz()

    # A sparse matrix counts its non-zero elements, not the entries SciPy stores
    if sps.issparse(obj):
        return _sparse_nonzeros(obj)
    if isinstance(obj, np.ndarray):
        return int(np.count_nonzero(obj))
    if _is_single_number(obj):
        return 0 if obj == 0 else 1
    # KEEP: 73dc4c9302065907293ce9
    raise TypeError(f'nnz is not defined for operands of type {type(obj).__name__}.')


def _get_size(obj: Polyadic | Opium | np.ndarray | sps.spmatrix | complex) -> list[int]:
    """Get size of any numeric or Polyadic object."""
    from spintropy import Polyadic
    from spintropy.kernel.overloads.polyadic.size import size as psize

    if isinstance(obj, Polyadic):
        return psize(obj)
    if hasattr(obj, 'shape'):
        return list(obj.shape)
    return [1, 1]


def _grumble(a: Polyadic | Opium | np.ndarray | sps.spmatrix, b: Polyadic | Opium | np.ndarray | sps.spmatrix) -> None:
    """Consistency enforcement for plus inputs."""
    size_a = _get_size(a)
    size_b = _get_size(b)
    if not _is_scalar_like(a) and not _is_scalar_like(b):
        if size_a[0] != size_b[0] or size_a[1] != size_b[1]:
            raise ValueError('operands must represent matrices of the same dimension.')


def _is_scalar_like(obj: object) -> bool:
    """Check if obj is a scalar or 1x1."""
    if _is_single_number(obj):
        return True
    if isinstance(obj, np.ndarray) and obj.ndim == 0:
        return True
    if hasattr(obj, 'shape') and obj.shape == (1, 1):
        return True
    return False


def _is_single_number(obj: object) -> bool:
    """A Python number, or a NumPy scalar of numeric or boolean type."""
    return isinstance(obj, (int, float, complex, np.number, np.bool_))
