"""
Returns a unit object of the same type as whatever is supplied.

Syntax:

    A = unit_like(A)

Parameters:

    A - a full or sparse square matrix, or a tensor train
        representation of a square matrix

Outputs:

    A - a unit matrix in the same format

Translated from @ttclass/unit_like.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/unit_like.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps

if TYPE_CHECKING:
    from spintropy import TtClass


def unit_like(
    A: TtClass | np.ndarray | sps.spmatrix,
) -> TtClass | np.ndarray | sps.spmatrix:
    """Return a unit (identity) object of the same type.

    Parameters
    ----------
    A : TtClass, np.ndarray, or scipy.sparse matrix
        The input object.

    Returns
    -------
    TtClass, np.ndarray, or scipy.sparse matrix
        An identity object with the same topology as A.
    """
    from spintropy import TtClass
    from spintropy.kernel.overloads.ttclass.sizes import sizes

    if isinstance(A, TtClass):
        # Unit tensor train of the same topology
        mode_sizes = sizes(A)
        if np.all(mode_sizes[:, 0] == mode_sizes[:, 1]):
            core = [[None] for _ in range(A.ncores)]
            for k in range(A.ncores):
                core[k][0] = np.eye(mode_sizes[k, 0]).reshape(1, mode_sizes[k, 0], mode_sizes[k, 0], 1)
            result = TtClass()
            result.coeff = np.array([1.0 + 0j])
            result.cores = core
            result.tolerance = np.array([0.0])
            return result
        else:
            raise ValueError('tensor train does not represent a square matrix.')

    elif isinstance(A, np.ndarray) and A.ndim == 2 and A.shape[0] == A.shape[1]:
        if sps.issparse(A):
            # Unit sparse matrix of the same dimension
            return sps.eye(A.shape[0], format='csc')
        else:
            # Unit dense matrix of the same dimension
            return np.eye(A.shape[0])

    elif sps.issparse(A):
        if A.shape[0] == A.shape[1]:
            return sps.eye(A.shape[0], format=A.format)
        else:
            raise ValueError('the input is not a square matrix or a representation thereof.')

    else:
        raise ValueError('the input is not a square matrix or a representation thereof.')
