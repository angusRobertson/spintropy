"""
Computes the norm of the matrix represented by a tensor train.

Syntax:

    ttnorm = norm(ttrain, norm_type)

Parameters:

    ttrain    - a tensor train representation of a matrix

    norm_type - the type of norm required:

                norm_type=1         not available for ttclass

                norm_type=np.inf    not available for ttclass

                norm_type=2         not available for ttclass

                norm_type='fro'     returns the Frobenius norm

Outputs:

    ttnorm - a positive real number

Note: only the Frobenius norm is currently available for tensor
      trains; the other norm types raise ValueError.

Translated from @ttclass/norm.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/norm.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def norm(ttrain: TtClass, norm_type: str | int = 'fro') -> float:
    """Compute the norm of a tensor train.

    Parameters
    ----------
    ttrain : TtClass
        A tensor train object.
    norm_type : str or int
        The type of norm. Only 'fro' (Frobenius) is supported.

    Returns
    -------
    float
        The norm of the tensor train.
    """
    from spintropy.kernel.overloads.ttclass.pack import pack
    from spintropy.kernel.overloads.ttclass.ttort import ttort

    # Compute the norm
    if norm_type == 'fro':
        # Frobenius norm
        ttrain = pack(ttrain)
        ttrain, _ = ttort(ttrain, -1)
        ttnorm = abs(ttrain.coeff[0]) * np.linalg.norm(ttrain.cores[0][0].ravel(), 2)
        return float(ttnorm)

    elif norm_type == 1:
        # Maximum absolute column sum
        raise ValueError('1-norm is not available for ttclass')

    elif norm_type == np.inf:
        # Maximum absolute row sum
        raise ValueError('inf-norm is not available for ttclass')

    elif norm_type == 2:
        # Maximum absolute eigenvalue
        raise ValueError('2-norm is not available for ttclass')

    else:
        # Complain and bomb out
        raise ValueError('unrecognized norm type.')
