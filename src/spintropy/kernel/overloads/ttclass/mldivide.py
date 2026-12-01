"""
Solves a linear system with tensor train objects. Syntax:

    x = mldivide(A, y)

Parameters:

    A - TtClass matrix

    y - TtClass vector

Outputs:

    x - TtClass vector

Note: the AMEn-solve algorithm is applied to symmetrised
      system (A'*A)*x=A'*y

Translated from @ttclass/mldivide.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/mldivide.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spintropy import TtClass


def mldivide(A: TtClass, y: TtClass) -> TtClass:
    """Solve A x = y for tensor trains using the AMEn algorithm.

    Forms the normal equations A'A x = A'y and solves them with
    the AMEn algorithm.

    Parameters
    ----------
    A : TtClass
        The tensor train matrix.
    y : TtClass
        The tensor train right-hand side.

    Returns
    -------
    TtClass
        The solution tensor train.
    """
    from spintropy import TtClass
    from spintropy.kernel.overloads.ttclass.shrink import shrink
    from spintropy.kernel.overloads.ttclass.ctranspose import ctranspose
    from spintropy.kernel.overloads.ttclass.mtimes import mtimes
    from spintropy.kernel.overloads.ttclass.amensolve import amensolve

    if isinstance(A, TtClass) and isinstance(y, TtClass):
        # Shrink the operands
        A = shrink(A)
        y = shrink(y)

        # Form a symmetrised system
        At = ctranspose(A)
        AA = shrink(mtimes(At, A))
        Ay = shrink(mtimes(At, y))

        # Solve it with AMEn algorithm
        x = amensolve(AA, Ay, 1e-6)

        return x

    else:
        # Complain and bomb out
        raise ValueError('both arguments should be tensor trains.')
