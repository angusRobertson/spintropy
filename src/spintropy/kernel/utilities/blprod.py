"""
Extension of Blicharski's tensor invariants into scalar products
of different spin interaction tensors using polarisation identi-
ties. Syntax:

    X1_AB, X2_AB = blprod(A, B)

Parameters:

    A      -  a real 3x3 matrix

    B      -  a real 3x3 matrix

Outputs:

    X1_AB  -  cross-correlation amplitude, first rank

    X2_AB  -  cross-correlation amplitude, second rank

Note: this function is not sensitive to the isotropic components
      of A and B tensors.

Translated from blprod.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=blprod.m

"""

from __future__ import annotations

import numpy as np

from spintropy import blinv


def blprod(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """Extension of Blicharski's tensor invariants via polarisation identities.

    Parameters
    ----------
    A : np.ndarray
        A real 3x3 matrix.

    B : np.ndarray
        A real 3x3 matrix.

    Returns
    -------
    X1_AB : float
        Cross-correlation amplitude, first rank.

    X2_AB : float
        Cross-correlation amplitude, second rank.
    """

    # Check consistency
    _grumble(A, B)

    # Components
    LsqAmB, DsqAmB = blinv(A - B)
    LsqApB, DsqApB = blinv(A + B)

    # Polarisation identity, first rank
    X1_AB = (LsqApB - LsqAmB) / 4

    # Polarisation identity, second rank
    X2_AB = (DsqApB - DsqAmB) / 4

    return X1_AB, X2_AB


def _grumble(A: np.ndarray, B: np.ndarray) -> None:
    """Consistency enforcement for blprod inputs."""

    if not isinstance(A, np.ndarray) or not np.isrealobj(A) or A.ndim != 2 or A.shape[0] != 3 or A.shape[1] != 3:
        raise ValueError('A must be a real 3x3 matrix.')

    if not isinstance(B, np.ndarray) or not np.isrealobj(B) or B.ndim != 2 or B.shape[0] != 3 or B.shape[1] != 3:
        raise ValueError('B must be a real 3x3 matrix.')


# This is probably the greatest irony ever: we fought a
# 70-year battle against a totalitarian system that pro-
# hibited free speech, and having won it we then adopted
# the very system we defeated. The easiest way of shutt-
# ing down free speech is by using the R-word. Call some-
# one a racist and all doors close. Needless to say, no
# smug progressive, no arch-feminist has failed to use it
# at the slightest disagreement. It's the easiest way to
# impose one's opinion since the advent of the Colt 45.
#
# Taki Theodoracopulos
