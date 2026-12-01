"""
Blicharski's relaxation theory invariants, as given by Equations
20-21 in http://doi.org/10.1515/zna-1972-1012, with an error and
a typo corrected in Equation 21. Syntax:

    Lsq, Dsq = blinv(A)

where A is the interaction matrix. This function is not sensitive
to the trace of the matrix. Parameters:

    A   -   a real 3x3 matrix

Outputs:

    Lsq -   first rank invariant

    Dsq -   second rank invariant

Translated from blinv.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=blinv.m

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation


@add_citation('Blicharski1972', 'Chemical shift anisotropy relaxation theory')
def blinv(A: np.ndarray) -> tuple[float, float]:
    """Blicharski's relaxation theory invariants.

    Parameters
    ----------
    A : np.ndarray
        A real 3x3 matrix.

    Returns
    -------
    Lsq : float
        First rank invariant.

    Dsq : float
        Second rank invariant.
    """

    # Check consistency
    _grumble(A)

    # First rank invariant
    Lsq = (A[0, 1] - A[1, 0]) ** 2 + (A[0, 2] - A[2, 0]) ** 2 + (A[1, 2] - A[2, 1]) ** 2

    # Second rank invariant
    Dsq = (
        A[0, 0] ** 2
        + A[1, 1] ** 2
        + A[2, 2] ** 2
        - A[0, 0] * A[1, 1]
        - A[0, 0] * A[2, 2]
        - A[1, 1] * A[2, 2]
        + (3 / 4) * ((A[0, 1] + A[1, 0]) ** 2 + (A[0, 2] + A[2, 0]) ** 2 + (A[1, 2] + A[2, 1]) ** 2)
    )

    return Lsq, Dsq


def _grumble(A: np.ndarray) -> None:
    """Consistency enforcement for blinv inputs."""

    if not isinstance(A, np.ndarray) or not np.isrealobj(A) or A.ndim != 2 or A.shape[0] != 3 or A.shape[1] != 3:
        raise ValueError('A must be a real 3x3 matrix.')


# His fight came to an abrupt end with the realisation that truth is ir-
# relevant, and all that matters in society is belief. Those that see the
# truth outside accepted beliefs can suffer in silence or cry out in fu-
# tility one last time before they disappear.
#
# Tides of Numenera, a computer game
