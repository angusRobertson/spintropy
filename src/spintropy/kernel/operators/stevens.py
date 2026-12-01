"""
Extended Stevens operators. Syntax:

                     S = stevens(mult, k, q)

Parameters:

  mult - multiplicity of the spin in question

  k    - Stevens operator rank, a non-negative
         integer

  q    - Stevens operator projection, an
         integer between -k and k

Outputs:

  S    - Stevens operator matrix

Note: for historical reasons, the definition of Stevens operators
      is irregular and must rely on explicitly stockpiled coeffi-
      cients. Only ranks smaller or equal to 12 are available.

Translated from stevens.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=stevens.m

"""

from __future__ import annotations

import numpy as np

from spintropy import pauli


# Stockpile the ugly integer coefficients (there is no systematic formula)
# _STEVENS_C[k] holds the k+1 coefficients for rank k (k = 0..12), indexed by abs(q)
_STEVENS_C = {
    0: [1],
    1: [2, 1],
    2: [4, 2, 1],
    3: [24, 6, 6, 1],
    4: [48, 24, 8, 4, 1],
    5: [480, 240, 240, 10, 10, 1],
    6: [2880, 1440, 360, 60, 12, 6, 1],
    7: [40320, 5040, 1680, 168, 168, 14, 14, 1],
    8: [80640, 40320, 40320, 6720, 672, 336, 16, 8, 1],
    9: [1451520, 725700, 725700, 60480, 60480, 864, 288, 18, 18, 1],
    10: [14515200, 7257600, 1209600, 604800, 86400, 2880, 360, 180, 20, 10, 1],
    11: [319334400, 79833600, 79833600, 13305600, 2661120, 23760, 7920, 1320, 1320, 22, 22, 1],
    12: [1916006400, 958003200, 958003200, 31933440, 3991680, 1995840, 31680, 15840, 1584, 264, 24, 12, 1],
}


def stevens(mult: int, k: int, q: int) -> np.ndarray:
    """
    Extended Stevens operator matrix.

    Parameters
    ----------
    mult : int
        Multiplicity of the spin in question (positive integer).

    k : int
        Stevens operator rank (0 to 12).

    q : int
        Stevens operator projection (-k to k).

    Returns
    -------
    s : scipy.sparse matrix or numpy.ndarray
        Stevens operator matrix.
    """

    # Check consistency
    _grumble(mult, k, q)
    mult = int(mult)
    k = int(k)
    q = int(q)

    # Get Pauli matrices
    big_l = pauli(mult)

    # Get the top state: (L+)^k
    # For k=0, L.p^0 = identity matrix
    if k == 0:
        s = big_l['u']
    else:
        s = big_l['p']
        for _ in range(k - 1):
            s = s @ big_l['p']

    # Commute down
    for _ in range(abs(q), k):
        s = big_l['m'] @ s - s @ big_l['m']

    # Distinguish odd and even indices
    if (k % 2 == 0) and (q % 2 != 0):
        # Even k, odd q
        coeff = ((-1) ** (k - q)) / _STEVENS_C[k][abs(q)] / 2
    else:
        coeff = ((-1) ** (k - q)) / _STEVENS_C[k][abs(q)]

    # Distinguish positive and negative indices
    if q >= 0:
        s = coeff * (s + s.conj().T) / 2
    else:
        s = coeff * (s - s.conj().T) / (2j)

    return s


def _grumble(mult: int, k: int, q: int) -> None:
    """Consistency enforcement for stevens inputs."""
    if not isinstance(mult, (int, float, np.integer, np.floating)):
        raise ValueError('the multiplicity must be a positive real integer.')
    if not np.isreal(mult) or not np.isscalar(mult):
        raise ValueError('the multiplicity must be a positive real integer.')
    if mult != int(mult) or mult < 0:
        raise ValueError('the multiplicity must be a positive real integer.')
    if not isinstance(k, (int, float, np.integer, np.floating)):
        raise ValueError('k must be a real integer between 0 and 12.')
    if not np.isreal(k) or not np.isfinite(k) or not np.isscalar(k):
        raise ValueError('k must be a real integer between 0 and 12.')
    if k != int(k) or k < 0 or k > 12:
        raise ValueError('k must be a real integer between 0 and 12.')
    if not isinstance(q, (int, float, np.integer, np.floating)):
        raise ValueError('q must be an integer between -k and k.')
    if not np.isreal(q) or not np.isfinite(q) or not np.isscalar(q):
        raise ValueError('q must be an integer between -k and k.')
    if q != int(q) or q < -k or q > k:
        raise ValueError('q must be an integer between -k and k.')
