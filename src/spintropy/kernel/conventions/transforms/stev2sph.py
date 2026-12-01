"""
Transforms the coefficients in front of Stevens operators,
as produced by stevens.py, into the coefficients before the irreducible
spherical tensor operators, as produced by irr_sph_ten.py. Works up to
12th spherical rank. Source for ranks up to 6:

    http://dx.doi.org/10.1088/0022-3719/18/7/009

Syntax:

    Bkq_out = stev2sph(k, Bkq)

Parameters:

    k     - the spherical rank in question (integer, 1 to 12)

    Bkq   - a column of 2k+1 real coefficients in front of
            Stevens operators, in increasing order of
            projections

Outputs:

    Bkq_out - a column of 2k+1 complex coefficients in front
              of irreducible spherical tensor operators, in
              decreasing order of projections

Note: the squared scaling factors for ranks 7 to 12 are exact
      rationals computed from the integer coefficient table of
      stevens.py (Ryabov, J. Magn. Reson. 140, 141 (1999)) and
      the normalisation of irr_sph_ten.py: 2^(k-2)*P(k,q)/C(k,q)^2
      for q>0 and 2^k*P(k,0)/C(k,0)^2 for q=0, where P(k,q) is
      the product of (k+p)(k-p+1) over p from q+1 to k, C(k,q)
      is the stevens.py coefficient (doubled for even k and odd q),
      and the same expression reproduces the published ranks 1
      to 6. The Ryabov table has a cluster of large primes at
      rank 9 projections 1 and 2, hence the denominators there.

Translated from stev2sph.m

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=stev2sph.m

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation


@add_citation('Rudowicz1985', 'Stevens operator to spherical tensor transforms')
@add_citation('Ryabov1999', 'Stevens operator integer coefficient table')
def stev2sph(k: int, Bkq: list | np.ndarray) -> np.ndarray:
    """Transforms Stevens operator coefficients into irreducible
    spherical tensor operator coefficients."""

    # Check consistency
    _grumble(k, Bkq)

    # Use the rank as an integer
    # DIV: e52b0bcd728842e0021f3c
    k = int(k)

    # Ensure Bkq is a column vector (1D array)
    Bkq = np.asarray(Bkq, dtype=float).ravel()

    # Catalog the stupid scaling factors
    a = {
        1: np.array([1 / np.sqrt(2), 1, 1 / np.sqrt(2)]),
        2: np.array([1, 1 / 2, np.sqrt(6), 1 / 2, 1]),
        3: np.array(
            [np.sqrt(2), 1 / np.sqrt(3), np.sqrt(10 / 3), np.sqrt(10), np.sqrt(10 / 3), 1 / np.sqrt(3), np.sqrt(2)]
        ),
        4: np.array(
            [
                2,
                1 / np.sqrt(2),
                np.sqrt(7),
                np.sqrt(7 / 2),
                2 * np.sqrt(70),
                np.sqrt(7 / 2),
                np.sqrt(7),
                1 / np.sqrt(2),
                2,
            ]
        ),
        5: np.array(
            [
                2 * np.sqrt(2),
                2 / np.sqrt(5),
                6 * np.sqrt(2 / 5),
                np.sqrt(3 / 5),
                2 * np.sqrt(21 / 5),
                6 * np.sqrt(14),
                2 * np.sqrt(21 / 5),
                np.sqrt(3 / 5),
                6 * np.sqrt(2 / 5),
                2 / np.sqrt(5),
                2 * np.sqrt(2),
            ]
        ),
        6: np.array(
            [
                4,
                2 / np.sqrt(3),
                4 * np.sqrt(11 / 6),
                2 * np.sqrt(11 / 5),
                4 * np.sqrt(11 / 5),
                np.sqrt(22),
                4 * np.sqrt(231),
                np.sqrt(22),
                4 * np.sqrt(11 / 5),
                2 * np.sqrt(11 / 5),
                4 * np.sqrt(11 / 6),
                2 / np.sqrt(3),
                4,
            ]
        ),
    }
    # fmt: off
    a[7] = np.sqrt(np.array([32, 16/7, 416/7, 104/7, 4576/7, 2288/7, 13728/7, 6864,
                             13728/7, 2288/7, 4576/7, 104/7, 416/7, 16/7, 32]))
    a[8] = np.sqrt(np.array([64, 4, 120, 20/7, 1040/7, 156/7, 1144/7, 2860, 823680,
                             2860, 1144/7, 156/7, 1040/7, 20/7, 120, 4, 64]))
    a[9] = np.sqrt(np.array([128, 64/9, 2176/9, 136/3, 2720/9, 272/63, 7072/21, 28742418432/146289025,
                             2529332822016/146289025, 1555840,
                             2529332822016/146289025, 28742418432/146289025, 7072/21, 272/63, 2720/9, 136/3, 2176/9,
                             64/9, 128]))
    a[10] = np.sqrt(np.array([256, 64/5, 2432/5, 1216/15, 82688/15, 5168/3, 10336/15, 5168/15, 537472/15, 134368/5,
                              11824384,
                              134368/5, 537472/15, 5168/15, 10336/15, 5168/3, 82688/15, 1216/15, 2432/5, 64/5, 256]))
    a[11] = np.sqrt(np.array([512, 256/11, 10752/11, 896/55, 68096/55, 34048/11, 1157632/33, 10336/33, 82688/55,
                              289408/55, 7524608/11, 22573824,
                              7524608/11, 289408/55, 82688/55, 10336/33, 1157632/33, 34048/11, 68096/55, 896/55,
                              10752/11, 256/11, 512]))
    a[12] = np.sqrt(np.array([1024, 128/3, 5888/3, 2944/11, 82432/33, 20608/33, 783104/11, 55936/99, 7607296/99,
                              475456/11, 950912/33, 3328192/3, 692263936,
                              3328192/3, 950912/33, 475456/11, 7607296/99, 55936/99, 783104/11, 20608/33, 82432/33,
                              2944/11, 5888/3, 128/3, 1024]))
    # fmt: on

    # Form the transformation matrix diagonal
    neg_part = -1j * ((-1.0) ** np.arange(k, 0, -1))
    criss = np.concatenate([neg_part, [1.0], np.ones(k)]) * a[k]

    # Form the transformation matrix antidiagonal
    pos_part = 1j * np.ones(k)
    alt_part = (-1.0) ** np.arange(1, k + 1)
    cross = np.concatenate([pos_part, [0.0], alt_part]) * a[k]

    # Form the transformation matrix
    A = np.diag(criss) + np.fliplr(np.diag(cross))

    # Transform the coefficients
    Bkq_out = A.T @ Bkq

    return Bkq_out


def _grumble(k: int, Bkq: list | np.ndarray) -> None:
    """Input validation for stev2sph."""

    # k must be a real integer between 1 and 12
    # DIV: b53fb4bd6eb0fd57785c64
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, float, np.integer, np.floating)):
        raise ValueError('k must be a real integer between 1 and 12.')
    if np.iscomplex(k) or not np.isfinite(k):
        raise ValueError('k must be a real integer between 1 and 12.')
    if not np.isscalar(k):
        raise ValueError('k must be a real integer between 1 and 12.')
    if k != int(k) or int(k) < 1 or int(k) > 12:
        raise ValueError('k must be a real integer between 1 and 12.')

    # Bkq must be a real column vector with 2*k+1 elements
    Bkq_arr = np.asarray(Bkq)
    if not np.issubdtype(Bkq_arr.dtype, np.number):
        raise ValueError('Bkq must be a column vector with 2*k+1 real elements.')
    if np.any(np.iscomplex(Bkq_arr)):
        raise ValueError('Bkq must be a column vector with 2*k+1 real elements.')
    if not np.all(np.isfinite(Bkq_arr)):
        raise ValueError('Bkq must be a column vector with 2*k+1 real elements.')
    if Bkq_arr.ravel().size != 2 * int(k) + 1:
        raise ValueError('Bkq must be a column vector with 2*k+1 real elements.')
