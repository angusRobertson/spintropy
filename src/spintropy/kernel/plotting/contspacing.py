"""
Non-linear adaptive contour spacing. Useful for NMR data where small
cross-peaks must be adequately contoured next to large diagonal peaks.
Syntax:

    all_conts, pos_conts, neg_conts = contspacing(smax, smin, delta,
                                                   k, signs, ncont)

Parameters:

    smax      - global maximum intensity in the spectrum

    smin      - global minimum intensity in the spectrum

    delta     - minimum and maximum elevation (as a fraction of the
                total intensity) of the contours above the baseline.
                A good starting value is [0.02, 0.2, 0.02, 0.2]. The
                first pair of numbers refers to the positive conto-
                urs and the second pair to the negative ones.

    k    - a coefficient that controls the curvature of the contour
           spacing function: k=1 corresponds to linear spacing and
           k>1 bends the spacing curve to increase the sampling den-
           sity near the baseline. A reasonable value is 2.

    signs   - can be set to 'positive', 'negative' or 'both' - this
              will cause the corresponding contours to be returned.

    ncont   - the number of contours, a reasonable value is 20

Outputs:

    all_conts - all contour levels, a 1D array

    pos_conts - positive contour levels, a 1D array

    neg_conts - negative contour levels, a 1D array

Note: the following functions are used to get contour levels

 pos_conts = (delta[1]-delta[0])*smax*linspace(0,1,ncont)**k + smax*delta[0]
 neg_conts = (delta[3]-delta[2])*smin*linspace(0,1,ncont)**k + smin*delta[2]

Translated from contspacing.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=contspacing.m

"""

from __future__ import annotations

import numpy as np

from spintropy import mlinspace


def contspacing(
    smax: int | float | np.integer | np.floating,
    smin: int | float | np.integer | np.floating,
    delta: list[float] | np.ndarray,
    k: int,
    signs: str,
    ncont: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-linear adaptive contour spacing for NMR spectra.

    Parameters
    ----------
    smax : float
        Global maximum intensity in the spectrum.

    smin : float
        Global minimum intensity in the spectrum.

    delta : list or np.ndarray
        Four-element array with min/max elevation fractions.
        [pos_min, pos_max, neg_min, neg_max], values between 0 and 1.

    k : int
        Curvature coefficient (positive integer). k=1 is linear,
        k>1 increases sampling density near baseline.

    signs : str
        'positive', 'negative', or 'both'.

    ncont : int
        Number of contour levels.

    Returns
    -------
    all_conts : np.ndarray
        All contour levels merged.

    pos_conts : np.ndarray
        Positive contour levels (empty array if not requested).

    neg_conts : np.ndarray
        Negative contour levels (empty array if not requested).
    """

    # Check consistency
    _grumble(smax, smin, delta, k, signs, ncont)

    # Ensure delta is indexable
    delta = np.asarray(delta)

    # Compute positive contour levels
    if (smax > 0) and (signs == 'positive' or signs == 'both'):
        pos_conts = (delta[1] - delta[0]) * smax * mlinspace(0, 1, ncont) ** k + smax * delta[0]
    else:
        # Empty if absent or not requested
        pos_conts = np.array([])

    # Compute negative contour levels
    if (smin < 0) and (signs == 'negative' or signs == 'both'):
        neg_conts = (delta[3] - delta[2]) * smin * mlinspace(0, 1, ncont) ** k + smin * delta[2]
    else:
        # Empty if absent or not requested
        neg_conts = np.array([])

    # Merge contour level arrays
    all_conts = np.concatenate((neg_conts[::-1], pos_conts))

    return all_conts, pos_conts, neg_conts


def _grumble(
    smax: int | float | np.integer | np.floating,
    smin: int | float | np.integer | np.floating,
    delta: list[float] | np.ndarray,
    k: int,
    signs: str,
    ncont: int,
) -> None:
    """Consistency enforcement for contspacing inputs."""

    if not isinstance(smax, (int, float, np.integer, np.floating)) or not np.isreal(smax) or not np.isfinite(smax):
        raise ValueError('smax must be a finite real scalar.')

    if not isinstance(smin, (int, float, np.integer, np.floating)) or not np.isreal(smin) or not np.isfinite(smin):
        raise ValueError('smin must be a finite real scalar.')

    if (
        not isinstance(ncont, (int, np.integer))
        or not np.isreal(ncont)
        or not np.isfinite(ncont)
        or ncont < 1
        or ncont % 1 != 0
    ):
        raise ValueError('ncont must be a positive integer.')

    delta = np.asarray(delta)
    if (
        delta.size != 4
        or not np.isrealobj(delta)
        or np.any(~np.isfinite(delta))
        or np.any(delta > 1)
        or np.any(delta < 0)
    ):
        raise ValueError('delta must be a finite real vector with four elements between 0 and 1.')
    if delta[0] > delta[1] or delta[2] > delta[3]:
        raise ValueError('delta must specify ascending minimum and maximum contour fractions.')

    if not isinstance(k, (int, np.integer)) or not np.isreal(k) or not np.isfinite(k) or k < 1 or k % 1 != 0:
        raise ValueError('k must be a positive integer.')

    if not isinstance(signs, str):
        raise ValueError('signs parameter must be a character string.')

    if signs not in ('positive', 'negative', 'both'):
        raise ValueError("signs parameter must be 'positive', 'negative', or 'both'.")


# "Permit me to point out that you have made
#  three mistakes in spelling."
#
# Marquis de Favras, after reading his
# death warrant in 1790
