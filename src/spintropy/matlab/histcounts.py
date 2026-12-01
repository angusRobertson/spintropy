"""
Histogram bin counts and edges with MATLAB's automatic binning. Syntax:

    counts, edges = histcounts(x)

Parameters:

    x      - the data, a real array of any shape or a scalar;
             NaN and Inf values are left out, as MATLAB's
             histcounts documentation says it leaves them out;
             logical, integer and single-precision data are
             binned as the doubles they convert to

Outputs:

    counts - the number of values in each bin, a vector of
             whole numbers held as doubles, as MATLAB's are, one
             element shorter than edges; a bin holds its left
             edge and not its right one, except the last bin,
             which holds both

    edges  - the bin edges, a rising vector

The edges are meant to be those that MATLAB's histcounts(X) and
histogram(X) choose when they are given the data alone. MathWorks
documents the default "auto" method only as choosing "a bin width to
cover the data range and reveal the shape of the underlying
distribution", with the number of bins adjusted so that the edges
"fall on nice numbers". This function follows four rules, each what
MATLAB R2025b was measured doing on double data, except where the
rule says that MATLAB was not measured:

 1. NaN and Inf values are dropped, and n counts what is left.
    With nothing left there is one bin, from 0 to 1.

 2. Integers of magnitude at most 2^52 whose largest and smallest
    values differ by at most 50 get one bin per integer: edges
    from min-1/2 to max+1/2 in steps of 1, built as MATLAB's colon
    builds them (marange).

 3. Otherwise, values whose range is at most sqrt(eps) times
    their largest magnitude get one bin, from floor(2*min-1/2)/2
    to ceil(2*max+1/2)/2.

 4. Otherwise the width is Scott's, 3.5*std(x)*n^(-1/3), rounded
    to the nearest of 1, 2, 3, 5 and 10 times its power of ten,
    which is MATLAB's 10^e: at some exponents a unit in the last
    place away from the double nearest 1e<e>. The first edge is the
    multiple of the width at or below the smallest value, or that
    value itself where the multiple rounds above it; each edge after
    it is the first plus a whole number of widths, as many as reach
    the multiple at or above the largest value, and one more where
    the last edge still rounds below it. A width outside 1e-150 to
    1e151, where MATLAB's widths were not measured, is refused.
    Integer data over a range above 50 take this width even where
    it is below 1; MATLAB's width for such data was not measured.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://www.mathworks.com/help/matlab/ref/double.histcounts.html
https://www.mathworks.com/help/matlab/ref/matlab.graphics.chart.primitive.histogram.html

"""

from __future__ import annotations

import numpy as np

from spintropy import marange

# MATLAB R2025b's 10^e for e from -150 to 150, where it is one unit in the last place above (1) or below (-1)
# the double nearest 1e<e>; at every other e it is that double
# fmt: off
_TEN_POWER_STEPS = {
    -148: 1, -145: 1, -138: -1, -128: -1, -122: -1, -111: -1, -106: 1, -104: 1, -98: 1, -88: 1, -86: -1, -76: 1,
    -67: 1, -63: -1, -39: 1, -32: -1, -29: 1, -24: 1, -21: 1, -20: 1, -17: -1, -11: 1, -5: -1, 29: 1, 34: 1,
    39: 1, 42: -1, 49: 1, 58: 1, 61: 1, 70: -1, 126: 1, 136: -1, 142: -1,
}
# fmt: on


def histcounts(x: np.ndarray | list | tuple | int | float | np.integer | np.floating) -> tuple[np.ndarray, np.ndarray]:
    """Bins data as MATLAB's histcounts does when it is given the data alone.

    Parameters
    ----------
    x : array_like
        The data, real, of any shape. NaN and Inf values are left out.

    Returns
    -------
    counts : ndarray
        The number of values in each bin, as doubles. Each bin holds
        its left edge, and the last bin its right edge too.
    edges : ndarray
        The bin edges, rising, one more than there are bins.
    """

    # Check consistency
    _grumble(x)

    # The finite values, as doubles
    # DIV: 86775f535214fc4221e1db
    values = np.asarray(x, dtype=float).ravel()
    values = values[np.isfinite(values)]

    # No values: one bin from 0 to 1
    # KEEP: 2d8952ff0ae58bd66010e1
    if values.size == 0:
        edges = np.array([0.0, 1.0])

    else:
        # The ends of the data, the range between them and the largest magnitude
        low = values.min()
        high = values.max()
        spread = high - low
        magnitude = max(abs(low), abs(high))

        # Integers up to 2^52 over a range of at most 50: one bin per integer, edges halfway between
        if np.all(values == np.round(values)) and (spread <= 50.0) and (magnitude <= 2.0**52):
            edges = marange(low - 0.5, 1.0, high + 0.5)

        # A range of at most sqrt(eps) of the largest magnitude: one bin, on the half-integers around it
        elif spread <= np.sqrt(np.finfo(float).eps) * magnitude:
            edges = np.array([np.floor(2.0 * low - 0.5) / 2.0, np.ceil(2.0 * high + 0.5) / 2.0])

        else:
            # Scott's width, which a range that overflows or underflows leaves without a value
            with np.errstate(over='ignore'):
                scott = 3.5 * np.std(values, ddof=1) * values.size ** (-1.0 / 3.0)
            # DIV: 343e56fb670e5552e6ca24
            if not (np.isfinite(scott) and (scott > 0.0)):
                raise ValueError('x has a range too large or too small for a finite, positive bin width.')

            # Its power of ten as MATLAB's 10^e, within the exponents MATLAB was measured on
            exponent = int(np.floor(np.log10(scott)))
            # DIV: e41ad0efc01c3a21f6f58f
            if not (-150 <= exponent <= 150):
                raise ValueError('x has a range whose bin width would lie outside 1e-150 to 1e151.')
            power = float(f'1e{exponent}')
            if exponent in _TEN_POWER_STEPS:
                power = float(np.nextafter(power, _TEN_POWER_STEPS[exponent] * np.inf))

            # Rounded to the nearest of 1, 2, 3, 5 and 10 times that power
            nice = np.array([1.0, 2.0, 3.0, 5.0, 10.0])[np.searchsorted([1.5, 2.5, 4.0, 7.5], scott / power, 'right')]
            width = nice * power

            # The first edge: the multiple of the width at or below the smallest value, never above it
            first_multiple = np.floor(low / width)
            first = min(first_multiple * width, low)

            # The first edge plus k widths up to the multiple at or above the largest value, and one more short of it
            count = int(np.ceil(high / width) - first_multiple)
            edges = first + np.arange(count + 1) * width
            if edges[-1] < high:
                edges = first + np.arange(count + 2) * width

    # The values in each bin, the last bin holding its right edge too
    counts = np.histogram(values, bins=edges)[0].astype(float)

    return counts, edges


def _grumble(x: np.ndarray | list | tuple | int | float | np.integer | np.floating) -> None:
    """Input validation for histcounts.

    Parameters
    ----------
    x : array_like
        Must be a real numeric array or scalar.
    """

    # The data must be numbers
    data = np.asarray(x)
    # DIV: c3134cde2b0343389fac06
    if data.dtype.kind not in 'biuf':
        if data.dtype.kind == 'c':
            raise ValueError('x must be real.')
        raise ValueError('x must be a numeric array.')
