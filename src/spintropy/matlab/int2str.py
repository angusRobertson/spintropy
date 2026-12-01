"""
MATLAB's rounded integer-to-text conversion, for real scalars
and real one-dimensional arrays.

Syntax:

    text = int2str(a)

Parameters:

    a    - a real number, or a real one-dimensional
           sequence or array of them

Outputs:

    text - the value rounded to the nearest integer and
           rendered as MATLAB renders it, including
           MATLAB's spelling of the two non-finite values
           and its common field width for arrays

Note: there is no int2str.m in Spinach. This is a MATLAB builtin, and
      this module emulates it so that console output matches MATLAB
      character for character.

Note: num2str delegates its whole-number branch here.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://uk.mathworks.com/help/matlab/ref/int2str.html

"""

from __future__ import annotations

import numpy as np


def int2str(a: object) -> str:
    """Converts a real number or real 1-D array to integer text, as MATLAB does."""

    # Check consistency
    _grumble(a)

    values = np.atleast_1d(np.asarray(a))

    # An empty argument gives an empty string, as in MATLAB
    if values.size == 0:
        return ''

    # int2str takes the real part before anything else
    values = np.real(values)
    is_integer_type = np.issubdtype(values.dtype, np.integer) or values.dtype == bool

    # Widths are measured before rounding, with the non-finite stand-in
    width_copy = values.astype(float)
    width_copy[~np.isfinite(width_copy)] = 314.0

    if not is_integer_type:
        values = _round_half_away(values.astype(float))

    # A scalar takes no field width at all
    if values.size == 1:
        return _format_fixed(float(values.reshape(-1)[0]))

    # For an array, every field is sized from the largest magnitude present
    width_max = float(np.max(np.abs(width_copy)))
    width = 3 if width_max == 0 else int(np.floor(np.log10(width_max))) + 3

    return ''.join(_format_fixed(float(v)).rjust(width) for v in values.reshape(-1)).strip()


def _format_fixed(value: float) -> str:
    """One %.0f field, in MATLAB's spelling of the non-finite values."""

    # C's %.0f prints 'nan' and 'inf'; MATLAB's sprintf prints 'NaN' and 'Inf'
    if np.isnan(value):
        return 'NaN'
    if np.isinf(value):
        return 'Inf' if value > 0 else '-Inf'

    return '%.0f' % value


def _round_half_away(values: np.ndarray) -> np.ndarray:
    """MATLAB rounds halves away from zero where numpy rounds them to even."""

    # Round to nearest exactly, then send each exact half away from zero; x - trunc(x) is exact
    # in floating point, so no sum is rounded on the way. The added zero clears a negative zero
    with np.errstate(invalid='ignore'):
        rounded = np.round(values)
        exact_half = np.abs(values - np.trunc(values)) == 0.5
        rounded = np.where(exact_half, np.trunc(values) + np.sign(values), rounded) + 0.0

    # The two non-finite values are returned unrounded, as MATLAB returns them
    return np.where(np.isfinite(values), rounded, values)


def _grumble(a: object) -> None:
    """Consistency enforcement for int2str function inputs."""

    values = np.atleast_1d(np.asarray(a))

    if not (np.issubdtype(values.dtype, np.number) or values.dtype == bool):
        raise ValueError('a must be numeric or logical.')

    if values.ndim > 1:
        # GAP: 7ac2f0e0d2fd88ba4d2b1e
        raise ValueError('a must be a scalar or a one-dimensional array; no call site needs a matrix.')
