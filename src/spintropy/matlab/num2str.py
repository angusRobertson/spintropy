"""
MATLAB's number-to-text conversion, for scalars and
one-dimensional arrays.

Syntax:

    text = num2str(a)
    text = num2str(a, precision)

Parameters:

    a         - a number, or a one-dimensional sequence or
                array of them; logicals, integers and
                complex values are accepted as MATLAB
                accepts them

    precision - maximum number of significant digits, an
                integer; omit it to get MATLAB's own
                magnitude-dependent choice

Outputs:

    text      - the value rendered as MATLAB renders it,
                including MATLAB's spelling of the two
                non-finite values and its column padding
                for arrays

Note: there is no num2str.m in Spinach. This is a MATLAB builtin, and
      this module emulates it so that console output matches MATLAB
      character for character.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://uk.mathworks.com/help/matlab/ref/num2str.html

"""

from __future__ import annotations

import re

import numpy as np

from spintropy import int2str

# A minus sign that begins a new element rather than an exponent: preceded by
# something that is neither whitespace nor the 'e' of a floating-point exponent
_ELEMENT_MINUS = re.compile(r'[^\sEe]-')


def num2str(a: object, precision: int | float | np.integer | np.floating | None = None) -> str:
    """Converts a real number or real 1-D array to text, as MATLAB does."""

    # A string is returned unchanged, as MATLAB returns a character array
    if isinstance(a, str):
        return a

    # Check consistency
    _grumble(a, precision)

    values = np.atleast_1d(np.asarray(a))

    # An empty argument gives an empty string, as in MATLAB
    if values.size == 0:
        return ''

    # A complex array whose imaginary part is everywhere zero is formatted as real, as in
    # MATLAB; numpy's arithmetic does not narrow it
    if np.iscomplexobj(values):
        if np.all(values.imag == 0):
            values = values.real
        else:
            return _complex_num2str(values, precision)

    # Integer and logical arrays keep their type through the width arithmetic;
    # everything else becomes double, and the added zero clears a negative zero
    is_integer_type = np.issubdtype(values.dtype, np.integer) or values.dtype == bool
    if not is_integer_type:
        values = values.astype(float) + 0.0

    # Explicit precision goes straight to the recycled format
    if precision is not None:
        return _recycled_sprintf(values, int(np.round(float(np.real(precision)))))

    # Non-finite values stand in as a three-digit number for the width arithmetic only
    width_copy = values.astype(float)
    width_copy[~np.isfinite(width_copy)] = 314.0
    a_max = float(np.max(np.abs(width_copy)))

    # Whole numbers route through int2str, provided the spacing of the doubles
    # at that magnitude is still fine enough to resolve integers
    float_values = values.astype(float)
    whole = bool(np.all(~np.isfinite(float_values) | (float_values == np.trunc(float_values))))
    if whole and (is_integer_type or np.spacing(a_max) <= 1):
        return int2str(values)

    # The precision is four significant digits past the integer part, capped at
    # twelve; an all-zero argument has already gone to int2str, so the zero branch is never taken
    if a_max == 0.0:
        digits = 1
    else:
        digits = min(12, max(1, int(np.floor(np.log10(a_max))) + 1)) + 4

    return _recycled_sprintf(values, digits)


def _complex_num2str(values: np.ndarray, precision: object) -> str:
    """Text of a complex array: a real field, an imaginary field, a doubled forced width."""

    flat = values.reshape(-1)

    if precision is not None:
        # An explicit precision gives a '%.<d>g' format and no field width
        digits = int(np.round(float(np.real(precision))))
        fmt = f'%.{digits}g'
        force_width = digits + 6
    else:
        # Non-finite parts stand in as a three-digit number for the width arithmetic only
        width_copy = flat.copy()
        width_copy[~np.isfinite(width_copy)] = 314.0
        a_max = float(np.max(np.abs(width_copy)))

        # The whole-number arm does NOT delegate to int2str here; only the real one does
        if _is_whole(flat) and np.spacing(a_max) <= 1:
            digits = min(12, int(np.floor(np.log10(a_max))) + 1)
            fmt = '%d'
            force_width = digits + 1
        else:
            if a_max == 0.0:
                digits = 1
            else:
                digits = min(12, max(1, int(np.floor(np.log10(a_max))) + 1)) + 4
            fmt = f'%.{digits}g'
            force_width = digits + 6

    # The complex branch doubles the forced width and adds room for the sign and the 'i'
    force_width = 2 * force_width + 2

    # The added zero clears a negative zero in the real part and leaves the imaginary part alone
    cells = [_format_part(fmt, float(v.real) + 0.0) + _format_imag(fmt, float(v.imag)) for v in flat]
    width = max([len(cell) for cell in cells] + [force_width])

    # Every column is right-justified to the common width, then gains one trailing space
    return ''.join(cell.rjust(width) + ' ' for cell in cells).strip()


def _is_whole(flat: np.ndarray) -> bool:
    """True when every real and imaginary part is a whole number; a non-finite part counts as whole."""

    for part in (flat.real, flat.imag):
        finite = np.isfinite(part)
        if np.any(part[finite] != np.trunc(part[finite])):
            return False
    return True


def _format_part(fmt: str, value: float) -> str:
    """One field of the complex format, in MATLAB's spelling of the non-finite values."""

    if np.isnan(value):
        return 'NaN'
    if np.isinf(value):
        return 'Inf' if value > 0 else '-Inf'

    # Python's %d refuses a float; the branch is only reached for whole values
    if fmt == '%d':
        return '%d' % int(value)

    return fmt % value


def _format_imag(fmt: str, value: float) -> str:
    """The imaginary field of the complex format: the value in its own sign, then the trailing 'i'."""

    text = _format_part(fmt, value)

    # A negative zero survives '%g' and is lost by '%d', so the sign is read off the
    # rendered text rather than computed from the value
    return (text if text.startswith('-') else '+' + text) + 'i'


def _recycled_sprintf(values: np.ndarray, digits: int) -> str:
    """One %g format, recycled over the row as MATLAB's sprintf recycles a format."""

    # The format is '%<d+7>.<d>g', applied to every element in turn
    width = digits + 7
    flat = values.reshape(-1).astype(float)
    text = ''.join(_format_g(float(v), width, digits) for v in flat)

    # A negative element abutting its predecessor gets a separating space; the
    # 'e' exclusion is what stops this firing inside a floating-point exponent
    if flat.size > 1 and float(np.min(flat)) < 0:
        for match in reversed(list(_ELEMENT_MINUS.finditer(text))):
            cut = match.start() + 1
            text = text[:cut] + ' ' + text[cut:]

    return text.strip()


def _format_g(value: float, width: int, digits: int) -> str:
    """One %<width>.<digits>g field, in MATLAB's spelling of the non-finite values."""

    if np.isnan(value):
        return 'NaN'.rjust(width)
    if np.isinf(value):
        return ('Inf' if value > 0 else '-Inf').rjust(width)

    return '%*.*g' % (width, digits, value)


def _grumble(a: object, precision: object) -> None:
    """Consistency enforcement for num2str function inputs."""

    values = np.atleast_1d(np.asarray(a))

    if not (np.issubdtype(values.dtype, np.number) or values.dtype == bool):
        raise ValueError('a must be numeric or logical.')

    if values.ndim > 1:
        # GAP: b8a1e05b6295cf6d1c9b0a
        raise ValueError('a must be a scalar or a one-dimensional array; no call site needs a matrix.')

    if precision is None:
        return

    if isinstance(precision, str):
        # GAP: 4ff05a2e6e1c4bd6bbd63d
        raise ValueError('a format string as the second argument is not supported; pass a digit count.')

    if not np.isscalar(precision) or not np.isreal(precision):
        raise ValueError('precision must be a real scalar.')
