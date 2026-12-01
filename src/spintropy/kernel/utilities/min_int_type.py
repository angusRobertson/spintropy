"""
Minimum integer data type sufficient to store the
specified value. Useful in many indexing operati-
ons in the Spinach kernel where double precision
would be a massive overkill. Syntax:

    int_type = min_int_type(max_val, issigned)

Parameters:

    max_val  - maximum value that the integer
               must cover

    issigned - whether the integer needs to
               cover the negative values:
               'signed' or 'unsigned'

Output:

    int_type - data type name to use

Note: the returned string is a NumPy dtype name, so it is
      directly usable as a dtype: np.zeros(n, dtype=min_int_type(
      n, 'unsigned')).

Translated from min_int_type.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=min_int_type.m

"""

from __future__ import annotations

import numpy as np


def min_int_type(max_val: int | float | np.integer | np.floating | np.ndarray, issigned: str) -> str:
    """Smallest integer data type sufficient to store the specified value.

    Parameters
    ----------
    max_val : int or float
        Maximum value that the integer must cover, a positive real
        integer. A size-one array is accepted.

    issigned : str
        Either 'signed' or 'unsigned', depending on whether the
        integer must also cover the negative values.

    Returns
    -------
    int_type : str
        Name of the integer data type to use, one of 'int8', 'int16',
        'int32', 'int64', 'uint8', 'uint16', 'uint32' or 'uint64'.
    """

    # Check consistency
    _grumble(max_val, issigned)

    # Take the bound as a plain Python integer, whose comparisons against the
    # width limits below are exact at every width; _grumble has already
    # established that the value is a finite whole number
    # DIV: df674a76d7bcfab6b04053
    bound = max_val if isinstance(max_val, int) else int(np.asarray(max_val).ravel()[0])

    # Sign matters
    if issigned == 'signed':
        if bound <= np.iinfo(np.int8).max:
            int_type = 'int8'

        elif bound <= np.iinfo(np.int16).max:
            int_type = 'int16'

        elif bound <= np.iinfo(np.int32).max:
            int_type = 'int32'

        elif bound <= np.iinfo(np.int64).max:
            int_type = 'int64'

        else:
            raise ValueError("Matlab's signed integer types cannot go that far.")

    elif issigned == 'unsigned':
        if bound <= np.iinfo(np.uint8).max:
            int_type = 'uint8'

        elif bound <= np.iinfo(np.uint16).max:
            int_type = 'uint16'

        elif bound <= np.iinfo(np.uint32).max:
            int_type = 'uint32'

        elif bound <= np.iinfo(np.uint64).max:
            int_type = 'uint64'

        else:
            raise ValueError("Matlab's unsigned integer types cannot go that far.")

    # Unreachable behind the grumble above, and kept as a guard
    # KEEP: b8cc5417af88eb70f95775
    else:
        raise ValueError('unrecognised sign handling type.')

    return int_type


def _grumble(max_val: int | float | np.integer | np.floating | np.ndarray, issigned: str) -> None:
    """Consistency enforcement for min_int_type inputs.

    Parameters
    ----------
    max_val : int or float
        Must be a positive real integer.

    issigned : str
        Must be 'signed' or 'unsigned'.
    """

    # The argument must be a real numeric scalar, whatever its value
    value = _real_scalar(max_val)

    # The remainder of Inf or NaN on division by one is NaN, which is not
    # equal to zero, so neither of them is a whole number here
    if value is None or value % 1 != 0 or value < 1:
        raise ValueError('max_val must be a positive real integer.')

    # Only two spellings of the sign handling are recognised
    if not isinstance(issigned, str) or issigned not in ('signed', 'unsigned'):
        raise ValueError("valid valued for issigned are 'signed' and 'unsigned'.")


def _real_scalar(max_val: int | float | np.integer | np.floating | np.ndarray) -> int | float | None:
    """Value of a real numeric scalar, or None if it is not one.

    A bool is not numeric, a complex value is not real even when its
    imaginary part is zero, and an array of size one is a scalar.
    """

    # A bool is an int subclass, but it is not a number here
    if isinstance(max_val, bool):
        return None

    # Python integers are exact and unbounded, so they are never routed
    # through numpy, which turns anything above the uint64 limit into an
    # object array rather than into a number
    # DIV: 156e7cf90e7916a2849f61
    if isinstance(max_val, (int, float)):
        return max_val

    # Everything else must be a numpy scalar or array, whose dtype carries
    # the numeric and real properties tested
    if not isinstance(max_val, (np.ndarray, np.number)):
        return None
    array = np.asarray(max_val)
    if array.size != 1:
        return None
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        return None

    # A size-one array is a scalar, whose single element is the value
    return array.ravel()[0].item()
