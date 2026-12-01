"""
Adds corresponding fields of two structures. Nested
structures are processed recursively. Syntax:

    str3 = plus(str1, str2)

Parameters:

    str1, str2 - input dictionaries, must have the
                 same topology

Outputs:

    str3       - output dictionary

Translated from @struct/plus.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=struct/plus.m

"""

from __future__ import annotations

from spintropy.kernel.overloads.cell.plus import plus as cell_plus


def plus(str1: dict, str2: dict) -> dict:
    """Add corresponding values of two dictionaries.

    Both dictionaries must have the same keys. Nested
    dictionaries are processed recursively.

    Parameters
    ----------
    str1 : dict
        First input dictionary.

    str2 : dict
        Second input dictionary.

    Returns
    -------
    dict
        The resulting dictionary with summed values.
    """

    # Decide how to proceed
    if isinstance(str1, dict) and isinstance(str2, dict):
        # Get the field names
        keys1 = set(str1.keys())
        keys2 = set(str2.keys())

        # Check topology
        if keys1 != keys2:
            raise ValueError('structure topology mismatch.')

        # Loop over field names
        str3 = {}
        for key in str1:
            # Recursive call for each field name
            str3[key] = _field_plus(str1[key], str2[key])

    else:
        # Complain and bomb out
        raise ValueError('structure topology mismatch.')

    return str3


def _field_plus(val1: object, val2: object) -> object:
    """Add a pair of field values, choosing the overload by the operand types."""

    # DIV: 6cfdf865e992a81415db4a
    if isinstance(val1, dict) or isinstance(val2, dict):
        # A dict operand on either side takes the struct overload
        return plus(val1, val2)

    if isinstance(val1, list) or isinstance(val2, list):
        # A list operand on either side takes the cell overload
        return cell_plus(val1, val2)

    # Everything else takes the builtin
    return val1 + val2
