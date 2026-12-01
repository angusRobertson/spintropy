"""
Allows interaction specification by spin label rather than
number. Returns the 0-based index of the spin whose label
matches the given string.

Syntax:

                     idx = idxof(sys, label)

Parameters:

    sys   - Spinach input structure (dict) that includes
            a 'labels' field with unique labels

    label - label whose index is to be returned

Outputs:

    idx   - the 0-based index of the spin, an integer

Translated from idxof.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=idxof.m

"""

from __future__ import annotations


def idxof(sys: dict, label: str) -> int:
    """Returns the 0-based index of a spin given its label.

    Searches the sys['labels'] list for an entry matching the
    given label string and returns its 0-based index.

    Parameters
    ----------
    sys : dict
        Spinach input structure containing at least 'labels'
        and 'isotopes' fields.

    label : str
        The label string to search for.

    Returns
    -------
    int
        The 0-based index of the matching spin.
    """

    # Check consistency
    _grumble(sys, label)

    # Locate the label
    matches = [k for k, entry in enumerate(sys['labels']) if entry == label]

    # Check the output
    if len(matches) == 0:
        raise ValueError('label not found.')
    if len(matches) > 1:
        raise ValueError('labels are not unique.')

    idx = matches[0]

    return idx


def _grumble(sys: dict, label: str) -> None:
    """Input validation for idxof.

    Parameters
    ----------
    sys : dict
        Spinach input structure.

    label : str
        The label string to search for.
    """

    # Check that label is a string
    if not isinstance(label, str):
        raise ValueError('label must be a character string.')

    # Check that sys has labels
    if 'labels' not in sys:
        raise ValueError("sys['labels'] is missing.")

    # Check that labels and isotopes have the same length
    if len(sys['labels']) != len(sys['isotopes']):
        raise ValueError("number of elements in sys['labels'] must match the number of spins.")
