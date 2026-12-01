"""
A wrapper intended to save data to a file. Can only save
one variable at a time; its name in the file is 'variable'.
Syntax:

    save_anyway(file_name, variable)

Parameters:

    file_name  - a string specifying the file name

    variable   - the variable to be saved

Translated from save_anyway.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=save_anyway.m

"""

from __future__ import annotations

import os

import numpy as np


def save_anyway(file_name: str, variable: object) -> None:
    """Save a single variable to a .npz archive.

    The variable is written with ``np.savez``, in NumPy's archive
    format.

    Parameters
    ----------
    file_name : str
        A string specifying the file name. A name with no
        extension gains ``.npz``; a name with an extension is
        written as it stands, whatever the extension says.

    variable : any
        The variable to be saved. Stored under the key
        ``'variable'`` in the archive. Anything but an array or
        a number is stored pickled, so reading it back takes
        ``np.load(file_name, allow_pickle=True)``.
    """

    # Check consistency
    _grumble(file_name)

    # A name with no extension gains the default one
    if not os.path.splitext(file_name)[1]:
        np.savez(file_name, variable=variable)
        return

    # A name with an extension is the file to write, and a handle stops savez extending it
    with open(file_name, 'wb') as file_handle:
        np.savez(file_handle, variable=variable)


def _grumble(file_name: str) -> None:
    """Consistency enforcement for save_anyway inputs."""

    if not isinstance(file_name, str):
        raise ValueError('file_name must be a character string.')
