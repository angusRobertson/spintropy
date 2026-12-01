"""
Variables of a MATLAB .mat file, as MATLAB's load returns them. Syntax:

    variables = matload(file_name)

Parameters:

    file_name - the .mat file, a character string or a path;
                a name with no extension is looked for with
                .mat appended, as load does

Outputs:

    variables - a dict mapping the name of each variable in
                the file to its value, in the class and the
                orientation MATLAB's load gives it

There is no load.m in Spinach: load is a MATLAB built-in. This
function reads the two MAT-file formats that Spinach's grid files
are written in.

Version 5 files, which save writes with -v6 and -v7, are read by
scipy.io.loadmat with mat_dtype=True. A file of this format may
store a double array in a narrower integer type, and without that
option an all-zero grid column comes back as uint8, where MATLAB's
load returns a double. The option has one known loss: under it,
scipy discards the imaginary part of a complex array with a warning
alone (measured with scipy 1.16.1). That warning is turned into a
refusal, so a complex array is never returned as its real part.

Version 7.3 files, which save writes with -v7.3, are HDF5 files,
which scipy.io.loadmat refuses. They are read through h5py. HDF5
lists MATLAB's column-major dimensions in reverse order, so every
array is transposed back: a 12800x1 column reads as 1x12800 and is
returned as 12800x1. Real numeric and logical arrays are read, in
the dtype of their MATLAB class. A char, cell, struct, sparse,
empty, complex or object variable is refused, by name.

The entries scipy.io.loadmat adds about the file itself, such as
__header__, are not variables, and are not returned.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://www.mathworks.com/help/matlab/ref/load.html

"""

from __future__ import annotations

import os
import warnings
from typing import Any

import h5py
import numpy as np
import scipy.io


def matload(file_name: str | os.PathLike[str]) -> dict[str, Any]:
    """Returns the variables of a .mat file, as MATLAB's load would.

    Parameters
    ----------
    file_name : str or os.PathLike
        The .mat file. A name with no extension has ``.mat``
        appended, as MATLAB's load does.

    Returns
    -------
    dict
        Each variable's name mapped to its value, in the dtype of its
        MATLAB class and in MATLAB's orientation: a double column of n
        elements is a float64 array of shape (n, 1), whatever type the
        file stores it in.

    Raises
    ------
    NotImplementedError
        For a variable this function cannot return as MATLAB's load
        would: a complex array in either format, and anything but a
        real numeric or logical array in a version 7.3 file.
    """

    # Check consistency
    _grumble(file_name)

    # A name with no extension is a .mat file, as in MATLAB's load
    file_name = os.fspath(file_name)
    if not os.path.splitext(file_name)[1]:
        file_name = file_name + '.mat'

    # Version 5 files, read with every array in the dtype of its MATLAB class
    if not h5py.is_hdf5(file_name):
        # A cast that would lose data, such as a dropped imaginary part, is refused
        # DIV: 6fc82642bbd05f34d2b04c
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            try:
                contents = scipy.io.loadmat(file_name, mat_dtype=True, appendmat=False)
            except RuntimeWarning as lossy_cast:
                raise NotImplementedError(
                    f'matload: {file_name} cannot be read in its MATLAB classes without loss: '
                    f'scipy.io.loadmat warned "{lossy_cast}". It does so for a complex array, '
                    f'whose imaginary part it would discard.'
                ) from lossy_cast

        # The entries loadmat adds about the file itself are not variables
        return {name: value for name, value in contents.items() if not name.startswith('__')}

    # The dtype of each MATLAB class that is read from a version 7.3 file
    class_dtypes = {
        'double': np.float64,
        'single': np.float32,
        'int8': np.int8,
        'uint8': np.uint8,
        'int16': np.int16,
        'uint16': np.uint16,
        'int32': np.int32,
        'uint32': np.uint32,
        'int64': np.int64,
        'uint64': np.uint64,
        'logical': np.bool_,
    }

    # Version 7.3 files are HDF5, with one top-level entry per variable
    variables: dict[str, Any] = {}
    with h5py.File(file_name, 'r') as mat_file:
        for name, entry in mat_file.items():
            # Entries named with a hash hold referenced data, not variables
            if name.startswith('#'):
                continue

            # The MATLAB class that save recorded for the variable
            matlab_class = entry.attrs.get('MATLAB_class', b'')
            if isinstance(matlab_class, bytes):
                matlab_class = matlab_class.decode('ascii')

            # Only a non-empty real numeric or logical array is read
            is_plain_array = (
                isinstance(entry, h5py.Dataset)
                and entry.dtype.names is None
                and 'MATLAB_empty' not in entry.attrs
                and matlab_class in class_dtypes
            )

            # Anything else is refused, by name and by what it is
            # DIV: d7fb901d33797b321f3293
            if not is_plain_array:
                if 'MATLAB_sparse' in entry.attrs:
                    kind = f'a sparse {matlab_class} matrix'
                elif 'MATLAB_empty' in entry.attrs:
                    kind = f'an empty {matlab_class} array'
                elif isinstance(entry, h5py.Dataset) and entry.dtype.names is not None:
                    kind = f'a complex {matlab_class} array'
                else:
                    kind = f"of MATLAB class '{matlab_class}'"
                raise NotImplementedError(
                    f"matload: cannot read variable '{name}' of {file_name}: it is {kind}, and "
                    f'matload reads only real numeric and logical arrays from a version 7.3 file.'
                )

            # HDF5 lists MATLAB's column-major dimensions in reverse order
            variables[name] = np.asarray(entry[()], dtype=class_dtypes[matlab_class]).T

    return variables


def _grumble(file_name: str | os.PathLike[str]) -> None:
    """Input validation for matload.

    Parameters
    ----------
    file_name : str or os.PathLike
        Must be a character string, or a path that is one.
    """

    # The file name must be text
    if not isinstance(file_name, (str, os.PathLike)) or not isinstance(os.fspath(file_name), str):
        raise ValueError('file_name must be a character string or a path.')
