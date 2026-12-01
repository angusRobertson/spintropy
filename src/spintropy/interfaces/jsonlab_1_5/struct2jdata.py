"""
Convert a JData object (in the form of a dict, or a list of dicts) into an
array. Syntax:

    newdata = struct2jdata(data, recursive)

Parameters:

    data      - a dict, or a list of dicts. If data contains JData keywords in
                the first level children, these fields are parsed and
                regrouped into a data object (arrays, trees, graphs etc)
                based on JData specification. The JData keywords are

                    '_ArrayType_', '_ArraySize_', '_ArrayData_'
                    '_ArrayIsSparse_', '_ArrayIsComplex_'

    recursive - (optional) if set to True, the conversion is applied to
                every child; False to disable

Outputs:

    newdata   - the converted data if the input data does contain a JData
                structure; otherwise, the same as the input.

Examples:

    obj = {'_ArrayType_': 'double', '_ArraySize_': [2, 3],
           '_ArrayIsSparse_': 1, '_ArrayData_': None}
    ubjdata = struct2jdata(obj)

License: BSD License, see LICENSE_BSD.txt files for details.

This function is part of the JSONLab toolbox
(http://iso2mesh.sf.net/cgi-bin/index.cgi?jsonlab)

Translated from struct2jdata.m

MATLAB implementation author(s):

    Qianqian Fang (q.fang <at> neu.edu)

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

# The dtype of each class name the _ArrayType_ field can hold
_DTYPES = {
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
    'logical': bool,
}


def _decode_sparse(block: np.ndarray, shape: tuple, is_complex: bool):
    """Rebuild a sparse array from savejson's triplets.

    savejson stores only the varying index for a vector -- column indices for
    a row vector, row indices for a column vector -- so the number of index
    columns depends on the shape and cannot be assumed to be two.
    """
    nindex = 1 if (shape is not None and 1 in shape[:2]) else 2
    values = block[:, nindex] + 1j * block[:, nindex + 1] if is_complex else block[:, nindex]

    # Turn the one-based index columns into indices, the missing one of a vector being zero
    if nindex == 2:
        rows = block[:, 0].astype(int) - 1
        cols = block[:, 1].astype(int) - 1
    elif shape[0] == 1:
        rows = np.zeros(block.shape[0], dtype=int)
        cols = block[:, 0].astype(int) - 1
    else:
        rows = block[:, 0].astype(int) - 1
        cols = np.zeros(block.shape[0], dtype=int)

    return sps.coo_matrix((values, (rows, cols)), shape=shape).tocsc()


def struct2jdata(data: object, recursive: bool = False) -> object:
    """Convert JData-annotated dicts into numpy arrays.

    Parameters
    ----------
    data : object
        A dict (or list of dicts) potentially containing JData
        keywords.
    recursive : bool
        If True, apply conversion recursively to all children.

    Returns
    -------
    newdata : object
        Converted data with JData dicts replaced by numpy arrays.
    """
    if isinstance(data, list):
        return [struct2jdata(item, recursive=recursive) for item in data]

    if not isinstance(data, dict):
        return data

    # Recurse into children first if requested
    if recursive:
        data = {k: struct2jdata(v, recursive=True) for k, v in data.items()}

    # Check for JData array annotations
    if '_ArrayType_' not in data or '_ArrayData_' not in data:
        return data

    # Read the type, the data, the size and the flags
    dtype = _DTYPES.get(data['_ArrayType_'], np.float64)
    arr_data = data['_ArrayData_']
    arr_size = data.get('_ArraySize_', None)
    is_sparse = bool(data.get('_ArrayIsSparse_', 0))
    is_complex = bool(data.get('_ArrayIsComplex_', 0))
    shape = tuple(int(s) for s in arr_size) if arr_size is not None else None

    # An empty-but-sized array writes its data as null, which loadjson has
    # already turned into an empty matrix by the time this runs.
    if arr_data is None or np.size(arr_data) == 0:
        # An all-zero sparse array is sparse, double whatever its type, and has two dimensions
        if is_sparse and shape is not None:
            return sps.csc_matrix((shape[0], int(np.prod(shape[1:]))))
        return np.zeros(shape if shape is not None else (0, 0), dtype=dtype)

    if is_sparse:
        return _decode_sparse(np.atleast_2d(np.array(arr_data, dtype=np.float64)), shape, is_complex)

    if is_complex:
        # Two columns, real and imaginary. A scalar comes back as a flat
        # [re, im] rather than a one-row matrix, because savejson emits any
        # single-row matrix without the outer bracket.
        pairs = np.array(arr_data, dtype=np.float64)
        pairs = pairs.reshape(1, 2) if pairs.ndim == 1 else pairs
        values = pairs[:, 0] + 1j * pairs[:, 1]
        return values.reshape(shape, order='F') if shape is not None else values

    values = np.array(arr_data, dtype=dtype).reshape(-1)
    return values.reshape(shape, order='F') if shape is not None else values
