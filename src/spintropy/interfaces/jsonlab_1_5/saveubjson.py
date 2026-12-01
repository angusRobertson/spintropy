"""
Convert a Python object (list, dict or array) into a Universal Binary JSON
(UBJSON) binary string. Requires the ubjson package (py-ubjson). Syntax:

    json = saveubjson(rootname, obj, filename)
      or
    json = saveubjson(rootname, obj, **kwargs)

Parameters:

    rootname - the name of the root-object, when set to '', the root name
               is ignored

    obj      - a Python object (array, list, dict). A sparse or a complex
               array becomes a JData object with the fields '_ArrayType_',
               '_ArraySize_', '_ArrayIsComplex_', '_ArrayIsSparse_' and
               '_ArrayData_'.

    filename - a string for the file name to save the output UBJSON data

    kwargs   - additional options, accepted for API compatibility with
               the MATLAB options FileName, ArrayToStruct, ParseLogical,
               SingletArray, SingletCell, ForceRootName, JSONP and
               UnpackHex

Outputs:

    json     - a binary string in the UBJSON format (see http://ubjson.org)

Examples:

    jsonmesh = {'MeshNode': [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                             [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
                'MeshTetra': [[1, 2, 4, 8], [1, 3, 4, 8], [1, 2, 6, 8],
                              [1, 5, 6, 8], [1, 5, 7, 8], [1, 3, 7, 8]],
                'MeshTri': [[1, 2, 4], [1, 2, 6], [1, 3, 4], [1, 3, 7],
                            [1, 5, 6], [1, 5, 7], [2, 8, 4], [2, 8, 6],
                            [3, 8, 4], [3, 8, 7], [5, 8, 6], [5, 8, 7]],
                'MeshCreator': 'FangQ', 'MeshTitle': 'T6 Cube',
                'SpecialData': [np.nan, np.inf, -np.inf]}
    saveubjson('jsonmesh', jsonmesh)
    saveubjson('jsonmesh', jsonmesh, 'meshdata.ubj')

License: BSD License, see LICENSE_BSD.txt files for details.

This function is part of the JSONLab toolbox
(http://iso2mesh.sf.net/cgi-bin/index.cgi?jsonlab)

Created on 2013/08/17.

Translated from saveubjson.m

MATLAB implementation author(s):

    Qianqian Fang (q.fang <at> neu.edu)

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from spintropy.interfaces.jsonlab_1_5.savejson import _as_matlab_array, _matlab_class, _sparse_block


def saveubjson(rootname: str, obj: object, filename: str = '', **kwargs: object) -> bytes:
    """Convert a Python object to UBJSON and optionally save to file.

    Parameters
    ----------
    rootname : str
        Name for the root object. If empty, the object is
        serialized directly.
    obj : object
        Python object to serialize. A sparse or a complex array
        becomes a JData object with the fields '_ArrayType_',
        '_ArraySize_', '_ArrayIsComplex_', '_ArrayIsSparse_'
        and '_ArrayData_'.
    filename : str
        If non-empty, the UBJSON bytes are written to this file.
    **kwargs
        Additional options for API compatibility.

    Returns
    -------
    ubjson_bytes : bytes
        The UBJSON binary representation.
    """
    try:
        import ubjson
    except ImportError:
        raise ImportError('The ubjson package is required. Install it with: pip install py-ubjson')

    # Convert numpy types to Python native types
    obj = _convert_numpy(obj, bool(rootname))

    if rootname:
        data = {rootname: obj}
    else:
        data = obj

    ubjson_bytes = ubjson.dumpb(data)

    if filename:
        with open(filename, 'wb') as f:
            f.write(ubjson_bytes)

    return ubjson_bytes


def _matdata(block: np.ndarray) -> list | None:
    """The _ArrayData_ values: an empty block is null, and a one-row block is a flat list."""
    if block.size == 0:
        return None
    return block[0].tolist() if block.shape[0] == 1 else block.tolist()


def _jdata_array(item: object, named: bool) -> dict | None:
    """The forced JData object for a sparse or a complex array; a named empty one is null."""
    issparse = sp.issparse(item)
    arr = item if issparse else _as_matlab_array(item)
    if named and 0 in arr.shape:
        return None

    # Sum any duplicate entries and drop stored zeros, on a copy
    if issparse:
        arr = arr.tocsc(copy=True)
        arr.sum_duplicates()
        arr.eliminate_zeros()
    iscomplex = np.iscomplexobj(arr.data if issparse else arr)

    # The type and the size come first
    jdata: dict = {'_ArrayType_': _matlab_class(arr), '_ArraySize_': [int(n) for n in arr.shape]}

    # Then the flags, the complex one first, and the values column by column
    if iscomplex:
        jdata['_ArrayIsComplex_'] = True
    if issparse:
        jdata['_ArrayIsSparse_'] = True
        jdata['_ArrayData_'] = _matdata(_sparse_block(arr, iscomplex))
    else:
        flat = arr.reshape(-1, order='F')
        jdata['_ArrayData_'] = _matdata(np.column_stack([flat.real, flat.imag]))
    return jdata


def _convert_numpy(obj: object, named: bool = False) -> object:
    """Recursively convert numpy types to Python native types."""
    if sp.issparse(obj):
        return _jdata_array(obj, named)
    if isinstance(obj, np.ndarray):
        if np.iscomplexobj(obj) and obj.size > 0:
            return _jdata_array(obj, named)
        return obj.tolist()
    if isinstance(obj, (complex, np.complexfloating)):
        return _jdata_array(obj, named)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _convert_numpy(v, True) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert_numpy(v) for v in obj]
    return obj
