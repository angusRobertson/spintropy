"""
Parse a JSON (JavaScript Object Notation) file or string; in Python, a
Universal Binary JSON (UBJSON) file or a bytes object. Requires the ubjson
package (py-ubjson). Syntax:

    data = loadubjson(fname, **kwargs)

Parameters:

    fname  - input file name, or raw UBJSON bytes

    kwargs - additional options, accepted for API compatibility with the
             MATLAB options SimplifyCell, IntEndian and NameIsString

Outputs:

    data   - parsed data as Python dicts, lists, etc.

Examples:

    obj = {'string': 'value', 'array': [1, 2, 3]}
    ubjdata = saveubjson('obj', obj)
    dat = loadubjson(ubjdata)
    dat = loadubjson(os.path.join('examples', 'example1.ubj'))
    dat = loadubjson(os.path.join('examples', 'example1.ubj'), SimplifyCell=1)

License: BSD License, see LICENSE_BSD.txt files for details.

This function is part of the JSONLab toolbox
(http://iso2mesh.sf.net/cgi-bin/index.cgi?jsonlab)

Created on 2013/08/01.

Translated from loadubjson.m

MATLAB implementation author(s):

    Qianqian Fang (q.fang <at> neu.edu)

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations


def loadubjson(fname: str | bytes, **kwargs: object) -> object:
    """Parse a UBJSON file or byte string.

    Parameters
    ----------
    fname : str or bytes
        Input file name, or raw UBJSON bytes.
    **kwargs
        Additional options for API compatibility.

    Returns
    -------
    data : object
        Parsed data as Python dicts, lists, etc.
    """
    try:
        import ubjson
    except ImportError:
        raise ImportError('The ubjson package is required. Install it with: pip install py-ubjson')

    if isinstance(fname, bytes):
        return ubjson.loadb(fname)

    with open(fname, 'rb') as f:
        return ubjson.load(f)
