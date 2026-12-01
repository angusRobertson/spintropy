"""
Get an option value from an options dict: setting options based on a
dict. The dict can be produced by varargin2struct from a list of
'param', 'value' pairs.

This is a dict lookup with a default; the wrapper is provided for API
compatibility with code that references jsonopt.

Syntax:

    val = jsonopt(key, default, opt)

Parameters:

    key     - a string with which one look up a value from a dict

    default - if the key does not exist, return default

    opt     - a dict where each sub-field is a key; when it is
              None, or absent, default is returned

Outputs:

    val     - if key exists, val=opt[key]; otherwise val=default

License: BSD License, see LICENSE_BSD.txt files for details.

This function is part of the JSONLab toolbox
(http://iso2mesh.sf.net/cgi-bin/index.cgi?jsonlab)

Translated from jsonopt.m

MATLAB implementation author(s):

    Qianqian Fang (q.fang <at> neu.edu)

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations


def jsonopt(key: str, default: object, opt: dict | None = None) -> object:
    """Look up a value in an options dict, with a default.

    Parameters
    ----------
    key : str
        Option name to look up.
    default : object
        Value to return if key is not found.
    opt : dict or None
        Options dictionary to search.

    Returns
    -------
    val : object
        opt[key] if present, otherwise default.
    """
    if opt is None:
        return default
    if key in opt:
        return opt[key]
    if key.lower() in opt:
        return opt[key.lower()]
    return default
