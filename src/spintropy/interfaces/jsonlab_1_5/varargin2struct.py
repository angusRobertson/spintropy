"""
Convert a series of input parameters into a structure; in Python, a dict.
In Python, **kwargs already serves this purpose; this wrapper is provided
for API compatibility. Syntax:

    opt = varargin2struct('param1', value1, 'param2', value2, ...)
      or
    opt = varargin2struct(..., optdict, ...)
      or
    opt = varargin2struct(..., param1=value1, ...)

Parameters:

    'param', value - the input parameters should be pairs of a string and a value

    optdict        - if a parameter is a dict, the fields will be merged
                     to the output dict

    kwargs         - keyword arguments, added to the output dict after
                     the positional ones, their names as given

Outputs:

    opt            - a dict where opt['param1'] = value1,
                     opt['param2'] = value2 ...

License: BSD License, see LICENSE_BSD.txt files for details.

This function is part of the JSONLab toolbox
(http://iso2mesh.sf.net/cgi-bin/index.cgi?jsonlab)

Date: 2012/12/22.

Translated from varargin2struct.m

MATLAB implementation author(s):

    Qianqian Fang (q.fang <at> neu.edu)

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from spintropy import mergestruct


def varargin2struct(*args: object, **kwargs: object) -> dict:
    """Convert a series of input parameters into a dict.

    Parameters
    ----------
    *args
        Alternating 'param', value pairs, or dicts whose
        fields will be merged into the output.
    **kwargs
        Additional keyword arguments merged directly.

    Returns
    -------
    opt : dict
        Dict where opt['param1'] = value1, etc.
    """
    opt: dict = {}
    i = 0
    while i < len(args):
        if isinstance(args[i], dict):
            opt = mergestruct(opt, args[i])
            i += 1
        elif isinstance(args[i], str) and i + 1 < len(args):
            opt[args[i].lower()] = args[i + 1]
            i += 2
        else:
            raise ValueError("input must be in the form of 'name', value pairs or dicts.")
    opt.update(kwargs)
    return opt
