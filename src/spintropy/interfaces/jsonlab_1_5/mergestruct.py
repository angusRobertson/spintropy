"""
Merge two struct objects into one; in Python, two dicts. This is simply
dict.update() on a copy of the first dict. Syntax:

    s = mergestruct(s1, s2)

Parameters:

    s1, s2 - a dict; s1 and s2 can not be arrays

Outputs:

    s      - the merged dict. Fields in s1 and s2 will be combined in s;
             fields from s2 override fields in s1 if there are conflicts.

License: BSD License, see LICENSE_BSD.txt files for details.

This function is part of the JSONLab toolbox
(http://iso2mesh.sf.net/cgi-bin/index.cgi?jsonlab)

Date: 2012/12/22.

Translated from mergestruct.m

MATLAB implementation author(s):

    Qianqian Fang (q.fang <at> neu.edu)

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations


def mergestruct(s1: dict, s2: dict) -> dict:
    """Merge two dicts into one.

    Fields from s2 override fields in s1 if there are conflicts.

    Parameters
    ----------
    s1 : dict
        First dict.
    s2 : dict
        Second dict.

    Returns
    -------
    s : dict
        Merged dict containing all fields from s1 and s2.
    """
    if not isinstance(s1, dict) or not isinstance(s2, dict):
        raise ValueError('input parameters contain non-dict.')
    s = dict(s1)
    s.update(s2)
    return s
