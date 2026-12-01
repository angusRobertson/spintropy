"""
Writes the parameters structure and the free induction decay
into a JSON file that can be imported by MestreNova.

Syntax:

    s2json(file_name, sys, inter, parameters, fid)

Parameters:

    file_name    - output file name

    sys          - Spinach input data structure

    inter        - Spinach input data structure

    parameters   - Spinach input data structure

    fid          - a dict or an array representing the
                   free induction decay

Outputs:

    this function writes a file

Notes: for data that only requires a Fourier transform, fid
       must be a complex matrix. For 2D States quadrature
       data (e.g. NOESY), fid['cos'] and fid['sin'] matrices
       must be supplied as a dict.

Translated from s2json.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=s2json.m

"""

from __future__ import annotations

import numpy as np

from spintropy.interfaces.jsonlab_1_5.savejson import savejson


def _grumble(file_name: str, sys: dict, inter: dict, parameters: dict, fid: np.ndarray | dict) -> None:
    """Consistency enforcement."""
    if not isinstance(file_name, str):
        raise ValueError('file_name must be a character string.')
    if not isinstance(sys, dict):
        raise ValueError('sys must be a dict.')
    if not isinstance(inter, dict):
        raise ValueError('inter must be a dict.')
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a dict.')
    if not isinstance(fid, (dict, np.ndarray)):
        raise ValueError('fid must be a dict or a numpy array.')


def _as_column(fid: object) -> object:
    """A 1-D array as an Nx1 column, anything else as it came."""
    if isinstance(fid, np.ndarray) and fid.ndim == 1:
        return fid.reshape(-1, 1)
    return fid


def s2json(file_name: str, sys: dict, inter: dict, parameters: dict, fid: np.ndarray | dict) -> None:
    """Write Spinach data structures and FID to a JSON file.

    Parameters
    ----------
    file_name : str
        Output file name.
    sys : dict
        Spinach system data structure.
    inter : dict
        Spinach interaction data structure.
    parameters : dict
        Spinach parameters data structure.
    fid : np.ndarray or dict
        Free induction decay data. For States quadrature
        data (e.g. NOESY), a dict with 'cos' and 'sin'
        keys containing numpy arrays.
    """

    # Check consistency
    _grumble(file_name, sys, inter, parameters, fid)

    # Write a 1-D FID from acquire as a column, since the file declares its size
    # DIV: 030c56f9c3af284bec7ca4
    if isinstance(fid, dict):
        fid = {key: _as_column(value) for key, value in fid.items()}
    else:
        fid = _as_column(fid)

    # Form the output structure
    spinach = {'sys': sys, 'inter': inter, 'parameters': parameters, 'fid': fid}

    # Save a JSON object
    savejson('spinach', spinach, file_name)
