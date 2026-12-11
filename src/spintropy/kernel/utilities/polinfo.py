"""
Draws an ASCII diagram of a polyadic object. Syntax:

    polinfo(p)

Parameters:

    p   -   polyadic object

Outputs:

    an ASCII diagram to the console

Note: polyadic objects can be huge, the code below
      avoids making memory copies.

Translated from polinfo.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/polinfo.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import Opium, Polyadic, isnumeric


def polinfo(p: Polyadic, level: int = 0, label: str = 'polyadic') -> None:
    """Prints an ASCII diagram of a polyadic object to the console.

    Parameters
    ----------
    p : Polyadic
        A polyadic object.
    level : int, optional
        Indentation level (default 0).
    label : str, optional
        Label for this polyadic object (default 'polyadic').
    """

    # Check consistency
    _grumble(p, level, label)

    # Set indentation level
    level = int(np.real(np.ravel(level)[0]))
    indent = ' ' * (4 * level)

    # Get the dimensions
    nrows, ncols = _matrix_size(p)

    # Print label and size
    print(f'{indent}{label} [{nrows}x{ncols}]')

    # Print prefixes
    if p.prefix:
        print(f'{indent}    prefix:')
    for n, pref_n in enumerate(p.prefix):
        if isinstance(pref_n, Polyadic):
            polinfo(pref_n, level + 2, f'polyad {n + 1}')
        elif isinstance(pref_n, Opium):
            nr, nc = _matrix_size(pref_n)
            print(f'{indent}        opium  {n + 1} [{nr}x{nc}]')
        else:
            nr, nc = _matrix_size(pref_n)
            print(f'{indent}        matrix {n + 1} [{nr}x{nc}]')

    # Print kron terms
    for n, core_n in enumerate(p.cores):
        print(f'{indent}    kron {n + 1}')
        for k, core_nk in enumerate(core_n):
            if isinstance(core_nk, Polyadic):
                polinfo(core_nk, level + 2, f'polyad {k + 1}')
            elif callable(core_nk):
                dims = p.core_dims[n][k]
                print(f'{indent}        handle {k + 1} [{dims[0]}x{dims[1]}]')
            elif isinstance(core_nk, Opium):
                nr, nc = _matrix_size(core_nk)
                print(f'{indent}        opium  {k + 1} [{nr}x{nc}]')
            else:
                nr, nc = _matrix_size(core_nk)
                print(f'{indent}        matrix {k + 1} [{nr}x{nc}]')

    # Print suffixes
    if p.suffix:
        print(f'{indent}    suffix:')
    for n, suf_n in enumerate(p.suffix):
        if isinstance(suf_n, Polyadic):
            polinfo(suf_n, level + 2, f'polyad {n + 1}')
        elif isinstance(suf_n, Opium):
            nr, nc = _matrix_size(suf_n)
            print(f'{indent}    opium  {n + 1} [{nr}x{nc}]')
        else:
            nr, nc = _matrix_size(suf_n)
            print(f'{indent}    matrix {n + 1} [{nr}x{nc}]')


def _matrix_size(m: np.ndarray | sps.spmatrix | Opium | Polyadic) -> tuple[int, int]:
    """Returns (nrows, ncols) for a dense or sparse matrix, an opium or a polyadic."""
    if sps.issparse(m):
        return m.shape
    if isinstance(m, np.ndarray):
        return m.shape[0], m.shape[1] if m.ndim > 1 else 1
    if isinstance(m, (Opium, Polyadic)):
        nrows, ncols = m.shape
        return int(nrows), int(ncols)
    return 0, 0


def _grumble(p: Polyadic, level: int, label: str) -> None:
    """Consistency enforcement."""
    if not isinstance(p, Polyadic):
        raise ValueError('p must be a polyadic object.')
    if (
        not isnumeric(level)
        or np.any(np.imag(np.asarray(level)) != 0)
        or np.size(level) != 1
        or np.any(np.real(level) < 0)
        or np.any(np.mod(np.real(level), 1) != 0)
    ):
        raise ValueError('level must be a non-negative integer.')
    if not isinstance(label, str):
        raise ValueError('label must be a character string.')
