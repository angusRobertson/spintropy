"""
Structure coefficient tables for single transition operators. Syntax:

    pt_left, pt_right = st_product_table(nlevels)

Parameters:

    nlevels - the number of energy levels in the system

Outputs:

    pt_left, pt_right - structure coefficients in
                        the following conventions:

        S[n] @ S[m] = ... + pt_left[n,m,k]*S[k] + ...

        S[m] @ S[n] = ... + pt_right[n,m,k]*S[k] + ...

corresponding to the expansion of the left and the right multiplica-
tive action by S[n] on S[m] as given in Eq 7.18 of the first edition
of IK's book (normalisation is missing in the book, that's a typo).
Numbering translation between single and double index is given by
kq2lin and lin2kq functions.

Note: these are expensive tables, disk cache is used automatically.

Translated from st_product_table.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=st_product_table.m

"""

from __future__ import annotations

import os
import warnings

import numpy as np

from spintropy._paths import cache_record

from spintropy import add_citation, hdot, sin_tran


@add_citation('Kuprov2023', 'Spin dynamics textbook')
def st_product_table(
    nlevels: int | float | np.integer | np.floating | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Left and right structure coefficient tables for the single
    transition operators of a system with the given level count.

    Parameters
    ----------
    nlevels : int
        Number of energy levels in the system (positive integer).
        A size-one array is accepted.

    Returns
    -------
    pt_left : ndarray, shape (nlevels**2,) * 3
        Left structure coefficients.

    pt_right : ndarray, shape (nlevels**2,) * 3
        Right structure coefficients.
    """

    # Check consistency, then take the level count as a plain integer so
    # that a size-one array never reaches the cache record name
    _grumble(nlevels)
    nlevels = int(np.asarray(nlevels).item())

    # Generate cache record name
    # DIV: f813cb7801ea7d3e43462a
    table_file, table_file_out = cache_record(f'st_product_table_{nlevels}.npz', __file__)

    # Check the cache
    # GAP: d38f6d8bdb325f51fa4574
    if os.path.isfile(table_file):
        # Lift data from the cache if the file is already available
        data = np.load(table_file)
        pt_left = data['pt_left']
        pt_right = data['pt_right']

    else:
        # Get ST operators
        st_ops = sin_tran(nlevels)

        # Preallocate the arrays
        dim = nlevels**2
        pt_left = np.zeros((dim, dim, dim))
        pt_right = np.zeros((dim, dim, dim))

        # Get the structure coefficients, in the loop order of the source
        # KEEP: a40cced07b686f7c3c5727
        for k in range(dim):
            for m in range(dim):
                for n in range(dim):
                    # Left product action
                    # DIV: fa3afe5c619308b6ab4a6d
                    pt_left[n, m, k] = np.real(hdot(st_ops[k], st_ops[n] @ st_ops[m]))

                    # Right product action
                    pt_right[n, m, k] = np.real(hdot(st_ops[k], st_ops[m] @ st_ops[n]))

        # Try to save a cache record, but don't insist
        try:
            # DIV: 5a71d3e0c9b2846f1e07a3
            # Write under a name no other process uses, then rename it onto the record
            temp_file_out = f'{table_file_out}.{os.getpid()}.tmp.npz'
            try:
                np.savez(temp_file_out, pt_left=pt_left, pt_right=pt_right)
                os.replace(temp_file_out, table_file_out)
            except BaseException:
                # A failed write leaves no temporary behind
                if os.path.exists(temp_file_out):
                    os.remove(temp_file_out)
                raise
        except OSError:
            warnings.warn('Spinach installation appears to be write-protected')

    return pt_left, pt_right


def _grumble(nlevels: int | float | np.integer | np.floating | np.ndarray) -> None:
    """Consistency enforcement for st_product_table inputs.

    Parameters
    ----------
    nlevels : int
        Must be a positive real integer.
    """

    # nlevels must be a real numeric scalar, and a size-one array counts as one
    # KEEP: fa679897edb04c3b08403f
    if not isinstance(nlevels, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('mult must be a positive real integer.')
    array = np.asarray(nlevels)
    if not _is_real_numeric(array) or array.size != 1:
        raise ValueError('mult must be a positive real integer.')

    # nlevels must be a finite whole number, and there must be at least one level
    value = array.ravel()[0]
    if not np.isfinite(value) or value != int(value) or value < 1:
        raise ValueError('mult must be a positive real integer.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    Realness is a property of the dtype, so complex(1,0) is not real, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
