"""
Structure coefficient tables for the associative envelopes of
truncated Weyl algebras spanned by orthogonalised bosonic
monomials. Syntax:

    product_table_left, product_table_right = bos_product_table(nlevels)

Parameters:

    nlevels - number of bosonic ladder population levels

Outputs:

    product_table_left
    product_table_right - structure coefficients in the
                          following conventions:

        B[n] @ B[m] = ... + product_table_left[n,m,k]*B[k] + ...

        B[m] @ B[n] = ... + product_table_right[n,m,k]*B[k] + ...

corresponding to the expansion of the left and the right multi-
plicative action by B[n] on B[m] as given in Eq 7.18 of the
first edition of IK's book (normalisation is missing in the
book, that's a typo).

Note: these are expensive tables, a disk cache is created and
      used automatically.

Translated from bos_product_table.m

MATLAB implementation author(s):

    sarbojoy.das@weizmann.ac.il
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=bos_product_table.m

"""

from __future__ import annotations

import os
import warnings

import numpy as np

from spintropy._paths import cache_record

from spintropy import add_citation, boson_ortho, hdot


@add_citation('Kuprov2023', 'Spin dynamics textbook')
def bos_product_table(
    nlevels: int | float | np.integer | np.floating | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Left and right structure coefficient tables for orthogonalised
    bosonic monomials of a mode with the given level truncation.

    Parameters
    ----------
    nlevels : int
        Number of bosonic ladder population levels (positive integer).
        A size-one array is accepted.

    Returns
    -------
    product_table_left : ndarray, shape (nlevels**2,) * 3
        Left structure coefficients.

    product_table_right : ndarray, shape (nlevels**2,) * 3
        Right structure coefficients.
    """

    # Check consistency, then take the level count as a plain integer so
    # that a size-one array never reaches the cache record name
    _grumble(nlevels)
    nlevels = int(np.asarray(nlevels).item())

    # Generate cache record name
    # DIV: 1f9391d7d8aae5ee552be2
    table_file, table_file_out = cache_record(f'bos_product_table_{nlevels}.npz', __file__)

    # Check the cache
    # GAP: 397d292ee780e04ff4aa10
    if os.path.isfile(table_file):
        # Lift data from the cache if the file is already available
        data = np.load(table_file)
        product_table_left = data['product_table_left']
        product_table_right = data['product_table_right']

    else:
        # Orthogonalised bosonic monomials
        b = boson_ortho(nlevels)

        # Precompute norms
        dim = nlevels**2
        norms = np.zeros(dim, dtype=complex)
        for n in range(dim):
            norms[n] = np.sqrt(hdot(b[n], b[n]))

        # Normalised monomials, hoisted out of the triple loop
        b_normalised = [b[n] / norms[n] for n in range(dim)]

        # Preallocate OBM product tables
        product_table_left = np.zeros((dim, dim, dim))
        product_table_right = np.zeros((dim, dim, dim))

        # Populate product tables
        for k in range(dim):
            for m in range(dim):
                for n in range(dim):
                    # Left product action
                    # DIV: de9f431bd9ec985fad7627
                    product_table_left[n, m, k] = np.real(
                        norms[n] * hdot(b_normalised[k], b_normalised[n] @ b_normalised[m])
                    )

                    # Right product action
                    product_table_right[n, m, k] = np.real(
                        norms[n] * hdot(b_normalised[k], b_normalised[m] @ b_normalised[n])
                    )

        # Try to save a cache record, but do not insist
        try:
            # DIV: 3c8e5b1a9d047f62e0a1b4
            # Write under a name no other process uses, then rename it onto the record
            temp_file_out = f'{table_file_out}.{os.getpid()}.tmp.npz'
            try:
                np.savez(temp_file_out, product_table_left=product_table_left, product_table_right=product_table_right)
                os.replace(temp_file_out, table_file_out)
            except BaseException:
                # A failed write leaves no temporary behind
                if os.path.exists(temp_file_out):
                    os.remove(temp_file_out)
                raise
        except OSError:
            warnings.warn('Spinach directory appears to be write-protected')

    return product_table_left, product_table_right


def _grumble(nlevels: int | float | np.integer | np.floating | np.ndarray) -> None:
    """Consistency enforcement for bos_product_table inputs.

    Parameters
    ----------
    nlevels : int
        Must be a positive integer.
    """

    # nlevels must be a real numeric scalar, and a size-one array counts as one
    if not isinstance(nlevels, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('nlevels must be a positive integer.')
    array = np.asarray(nlevels)
    if not _is_real_numeric(array) or array.size != 1:
        raise ValueError('nlevels must be a positive integer.')

    # nlevels must be a finite whole number, and there must be at least one level
    value = array.ravel()[0]
    if not np.isfinite(value) or value != int(value) or value < 1:
        raise ValueError('nlevels must be a positive integer.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    Realness is a property of the dtype, so complex(1,0) is not real, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
