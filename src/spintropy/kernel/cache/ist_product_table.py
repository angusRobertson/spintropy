"""
Structure coefficient tables for the associative envelopes of su(mult)
algebras. Syntax:

    product_table_left, product_table_right = ist_product_table(mult)

Parameters:

    mult - multiplicity (number of energy levels) of
           the spin in question

Outputs:

    product_table_left
    product_table_right - structure coefficients in
                          the following conventions:

          T{n}*T{m}=...+product_table_left[n,m,k]*T{k}+...

          T{m}*T{n}=...+product_table_right[n,m,k]*T{k}+...

corresponding to the IST expansion of the left and the right multiplica-
tive action by T{n} on T{m} as given in Eq 7.18 of the first edition of
IK's book (normalisation is missing in the book, that's a typo). Number-
ing translation between single and double index is given by lm2lin and
lin2lm functions.

Note: these are expensive tables, disk cache is used automatically,
      the smallest and most frequently used case is hard-coded.

Translated from ist_product_table.m

MATLAB implementation author(s):

    hannah.hogben@chem.ox.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ist_product_table.m

"""

from __future__ import annotations

import os
import warnings

import numpy as np

from spintropy._paths import cache_record

from spintropy import add_citation, hdot, irr_sph_ten


@add_citation('Kuprov2023', 'Spin dynamics textbook')
def ist_product_table(mult: int) -> tuple[np.ndarray, np.ndarray]:
    """Computes left and right product tables for irreducible spherical
    tensor operators of a given spin multiplicity.

    Parameters
    ----------
    mult : int
        Multiplicity of the spin in question (positive integer >= 2).

    Returns
    -------
    product_table_left : ndarray, shape (mult**2, mult**2, mult**2)
        Left structure coefficients.
    product_table_right : ndarray, shape (mult**2, mult**2, mult**2)
        Right structure coefficients.
    """

    # Check consistency
    _grumble(mult)
    mult = int(mult)

    # Hard-coded for spin-1/2 to avoid expensive disk hit
    if mult == 2:
        # Left multiplication table
        product_table_left = np.zeros((4, 4, 4))
        product_table_left[:, :, 0] = np.array(
            [
                [1.0, 0, 0, 0],
                [0, 0, 0, -0.5],
                [0, 0, 0.5, 0],
                [0, -0.5, 0, 0],
            ]
        )
        product_table_left[:, :, 1] = np.array(
            [
                [0, 1.0, 0, 0],
                [0.5, 0, -0.5, 0],
                [0, 0.5, 0, 0],
                [0, 0, 0, 0],
            ]
        )
        product_table_left[:, :, 2] = np.array(
            [
                [0, 0, 1.0, 0],
                [0, 0, 0, -0.5],
                [0.5, 0, 0, 0],
                [0, 0.5, 0, 0],
            ]
        )
        product_table_left[:, :, 3] = np.array(
            [
                [0, 0, 0, 1.0],
                [0, 0, 0, 0],
                [0, 0, 0, -0.5],
                [0.5, 0, 0.5, 0],
            ]
        )

        # Right multiplication table
        product_table_right = np.zeros((4, 4, 4))
        product_table_right[:, :, 0] = np.array(
            [
                [1.0, 0, 0, 0],
                [0, 0, 0, -0.5],
                [0, 0, 0.5, 0],
                [0, -0.5, 0, 0],
            ]
        )
        product_table_right[:, :, 1] = np.array(
            [
                [0, 1.0, 0, 0],
                [0.5, 0, 0.5, 0],
                [0, -0.5, 0, 0],
                [0, 0, 0, 0],
            ]
        )
        product_table_right[:, :, 2] = np.array(
            [
                [0, 0, 1.0, 0],
                [0, 0, 0, 0.5],
                [0.5, 0, 0, 0],
                [0, -0.5, 0, 0],
            ]
        )
        product_table_right[:, :, 3] = np.array(
            [
                [0, 0, 0, 1.0],
                [0, 0, 0, 0],
                [0, 0, 0, 0.5],
                [0.5, 0, -0.5, 0],
            ]
        )
        return product_table_left, product_table_right

    # Generate cache record name
    table_file, table_file_out = cache_record(f'ist_product_table_{mult}.npz', __file__)

    # Check the cache
    if os.path.isfile(table_file):
        # Lift data from the cache if the file is already available
        data = np.load(table_file)
        product_table_left = data['product_table_left']
        product_table_right = data['product_table_right']

    else:
        # Get IST operators
        T = irr_sph_ten(mult)
        dim = mult**2
        T = [t.toarray() if hasattr(t, 'toarray') else np.asarray(t) for t in T]

        # Precompute norms
        norms = np.zeros(dim)
        for n in range(dim):
            norms[n] = np.sqrt(np.real(hdot(T[n], T[n])))

        # Normalised operators, hoisted out of the triple loop
        T_hat = [T[n] / norms[n] for n in range(dim)]

        # Preallocate IST product tables
        product_table_left = np.zeros((dim, dim, dim))
        product_table_right = np.zeros((dim, dim, dim))

        # Populate product tables
        for k in range(dim):
            for m in range(dim):
                for n in range(dim):
                    # Left product action: carefully tiptoe around extreme norms
                    product_table_left[n, m, k] = np.real(norms[n] * hdot(T_hat[k], T_hat[n] @ T_hat[m]))

                    # Right product action: carefully tiptoe around extreme norms
                    product_table_right[n, m, k] = np.real(norms[n] * hdot(T_hat[k], T_hat[m] @ T_hat[n]))

        # Try to save a cache record, but do not insist
        try:
            # DIV: b5cc3d87c0b3301336792e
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


def _grumble(mult: int) -> None:
    """Consistency enforcement for ist_product_table.

    Parameters
    ----------
    mult : int
        Must be a real integer greater than 1.
    """
    if (
        not np.isscalar(mult)
        or not isinstance(mult, (int, float, np.integer, np.floating))
        or not np.isreal(mult)
        or mult < 2
        or mult != int(mult)
    ):
        raise ValueError('mult must be a real integer greater than 1.')
