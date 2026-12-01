"""
Global order-preserving root matching between three magnetic field root
lists. The routine returns indices into the input lists that identify
matching roots with minimum field-continuation cost. Syntax:

           idx1, idx2, idx3 = rootmatch(field1, field2, field3,
                                        edge12, edge23, edge31)

Parameters:

     field1 - real vector of roots at the first triangle vertex

     field2 - real vector of roots at the second triangle vertex

     field3 - real vector of roots at the third triangle vertex

     edge12 - positive distance between the first and the second
              triangle vertices

     edge23 - positive distance between the second and the third
              triangle vertices

     edge31 - positive distance between the third and the first
              triangle vertices

Outputs:

     idx1   - indices of matched roots in field1

     idx2   - indices of matched roots in field2

     idx3   - indices of matched roots in field3

Translated from rootmatch.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rootmatch.m

"""

from __future__ import annotations

import numpy as np


def rootmatch(
    field1: np.ndarray,
    field2: np.ndarray,
    field3: np.ndarray,
    edge12: int | float | np.integer | np.floating,
    edge23: int | float | np.integer | np.floating,
    edge31: int | float | np.integer | np.floating,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matches roots across three triangle vertices at minimum continuation cost.

    Parameters
    ----------
    field1, field2, field3 : numpy.ndarray
        Real vectors of roots at the three triangle vertices.

    edge12, edge23, edge31 : float
        Positive distances between the corresponding vertex pairs.

    Returns
    -------
    tuple of numpy.ndarray
        Three index arrays of equal length, giving the matched roots
        in each input list. The indices are 0-based.
    """

    # Check consistency
    _grumble(field1, field2, field3, edge12, edge23, edge31)

    # Take the edge lengths as floats, since a size-one array would broadcast the cost
    edge12 = float(np.asarray(edge12).ravel()[0])
    edge23 = float(np.asarray(edge23).ravel()[0])
    edge31 = float(np.asarray(edge31).ravel()[0])

    # Initialise empty output
    idx1: list[int] = []
    idx2: list[int] = []
    idx3: list[int] = []
    # KEEP: 6c1d0a96b899a7c354169c
    empty = (np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0, dtype=int))

    # Nothing to match
    field1 = np.asarray(field1, dtype=float).ravel()
    field2 = np.asarray(field2, dtype=float).ravel()
    field3 = np.asarray(field3, dtype=float).ravel()
    if field1.size == 0 or field2.size == 0 or field3.size == 0:
        return empty

    # Sort roots by field
    ord1 = np.argsort(field1, kind='stable')
    ord2 = np.argsort(field2, kind='stable')
    ord3 = np.argsort(field3, kind='stable')
    field1 = field1[ord1]
    field2 = field2[ord2]
    field3 = field3[ord3]

    # Equal lists match by root order
    if field1.size == field2.size == field3.size:
        return ord1, ord2, ord3

    # Get list dimensions
    n1 = field1.size
    n2 = field2.size
    n3 = field3.size

    # Initialise dynamic programme
    match_count = np.zeros((n1 + 1, n2 + 1, n3 + 1))
    match_cost = np.full((n1 + 1, n2 + 1, n3 + 1), np.inf)
    prev_move = np.zeros((n1 + 1, n2 + 1, n3 + 1), dtype=np.uint8)
    match_cost[0, 0, 0] = 0.0

    # Dynamic programme over sorted root lists
    for a in range(n1 + 1):
        for b in range(n2 + 1):
            for c in range(n3 + 1):
                # Skip the initial state
                if a == 0 and b == 0 and c == 0:
                    continue

                # Initialise the local optimum
                best_count = -np.inf
                best_cost = np.inf
                best_move = 0

                # Skip a root from the first list
                if a > 0 and np.isfinite(match_cost[a - 1, b, c]):
                    test_count = match_count[a - 1, b, c]
                    test_cost = match_cost[a - 1, b, c]
                    if (test_count > best_count) or (test_count == best_count and test_cost < best_cost):
                        best_count = test_count
                        best_cost = test_cost
                        best_move = 1

                # Skip a root from the second list
                if b > 0 and np.isfinite(match_cost[a, b - 1, c]):
                    test_count = match_count[a, b - 1, c]
                    test_cost = match_cost[a, b - 1, c]
                    if (test_count > best_count) or (test_count == best_count and test_cost < best_cost):
                        best_count = test_count
                        best_cost = test_cost
                        best_move = 2

                # Skip a root from the third list
                if c > 0 and np.isfinite(match_cost[a, b, c - 1]):
                    test_count = match_count[a, b, c - 1]
                    test_cost = match_cost[a, b, c - 1]
                    if (test_count > best_count) or (test_count == best_count and test_cost < best_cost):
                        best_count = test_count
                        best_cost = test_cost
                        best_move = 3

                # Match one root from each list
                if a > 0 and b > 0 and c > 0 and np.isfinite(match_cost[a - 1, b - 1, c - 1]):
                    sheet_cost = (
                        ((field1[a - 1] - field2[b - 1]) / edge12) ** 2
                        + ((field2[b - 1] - field3[c - 1]) / edge23) ** 2
                        + ((field3[c - 1] - field1[a - 1]) / edge31) ** 2
                    )
                    test_count = match_count[a - 1, b - 1, c - 1] + 1
                    test_cost = match_cost[a - 1, b - 1, c - 1] + sheet_cost
                    if (test_count > best_count) or (test_count == best_count and test_cost < best_cost):
                        best_count = test_count
                        best_cost = test_cost
                        best_move = 4

                # Store the local optimum
                match_count[a, b, c] = best_count
                match_cost[a, b, c] = best_cost
                prev_move[a, b, c] = best_move

    # Start traceback
    a, b, c = n1, n2, n3

    # Trace the optimal path
    while a > 0 or b > 0 or c > 0:
        # Follow the stored move
        move = prev_move[a, b, c]
        if move == 1:
            a = a - 1
        elif move == 2:
            b = b - 1
        elif move == 3:
            c = c - 1
        elif move == 4:
            idx1.append(int(ord1[a - 1]))
            idx2.append(int(ord2[b - 1]))
            idx3.append(int(ord3[c - 1]))
            a, b, c = a - 1, b - 1, c - 1
        else:
            break

    # Restore forward order
    # DIV: 5ff56fb9190190d5f59430
    return (
        np.array(idx1[::-1], dtype=int),
        np.array(idx2[::-1], dtype=int),
        np.array(idx3[::-1], dtype=int),
    )


def _grumble(
    field1: np.ndarray,
    field2: np.ndarray,
    field3: np.ndarray,
    edge12: int | float | np.integer | np.floating,
    edge23: int | float | np.integer | np.floating,
    edge31: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for rootmatch."""

    for name, field in (('field1', field1), ('field2', field2), ('field3', field3)):
        if not _is_finite_real_vector(field):
            raise ValueError(f'{name} must be a finite real vector.')
    for name, edge in (('edge12', edge12), ('edge23', edge23), ('edge31', edge31)):
        if not _is_finite_positive_scalar(edge):
            raise ValueError(f'{name} must be a finite positive real scalar.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)


def _is_finite_real_vector(x: object) -> bool:
    """True for a finite real array that is empty or vector-shaped.

    A bare scalar, of ndim 0, counts as a vector.
    """

    array = np.asarray(x)
    if not _is_real_numeric(array):
        return False
    if array.size > 0 and not (array.ndim <= 1 or (array.ndim == 2 and 1 in array.shape)):
        return False
    return bool(np.all(np.isfinite(array)))


def _is_finite_positive_scalar(x: object) -> bool:
    """True for a finite positive real scalar.

    A size-one array qualifies as readily as a bare number does.
    """

    array = np.asarray(x)
    if not _is_real_numeric(array) or array.size != 1:
        return False
    value = array.ravel()[0]
    return bool(np.isfinite(value)) and bool(value > 0)
