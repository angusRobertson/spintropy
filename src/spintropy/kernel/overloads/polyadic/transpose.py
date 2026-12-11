"""
Computes the transpose of a matrix in a polyadic representa-
tion. Syntax:

    p = transpose(p)

Translated from @polyadic/transpose.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/transpose.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import functools

import numpy as np
import scipy.sparse as sps
import copy

if TYPE_CHECKING:
    from spintropy import Polyadic


def transpose(p: Polyadic) -> Polyadic:
    """Compute the transpose of a polyadic (no conjugation).

    Parameters
    ----------
    p : Polyadic
        A Polyadic object.

    Returns
    -------
    Polyadic
        The transposed polyadic.
    """
    p = copy.deepcopy(p)

    # Transpose every core
    for n in range(len(p.cores)):
        for k in range(len(p.cores[n])):
            if callable(p.cores[n][k]):
                action = p.cores[n][k]
                adjoint = p.core_adj[n][k]
                p.cores[n][k] = _conjugated_action(adjoint)
                p.core_adj[n][k] = _conjugated_action(action)
                p.core_dims[n][k] = p.core_dims[n][k][::-1]
            else:
                p.cores[n][k] = _transpose(p.cores[n][k])

    # Process prefix and suffix: swap and transpose
    new_prefix = list(reversed(p.suffix))
    for n in range(len(new_prefix)):
        new_prefix[n] = _transpose(new_prefix[n])
    new_suffix = list(reversed(p.prefix))
    for n in range(len(new_suffix)):
        new_suffix[n] = _transpose(new_suffix[n])
    p.prefix = new_prefix
    p.suffix = new_suffix

    return p


def _conjugated_action(action: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """The action x -> conj(action(conj(x))) of an implicit core."""

    # KEEP: 04545f3c1adaa115552372
    return functools.partial(_apply_conjugated, action)


def _apply_conjugated(action: Callable[[Any], Any], x: Any) -> Any:
    """Conjugate the operand, apply the action, conjugate the result."""
    return action(x.conj()).conj()


def _transpose(obj: np.ndarray | sps.spmatrix | Polyadic | complex) -> np.ndarray | sps.spmatrix | Polyadic | complex:
    """Transpose a single matrix or Polyadic."""
    from spintropy import Polyadic

    if isinstance(obj, Polyadic):
        return transpose(obj)
    if sps.issparse(obj):
        return obj.T
    if isinstance(obj, np.ndarray):
        return obj.T
    # Scalar
    return obj
