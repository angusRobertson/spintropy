"""
MD5 hash of any Python object as a hex string. Identical sparse
and full matrices return different hashes. Syntax:

    hashstr = md5_hash(A)

Parameters:

    A - Python object of any type

Outputs:

    hashstr - hexadecimal character string

Translated from md5_hash.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=md5_hash.m

"""

from __future__ import annotations

import hashlib
import pickle
from typing import Any

import scipy.sparse as sps

#: What scipy caches on a sparse matrix, or keeps for display, and not what the matrix holds.
_NOT_CONTENT = frozenset({'_has_canonical_format', '_has_sorted_indices', 'has_canonical_format', 'maxprint'})


def md5_hash(a: Any) -> str:
    """Compute the MD5 hash of any Python object.

    Serialises the input to bytes using ``pickle``, then computes
    the MD5 digest and returns it as a hexadecimal string.

    Parameters
    ----------
    a : object
        Any picklable Python object with no container inside itself.

    Returns
    -------
    str
        A 32-character hexadecimal MD5 hash string.
    """

    # Serialize the object into a bytestream
    # DIV: ccfa409bcb9720d32b69b1
    byte_stream = pickle.dumps(_content_of(a))

    # Compute MD5 hash and return as hex string
    return hashlib.md5(byte_stream).hexdigest()


def _content_of(a: Any) -> Any:
    """A sparse matrix's class name and attributes less scipy's cached flags, through lists, tuples and dictionaries.

    A container with no sparse matrix inside stays the object it was, so its pickle does not change.
    """

    # A sparse matrix is what it holds
    if sps.issparse(a):
        return [type(a).__name__, sorted(item for item in vars(a).items() if item[0] not in _NOT_CONTENT)]

    # The containers a hash is taken of are walked
    if type(a) in (list, tuple):
        items = [_content_of(item) for item in a]
        return a if all(new is old for new, old in zip(items, a)) else type(a)(items)
    if type(a) is dict:
        values = {key: _content_of(value) for key, value in a.items()}
        return a if all(values[key] is value for key, value in a.items()) else values

    # Anything else is hashed as it is
    return a
