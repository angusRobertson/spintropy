"""
Loads the current parallel pool ValueStore from a file. The
current store is cleared before the saved keys and values are
inserted. Callback functions are session-local and are not
loaded. Syntax:

    load_vstore(file_name)

Parameters:

    file_name - a character string specifying the
                source file

Note: Spintropy has no parallel pool ValueStore. The session
      pool in kernel/utilities/parallel.py carries one broadcast
      payload per call and no key-value store, and the operator,
      Hamiltonian and propagator caches are held as pickle files
      in the scratch directory. The store is fetched through a
      private accessor that returns nothing, so this function reads
      the snapshot, checks it, and then refuses, rather than
      restoring the keys into a place the caller cannot see.

Note: the snapshot is the pickle that save_vstore writes: a dict
      with the two keys key_set and val_set, holding a list of
      strings and a list of arbitrary Python objects. The file
      name is used exactly as given rather than having an
      extension appended.

Note: pickle.load executes arbitrary code from the file it is
      given, so a snapshot is only as trustworthy as its source.

Translated from load_vstore.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=load_vstore.m

"""

from __future__ import annotations

from collections.abc import MutableMapping

import os
import pickle


def load_vstore(file_name: str) -> None:
    """Loads the current parallel pool ValueStore from a file.

    Parameters
    ----------
    file_name : str
        A non-empty character string naming an existing file that
        holds a snapshot written by save_vstore. It is used exactly
        as given.

    Raises
    ------
    ValueError
        If file_name is not a non-empty character string, does not
        point at an existing file, or the file does not hold a
        ValueStore snapshot.
    RuntimeError
        If there is no parallel pool ValueStore to restore into,
        which in Spintropy is always the case.
    """

    # Check consistency
    _grumble(file_name)

    # Load the snapshot
    # DIV: 0dba8e1d2f5aed58e2c8f7
    with open(file_name, 'rb') as snapshot_file:
        snapshot = pickle.load(snapshot_file)

    # Check snapshot format
    # DIV: 60457aad1a547905095a9c
    if (
        not isinstance(snapshot, dict)
        or 'key_set' not in snapshot
        or 'val_set' not in snapshot
        or not _is_string_array(snapshot['key_set'])
        or not isinstance(snapshot['val_set'], list)
        or len(snapshot['key_set']) != len(snapshot['val_set'])
    ):
        raise ValueError('the file must contain a ValueStore snapshot from save_vstore.')

    # Get the ValueStore of the current parallel pool
    store = _pool_value_store()

    # There is nothing to restore into without one
    if store is None:
        raise RuntimeError(
            'no current parallel pool found. Spintropy has no parallel pool ValueStore: the session pool in '
            'kernel/utilities/parallel.py carries one broadcast payload per call and no key-value store, and '
            'the operator, Hamiltonian and propagator caches that MATLAB Spinach keeps on the ValueStore are '
            'kept as pickle files in the scratch directory here.'
        )

    # Remove current keys
    old_keys = list(store.keys())
    if old_keys:
        for old_key in old_keys:
            del store[old_key]

    # Insert saved keys and values
    if snapshot['key_set']:
        for key, value in zip(snapshot['key_set'], snapshot['val_set']):
            store[key] = value


def _pool_value_store() -> MutableMapping[str, object] | None:
    """The ValueStore of the current parallel pool, or None if there is none.

    The counterpart of the accessor of the same name in ``save_vstore.py``.
    The session pool built by ``parfor`` holds one pickled broadcast payload
    per call in each worker rather than a key-value store the client can
    read, so this returns nothing, and it is the one place a later decision
    on pool state would change. The reader half needs to delete and to insert, so the promise
    is a ``MutableMapping`` where the writer half promises only a ``Mapping``.

    Returns
    -------
    MutableMapping[str, object] or None
        The key-value store of the current parallel pool. Always None.
    """

    # GAP: 13feaf8388781c05ee1707
    return None


def _is_string_array(candidate: object) -> bool:
    """True for a list of str.

    A Python list carries no guarantee about the types of its elements, so
    they are tested one by one.
    """

    return isinstance(candidate, list) and all(isinstance(element, str) for element in candidate)


def _grumble(file_name: str) -> None:
    """Consistency enforcement for load_vstore inputs.

    Parameters
    ----------
    file_name : str
        Must be a non-empty character string pointing at an
        existing file.
    """

    # The file name has to be a non-empty str
    if not isinstance(file_name, str) or file_name == '':
        raise ValueError('file_name must be a non-empty character string.')

    # The file has to be there, and a directory is not a file
    if not os.path.isfile(file_name):
        raise ValueError('file_name does not point to an existing file.')
