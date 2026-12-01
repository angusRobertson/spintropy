"""
Saves the current parallel pool ValueStore into a file. The
snapshot contains keys and values only; callback functions are
session-local and are not stored. Syntax:

    save_vstore(file_name)

Parameters:

    file_name - a character string specifying the
                destination file

Note: Spintropy has no parallel pool ValueStore. The session
      pool in kernel/utilities/parallel.py carries one broadcast
      payload per call and no key-value store, and the operator,
      Hamiltonian and propagator caches are held as pickle files
      in the scratch directory. The store is fetched through a
      private accessor that returns nothing, so this function
      refuses rather than writing a snapshot that is empty for a
      reason the caller cannot see.

Note: the snapshot is a pickle holding a dict with the two keys
      key_set and val_set, because the stored values are arbitrary
      Python objects, and the file name is used exactly as given
      rather than having an extension appended.

Translated from save_vstore.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=save_vstore.m

"""

from __future__ import annotations

from collections.abc import Mapping

import pickle


def save_vstore(file_name: str) -> None:
    """Saves the current parallel pool ValueStore into a file.

    Parameters
    ----------
    file_name : str
        A non-empty character string specifying the destination
        file. It is used exactly as given.

    Raises
    ------
    RuntimeError
        If there is no parallel pool ValueStore to snapshot, which
        in Spintropy is always the case.
    """

    # Check consistency
    _grumble(file_name)

    # Get the ValueStore of the current parallel pool
    store = _pool_value_store()

    # There is nothing to snapshot without one
    if store is None:
        raise RuntimeError(
            'no current parallel pool found. Spintropy has no parallel pool ValueStore: the session pool in '
            'kernel/utilities/parallel.py carries one broadcast payload per call and no key-value store, and '
            'the operator, Hamiltonian and propagator caches that MATLAB Spinach keeps on the ValueStore are '
            'kept as pickle files in the scratch directory here.'
        )

    # Get all keys
    key_set = list(store.keys())

    # An empty store contributes a value list of the same size
    if not key_set:
        val_set: list = []
    else:
        val_set = [store[key] for key in key_set]

    # Save the snapshot
    # DIV: 059705ce57f419be4e5db3
    with open(file_name, 'wb') as snapshot_file:
        pickle.dump({'key_set': key_set, 'val_set': val_set}, snapshot_file, protocol=pickle.HIGHEST_PROTOCOL)


def _pool_value_store() -> Mapping[str, object] | None:
    """The ValueStore of the current parallel pool, or None if there is none.

    The session pool built by ``parfor`` holds one pickled broadcast payload
    per call in each worker rather than a key-value store the client can
    read, so this returns nothing, and it is the one place a later decision
    on pool state would change.

    Returns
    -------
    Mapping[str, object] or None
        The key-value store of the current parallel pool. Always None.
    """

    # GAP: a9b3676a98cc28fde2a090
    return None


def _grumble(file_name: str) -> None:
    """Consistency enforcement for save_vstore inputs.

    Parameters
    ----------
    file_name : str
        Must be a non-empty character string.
    """

    # The file name has to be a non-empty str
    if not isinstance(file_name, str) or file_name == '':
        raise ValueError('file_name must be a non-empty character string.')
