"""
Tests deterministic metadata, hashing, and partition helpers. Syntax:

    test_dynamic_metadata_partition_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks hashing stability, duplicate-row removal, parallel-state
metadata, transfer matrices, graph components, and safe partition exits.

Translated from test_dynamic_metadata_partition_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import string

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import isworkernode, md5_hash, path_trace, poolsize, scomponents, tolerances, transfermat, unihash, zte
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_metadata_partition_suite():
    """small metadata and partition helpers must preserve stable identity and exact graph or algebraic behaviour."""

    # Check parallel-state metadata on the client
    pool_count = poolsize()
    test_true(
        'poolsize client scalar',
        isinstance(pool_count, (int, float, np.integer, np.floating))
        and not isinstance(pool_count, bool)
        and (np.size(pool_count) == 1)
        and (pool_count >= 0)
        and (np.mod(pool_count, 1) == 0),
        'poolsize must return a non-negative integer worker count on the client',
    )
    test_true(
        'isworkernode client',
        not isworkernode(),
        'the validation driver runs on the MATLAB client rather than a parallel worker',
    )

    # Check MD5 hash stability and object-type sensitivity
    hash_a = md5_hash([np.array([1.0, 2.0, 3.0]), 'abc'])
    hash_b = md5_hash([np.array([1.0, 2.0, 3.0]), 'abc'])
    hash_c = md5_hash([np.array([1.0, 2.0, 4.0]), 'abc'])
    test_true(
        'md5_hash stable hex',
        (hash_a == hash_b) and len(hash_a) == 32 and all(character in string.hexdigits for character in hash_a),
        'identical MATLAB objects must produce identical 32-character hexadecimal MD5 hashes',
    )
    test_true(
        'md5_hash data sensitivity',
        hash_a != hash_c,
        'changing the serialised object contents must change the MD5 hash',
    )
    test_true(
        'md5_hash storage sensitivity',
        md5_hash(np.eye(2)) != md5_hash(sps.eye(2, format='csc')),
        'full and sparse matrices are distinct MATLAB objects and must hash differently',
    )

    # Check stable duplicate-row removal through hash-table identity
    A = sps.csc_matrix(np.array([[1.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [1.0, 0.0, 2.0], [4.0, 0.0, 0.0]]))
    test_close(
        'unihash stable rows',
        unihash(A),
        sps.csc_matrix(np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [4.0, 0.0, 0.0]])),
        1e-15,
        1e-15,
        'unihash must keep the first occurrence of each unique sparse row in stable order',
    )

    # Check least-squares transfer matrix recovery from overdetermined samples
    T_ref = np.array([[2.0, 1.0], [0.0, -1.0]])
    amp_inps = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    amp_outs = T_ref @ amp_inps
    test_close(
        'transfermat exact recovery',
        transfermat(amp_inps, amp_outs),
        T_ref,
        1e-14,
        1e-14,
        'linearly complete input-output samples must recover the exact linear transfer matrix',
    )

    # Check strongly connected components on a two-component directed graph
    G = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=bool)
    sci = scomponents(G)
    test_true(
        'scomponents component partition',
        (sci[0] == sci[1]) and (sci[2] != sci[0]) and (np.unique(sci).size == 2),
        'nodes one and two are mutually reachable, and node three is a separate component',
    )

    # Check path tracing disabled exit without graph partition work
    spin_system: dict = {'sys': {}}
    spin_system['sys']['output'] = 'hush'
    spin_system['sys']['disable'] = ['pt']
    projectors = path_trace(spin_system, sps.eye(3, format='csc'), None)
    test_true(
        'path_trace disabled projector',
        isinstance(projectors, list) and len(projectors) == 1 and local_isequal(projectors[0], 1),
        'disabled path tracing must return a unit projector placeholder',
    )

    # Check zero-track elimination default exit without Krylov propagation
    spin_system['bas'] = {}
    spin_system['bas']['formalism'] = 'sphten-liouv'
    spin_system['sys']['enable'] = []
    projector = zte(spin_system, sps.eye(3, format='csc'), np.array([[1.0], [0.0], [0.0]]))
    test_true(
        'zte default projector',
        local_isequal(projector, 1),
        'zero-track elimination must be opt-in and return a unit projector placeholder by default',
    )

    # Check explicit zero-track elimination on an invariant coordinate subspace
    spin_system['sys']['enable'] = ['zte']
    spin_system, _ = tolerances(spin_system, {})
    populated = np.array([[0.0], [1.0], [0.0], [0.0]])
    projector = zte(
        spin_system, sps.diags(np.arange(1.0, 5.0), 0, shape=(4, 4), format='csc'), sps.csc_matrix(populated)
    )
    test_true(
        'zte enabled reduction',
        local_isequal(np.array(np.shape(projector)), np.array([4, 1]))
        and local_isequal(projector @ projector.conj().T @ populated, populated),
        'enabled zero-track elimination must retain the populated coordinate and remove three empty tracks',
    )

    # Check that paranoia overrides an explicit zero-track elimination request
    spin_system['sys']['enable'] = ['zte', 'paranoia']
    spin_system, _ = tolerances(spin_system, {})
    projector = zte(spin_system, sps.eye(3, format='csc'), np.array([[1.0], [0.0], [0.0]]))
    test_true(
        'zte paranoia override',
        local_isequal(projector, 1) and 'zte' not in spin_system['sys']['enable'],
        'paranoid tolerances must leave zero-track elimination disabled',
    )


def local_isequal(
    first: sps.spmatrix | np.ndarray | int | float | np.integer | np.floating,
    second: sps.spmatrix | np.ndarray | int | float | np.integer | np.floating,
) -> bool:
    """Exact equality of two numeric values, either of which may be sparse.

    Parameters
    ----------
    first : scipy sparse matrix, np.ndarray or scalar
        Left comparand.

    second : scipy sparse matrix, np.ndarray or scalar
        Right comparand.

    Returns
    -------
    bool
        True when the shapes agree and every element pair is equal.
    """

    # Equality ignores the storage class, so both sides densify
    first_dense = first.toarray() if sps.issparse(first) else np.asarray(first)
    second_dense = second.toarray() if sps.issparse(second) else np.asarray(second)

    # A bare scalar compares as a 1x1 matrix
    if first_dense.ndim == 0:
        first_dense = first_dense.reshape(1, 1)
    if second_dense.ndim == 0:
        second_dense = second_dense.reshape(1, 1)

    # Differently shaped arrays are never equal
    if first_dense.shape != second_dense.shape:
        return False

    # NaN is not equal to itself
    return bool(np.all(first_dense == second_dense))
