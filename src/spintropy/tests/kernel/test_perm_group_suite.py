"""
Tests permutation group database metadata. Syntax:

    test_perm_group_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks the real-valued-character Abelian permutation subgroups
against explicit element tables, explicit character tables, character
orthogonality, closure, commutativity, and involution order.

Translated from test_perm_group_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from spintropy import perm_group
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_perm_group_suite():
    """real-valued-character Abelian permutation subgroup tables must be exact and internally consistent."""

    # Check the S6 Abelian subgroup table
    G = perm_group('S6A')
    # DIV: 15b2192c39881d0a46929e
    # fmt: off
    elements_ref = np.array([
        [1, 2, 3, 4, 5, 6], [2, 1, 4, 3, 5, 6], [3, 4, 1, 2, 5, 6], [4, 3, 2, 1, 5, 6],
        [1, 2, 3, 4, 6, 5], [2, 1, 4, 3, 6, 5], [3, 4, 1, 2, 6, 5], [4, 3, 2, 1, 6, 5],
    ]) - 1
    chars_ref = np.array([
        [1,  1,  1,  1,  1,  1,  1,  1],
        [1,  1, -1, -1,  1,  1, -1, -1],
        [1, -1,  1, -1,  1, -1,  1, -1],
        [1, -1, -1,  1,  1, -1, -1,  1],
        [1,  1,  1,  1, -1, -1, -1, -1],
        [1,  1, -1, -1, -1, -1,  1,  1],
        [1, -1,  1, -1, -1,  1, -1,  1],
        [1, -1, -1,  1, -1,  1,  1, -1],
    ])
    # fmt: on
    test_close(
        'perm_group S6A elements',
        G['elements'],
        elements_ref,
        1e-15,
        1e-15,
        'S6A is represented by the direct product of S4A and S2',
    )
    test_close(
        'perm_group S6A characters',
        G['class_characters'],
        chars_ref,
        1e-15,
        1e-15,
        'S6A has the real character table of C2 x C2 x C2',
    )

    # Check the S8 Abelian subgroup table
    G = perm_group('S8A')
    # DIV: 15b2192c39881d0a46929e
    # fmt: off
    elements_ref = np.array([
        [1, 2, 3, 4, 5, 6, 7, 8], [2, 1, 4, 3, 5, 6, 7, 8], [3, 4, 1, 2, 5, 6, 7, 8], [4, 3, 2, 1, 5, 6, 7, 8],
        [1, 2, 3, 4, 6, 5, 8, 7], [2, 1, 4, 3, 6, 5, 8, 7], [3, 4, 1, 2, 6, 5, 8, 7], [4, 3, 2, 1, 6, 5, 8, 7],
        [1, 2, 3, 4, 7, 8, 5, 6], [2, 1, 4, 3, 7, 8, 5, 6], [3, 4, 1, 2, 7, 8, 5, 6], [4, 3, 2, 1, 7, 8, 5, 6],
        [1, 2, 3, 4, 8, 7, 6, 5], [2, 1, 4, 3, 8, 7, 6, 5], [3, 4, 1, 2, 8, 7, 6, 5], [4, 3, 2, 1, 8, 7, 6, 5],
    ]) - 1
    chars_ref = np.array([
        [1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1],
        [1,  1, -1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1,  1, -1, -1],
        [1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1],
        [1, -1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1],
        [1,  1,  1,  1,  1,  1,  1,  1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1,  1, -1, -1,  1,  1, -1, -1, -1, -1,  1,  1, -1, -1,  1,  1],
        [1, -1,  1, -1,  1, -1,  1, -1, -1,  1, -1,  1, -1,  1, -1,  1],
        [1, -1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1, -1,  1,  1, -1],
        [1,  1,  1,  1, -1, -1, -1, -1,  1,  1,  1,  1, -1, -1, -1, -1],
        [1,  1, -1, -1, -1, -1,  1,  1,  1,  1, -1, -1, -1, -1,  1,  1],
        [1, -1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1],
        [1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1],
        [1,  1,  1,  1, -1, -1, -1, -1, -1, -1, -1, -1,  1,  1,  1,  1],
        [1,  1, -1, -1, -1, -1,  1,  1, -1, -1,  1,  1,  1,  1, -1, -1],
        [1, -1,  1, -1, -1,  1, -1,  1, -1,  1, -1,  1,  1, -1,  1, -1],
        [1, -1, -1,  1, -1,  1,  1, -1, -1,  1,  1, -1,  1, -1, -1,  1],
    ])
    # fmt: on
    test_close(
        'perm_group S8A elements',
        G['elements'],
        elements_ref,
        1e-15,
        1e-15,
        'S8A is represented by a maximal C2 x C2 x C2 x C2 subgroup',
    )
    test_close(
        'perm_group S8A characters',
        G['class_characters'],
        chars_ref,
        1e-15,
        1e-15,
        'S8A has the real character table of C2 x C2 x C2 x C2',
    )

    # Check structural consistency of all real-valued-character Abelian options
    group_names = ['S4A', 'S6A', 'S8A']
    group_degrees = [4, 6, 8]
    group_orders = [4, 8, 16]
    for n in range(len(group_names)):
        # Get the group under test
        G = perm_group(group_names[n])

        # Check scalar group metadata
        test_true(
            f'{group_names[n]} scalar metadata',
            (G['order'] == group_orders[n])
            and (G['nclasses'] == group_orders[n])
            and (G['n_irreps'] == group_orders[n]),
            'Abelian real-character subgroup metadata must match the group order',
        )
        test_true(
            f'{group_names[n]} maximum real-character order',
            G['order'] == 2 ** (group_degrees[n] // 2),
            'real-character Abelian subgroup order must be maximal for the permutation degree',
        )

        # Check class and irrep dimensions
        # DIV: 92f17a8935e486583ad838
        test_close(
            f'{group_names[n]} singleton classes',
            G['class_sizes'],
            np.ones(group_orders[n]),
            1e-15,
            1e-15,
            'Abelian subgroup conjugacy classes are singletons',
        )
        test_close(
            f'{group_names[n]} irrep dimensions',
            G['irrep_dims'],
            np.ones(group_orders[n]),
            1e-15,
            1e-15,
            'Abelian subgroup irreducible representations are one-dimensional',
        )

        # Check character reality and orthogonality
        # DIV: 64050c8b9b77b8553af672
        test_true(
            f'{group_names[n]} real characters',
            np.isrealobj(G['class_characters']) and bool(np.all(np.abs(G['class_characters'].ravel(order='F')) == 1)),
            'real-valued-character Abelian subgroup characters must be signs',
        )
        test_close(
            f'{group_names[n]} character orthogonality',
            G['class_characters'] @ G['class_characters'].T,
            group_orders[n] * np.eye(group_orders[n]),
            1e-15,
            1e-15,
            'Abelian subgroup character rows must be orthogonal',
        )

        # Initialise multiplication checks
        group_closed = True
        group_comm = True
        group_invol = True
        group_perm = True
        identity = np.arange(group_degrees[n])

        # Check every permutation and every product
        for k in range(G['order']):
            element = G['elements'][k, :]
            group_perm = group_perm and bool(np.array_equal(np.sort(element), identity))
            group_invol = group_invol and bool(np.array_equal(element[element], identity))
            for m in range(G['order']):
                prod_left = G['elements'][k, G['elements'][m, :]]
                prod_right = G['elements'][m, G['elements'][k, :]]
                # DIV: ee5b3c35017cfef4cc96d4
                group_closed = group_closed and bool(np.any(np.all(G['elements'] == prod_left, axis=1)))
                group_comm = group_comm and bool(np.array_equal(prod_left, prod_right))

        # Check permutation-table structure
        test_true(
            f'{group_names[n]} permutation rows',
            group_perm,
            'all group elements must be valid permutation rows',
        )
        test_true(
            f'{group_names[n]} closure',
            group_closed,
            'the listed permutation rows must be closed under composition',
        )
        test_true(
            f'{group_names[n]} commutativity',
            group_comm,
            'the listed permutation rows must commute',
        )
        test_true(
            f'{group_names[n]} involutions',
            group_invol,
            'all real-character Abelian subgroup elements must square to identity',
        )

        # Check maximality inside the ambient symmetric group
        central_count = 0
        # DIV: 2b1b17ad0622e2d0c3f037
        all_perms = np.array(list(itertools.permutations(identity)))
        for k in range(all_perms.shape[0]):
            central_perm = True
            for m in range(G['order']):
                central_perm = central_perm and bool(
                    np.array_equal(all_perms[k, G['elements'][m, :]], G['elements'][m, all_perms[k, :]])
                )
            central_count = central_count + int(central_perm)
        test_true(
            f'{group_names[n]} centraliser',
            central_count == G['order'],
            'the subgroup centraliser must be the subgroup itself',
        )
