"""Tests for etc/molecules/dac_reaction.py: the merged system and the matching tables of the two reactions.

The reference merges five molecules (six, three, nine, nine and three protons) and writes each reaction's matching
table one-based. The tables here are the reference's numbers, shifted to zero-based in one place, so that they do not
share a transcription with the module. Each reactant proton must land inside the product that the table names.

Coverage: PARTIAL -- what the function returns and how its parts fit together. The chemical shifts and the couplings
are transcribed data, and the simulations that use them are run by the examples that import this function.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import dac_reaction

# The reference's kin{1}.matching and kin{2}.matching, one-based, as printed there
REFERENCE_ENDO_MATCHING = [[1, 12], [2, 17], [3, 18], [4, 16], [5, 10], [6, 11], [7, 14], [8, 15], [9, 13]]
REFERENCE_EXO_MATCHING = [[1, 21], [2, 26], [3, 27], [4, 25], [5, 19], [6, 20], [7, 23], [8, 24], [9, 22]]


@pytest.fixture(scope='module')
def reaction():
    """One call: it parses four Gaussian logs."""
    return dac_reaction()


def test_four_items_come_back(reaction):
    assert len(reaction) == 4


def test_the_merged_system_holds_thirty_protons(reaction):
    sys, _inter, _bas, _kin = reaction
    assert sys['isotopes'] == ['1H'] * 30
    assert len(sys['labels']) == 30


def test_the_molecule_labels_stay_in_merge_order(reaction):
    sys, _inter, _bas, _kin = reaction
    assert sys['labels'][:6] == ['HB', 'HA', 'HAp', 'HBp', 'HCp', 'HC']
    assert sys['labels'][6:9] == ['H7', 'H8', 'H9']
    assert sys['labels'][-3:] == ['H28', 'H29', 'H30']


def test_only_the_solvent_protons_carry_explicit_relaxation_rates(reaction):
    _sys, inter, _bas, _kin = reaction
    assert inter['r1_rates'] == [0] * 27 + [0.5] * 3
    assert inter['r2_rates'] == [0] * 27 + [0.5] * 3


def test_the_basis_is_the_references(reaction):
    _sys, _inter, bas, _kin = reaction
    assert bas['formalism'] == 'sphten-liouv'
    assert bas['approximation'] == 'IK-2'
    assert bas['connectivity'] == 'scalar_couplings'
    assert bas['prox_level'] == 1


@pytest.mark.parametrize(
    'reaction_index, product_index, reference_matching, product_protons',
    [
        (0, 2, REFERENCE_ENDO_MATCHING, range(9, 18)),
        (1, 3, REFERENCE_EXO_MATCHING, range(18, 27)),
    ],
)
def test_each_reaction_is_the_references_less_one(
    reaction, reaction_index, product_index, reference_matching, product_protons
):
    _sys, _inter, _bas, kin = reaction
    table = kin[reaction_index]
    assert table['reactants'] == [0, 1]
    assert table['products'] == product_index
    np.testing.assert_array_equal(table['matching'], np.array(reference_matching) - 1)

    # The nine reactant protons, each mapped onto its own proton of the product
    assert sorted(table['matching'][:, 0].tolist()) == list(range(9))
    assert sorted(table['matching'][:, 1].tolist()) == list(product_protons)
