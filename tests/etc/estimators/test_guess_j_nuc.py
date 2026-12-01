"""Database parity for etc/estimators/guess_j_nuc.py.

`guess_j_nuc.m` stores its three coupling tables as cell matrices and selects
rows with `strcmp`, which returns EVERY matching row. All three lookups then
branch three ways -- none, several, exactly one -- and the "several" branch is
an error (the `elseif size(spec_string,1)>1` branch, once per database):

    spec_string=pairs_database(strcmp(...,pairs_database(:,1)),:);
    if isempty(spec_string)
        disp(['WARNING: unknown atom pair ...']);
    elseif size(spec_string,1)>1
        error([spec_string{1} ' coupling has been specified multiple times in the coupling database.']);

The Python module keeps every table as a list of records per descriptor so
that the middle branch stays expressible.

Upstream's removal of the duplicate `C2p_C3p_H2p` record from the triples
database rewrote the data, and nothing else:

- the four generics J_NH, J_CN, J_CCN and J_HNH change sign, and twelve
  literal pair records and six literal triple records with them (B3LYP/pcJ-2,
  negative gamma of 15N; C3'-endo signs for the sugar two-bond couplings);
- the guanine imino record `H_N1` (no such atom) becomes `H1_N1` at -95 Hz,
  and the generic `H1_N1` that shadowed it goes;
- `C_C5` and `H61_N1`, which could never match, are removed, and so is the
  unsorted quad `C2_H22_N2_N1`, which could never be formed;
- `C5_N7` and `C8_N7` get small positive literals instead of the generic;
- four triples get the bonding order of a real chain -- the old orders named
  a non-bonded path and were silently skipped, because the bonded-chain test
  has no else branch -- and the generic duplicate of `C2p_C3p_H2p` goes.

The tests below pin every CHANGED record and an anchor set of unchanged ones
through the public entry point, each on a synthetic residue whose geometry
bonds exactly the chain the record names; the triple records are transcribed
from the `.m` in its 1-based form, so a mis-converted index base fails. One
source guard checks the structure no behavioural test can see.

Coverage: PARTIAL -- this pins the database contents and lookup
semantics described above. The Karplus three-bond pass and the collision
guard are not covered.
"""

from __future__ import annotations

import ast
import inspect
import pathlib

import numpy as np
import pytest

from spintropy import guess_j_nuc

# Bonding is decided by a hard 1.55 Angstrom cutoff, so these two lengths
# make a chain and the diagonal of the triangle does not
BOND = 1.1
LONG_BOND = 1.5

# Chain positions: P0-P1 and P1-P2 are bonded, P0-P2 is 1.86 A and is not
P0, P1, P2 = [0.0, 0.0, 0.0], [LONG_BOND, 0.0, 0.0], [LONG_BOND, BOND, 0.0]


def _guess(labels: list[str], coords: list[list[float]]) -> list[list[float | None]]:
    """Run guess_j_nuc on a single synthetic residue."""
    return guess_j_nuc(
        np.array([1] * len(labels)),
        ['G'] * len(labels),
        list(labels),
        [np.array(xyz, dtype=float) for xyz in coords],
    )


def _chain(key: str, order_1based: tuple[int, int, int]) -> tuple[list[str], list[list[float]]]:
    """Sorted descriptor atoms placed so that exactly L_i-L_j-L_k is a bonded chain."""
    labels = key.split('_')
    coords: list[list[float]] = [[], [], []]
    for position, index in zip((P0, P1, P2), order_1based):
        coords[index - 1] = position
    return labels, coords


def _two_bond(key: str, order_1based: tuple[int, int, int]) -> float | None:
    """The coupling guess_j_nuc writes from the first to the last atom of the chain."""
    labels, coords = _chain(key, order_1based)
    jmatrix = _guess(labels, coords)
    i, _, k = order_1based
    return jmatrix[i - 1][k - 1]


# Pair records whose value upstream's rewrite changed, as the .m at 94507779 has them
CHANGED_PAIRS = [
    ('C1p_N9', -11.0),
    ('C1p_N1', -12.0),
    ('H1_N1', -95.0),
    ('H3_N3', -91.0),
    ('C6_N1', -7.5),
    ('C4_N3', -10.7),
    ('C2_N3', -19.0),
    ('C2_N1', -19.0),
    ('C4_N9', -20.0),
    ('H41_N4', -86.0),
    ('C4_N4', -20.0),
    ('C8_N9', -11.0),
    ('H42_N4', -86.0),
    ('C5_N7', 1.9),
    ('C8_N7', 0.4),
    ('C6_N6', -20.0),
    ('H61_N6', -86.0),
    ('H62_N6', -86.0),
    ('C2_N2', -20.0),
    ('H21_N2', -86.0),
    ('H22_N2', -86.0),
]

# Pair records the rewrite did not change: literals, and one on each untouched generic
UNCHANGED_PAIRS = [
    ('C4_C5', 65.0),
    ('C5_H5', 176.0),
    ('C8_H8', 216.0),
    ('C6_H6', 185.0),
    ('C5_C6', 67.0),
    ('C1p_H1p', 170.0),
    ('C2_H2', 180.0),
    ('C1p_C2p', 65.0),
]

# Triple records whose value or bonding order the rewrite changed, bonding order 1-based as in the .m
CHANGED_TRIPLES = [
    ('C4p_C5p_H4p', (3, 1, 2), 5.5),
    ('C2p_C3p_H3p', (1, 2, 3), 2.3),
    ('C2p_C3p_H2p', (2, 1, 3), -2.3),
    ('C8_H8_N9', (2, 1, 3), -8.0),
    ('C8_H8_N7', (2, 1, 3), -11.0),
    ('C2_H2_N1', (2, 1, 3), -15.0),
    ('C2_H2_N3', (2, 1, 3), -15.0),
    ('C4_C5_N3', (2, 1, 3), -7.0),
    ('C4_C5_N9', (2, 1, 3), -7.0),
    ('C5_C6_N6', (1, 2, 3), -7.0),
    ('C4_C5_N7', (1, 2, 3), -7.0),
    ('C5_C6_N7', (2, 1, 3), -7.0),
    ('C5_C6_N1', (1, 2, 3), -7.0),
    ('C4_C5_N4', (2, 1, 3), -7.0),
    ('C1p_C2p_N9', (2, 1, 3), -7.0),
    ('C1p_C2p_N1', (2, 1, 3), -7.0),
    ('H21_H22_N2', (1, 3, 2), 10.0),
    ('H41_H42_N4', (1, 3, 2), 10.0),
    ('H61_H62_N6', (1, 3, 2), 10.0),
    ('C3p_C4p_H4p', (1, 2, 3), 0.0),
    ('C2p_C3p_H2p1', (3, 1, 2), 0.0),
]

# Triple records the rewrite did not change: both literature blocks, and one on each untouched generic
UNCHANGED_TRIPLES = [
    ('C4p_C5p_H5p', (1, 2, 3), -5.5),
    ('C4p_C5p_H5pp', (1, 2, 3), 2.0),
    ('C4_C5_C6', (1, 2, 3), 9.5),
    ('C4_C8_N9', (1, 3, 2), 8.0),
    ('C2_C4_N3', (1, 3, 2), 10.0),
    ('C1p_C2p_C3p', (1, 2, 3), -1.2),
    ('C5p_H5p_H5pp', (2, 1, 3), -12.0),
    ('C6_N1_N6', (2, 1, 3), 0.0),
    ('C6_H6_N1', (3, 1, 2), 0.0),
    ('C6_H61_N6', (1, 3, 2), 0.0),
    ('C2_C6_N1', (1, 3, 2), 0.0),
]


class TestTheFormerlyDuplicatedTripleResolves:
    """C2p_C3p_H2p has one record, so the triple resolves instead of raising."""

    def test_the_triple_completes_with_the_literature_record(self):
        """The generic duplicate is gone and the literature record reads C3p-C2p-H2p.

        C2p-C3p is 1.5 A, C2p-H2p 1.1 A and C3p-H2p 1.86 A, so the bonded
        chain is C3p-C2p-H2p: bonding order 2,1,3 writes C3p to H2p.
        """
        jmatrix = _guess(['C2p', 'C3p', 'H2p'], [[0, 0, 0], [LONG_BOND, 0, 0], [0, BOND, 0]])
        assert jmatrix[1][2] == -2.3
        assert jmatrix[2][1] is None
        assert jmatrix[0][1] == 65.0
        assert jmatrix[0][2] == 180.0


class TestPairRecords:
    @pytest.mark.parametrize('key, J', CHANGED_PAIRS)
    def test_every_changed_pair_record(self, key, J):
        jmatrix = _guess(key.split('_'), [[0, 0, 0], [BOND, 0, 0]])
        assert jmatrix[0][1] == J

    @pytest.mark.parametrize('key, J', UNCHANGED_PAIRS)
    def test_unchanged_pair_records_are_untouched(self, key, J):
        jmatrix = _guess(key.split('_'), [[0, 0, 0], [BOND, 0, 0]])
        assert jmatrix[0][1] == J

    @pytest.mark.parametrize('key', ['H_N1', 'C_C5', 'H61_N1'])
    def test_removed_pair_records_are_unknown(self, key, capsys):
        jmatrix = _guess(key.split('_'), [[0, 0, 0], [BOND, 0, 0]])
        assert jmatrix[0][1] is None
        assert f'unknown atom pair or unphysical proximity, {key} in residues' in capsys.readouterr().out


class TestTripleRecords:
    @pytest.mark.parametrize('key, order, J', CHANGED_TRIPLES)
    def test_every_changed_triple_record(self, key, order, J):
        value = _two_bond(key, order)
        assert value is not None
        assert value == J

    @pytest.mark.parametrize('key, order, J', UNCHANGED_TRIPLES)
    def test_unchanged_triple_records_are_untouched(self, key, order, J):
        value = _two_bond(key, order)
        assert value is not None
        assert value == J


class TestUniqueDescriptorsStillResolve:
    """Non-vacuity: the guard must not have broken ordinary lookups."""

    def test_one_bond_pair_is_assigned(self):
        """C2p-C3p is a sugar-ring generic, J_CC == 65.0 Hz."""
        jmatrix = _guess(['C2p', 'C3p'], [[0, 0, 0], [LONG_BOND, 0, 0]])
        assert jmatrix[0][1] == 65.0

    def test_two_bond_triple_is_assigned(self):
        """C2p-C3p-H3p carries the C3'-endo literature value +2.3 Hz, bond order 1,2,3.

        The coupling is written to (spin_a, spin_c) -- the two ENDS of the
        chain -- so it lands on C2p/H3p and not on the bonded middle pair.
        """
        jmatrix = _guess(['C2p', 'C3p', 'H3p'], [[0, 0, 0], [LONG_BOND, 0, 0], [LONG_BOND, BOND, 0]])
        assert jmatrix[0][2] == 2.3


def _database_source() -> tuple[dict[str, list[str]], list[ast.If]]:
    """Every database key in guess_j_nuc(), per database, and every `if len(...) > 1` guard."""
    tree = ast.parse(pathlib.Path(inspect.getsourcefile(guess_j_nuc)).read_text())
    (body,) = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'guess_j_nuc']
    keys: dict[str, list[str]] = {'pairs_database': [], 'triples_database': [], 'quads_database': []}
    guards: list[ast.If] = []
    for node in ast.walk(body):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ('pairs_database', 'triples_database'):
                assert isinstance(node.value.func, ast.Name) and node.value.func.id == '_index_database'
                keys[target.id] += [ast.literal_eval(row.elts[0]) for row in node.value.args]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == '_add_quad':
            keys['quads_database'].append(ast.literal_eval(node.args[0]))
        elif (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Call)
            and isinstance(node.test.left.func, ast.Name)
            and node.test.left.func.id == 'len'
            and isinstance(node.test.ops[0], ast.Gt)
            and ast.literal_eval(node.test.comparators[0]) == 1
        ):
            guards.append(node)
    return keys, guards


class TestDatabaseStructure:
    """Source guard: the one change no behavioural test can see is a key that can never be formed."""

    def test_database_keys_are_unique_and_sorted(self):
        keys, _ = _database_source()
        assert {name: len(rows) for name, rows in keys.items()} == {
            'pairs_database': 41,
            'triples_database': 68,
            'quads_database': 97,
        }
        for name, rows in keys.items():
            assert len(rows) == len(set(rows)), name
            assert [key for key in rows if key != '_'.join(sorted(key.split('_')))] == [], name

    def test_the_three_multiple_record_guards_survive(self):
        """The .m keeps `elseif size(spec_string,1)>1` in all three passes.

        No shipped record repeats now, so no behavioural test can reach the
        branch; this stops it being deleted as dead code.
        """
        _, guards = _database_source()
        messages = []
        for guard in guards:
            (stmt,) = guard.body
            assert isinstance(stmt, ast.Raise) and stmt.exc.func.id == 'ValueError'
            (message,) = stmt.exc.args
            messages.append(''.join(str(part.value) for part in message.values if isinstance(part, ast.Constant)))
        assert messages == [' coupling has been specified multiple times in the coupling database.'] * 3


class TestTheRefusalsSpeakMatlabsWords:
    @pytest.mark.parametrize(
        'bad_argument, message',
        [
            ('nuc_typ', r'^nuc_typ must be a cell array of strings\.$'),
            ('pdb_id', r'^pdb_id must be a cell array of strings\.$'),
            ('coords', r'^coords must be a cell array of 3-vectors\.$'),
        ],
    )
    def test_a_non_list_argument_is_refused_with_matlabs_text(self, bad_argument, message):
        arguments = {
            'nuc_num': np.array([1]),
            'nuc_typ': ['G'],
            'pdb_id': ['C2'],
            'coords': [np.zeros(3)],
        }
        arguments[bad_argument] = 'x'
        with pytest.raises(ValueError, match=message):
            guess_j_nuc(**arguments)

    def test_a_triple_collision_says_amino_acids_and_leaves_the_parenthesis_open(self):
        """Two C2p atoms bridge one C3p-H2p pair, so the second chain meets the first one's value."""
        with pytest.raises(ValueError) as excinfo:
            _guess(['C3p', 'C2p', 'C2p', 'H2p'], [[0, 0, 0], [0.5, 0.8, 0], [0.5, -0.8, 0], [1.0, 0, 0]])
        assert str(excinfo.value).startswith('Atom triple: C2p_C3p_H2p in amino acids ')
        assert str(excinfo.value).endswith('(1 collides with other data.')


def test_the_module_opens_with_a_docstring_header():
    import spintropy.etc.estimators.guess_j_nuc as module

    assert module.__doc__ is not None
    assert 'jmatrix = guess_j_nuc(nuc_num, nuc_typ, pdb_id, coords)' in module.__doc__


def test_the_grumble_helper_is_defined_after_the_main_function():
    import ast
    import inspect

    import spintropy.etc.estimators.guess_j_nuc as module

    names = [node.name for node in ast.parse(inspect.getsource(module)).body if isinstance(node, ast.FunctionDef)]
    assert names[-1] == '_grumble'
