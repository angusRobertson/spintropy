"""Tests for kernel/operators/superop.py.

Target: src/spintropy/kernel/operators/superop.py

`superop()` maps every path through the active spins' sub-algebra onto the
whole basis. For each path it finds the source and the destination subspaces
(the basis rows whose active spins sit in the path's states) and pairs their
rows by the passive part, the columns of the spins the operator does not act
on. The .m reads both subspaces out of the sparse basis inside the path loop.
`superop()` retrieves each distinct subspace once per call, lays the passive
part of all their rows side by side in one dense block, and reads each path's
two subspaces out of that block as slices (`DIV: 046bf40b2cef5bc548f0a0`).
Reading the subspaces inside the loop costs four scipy sparse indexing calls
for each path that lands, each with a fixed overhead of tens of microseconds
whatever its size. A three-proton frame Hamiltonian has about 1500 such paths,
and that reading would make `superop()` nearly all of the frame's time. Where
the two passive parts differ, as they do in a restricted basis,
`_ismember_rows` stands in for `ismember(...,'rows')`; it labels the distinct
rows of both arrays at once (`KEEP: 8237a564478d303b02c3ba`), where comparing
the rows one pair at a time would take about 14.6 million `np.array_equal`
calls for one frame of eight protons in an IK-0 basis.

Three claims carry the weight:

- **The result is the one the .m's per-path reading gives, exactly.** Every
  opspec of one and two active spins, on every side, is compared against a
  transcription of the .m's subspace matching that reads each subspace out of
  the basis on its own, with `ismember(...,'rows')` as a first-match lookup.
  The comparison is of the whole three-column array: row order, values to the
  last bit, and dtype. The systems are a complete basis of three protons (the
  `from_md` examples' system), a complete basis with a spin-1, and an IK-0
  basis in which source and destination subspaces differ, so the
  `ismember` branch is compared too; a spy proves that it is reached. Every
  opspec with all three spins active is compared the same way on three
  protons at IK-0 level 2, where no passive column is left and some
  destinations are not in the basis; a spy proves that `_ismember_rows` meets
  rows of no columns and an empty destination there. The IK-0 comparison is
  also run with the basis held as a dense int64 and a dense float64 array.
- **The basis is read a fixed number of times per side, whatever the number
  of paths.** A counting basis records every sparse indexing call made on it
  and on what is cut from it. One side reads it three times: its active
  columns, the retrieved rows, and their passive columns. Reading the
  subspaces inside the path loop reads it four more times for each path that
  lands.
- **`_ismember_rows` is MATLAB's `ismember(A,B,'rows')`, without comparing
  rows a pair at a time.** It returns the lowest index in B, as MATLAB does,
  where B holds a row more than once, and handles an empty B and rows of no
  columns. A spy on `np.array_equal` proves that the number of comparisons
  does not grow with the number of row pairs.

Three more checks hold whatever `superop()` does inside, so they do not lean
on any transcription of the .m:

- **The superoperator is the product it represents.** Seen through the
  projector `sphten2zeeman()` builds, every one of them equals the
  Zeeman-Liouville superoperator of the same product operator, built from the
  Hilbert-space spherical tensors alone. The structure tables hold
  `<T_a|T_n T_b>` between normalised tensors, so in a basis of orthonormal
  states the matrix is `P' L P / prod(mults)`, in a complete basis and, as a
  compression, in a restricted one.
- **A restricted basis holds the complete basis's elements between its own
  states, exactly.** Four protons at IK-0 reach `_ismember_rows`; the same
  four in a complete basis never do, because there every source and
  destination passive part is the same array. A spy confirms both, so the two
  sides of each comparison take different branches of `superop()`.
- **The cost does not grow with the paths, however it is spent.** A basis
  that counts every sparse indexing call and densification, on itself and on
  each piece cut from it, sees the same count for every operator, though the
  number of paths runs from 2 to 56. A trace that counts the lines of Python
  run inside `_ismember_rows` sees no more for ten times the rows, whatever
  the rows are compared with.

One more test crafts a structure-table page whose every path leaves or enters
the unit state, so that both halves of a commutator remove every path and
return the zero placeholder. The empty first entry of the list the retrieved
rows are concatenated from is what keeps that call valid.
"""

from __future__ import annotations

import importlib
import itertools
import sys

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, irr_sph_ten, sphten2zeeman, superop

# The module, for its private helper; the flat name superop is the function
superop_module = importlib.import_module('spintropy.kernel.operators.superop')

# Sides superop() accepts from its callers
SIDES = ('left', 'right', 'comm', 'acomm')


def _spin_system(isotopes: list[str], bas: dict) -> dict:
    """A hushed spin system with no interactions, in the sphten-liouv basis described by bas."""

    spin_system = create({'magnet': 14.1, 'isotopes': isotopes, 'output': 'hush'}, {})
    return basis(spin_system, dict(bas, formalism='sphten-liouv'))


def _three_protons() -> dict:
    """Three protons in a complete basis, as the from_md examples build them."""

    return _spin_system(['1H', '1H', '1H'], {'approximation': 'none'})


def _quadrupolar_trio() -> dict:
    """A spin-1 beside two spin-1/2, complete basis."""

    return _spin_system(['14N', '1H', '13C'], {'approximation': 'none'})


def _restricted_five() -> dict:
    """Five protons, IK-0 at two-spin order: subspaces whose passive parts differ."""

    return _spin_system(['1H'] * 5, {'approximation': 'IK-0', 'inter_level': 2})


SYSTEMS = {
    'three protons, complete': _three_protons,
    'spin-1 trio, complete': _quadrupolar_trio,
    'five protons, IK-0 level 2': _restricted_five,
}


def _opspecs(spin_system: dict):
    """Every opspec with one or two active spins, each active spin in each of its non-unit states."""

    nspins = spin_system['comp']['nspins']
    mults = spin_system['comp']['mults']
    for n_active in (1, 2):
        for spins in itertools.combinations(range(nspins), n_active):
            for states in itertools.product(*[range(1, int(mults[spin]) ** 2) for spin in spins]):
                opspec = np.zeros(nspins, dtype=int)
                opspec[list(spins)] = states
                yield opspec


def _reference_superop(spin_system: dict, opspec: np.ndarray, side: str) -> np.ndarray:
    """The .m's subspace matching, reading each subspace out of the basis on its own.

    The paths are enumerated as `superop()` enumerates them (row-major over each
    structure-table page), so the rows come out in its order.
    """

    # The two composite sides, as the .m builds them
    if side == 'comm':
        left = _reference_superop(spin_system, opspec, 'leftofcomm')
        right = _reference_superop(spin_system, opspec, 'rightofcomm')
        right[:, 2] = -right[:, 2]
        return np.vstack([left, right])
    if side == 'acomm':
        return np.vstack(
            [_reference_superop(spin_system, opspec, 'left'), _reference_superop(spin_system, opspec, 'right')]
        )

    # Paths through the sub-algebra: the Kronecker product of each active spin's page
    active_spins = np.nonzero(opspec)[0]
    tables = spin_system['bas']['lpst' if side in ('left', 'leftofcomm') else 'rpst']
    from_idx = np.zeros((1, 0), dtype=int)
    to_idx = np.zeros((1, 0), dtype=int)
    coeff = None
    for spin in active_spins:
        page = tables[int(spin_system['comp']['mults'][spin])][int(opspec[spin]), :, :]
        destin, source = np.nonzero(page)
        values = page[destin, source]
        n_paths = from_idx.shape[0]
        from_idx = np.hstack([np.repeat(from_idx, len(source), axis=0), np.tile(source, n_paths)[:, None]])
        to_idx = np.hstack([np.repeat(to_idx, len(destin), axis=0), np.tile(destin, n_paths)[:, None]])
        coeff = values if coeff is None else np.repeat(coeff, len(values)) * np.tile(values, len(coeff))

    # Commuting paths drop out of the two halves of a commutator
    if side in ('leftofcomm', 'rightofcomm'):
        keep = (from_idx.sum(axis=1) != 0) & (to_idx.sum(axis=1) != 0)
        from_idx, to_idx, coeff = from_idx[keep], to_idx[keep], coeff[keep]

    # Each path's subspaces, read out of the dense basis one at a time
    basis_matrix = spin_system['bas']['basis']
    dense_basis = basis_matrix.toarray() if sps.issparse(basis_matrix) else np.asarray(basis_matrix)
    active_part = dense_basis[:, active_spins]
    parts = []
    for path in range(from_idx.shape[0]):
        source_rows = np.flatnonzero(np.all(active_part == from_idx[path], axis=1))
        destin_rows = np.flatnonzero(np.all(active_part == to_idx[path], axis=1))
        if len(source_rows) == 0:
            continue
        source_passive = np.delete(dense_basis[source_rows], active_spins, axis=1)
        destin_passive = np.delete(dense_basis[destin_rows], active_spins, axis=1)

        # isequal(source_subsp,destin_subsp): the raw indices
        if np.array_equal(source_passive, destin_passive):
            parts.append(np.column_stack([source_rows, destin_rows, coeff[path] * np.ones(len(source_rows))]))
            continue

        # ismember(source_subsp,destin_subsp,'rows'): the first destination row with the same passive part
        first_match: dict[tuple, int] = {}
        for position, row in enumerate(map(tuple, destin_passive)):
            first_match.setdefault(row, position)
        hits = [(k, first_match[row]) for k, row in enumerate(map(tuple, source_passive)) if row in first_match]
        if hits:
            source_hits, destin_hits = np.array(hits).T
            parts.append(
                np.column_stack([source_rows[source_hits], destin_rows[destin_hits], coeff[path] * np.ones(len(hits))])
            )

    # The .m's [1 1 0] when no path lands anywhere
    if not parts:
        return np.array([[0, 0, 0]], dtype=float)
    return np.vstack(parts)


class _CountingBasis(sps.csc_matrix):
    """A CSC basis that counts the sparse indexing calls made on it and on what is cut from it."""

    reads = 0

    def __getitem__(self, key):
        type(self).reads += 1
        return super().__getitem__(key)


class TestTheResultIsTheMatlabSubspaceMatching:
    """Retrieving each subspace once changes the cost, not one value."""

    @pytest.mark.parametrize('system_name', list(SYSTEMS))
    def test_every_opspec_and_side_matches_the_reference_exactly(self, system_name):
        spin_system = SYSTEMS[system_name]()
        compared = 0
        for opspec in _opspecs(spin_system):
            for side in SIDES:
                result = superop(spin_system, opspec, side)
                expected = _reference_superop(spin_system, opspec, side)
                assert result.dtype == expected.dtype, (opspec, side)
                assert result.shape == expected.shape, (opspec, side)
                assert result.tobytes() == expected.tobytes(), (opspec, side)
                compared += 1
        assert compared >= 36 * len(SIDES)

    def test_the_ismember_branch_is_compared(self, monkeypatch):
        """The restricted basis reaches `_ismember_rows`, so the comparison above covers it."""

        calls = {'count': 0}
        real_ismember_rows = superop_module._ismember_rows

        def counting_ismember_rows(source_passive, destin_passive):
            calls['count'] += 1
            return real_ismember_rows(source_passive, destin_passive)

        monkeypatch.setattr(superop_module, '_ismember_rows', counting_ismember_rows)
        spin_system = _restricted_five()
        for opspec in _opspecs(spin_system):
            superop(spin_system, opspec, 'left')
        assert calls['count'] > 0

    def test_three_active_spins_in_a_restricted_basis_match_the_reference_exactly(self, monkeypatch):
        """Every spin active leaves no passive column, and the basis holds no destination with all three."""

        # Count the calls of _ismember_rows that meet rows of no columns and an empty destination
        calls = {'no_columns_and_empty_destination': 0}
        real_ismember_rows = superop_module._ismember_rows

        def counting_ismember_rows(source_passive, destin_passive):
            if source_passive.shape[1] == 0 and destin_passive.shape[0] == 0:
                calls['no_columns_and_empty_destination'] += 1
            return real_ismember_rows(source_passive, destin_passive)

        monkeypatch.setattr(superop_module, '_ismember_rows', counting_ismember_rows)

        # Three protons at IK-0 level 2: the 37 states with at most two spins out of the unit state
        spin_system = _spin_system(['1H'] * 3, {'approximation': 'IK-0', 'inter_level': 2})
        assert spin_system['bas']['basis'].shape[0] == 1 + 3 * 3 + 3 * 9

        # Every opspec with all three spins active, on every side, against the reference
        compared = 0
        for states in itertools.product(range(1, 4), repeat=3):
            opspec = np.array(states)
            for side in SIDES:
                result = superop(spin_system, opspec, side)
                expected = _reference_superop(spin_system, opspec, side)
                assert result.dtype == expected.dtype, (opspec, side)
                assert result.shape == expected.shape, (opspec, side)
                assert result.tobytes() == expected.tobytes(), (opspec, side)
                compared += 1

        # All 27 opspecs were compared, and the comparison reached the case
        assert compared == 27 * len(SIDES)
        assert calls['no_columns_and_empty_destination'] > 0

    @pytest.mark.parametrize('dtype', [np.int64, np.float64], ids=['int64', 'float64'])
    def test_a_dense_basis_matches_the_reference_exactly(self, dtype):
        """A basis held as a numpy array, as some oracle fixtures hold one, takes the branch that densifies nothing."""

        # Five protons at IK-0 level 2, their basis as a dense array of the given dtype
        spin_system = _restricted_five()
        spin_system['bas']['basis'] = spin_system['bas']['basis'].toarray().astype(dtype)
        assert not sps.issparse(spin_system['bas']['basis'])

        # Every opspec of one and two active spins, on every side, against the reference
        compared = 0
        for opspec in _opspecs(spin_system):
            for side in SIDES:
                result = superop(spin_system, opspec, side)
                expected = _reference_superop(spin_system, opspec, side)
                assert result.dtype == expected.dtype, (opspec, side)
                assert result.shape == expected.shape, (opspec, side)
                assert result.tobytes() == expected.tobytes(), (opspec, side)
                compared += 1
        assert compared == 105 * len(SIDES)


class TestACommutatorHalfWithNoPathLeft:
    """A commutator half whose every path leaves or enters the unit state has nothing left to retrieve."""

    def test_it_returns_the_zero_placeholder(self):
        """A crafted page keeps only paths through the unit state, which both halves remove."""

        # Three protons whose Lz pages keep only their unit row and unit column, copied, never edited in place
        spin_system = _three_protons()
        for table in ('lpst', 'rpst'):
            pages = spin_system['bas'][table][2].copy()
            pages[2, 1:, 1:] = 0
            spin_system['bas'][table] = {**spin_system['bas'][table], 2: pages}

        # Each page still holds paths, and every one of them leaves or enters the unit state
        for table in ('lpst', 'rpst'):
            destin, source = np.nonzero(spin_system['bas'][table][2][2])
            assert len(destin) > 0
            assert np.all((destin == 0) | (source == 0))

        # The one-sided products land, and both commutator halves return the .m's [1 1 0], 0-based
        opspec = np.array([2, 0, 0])
        assert superop(spin_system, opspec, 'left').shape[0] > 1
        assert superop(spin_system, opspec, 'right').shape[0] > 1
        for side in ('leftofcomm', 'rightofcomm'):
            result = superop(spin_system, opspec, side)
            assert result.dtype == np.float64, side
            assert result.tolist() == [[0.0, 0.0, 0.0]], side


class TestANegativeLabelIsNotAPage:
    """A negative label would read a page from the end of the table; the reference fails to index with it."""

    @pytest.mark.parametrize('opspec', [[-1, 0, 0], [0, -2, 0], [3, 0, -1]])
    @pytest.mark.parametrize('side', SIDES)
    def test_it_is_refused_on_every_side(self, opspec, side):
        with pytest.raises(ValueError, match='physically impossible state requested in opspec.'):
            superop(_three_protons(), np.array(opspec), side)

    def test_the_labels_that_work_give_what_they_gave(self):
        """Labels 0 to 3 of a spin 1/2 are the unit operator and the three first-rank states, and all are served."""

        spin_system = _three_protons()
        for label in range(4):
            assert superop(spin_system, np.array([label, 0, 0]), 'left').shape[1] == 3


class TestTheBasisIsReadAFixedNumberOfTimes:
    """The structural pin on the cost: the basis is not read inside the path loop."""

    @pytest.mark.parametrize(
        'opspec',
        [np.array([2, 0, 0]), np.array([1, 3, 0]), np.array([0, 2, 2])],
        ids=['Lz on spin 1', 'L+ L- on spins 1 and 2', 'Lz Lz on spins 2 and 3'],
    )
    @pytest.mark.parametrize('side', ['left', 'leftofcomm', 'rightofcomm'])
    def test_one_side_reads_the_basis_three_times(self, opspec, side):
        spin_system = _three_protons()
        spin_system['bas']['basis'] = _CountingBasis(spin_system['bas']['basis'])
        _CountingBasis.reads = 0
        result = superop(spin_system, opspec, side)

        # A path landed, for which reading the subspaces in the loop pays four reads more
        assert result.shape[0] > 1
        assert _CountingBasis.reads <= 3

    def test_a_commutator_reads_it_three_times_per_side(self):
        spin_system = _three_protons()
        spin_system['bas']['basis'] = _CountingBasis(spin_system['bas']['basis'])
        _CountingBasis.reads = 0
        superop(spin_system, np.array([1, 3, 0]), 'comm')
        assert _CountingBasis.reads <= 6

    def test_the_counting_basis_gives_the_same_result(self):
        """The spy changes nothing it measures."""

        spin_system = _three_protons()
        plain = superop(spin_system, np.array([1, 3, 0]), 'comm')
        spin_system['bas']['basis'] = _CountingBasis(spin_system['bas']['basis'])
        counted = superop(spin_system, np.array([1, 3, 0]), 'comm')
        assert plain.tobytes() == counted.tobytes()


class TestIsmemberRowsIsMatlabsIsmember:
    """The stand-in for `[tf,loc]=ismember(A,B,'rows')`."""

    def test_the_lowest_index_in_b_is_returned(self):
        """MATLAB's loc is the lowest index of a row that B holds more than once."""

        a = np.array([[1, 2], [3, 4], [5, 6], [1, 2]])
        b = np.array([[3, 4], [1, 2], [1, 2], [7, 8]])
        is_member, indices = superop_module._ismember_rows(a, b)
        assert is_member.tolist() == [True, True, False, True]
        assert indices.tolist() == [1, 0, 0, 1]
        assert is_member.dtype == bool
        assert indices.dtype == np.dtype(int)

    def test_an_empty_b_holds_nothing(self):
        is_member, indices = superop_module._ismember_rows(np.array([[0, 1], [2, 3]]), np.zeros((0, 2), dtype=int))
        assert is_member.tolist() == [False, False]
        assert indices.tolist() == [0, 0]

    def test_rows_of_no_columns_all_match_the_first_row(self):
        """With no passive spin left every row is the same empty row, so each matches the first row of B."""

        is_member, indices = superop_module._ismember_rows(np.zeros((3, 0), dtype=int), np.zeros((2, 0), dtype=int))
        assert is_member.tolist() == [True, True, True]
        assert indices.tolist() == [0, 0, 0]

    def test_it_agrees_with_a_row_by_row_search_on_random_rows(self):
        """Small integer rows with many repeats, against the first-match search written out."""

        generator = np.random.default_rng(20261028)
        for _ in range(200):
            n_cols = int(generator.integers(0, 4))
            a = generator.integers(0, 3, size=(int(generator.integers(0, 10)), n_cols))
            b = generator.integers(0, 3, size=(int(generator.integers(0, 10)), n_cols))
            expected_member = [any(np.array_equal(row, other) for other in b) for row in a]
            expected_index = [next((k for k, other in enumerate(b) if np.array_equal(row, other)), 0) for row in a]
            is_member, indices = superop_module._ismember_rows(a, b)
            assert is_member.tolist() == expected_member
            assert indices.tolist() == expected_index

    def test_rows_are_not_compared_a_pair_at_a_time(self, monkeypatch):
        """Sixty rows against sixty with no match took 3600 np.array_equal calls when the search was a double loop."""

        calls = {'count': 0}
        real_array_equal = np.array_equal

        def counting_array_equal(*args, **kwargs):
            calls['count'] += 1
            return real_array_equal(*args, **kwargs)

        a = np.arange(240).reshape(60, 4)
        b = a + 1000
        monkeypatch.setattr(np, 'array_equal', counting_array_equal)
        is_member, _ = superop_module._ismember_rows(a, b)
        monkeypatch.undo()
        assert not is_member.any()
        assert calls['count'] < a.shape[0]


# The four sides a single call of superop() builds, without its recursion
SINGLE_SIDES = ('left', 'right', 'leftofcomm', 'rightofcomm')


def _every_opspec(spin_system: dict, most_active: int):
    """Every opspec with one to most_active active spins, each active spin in each of its non-unit states."""

    nspins = spin_system['comp']['nspins']
    mults = spin_system['comp']['mults']
    for n_active in range(1, most_active + 1):
        for spins in itertools.combinations(range(nspins), n_active):
            for states in itertools.product(*[range(1, int(mults[spin]) ** 2) for spin in spins]):
                opspec = np.zeros(nspins, dtype=int)
                opspec[list(spins)] = states
                yield opspec


def _as_matrix(triplets: np.ndarray, dim: int) -> sps.csc_matrix:
    """superop()'s three columns as the sparse matrix operator() makes of them: row, column, value."""

    return sps.csc_matrix(
        (triplets[:, 2].astype(complex), (np.real(triplets[:, 0]).astype(int), np.real(triplets[:, 1]).astype(int))),
        shape=(dim, dim),
    )


def _zeeman_liouville_product(tensors: dict, mults, opspec: np.ndarray, side: str) -> sps.csc_matrix:
    """The Zeeman-Liouville superoperator of the product operator opspec names, from Hilbert-space matrices alone.

    The operator is the Kronecker product of each spin's spherical tensor, the unit
    matrix on a spin in state 0. State vectors stack the density matrix by columns,
    as sphten2zeeman() does, so vec(O X) = (1 x O) vec(X) and vec(X O) = (O^T x 1) vec(X).
    """

    # The product operator in Hilbert space
    product = sps.csc_matrix(np.ones((1, 1), dtype=complex))
    for spin, state in enumerate(opspec):
        product = sps.kron(product, tensors[int(mults[spin])][int(state)], format='csc')

    # Its left and right product superoperators, and their difference and sum
    unit = sps.identity(product.shape[0], dtype=complex, format='csc')
    left = sps.kron(unit, product, format='csc')
    right = sps.kron(product.T, unit, format='csc')
    return {'left': left, 'right': right, 'comm': left - right, 'acomm': left + right}[side]


def _sorted_triplets(triplets: np.ndarray) -> np.ndarray:
    """Three-column triplets ordered by row index, then by column index."""

    order = np.lexsort((np.real(triplets[:, 1]), np.real(triplets[:, 0])))
    return triplets[order]


def _path_count(spin_system: dict, opspec: np.ndarray, side: str) -> int:
    """How many paths through the active spins' sub-algebra a side keeps, from the structure tables alone."""

    # One page per active spin, rows destination states and columns source states
    mults = spin_system['comp']['mults']
    tables = spin_system['bas']['lpst' if side in ('left', 'leftofcomm') else 'rpst']
    pages = [tables[int(mults[spin])][int(opspec[spin])] for spin in np.flatnonzero(opspec)]
    every_path = int(np.prod([np.count_nonzero(page) for page in pages]))
    if side in ('left', 'right'):
        return every_path

    # A commutator half drops each path that leaves or enters the all-unit state
    from_unit = int(np.prod([np.count_nonzero(page[:, 0]) for page in pages]))
    into_unit = int(np.prod([np.count_nonzero(page[0, :]) for page in pages]))
    unit_to_unit = int(np.prod([page[0, 0] != 0 for page in pages]))
    return every_path - from_unit - into_unit + unit_to_unit


def _counting_copy(matrix: sps.spmatrix) -> tuple[sps.csc_matrix, dict]:
    """A copy of a sparse basis that counts the sparse work done on it.

    Every indexing call and every densification counts, made on the copy or on
    any piece cut from it, whatever the cut is used for afterwards.
    """

    # A CSC matrix whose indexing and densification bump one shared count, and whose pieces do too
    counter = {'operations': 0}

    class CountingBasis(sps.csc_matrix):
        def __getitem__(self, key):
            counter['operations'] += 1
            piece = super().__getitem__(key)
            return CountingBasis(piece) if sps.issparse(piece) else piece

        def toarray(self, *args, **kwargs):
            counter['operations'] += 1
            return super().toarray(*args, **kwargs)

    return CountingBasis(matrix), counter


def _python_lines_run(function, *args) -> int:
    """How many lines of Python run while function runs, in its own frame and in every frame it opens."""

    # A trace function that counts line events, and follows the run into every new frame
    lines = {'count': 0}

    def trace(frame, event, arg):
        if event == 'line':
            lines['count'] += 1
        return trace

    # Trace the call alone, and hand back whatever tracer was there before
    previous_trace = sys.gettrace()
    sys.settrace(trace)
    try:
        function(*args)
    finally:
        sys.settrace(previous_trace)
    return lines['count']


class TestTheSuperoperatorIsTheProductItRepresents:
    """Identities that hold whatever superop() does inside."""

    @pytest.mark.parametrize(
        ('system_name', 'most_active'),
        [('three protons, complete', 3), ('spin-1 trio, complete', 3), ('five protons, IK-0 level 2', 2)],
    )
    def test_it_is_the_zeeman_liouville_product_seen_through_the_basis(self, system_name, most_active):
        """P' L P / prod(mults), for every opspec of up to most_active active spins, on every side."""

        # The system, its single-spin tensors, and the projector into Zeeman-Liouville space
        spin_system = SYSTEMS[system_name]()
        mults = spin_system['comp']['mults']
        tensors = {int(mult): irr_sph_ten(int(mult)) for mult in set(mults)}
        projector = sphten2zeeman(spin_system)
        hilbert_dim = int(np.prod(mults))
        n_states = spin_system['bas']['basis'].shape[0]

        # The projector's columns are orthogonal, each of squared norm prod(mults)
        gram = (projector.conj().T @ projector).toarray()
        assert np.abs(gram - hilbert_dim * np.eye(n_states)).max() < 1e-12

        # Each superoperator against the product it stands for, seen through the projector
        compared = 0
        nontrivial = 0
        for opspec in _every_opspec(spin_system, most_active):
            for side in SIDES:
                result = _as_matrix(superop(spin_system, opspec, side), n_states)
                liouville = _zeeman_liouville_product(tensors, mults, opspec, side)
                expected = (projector.conj().T @ liouville @ projector) / hilbert_dim
                assert abs(result - expected).max() < 1e-12, (opspec, side)
                compared += 1
                nontrivial += bool(abs(expected).max() > 0.1)

        # Every comparison is of a superoperator that is not zero
        assert compared >= 63 * len(SIDES)
        assert nontrivial == compared

    def test_a_restricted_basis_holds_the_complete_basis_elements_between_its_own_states(self, monkeypatch):
        """Four protons at IK-0 against the same four in a complete basis, element for element and bit for bit."""

        # The same four protons in both bases
        complete = _spin_system(['1H'] * 4, {'approximation': 'none'})
        restricted = _spin_system(['1H'] * 4, {'approximation': 'IK-0', 'inter_level': 2})
        complete_states = complete['bas']['basis'].toarray().astype(int)
        restricted_states = restricted['bas']['basis'].toarray().astype(int)

        # Where each state of the complete basis sits in the restricted one, or -1
        complete_row_of = {tuple(state): row for row, state in enumerate(complete_states.tolist())}
        restricted_row = np.full(complete_states.shape[0], -1)
        for row, state in enumerate(restricted_states.tolist()):
            restricted_row[complete_row_of[tuple(state)]] = row

        # Count the calls of _ismember_rows made for each basis
        calls = {'complete': 0, 'restricted': 0}
        calling_basis = {'name': ''}
        real_ismember_rows = superop_module._ismember_rows

        def counting_ismember_rows(source_passive, destin_passive):
            calls[calling_basis['name']] += 1
            return real_ismember_rows(source_passive, destin_passive)

        monkeypatch.setattr(superop_module, '_ismember_rows', counting_ismember_rows)

        # Each opspec and single side, built in both bases
        compared = 0
        for opspec in _every_opspec(restricted, 3):
            for side in SINGLE_SIDES:
                calling_basis['name'] = 'complete'
                whole = superop(complete, opspec, side)
                calling_basis['name'] = 'restricted'
                part = superop(restricted, opspec, side)

                # The complete basis's elements between two restricted states, renumbered
                source = restricted_row[np.real(whole[:, 0]).astype(int)]
                destin = restricted_row[np.real(whole[:, 1]).astype(int)]
                inside = (source >= 0) & (destin >= 0)
                expected = np.column_stack([source[inside], destin[inside], whole[inside, 2]])

                # The placeholder [0, 0, 0] stands for no element at all
                part = part[part[:, 2] != 0]
                assert np.array_equal(_sorted_triplets(part), _sorted_triplets(expected)), (opspec, side)
                compared += 1

        # Every opspec of one to three active spins was compared, and only the restricted basis reached _ismember_rows
        assert compared == 174 * len(SINGLE_SIDES)
        assert calls['complete'] == 0
        assert calls['restricted'] > 0


class TestTheCostDoesNotGrowWithThePaths:
    """Structural pins on the cost, blind to how the work inside is arranged."""

    @pytest.mark.parametrize('system_name', list(SYSTEMS))
    def test_every_operator_costs_the_same_sparse_work(self, system_name):
        """Reading or densifying the basis inside the path loop makes the count follow the paths."""

        # The sparse work of each opspec and single side, beside its number of paths
        spin_system = SYSTEMS[system_name]()
        spin_system['bas']['basis'], counter = _counting_copy(spin_system['bas']['basis'])
        paths = set()
        operations = set()
        for opspec in _every_opspec(spin_system, 2):
            for side in SINGLE_SIDES:
                counter['operations'] = 0
                superop(spin_system, opspec, side)
                operations.add(counter['operations'])
                paths.add(_path_count(spin_system, opspec, side))

        # The operators span many path counts, and every one of them cost the same sparse work
        assert len(paths) >= 4, sorted(paths)
        assert len(operations) == 1, sorted(operations)

    def test_the_counting_copy_changes_nothing(self):
        """The spy changes nothing it measures, on the system with the most path counts."""

        # The same calls on the plain basis and on its counting copy
        spin_system = _quadrupolar_trio()
        plain = [superop(spin_system, opspec, 'comm') for opspec in _every_opspec(spin_system, 2)]
        spin_system['bas']['basis'], _ = _counting_copy(spin_system['bas']['basis'])
        counted = [superop(spin_system, opspec, 'comm') for opspec in _every_opspec(spin_system, 2)]
        assert all(one.tobytes() == other.tobytes() for one, other in zip(plain, counted, strict=True))

    def test_ismember_rows_runs_no_more_python_for_ten_times_the_rows(self):
        """A loop over rows, or over row pairs, in any form, makes the line count follow the rows."""

        # Half the rows of A are rows of B, in shuffled order; the other half are in no row of B
        generator = np.random.default_rng(0x1853D98F)

        def half_found(n_rows: int) -> tuple[np.ndarray, np.ndarray]:
            b = generator.integers(0, 4, size=(n_rows, 5))
            found = b[generator.permutation(n_rows)[: n_rows // 2]]
            missing = generator.integers(10, 14, size=(n_rows - n_rows // 2, 5))
            return np.vstack([found, missing]), b

        # Thirty rows a side, and ten times as many
        few_a, few_b = half_found(30)
        many_a, many_b = half_found(300)

        # Both pairs hold matches and misses, and a first call does any one-off work
        for a, b in ((few_a, few_b), (many_a, many_b)):
            is_member, _ = superop_module._ismember_rows(a, b)
            assert is_member.tolist() == [True] * (a.shape[0] // 2) + [False] * (a.shape[0] - a.shape[0] // 2)

        # The Python the helper runs does not follow the number of rows
        few_lines = _python_lines_run(superop_module._ismember_rows, few_a, few_b)
        many_lines = _python_lines_run(superop_module._ismember_rows, many_a, many_b)
        assert many_lines < 2 * few_lines, (few_lines, many_lines)
