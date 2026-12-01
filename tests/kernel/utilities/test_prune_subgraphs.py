"""Tests for kernel/utilities/prune_subgraphs.py.

Target: src/spintropy/kernel/utilities/prune_subgraphs.py

`basis` calls `prune_subgraphs` on every `sphten-liouv` basis, so it runs on
every protein. A dense overlap matrix on `nmr_stochastic/snmr_gb1`, 121,529
subgraphs, is a 151 GiB allocation, so the function keeps the overlap sparse
and walks it in row blocks.

That form has to be answer-for-answer identical to the `.m`'s dense one, so
`dense_reference` below is a literal transcription of `prune_subgraphs.m` —
dense product, dense comparison, implicit expansion against a column — and the
equivalence tests put random, corpus-shaped and adversarially nested tables
through both. `test_the_answer_does_not_depend_on_the_block_size` is the guard
on the one thing blocking could break.

Nothing here has been compared against MATLAB. The reference values are the
`.m`'s own arithmetic, transcribed; the one worked example that upstream ships
is `test_sparse_tensor_graph_suite.m`, and it is pinned first.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.kernel.utilities.prune_subgraphs as module
from spintropy.kernel.utilities.prune_subgraphs import prune_subgraphs


def dense_reference(subgraphs):
    """Literal transcription of `prune_subgraphs.m`, dense from end to end.

    `spin_counts=sum(subgraphs,2); C=subgraphs*transpose(subgraphs);
    supersets=((C==spin_counts)&(transpose(spin_counts)>spin_counts));
    subgraphs=subgraphs(~any(supersets,2),:)`
    """

    if subgraphs.ndim < 2 or subgraphs.shape[0] < 2 or subgraphs.shape[1] < 2:
        return subgraphs
    dense = subgraphs.toarray() if sps.issparse(subgraphs) else np.asarray(subgraphs)
    membership = dense.astype(np.float64)
    spin_counts = membership.sum(axis=1).reshape(-1, 1)
    overlaps = membership @ membership.T
    supersets = (overlaps == spin_counts) & (spin_counts.T > spin_counts)
    return subgraphs[~supersets.any(axis=1), :]


def as_dense(subgraphs):
    """Whatever came back, as a plain boolean ndarray."""

    return subgraphs.toarray() if sps.issparse(subgraphs) else np.asarray(subgraphs)


def containers(table):
    """The same table in each container a caller can legitimately hand over."""

    return {'ndarray': table, 'csr': sps.csr_matrix(table), 'csc': sps.csc_matrix(table)}


def small_set_table(rng, nrows, nspins, sizes):
    """A corpus-shaped table: every row a small set of spins, as `dfpt` returns."""

    table = np.zeros((nrows, nspins), dtype=bool)
    for row in range(nrows):
        size = int(rng.choice(sizes))
        if size:
            table[row, rng.choice(nspins, size=size, replace=False)] = True
    return table


# --------------------------------------------------------------------------
# The one worked example upstream ships, in test_sparse_tensor_graph_suite.m
# --------------------------------------------------------------------------


def test_the_upstream_test_suite_example():
    """`subgraphs=logical([1 1 0;1 0 0;0 1 1;0 1 0])` prunes to `[1 1 0;0 1 1]`."""

    subgraphs = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 1], [0, 1, 0]], dtype=bool)
    reference = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)

    # Row 2 is {spin 1} inside row 1's {spin 1, spin 2}; row 4 is {spin 2},
    # inside both row 1 and row 3; rows 1 and 3 share spin 2 but neither
    # contains the other
    assert np.array_equal(prune_subgraphs(subgraphs), reference)
    assert np.array_equal(as_dense(prune_subgraphs(sps.csc_matrix(subgraphs))), reference)


# --------------------------------------------------------------------------
# The superset rule, and the three ways it looks like a bug
# --------------------------------------------------------------------------


def test_only_a_strictly_larger_subgraph_prunes():
    """`(C==spin_counts)` is containment and `(transpose(spin_counts)>spin_counts)` is strict."""

    table = np.array([[1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 0, 1]], dtype=bool)
    assert np.array_equal(prune_subgraphs(table), table[[1, 2], :])


def test_duplicate_subgraphs_both_survive():
    """Equal rows give `c(j)>c(i)` false in both directions, so neither prunes the other."""

    table = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 0]], dtype=bool)
    assert np.array_equal(prune_subgraphs(table), table[[0, 1], :])


def test_an_empty_subgraph_is_pruned_by_any_non_empty_one():
    """`C(i,j)==0==c(i)` holds everywhere on an empty row, so any `c(j)>0` prunes it."""

    table = np.array([[0, 0, 0], [1, 1, 0], [0, 0, 0]], dtype=bool)
    assert np.array_equal(prune_subgraphs(table), table[[1], :])


def test_a_table_of_nothing_but_empty_subgraphs_is_returned_whole():
    """With every count zero, `c(j)>c(i)` is false everywhere and nothing is pruned."""

    table = np.zeros((4, 3), dtype=bool)
    assert prune_subgraphs(table).shape == (4, 3)


def test_surviving_subgraphs_keep_their_original_order():
    """`subgraphs(~any(supersets,2),:)` is a mask, not a sort."""

    table = np.array([[0, 0, 1, 1], [1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0]], dtype=bool)
    assert np.array_equal(prune_subgraphs(table), table[[0, 2], :])


# --------------------------------------------------------------------------
# DIV: 76af326f4f4cd35164e276, 756c60b7eb4cadaaaba38b -- the sparse overlap is
# answer-for-answer the dense one
# --------------------------------------------------------------------------


@pytest.mark.parametrize('density', [0.05, 0.2, 0.5, 0.9, 1.0])
def test_random_tables_agree_with_the_dense_transcription(density):
    """Every density from nearly empty to solidly full, in all three containers."""

    rng = np.random.default_rng(int(1000 * density))
    for _ in range(40):
        table = rng.random((int(rng.integers(2, 30)), int(rng.integers(2, 12)))) < density
        for name, argument in containers(table).items():
            got = as_dense(prune_subgraphs(argument))
            want = as_dense(dense_reference(argument))
            assert got.shape == want.shape, name
            assert np.array_equal(got, want), name


def test_corpus_shaped_tables_agree_with_the_dense_transcription():
    """Rows of one to four spins over a few dozen, which is what `dfpt` hands `basis`."""

    rng = np.random.default_rng(52)
    for nspins in (12, 40, 90):
        table = small_set_table(rng, 600, nspins, sizes=(0, 1, 2, 3, 4))
        for name, argument in containers(table).items():
            got = as_dense(prune_subgraphs(argument))
            want = as_dense(dense_reference(argument))
            assert got.shape == want.shape, (nspins, name)
            assert np.array_equal(got, want), (nspins, name)


def test_nested_chains_agree_with_the_dense_transcription():
    """Rows built as prefixes of each other, so almost everything is a subset of something."""

    rng = np.random.default_rng(1215)
    for _ in range(30):
        nspins = int(rng.integers(2, 16))
        nrows = int(rng.integers(2, 40))
        table = np.zeros((nrows, nspins), dtype=bool)
        for row in range(nrows):
            table[row, : int(rng.integers(0, nspins + 1))] = True
        got = as_dense(prune_subgraphs(table))
        want = as_dense(dense_reference(table))
        assert got.shape == want.shape
        assert np.array_equal(got, want)


# --------------------------------------------------------------------------
# DIV: f1ad72357ae86c47e72a67 -- the row block is a memory bound, never an answer
# --------------------------------------------------------------------------


@pytest.mark.parametrize('block', [1, 2, 3, 7, 64, 10_000])
def test_the_answer_does_not_depend_on_the_block_size(monkeypatch, block):
    """The blocks partition the rows of one overlap matrix; the union is that matrix."""

    rng = np.random.default_rng(76)
    table = small_set_table(rng, 200, 25, sizes=(0, 1, 2, 3, 4))
    want = as_dense(dense_reference(table))
    monkeypatch.setattr(module, '_ROW_BLOCK', block)
    assert np.array_equal(as_dense(prune_subgraphs(table)), want)


def test_a_superset_is_found_across_a_block_boundary_in_both_directions():
    """A pruning row may sit in a later block than its victim, or in an earlier one."""

    assert module._ROW_BLOCK < 3000
    nrows, nspins = 3000, 6200
    table = np.zeros((nrows, nspins), dtype=bool)

    # Disjoint pairs, so nothing in the filler prunes anything in the filler
    for row in range(nrows):
        table[row, [2 * row + 100, 2 * row + 101]] = True

    # Row 0 is pruned from block 2, row 2999 from block 0
    table[0] = False
    table[0, [0, 1]] = True
    table[2500] = False
    table[2500, [0, 1, 2]] = True
    table[2999] = False
    table[2999, [5, 6]] = True
    table[10] = False
    table[10, [5, 6, 7]] = True

    survivors = prune_subgraphs(table)
    assert survivors.shape[0] == nrows - 2
    assert np.array_equal(survivors, table[[row for row in range(nrows) if row not in (0, 2999)], :])


def test_the_answer_is_still_right_at_twenty_thousand_rows():
    """4000 disjoint quartets and their 3-spin subsets, with a ground truth known by construction.

    The point is the scale: at 20,000 rows a dense overlap takes 4.10 GiB, and
    the sparse overlap here holds 100,000 entries. This test asserts the ANSWER
    at that size and nothing about memory -- no test in this file measures
    memory.
    """

    nblocks, nrows = 4000, 20_000
    rows, cols = [], []
    for block in range(nblocks):
        spins = [4 * block, 4 * block + 1, 4 * block + 2, 4 * block + 3]
        rows.extend([5 * block] * 4)
        cols.extend(spins)
        for dropped in range(4):
            rows.extend([5 * block + 1 + dropped] * 3)
            cols.extend(spin for index, spin in enumerate(spins) if index != dropped)
    table = sps.csr_matrix(
        (np.ones(len(rows), dtype=bool), (np.array(rows), np.array(cols))), shape=(nrows, 4 * nblocks)
    )

    # Only the quartets survive: each 3-spin row sits strictly inside its own
    # quartet, and the quartets are disjoint from one another
    survivors = prune_subgraphs(table)
    assert survivors.shape == (nblocks, 4 * nblocks)
    assert np.array_equal(as_dense(survivors), as_dense(table[[5 * block for block in range(nblocks)], :]))


# --------------------------------------------------------------------------
# The trivial cases, and DIV: 0fcf90114027cb2b356c92
# --------------------------------------------------------------------------


@pytest.mark.parametrize('shape', [(0, 4), (1, 4), (4, 1), (1, 1), (0, 0)])
def test_a_table_too_small_to_have_a_superset_is_handed_straight_back(shape):
    """`(size(subgraphs,1)<2)||(size(subgraphs,2)<2)` is a bare `return`."""

    table = np.ones(shape, dtype=bool)
    assert prune_subgraphs(table) is table


def test_a_zero_dimensional_logical_is_handed_straight_back():
    """MATLAB's `prune_subgraphs(true)` returns `true` on the same short circuit."""

    scalar = np.array(True)
    assert prune_subgraphs(scalar) is scalar


# --------------------------------------------------------------------------
# DIV: bb7f1cfe0be1c52b3607ee -- the container and the caller's own table
# --------------------------------------------------------------------------


@pytest.mark.parametrize('container', ['ndarray', 'csr', 'csc'])
def test_the_container_of_the_input_is_the_container_of_the_output(container):
    """A sparse argument comes back sparse in its own format, a dense one dense."""

    table = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 1]], dtype=bool)
    argument = containers(table)[container]
    result = prune_subgraphs(argument)
    assert type(result) is type(argument)
    assert result.dtype == bool


@pytest.mark.parametrize('container', ['ndarray', 'csr', 'csc'])
def test_the_pruned_table_is_a_copy_and_the_caller_s_is_untouched(container):
    """`astype` always allocates, and the pruning indexes rather than writes.

    The trivial branch is the other half of `DIV: 0fcf90114027cb2b356c92` and
    returns the caller's own object; this branch must not, so writing into the
    result has to leave the argument alone.
    """

    table = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 1], [0, 0, 0]], dtype=bool)
    argument = containers(table)[container]
    result = prune_subgraphs(argument)

    assert result is not argument
    assert np.array_equal(as_dense(argument), table)

    # Writing into the pruned table must not reach back into the argument
    if sps.issparse(result):
        result = result.tolil()
    result[0, 2] = True
    assert np.array_equal(as_dense(argument), table)


# --------------------------------------------------------------------------
# DIV: fe54928f46fefb1b98f30f -- a container that cannot be row-indexed
# --------------------------------------------------------------------------


@pytest.mark.parametrize('constructor', [sps.coo_matrix, sps.bsr_matrix, sps.dia_matrix])
def test_a_sparse_format_that_cannot_be_row_indexed_is_named_in_the_error(constructor):
    """`bsr` raises `NotImplementedError` with an EMPTY message from inside scipy."""

    table = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0]], dtype=bool)
    with pytest.raises(ValueError, match=r"format '(coo|bsr|dia)' does not support boolean row indexing"):
        prune_subgraphs(constructor(table))


@pytest.mark.parametrize('constructor', [sps.csr_matrix, sps.csc_matrix, sps.lil_matrix, sps.dok_matrix, sps.csr_array])
def test_every_other_container_prunes_and_keeps_its_type(constructor):
    """The containers every supported scipy can row-index come back pruned, in their own type."""

    table = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0]], dtype=bool)
    argument = constructor(table)
    result = prune_subgraphs(argument)

    assert type(result) is type(argument)
    assert np.array_equal(as_dense(result), table[[0, 2], :])


class _CooArrayThatIndexes(sps.coo_array):
    """A `coo_array` that row-indexes on every scipy release, by way of csr, and stays this class."""

    def __getitem__(self, key):
        return type(self)(self.tocsr()[key])


# Every scipy container in both flavours, and a coo_array that can index on every release
_EVERY_CONTAINER = {
    name: getattr(sps, name)
    for name in (
        'csr_matrix',
        'csc_matrix',
        'lil_matrix',
        'dok_matrix',
        'coo_matrix',
        'bsr_matrix',
        'dia_matrix',
        'csr_array',
        'csc_array',
        'lil_array',
        'dok_array',
        'coo_array',
        'bsr_array',
        'dia_array',
    )
}
_EVERY_CONTAINER['coo_array_that_indexes'] = _CooArrayThatIndexes


@pytest.mark.parametrize('constructor', list(_EVERY_CONTAINER.values()), ids=list(_EVERY_CONTAINER))
def test_every_container_is_pruned_exactly_when_it_can_be_row_indexed(constructor):
    """Whether a boolean row mask is taken depends on the format, the flavour and the scipy release.

    `coo_array` gained row indexing in scipy 1.17.0 and `coo_matrix` did not, so
    an allow-list of formats or flavours would be wrong on some release.
    `prune_subgraphs` lets the index happen and names the format when it is refused, so the
    expectation here is the container's own answer to the same index.
    """

    table = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0]], dtype=bool)
    argument = constructor(table)

    # Ask the container itself whether it takes a boolean row mask
    try:
        argument[np.array([True, False, True, False]), :]
    except (TypeError, NotImplementedError):
        with pytest.raises(ValueError, match=rf"format '{argument.format}' does not support boolean row indexing"):
            prune_subgraphs(argument)
        return

    # It does, so the pruned table comes back in the same type
    result = prune_subgraphs(argument)
    assert type(result) is type(argument)
    assert np.array_equal(as_dense(result), table[[0, 2], :])


def test_the_overlap_counts_spins_rather_than_or_ing_them():
    """A boolean matmul makes every overlap `True`, and nothing of size two or more prunes.

    Rows of one spin still prune under that mutant, because `True == 1`, which
    is why the upstream four-row example does not catch it.
    """

    # A boolean overlap is True wherever two rows share any spin, and True
    # never equals a count of two or more, so rows 1 and 2 would both survive
    # inside row 3 and the function would return all three rows
    table = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1]], dtype=bool)
    assert np.array_equal(prune_subgraphs(table), table[[2], :])


# --------------------------------------------------------------------------
# grumble, and DIV: 258c24c9755b4081b570a8, bfca008e755c0ce3d42e0a
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    'argument',
    [True, [[True, False]], np.array([[1, 0], [0, 1]]), np.array([[1.0, 0.0], [0.0, 1.0]]), 'subgraphs'],
)
def test_a_non_logical_argument_is_refused(argument):
    """`if ~islogical(subgraphs), error('subgraphs must be a logical array.')`."""

    with pytest.raises(ValueError, match=r'^subgraphs must be a logical array\.$'):
        prune_subgraphs(argument)


def test_a_sparse_argument_of_the_wrong_dtype_is_refused():
    """`islogical` is a property of the type, and a sparse double is not logical."""

    with pytest.raises(ValueError, match=r'^subgraphs must be a logical array\.$'):
        prune_subgraphs(sps.csr_matrix(np.eye(3)))


def test_more_than_two_dimensions_is_refused():
    """`transpose` is undefined for an N-D MATLAB array; numpy would batch the product."""

    with pytest.raises(ValueError, match=r'^subgraphs must be a logical array of at most two dimensions\.$'):
        prune_subgraphs(np.ones((2, 2, 2), dtype=bool))
