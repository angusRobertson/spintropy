"""Multi-rank product superoperators, and the rank-2 result that must not move.

Target: src/spintropy/kernel/cache/sle_operators.py

`sle_operators` takes a second, mandatory `int_ranks` argument, returns `D` as
one cell per requested rank rather than a flat 5x5 cell of second-rank product
superoperators, keys the disk cache on the requested ranks, and routes every
rank other than 2 through the exact general `clebsch_gordan.m`. The hard-coded
rank-2 bypass is kept bitwise intact, and that is the load-bearing claim: every
SLE simulation in the corpus asks for rank 2 and only rank 2, so code that got
the general path right but perturbed rank 2 would move every one of them.

What is asserted here:

- **Rank 2 is bitwise what the reference record holds.**
  `tests/reference_data/sle_operators_rank_1.npz` is a cache record of the flat
  5x5 `D`, written by the rank-2-only code and kept as this test's oracle. The
  package does not ship it: `sle_operators()` names its records by rank and
  interaction ranks, so it would never load a record of that name. `D[1]` must
  equal it element for element, along with `space_basis`, `Lx`, `Ly` and `Lz`.
- **The general Clebsch-Gordan path is right**, checked against the only
  oracle available without MATLAB: the hard-coded rank-2 bypass, which it must
  reproduce when pointed at rank 2.
- **The rank-indexed container follows the `Q` convention of the code**, `D[r-1]`
  with `None` for ranks that were not requested, and round-trips through the
  cache unchanged.
- **`_grumble` rejects what the `.m`'s `grumble` rejects.**
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import sle_operators
from spintropy.kernel.cache import sle_operators as sle_module
from spintropy.kernel.cache.sle_operators import _clebsch_gordan_bypass, _clebsch_gordan_general

REFERENCE_RECORD = Path(__file__).resolve().parents[2] / 'reference_data' / 'sle_operators_rank_1.npz'


@pytest.fixture(autouse=True)
def _isolated_cache(isolated_cache: Path) -> None:
    """Every cache write here goes to a directory that is empty when the test starts.

    `isolated_cache` lives in `tests/conftest.py` and explains why it is neither
    `tmp_path` nor a fixed folder. It matters most in this module: the build
    tests below assert what a FRESH build produces, the rank-2 one against the
    reference record, and a directory that survived the previous run turns that
    into a comparison of a file with itself.
    """


def _to_sparse(record: dict) -> sps.csc_matrix:
    """Rebuild a sparse matrix from the module's own serialisation form."""
    return sps.csc_matrix((record['data'], (record['row'], record['col'])), shape=record['shape'])


def _max_abs(left, right) -> float:
    """Largest absolute difference between two sparse or dense matrices."""
    diff = left - right
    diff = diff.toarray() if sps.issparse(diff) else np.asarray(diff)
    return float(np.abs(diff).max()) if diff.size else 0.0


def test_rank_two_output_is_bitwise_unchanged():
    """The rank-2 build must reproduce the rank-2-only reference record exactly."""

    reference = np.load(REFERENCE_RECORD, allow_pickle=True)
    Lx, Ly, Lz, D, space_basis = sle_operators(1, [2])

    assert np.array_equal(space_basis, reference['space_basis'])
    assert _max_abs(Lx, _to_sparse(reference['Lx'].item())) == 0.0
    assert _max_abs(Ly, _to_sparse(reference['Ly'].item())) == 0.0
    assert _max_abs(Lz, _to_sparse(reference['Lz'].item())) == 0.0

    D_flat = reference['D_flat'].item()
    for m in range(5):
        for n in range(5):
            assert _max_abs(D[1][m][n], _to_sparse(D_flat[m * 5 + n])) == 0.0


def test_general_clebsch_gordan_reproduces_the_rank_two_bypass():
    """The exact general path must agree with the hard-coded L1=2 formulae."""

    # The screened argument lists the rank-2 build actually feeds the two helpers
    L = np.array([1.0, 2.0, 2.0, 3.0, 2.0, 1.0, 3.0, 2.0], dtype=float)
    L2 = np.array([1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 2.0], dtype=float)
    M1 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 0.0, -1.0, 1.0], dtype=float)
    M2 = np.array([1.0, 1.0, 0.0, -1.0, -2.0, 1.0, 2.0, -1.0], dtype=float)
    L1 = np.full_like(L, 2.0)
    M = M1 + M2

    bypass = _clebsch_gordan_bypass(L, M, L1, M1, L2, M2)
    general = _clebsch_gordan_general(L, M, L1, M1, L2, M2)

    assert np.abs(bypass).max() > 0.0
    assert np.allclose(bypass, general, rtol=0.0, atol=1e-14)


def test_every_requested_rank_is_built_at_its_own_dimension():
    """D[r-1] is (2r+1)x(2r+1); ranks that were not asked for stay None."""

    Lx, Ly, Lz, D, space_basis = sle_operators(3, [1, 3])

    assert len(D) == 3
    assert D[1] is None
    for rank in (1, 3):
        block = D[rank - 1]
        assert len(block) == 2 * rank + 1
        assert all(len(row) == 2 * rank + 1 for row in block)
        assert all(cell.shape == (space_basis.shape[0],) * 2 for row in block for cell in row)
        # Every stored coefficient must be a number. This does NOT establish
        # that each rank took the right path -- see the two tests below, which
        # do, and which exist because this assertion cannot.
        assert all(np.all(np.isfinite(cell.data)) for row in block for cell in row)

    # The rank-1 operators must actually carry something
    assert sum(cell.nnz for row in D[0] for cell in row) > 0


def test_empty_int_ranks_builds_generators_only():
    """An empty request is legal and yields no product superoperators at all."""

    Lx, Ly, Lz, D, space_basis = sle_operators(2, [])

    assert D == []
    assert Lx.shape == (space_basis.shape[0],) * 2


def test_cache_record_round_trips_the_rank_indexed_container():
    """A second call is served from disk and must return the same operators."""

    first = sle_operators(2, [1, 2])
    cache_path = os.path.join(os.environ['SPINTROPY_CACHE'], 'tables', 'sle_operators_rank_2_int_1_2.npz')
    assert os.path.isfile(cache_path), 'the cache record name must carry the requested ranks'

    second = sle_operators(2, [1, 2])
    for rank in (1, 2):
        for m in range(2 * rank + 1):
            for n in range(2 * rank + 1):
                assert _max_abs(first[3][rank - 1][m][n], second[3][rank - 1][m][n]) == 0.0


@pytest.mark.parametrize(
    'int_ranks',
    [[0], [2, 2], [1.5], 'abc', [[1, 2], [3, 4]], [-1]],
)
def test_grumble_rejects_malformed_int_ranks(int_ranks):
    """The message is the .m's, byte for byte."""

    with pytest.raises(ValueError, match='int_ranks must be a row vector of distinct positive integers.'):
        sle_operators(2, int_ranks)


def test_int_ranks_has_no_default():
    """The argument is mandatory, as in the .m, and sle_operators gives it no default."""

    # Called through Any so that the arity is checked at run time, which is
    # where the .m checks it, rather than being rejected by mypy first
    one_argument = cast(Any, sle_operators)
    with pytest.raises(TypeError):
        one_argument(1)


def test_rank_three_never_reaches_the_rank_two_bypass(monkeypatch):
    """The `int_rank == 2` gate is real, checked by making the wrong path fatal.

    `_clebsch_gordan_bypass` is a hard-coded set of L1=2 formulae. Handed L1=3
    arguments it does not raise and does not produce `NaN` -- it produces
    finite, plausible, WRONG coefficients. Measured: flipping the gate to
    `int_rank >= 2` leaves **every** test in this module green, this one
    excepted. So a finiteness assertion cannot see the routing, and neither can
    a shape assertion; the only thing that can is refusing to let the wrong
    helper run at all.
    """

    def _explode(*args, **kwargs):
        raise AssertionError('rank 3 was routed through the hard-coded L1=2 bypass')

    monkeypatch.setattr(sle_module, '_clebsch_gordan_bypass', _explode)
    _, _, _, D, _ = sle_operators(3, [3])
    assert D[2] is not None
    assert sum(cell.nnz for row in D[2] for cell in row) > 0


def test_rank_two_DOES_reach_the_bypass(monkeypatch):
    """The other half: the gate must not have become dead in the safe direction.

    Without this, deleting the bypass branch entirely would pass the test above
    and the one it guards, and the fast path would be silently gone.
    """

    seen = []
    real = sle_module._clebsch_gordan_bypass

    def _spy(*args, **kwargs):
        seen.append(len(args))
        return real(*args, **kwargs)

    monkeypatch.setattr(sle_module, '_clebsch_gordan_bypass', _spy)
    sle_operators(2, [2])
    assert seen, 'rank 2 did not take the bypass'


def _record_directory() -> str:
    """The directory the cache records of this test are written to."""
    return os.path.join(os.environ['SPINTROPY_CACHE'], 'tables')


def test_record_holds_the_returned_operators_under_the_same_keys():
    """The record's keys are the five the reader expects, and its basis is the returned one."""

    result = sle_operators(2, [1])
    with np.load(os.path.join(_record_directory(), 'sle_operators_rank_2_int_1.npz'), allow_pickle=True) as record:
        assert sorted(record.files) == ['D_flat', 'Lx', 'Ly', 'Lz', 'space_basis']
        assert np.array_equal(record['space_basis'], result[4])
        assert np.array_equal(record['Lx'].item()['data'], result[0].tocoo().data)
        assert np.array_equal(record['Lz'].item()['row'], result[2].tocoo().row)


def test_record_save_never_targets_the_final_name(monkeypatch):
    """The save goes to a name of its own, in the same directory, and is renamed."""

    final_name = os.path.join(_record_directory(), 'sle_operators_rank_2_int_1.npz')
    real_savez = np.savez
    targets = []

    def recording_savez(target, **arrays):
        targets.append(target)
        real_savez(target, **arrays)

    monkeypatch.setattr(np, 'savez', recording_savez)
    sle_operators(2, [1])
    assert len(targets) == 1
    assert targets[0] != final_name
    assert os.path.dirname(targets[0]) == os.path.dirname(final_name)
    assert os.path.isfile(final_name)


def test_record_save_that_fails_partway_leaves_no_file_behind(monkeypatch):
    """A write that dies after writing some bytes leaves neither a temporary nor a final file."""

    def failing_savez(target, **arrays):
        with open(target, 'wb') as partial:
            partial.write(b'PK-half-a-record')
        raise OSError('disk full')

    monkeypatch.setattr(np, 'savez', failing_savez)
    with pytest.warns(UserWarning, match='write-protected'):
        result = sle_operators(2, [1])
    assert result[0].shape[0] == result[4].shape[0]
    assert [name for name in os.listdir(_record_directory()) if name.startswith('sle_operators_rank_2_int_1')] == []
