"""Parity tests for kernel/cache/bos_product_table.py.

Ground truth is MATLAB R2025b. Upstream SHIPS the tables it has already
computed as `kernel/cache/bos_product_table_*.mat`; a fresh
run of the else-branch reproduced the shipped nlevels 2 and 3 tables with
max|fresh - cached| = 0 exactly, which is what makes the numbers below safe to
quote. The full nlevels = 2 tables are transcribed here; all 729 elements of
the nlevels = 3 tables were compared separately at max|ML - PY| = 7.065e-16.

The structure-coefficient identity from
`examples/fundamentals/operator_tests/expansions.m` is asserted directly,
because a permutation of the basis or a swap of the left and right tables
would still produce two plausible arrays of the right shape.

The cache is exercised in an isolated directory under the repo's own `tmp/`
(the project keeps scratch files out of /tmp) by repointing the module's
__file__, which is what the cache path is derived from. No .mat is written or
read.

Coverage: SCOPE31-PARTIAL — pins the nlevels = 2 tables against MATLAB, the
product-action identity, the left/right asymmetry, the cache round trip and
the grumble.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

from _paths import ROOT
from spintropy import _paths
from spintropy import bos_product_table, boson_ortho, hdot
from spintropy.kernel.cache import bos_product_table as bos_product_table_module

R = 0.7071067811865475

# bos_product_table(2) as MATLAB R2025b prints it: one 4x4 block per k, rows
# running over n and columns over m. So the literals below are indexed
# [k][n][m] and are transposed to the table's own [n, m, k] afterwards.
# fmt: off
LEFT_2_BY_K = np.array([[[1.0, 0.0, 0.0, 0.0],
                         [0.0, 0.0, R,   0.0],
                         [0.0, R,   0.0, 0.0],
                         [0.0, 0.0, 0.0, 0.5]],

                        [[0.0, 1.0, 0.0,  0.0],
                         [R,   0.0, 0.0, -R  ],
                         [0.0, 0.0, 0.0,  0.0],
                         [0.0, 0.5, 0.0,  0.0]],

                        [[0.0, 0.0,  1.0, 0.0],
                         [0.0, 0.0,  0.0, 0.0],
                         [R,   0.0,  0.0, R  ],
                         [0.0, 0.0, -0.5, 0.0]],

                        [[0.0,  0.0, 0.0, 1.0],
                         [0.0,  0.0, R,   0.0],
                         [0.0, -R,   0.0, 0.0],
                         [0.5,  0.0, 0.0, 0.0]]])

RIGHT_2_BY_K = np.array([[[1.0, 0.0, 0.0, 0.0],
                          [0.0, 0.0, R,   0.0],
                          [0.0, R,   0.0, 0.0],
                          [0.0, 0.0, 0.0, 0.5]],

                         [[0.0,  1.0, 0.0, 0.0],
                          [R,    0.0, 0.0, R  ],
                          [0.0,  0.0, 0.0, 0.0],
                          [0.0, -0.5, 0.0, 0.0]],

                         [[0.0, 0.0, 1.0,  0.0],
                          [0.0, 0.0, 0.0,  0.0],
                          [R,   0.0, 0.0, -R  ],
                          [0.0, 0.0, 0.5,  0.0]],

                         [[0.0, 0.0,  0.0, 1.0],
                          [0.0, 0.0, -R,   0.0],
                          [0.0, R,    0.0, 0.0],
                          [0.5, 0.0,  0.0, 0.0]]])
# fmt: on

LEFT_2 = np.transpose(LEFT_2_BY_K, (1, 2, 0))
RIGHT_2 = np.transpose(RIGHT_2_BY_K, (1, 2, 0))


@pytest.fixture
def isolated_cache(monkeypatch):
    """Repoint both halves of the cache into the repo's own tmp/.

    Reading and writing are two different paths. A SHIPPED record is still read
    from beside the module, so patching __file__ still isolates the read;
    anything computed at runtime is written to the user cache directory, which
    SPINTROPY_CACHE redirects. Patching only the first would leave this test
    writing into the real ~/.cache/spintropy.

    The yielded directory is the one records are WRITTEN to, which is what
    every assertion here is about.
    """
    scratch_root = ROOT / 'tmp'
    scratch_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(scratch_root)) as scratch:
        monkeypatch.setattr(bos_product_table_module, '__file__', os.path.join(scratch, 'bos_product_table.py'))
        monkeypatch.setenv(_paths.ENV_VAR, scratch)
        yield _paths.table_cache_dir(create=True)


class TestAgainstMatlab:
    """The nlevels = 2 tables, element for element."""

    def test_left_table(self, isolated_cache):
        left, _ = bos_product_table(2)
        assert np.allclose(left, LEFT_2, rtol=0, atol=1e-14)

    def test_right_table(self, isolated_cache):
        _, right = bos_product_table(2)
        assert np.allclose(right, RIGHT_2, rtol=0, atol=1e-14)

    def test_left_and_right_are_not_the_same_table(self, isolated_cache):
        # The bosonic monomials do not commute, so code that computed one
        # table twice would be caught here and nowhere else.
        left, right = bos_product_table(2)
        assert not np.allclose(left, right, atol=1e-9)
        assert np.max(np.abs(left - right)) == pytest.approx(2 * R, abs=1e-12)

    def test_three_level_left_right_separation(self, isolated_cache):
        # MATLAB reports max|L - R| = 2.0000000000000004 at nlevels = 3.
        left, right = bos_product_table(3)
        assert np.max(np.abs(left - right)) == pytest.approx(2.0, abs=1e-12)

    def test_three_level_aggregates(self, isolated_cache):
        # MATLAB: sum(L(:)) = 26.910450637663558, norm(L(:)) = 7.1414284285428504
        left, right = bos_product_table(3)
        assert float(left.sum()) == pytest.approx(26.910450637663558, abs=1e-12)
        assert float(right.sum()) == pytest.approx(26.910450637663558, abs=1e-12)
        assert float(np.linalg.norm(left.ravel())) == pytest.approx(7.1414284285428504, abs=1e-12)


class TestProductActionIdentity:
    """upstream's expansions.m assertion, both sides."""

    @pytest.mark.parametrize('nlevels', [2, 3])
    def test_left_and_right_product_actions(self, nlevels, isolated_cache):
        b = boson_ortho(nlevels)
        left, right = bos_product_table(nlevels)
        norms = np.array([float(np.sqrt(hdot(m, m)).real) for m in b])
        dim = len(b)
        for n in range(dim):
            for m in range(dim):
                left_table = np.zeros((nlevels, nlevels), dtype=complex)
                right_table = np.zeros((nlevels, nlevels), dtype=complex)
                for k in range(dim):
                    left_table += left[n, m, k] * b[k].toarray() / norms[k]
                    right_table += right[n, m, k] * b[k].toarray() / norms[k]
                left_known = (b[n] @ b[m]).toarray() / norms[m]
                right_known = (b[m] @ b[n]).toarray() / norms[m]
                scale = norms[m]
                assert np.linalg.norm(left_table - left_known) / scale < 1e-8, (n, m)
                assert np.linalg.norm(right_table - right_known) / scale < 1e-8, (n, m)

    def test_the_two_tables_are_not_interchangeable(self, isolated_cache):
        # Feeding the right table into the left identity must FAIL, or the
        # test above would pass for code that returned one table twice.
        b = boson_ortho(3)
        _, right = bos_product_table(3)
        norms = np.array([float(np.sqrt(hdot(m, m)).real) for m in b])
        n, m = 1, 2
        rebuilt = np.zeros((3, 3), dtype=complex)
        for k in range(len(b)):
            rebuilt += right[n, m, k] * b[k].toarray() / norms[k]
        left_known = (b[n] @ b[m]).toarray() / norms[m]
        assert np.linalg.norm(rebuilt - left_known) > 1e-6


class TestShape:
    """Dimensions and dtype."""

    @pytest.mark.parametrize('nlevels', [1, 2, 3])
    def test_cube_of_side_nlevels_squared(self, nlevels, isolated_cache):
        left, right = bos_product_table(nlevels)
        assert left.shape == (nlevels**2,) * 3
        assert right.shape == (nlevels**2,) * 3

    def test_tables_are_real(self, isolated_cache):
        # isreal(product_table_left) is 1 in MATLAB for a fresh computation.
        left, right = bos_product_table(2)
        assert not np.iscomplexobj(left)
        assert not np.iscomplexobj(right)


class TestCache:
    """The disk cache is .npz beside the module, never .mat."""

    def test_a_record_is_written_on_first_call(self, isolated_cache):
        assert not os.path.isfile(os.path.join(isolated_cache, 'bos_product_table_2.npz'))
        bos_product_table(2)
        assert os.path.isfile(os.path.join(isolated_cache, 'bos_product_table_2.npz'))

    def test_no_mat_file_is_produced(self, isolated_cache):
        bos_product_table(2)
        assert not any(name.endswith('.mat') for name in os.listdir(isolated_cache))

    def test_the_cached_read_returns_the_computed_tables(self, isolated_cache):
        computed_left, computed_right = bos_product_table(3)
        cached_left, cached_right = bos_product_table(3)
        assert np.array_equal(computed_left, cached_left)
        assert np.array_equal(computed_right, cached_right)

    def test_the_second_call_really_reads_the_file(self, isolated_cache):
        bos_product_table(2)
        # Corrupt the record; a genuine cache hit must serve the corruption.
        sentinel_left = np.full((4, 4, 4), 7.0)
        sentinel_right = np.full((4, 4, 4), -7.0)
        np.savez(
            os.path.join(isolated_cache, 'bos_product_table_2.npz'),
            product_table_left=sentinel_left,
            product_table_right=sentinel_right,
        )
        left, right = bos_product_table(2)
        assert np.array_equal(left, sentinel_left)
        assert np.array_equal(right, sentinel_right)

    def test_each_level_count_gets_its_own_record(self, isolated_cache):
        bos_product_table(2)
        bos_product_table(3)
        names = sorted(name for name in os.listdir(isolated_cache) if name.endswith('.npz'))
        assert names == ['bos_product_table_2.npz', 'bos_product_table_3.npz']


class TestGrumble:
    """Rejections, matching bos_product_table.m's grumble."""

    @pytest.mark.parametrize('bad', [0, -1, 2.5, 'two', None, [2], np.array([2, 3])])
    def test_rejected(self, bad):
        with pytest.raises(ValueError, match='nlevels must be a positive integer'):
            bos_product_table(bad)

    @pytest.mark.parametrize('bad', [float('inf'), -float('inf'), float('nan')])
    def test_non_finite_rejected(self, bad):
        # mod(Inf,1) is NaN in MATLAB, so bos_product_table.m's grumble fires and R2025b
        # answers 'nlevels must be a positive integer.'. Without an explicit finiteness
        # test the code would reach int(), and the cache record name with it
        with pytest.raises(ValueError, match='nlevels must be a positive integer'):
            bos_product_table(bad)


class TestScalarIsNumelOne:
    """MATLAB's isscalar is numel(x)==1, so a 1x1 array is a legal scalar."""

    @pytest.mark.parametrize('one_by_one', [np.array([2]), np.array([[2]]), np.array(2), np.array([2.0])])
    def test_size_one_array_gives_the_matlab_tables(self, one_by_one, isolated_cache):
        # R2025b: bos_product_table([2]) returns two 4x4x4 tables. Compared with the MATLAB literals rather
        # than with bos_product_table(2), so the coerced value is proved to reach the BODY and the cache
        # record name, which an uncoerced array would format with brackets
        left, right = bos_product_table(one_by_one)
        assert np.allclose(left, LEFT_2, rtol=0, atol=1e-15)
        assert np.allclose(right, RIGHT_2, rtol=0, atol=1e-15)
        names = sorted(name for name in os.listdir(isolated_cache) if name.endswith('.npz'))
        assert names == ['bos_product_table_2.npz']


class TestRecordIsWrittenAtomically:
    """A reader must never see a half-written record, and a failed write leaves nothing."""

    def test_the_record_holds_the_returned_tables_under_the_same_keys(self, isolated_cache):
        left, right = bos_product_table(2)
        with np.load(os.path.join(isolated_cache, 'bos_product_table_2.npz')) as record:
            assert sorted(record.files) == ['product_table_left', 'product_table_right']
            assert np.array_equal(record['product_table_left'], left)
            assert np.array_equal(record['product_table_right'], right)

    def test_the_save_never_targets_the_final_name(self, isolated_cache, monkeypatch):
        final_name = os.path.join(isolated_cache, 'bos_product_table_2.npz')
        real_savez = np.savez
        targets = []

        def recording_savez(target, **arrays):
            targets.append(target)
            real_savez(target, **arrays)

        monkeypatch.setattr(np, 'savez', recording_savez)
        bos_product_table(2)
        assert len(targets) == 1
        assert targets[0] != final_name
        assert os.path.dirname(targets[0]) == isolated_cache
        assert os.path.isfile(final_name)

    def test_a_save_that_fails_partway_leaves_no_file_behind(self, isolated_cache, monkeypatch):
        def failing_savez(target, **arrays):
            with open(target, 'wb') as partial:
                partial.write(b'PK-half-a-table')
            raise OSError('disk full')

        monkeypatch.setattr(np, 'savez', failing_savez)
        with pytest.warns(UserWarning, match='write-protected'):
            left, right = bos_product_table(2)
        assert left.shape == (4, 4, 4)
        assert right.shape == (4, 4, 4)
        assert os.listdir(isolated_cache) == []

    def test_the_write_protected_warning_uses_the_m_files_wording(self, isolated_cache, monkeypatch):
        def failing_savez(target, **arrays):
            raise OSError('read-only file system')

        monkeypatch.setattr(np, 'savez', failing_savez)
        with pytest.warns(UserWarning) as recorded:
            bos_product_table(2)
        assert [str(item.message) for item in recorded] == ['Spinach directory appears to be write-protected']
