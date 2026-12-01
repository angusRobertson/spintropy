"""Spintropy writes to the user's cache directory, never into its own install.

`site-packages` is read-only on a managed install and shared between users on a
multi-user box. MATLAB Spinach caches inside its own installation directory,
which is fine from a checkout and wrong for a wheel -- so this is the seam that
has to hold once Spintropy is installed rather than cloned.

`_paths.py` has no MATLAB counterpart -- it exists because a wheel does and
a MATLAB toolbox does not -- but it is one source file, so this sits at its
mirrored path rather than in tests/crosscutting/.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from spintropy import _paths, st_product_table


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    monkeypatch.setenv(_paths.ENV_VAR, str(tmp_path))
    return tmp_path


def test_env_var_overrides_everything(cache_root):
    assert _paths.user_cache_dir() == str(cache_root)


def test_scratch_and_tables_are_separate(cache_root):
    # cacheman() deletes scratch by age. A product table is the same forever
    # and is expensive to rebuild, so it must not be swept with the cached propagators.
    assert _paths.scratch_dir() != _paths.table_cache_dir()
    assert os.path.commonpath([_paths.scratch_dir(), _paths.table_cache_dir()]) == str(cache_root)


def test_directories_are_not_created_unless_asked(cache_root):
    path = _paths.scratch_dir()
    assert not os.path.exists(path)
    assert _paths.scratch_dir(create=True) == path
    assert os.path.isdir(path)


def test_cache_record_prefers_a_shipped_copy(cache_root, tmp_path):
    # Upstream distributes some tables precomputed and they ship inside the
    # wheel; those must still be found where they are.
    module = tmp_path / 'pretend_module.py'
    module.write_text('')
    shipped = tmp_path / 'table_2.npz'
    shipped.write_bytes(b'not really an npz')

    read_from, write_to = _paths.cache_record('table_2.npz', str(module))
    assert read_from == str(shipped)
    assert write_to.startswith(str(cache_root))
    assert read_from != write_to


def test_cache_record_falls_back_to_the_user_cache(cache_root, tmp_path):
    module = tmp_path / 'pretend_module.py'
    module.write_text('')
    read_from, write_to = _paths.cache_record('never_shipped.npz', str(module))
    assert read_from == write_to
    assert read_from.startswith(str(cache_root))


def test_cache_record_creates_the_writable_directory(cache_root, tmp_path):
    # A directory the callers' np.savez could write into, but which nobody made,
    # would cost a warning on every call and a recomputed table.
    module = tmp_path / 'pretend_module.py'
    module.write_text('')
    _paths.cache_record('anything.npz', str(module))
    assert os.path.isdir(_paths.table_cache_dir())


@pytest.fixture
def uncreatable_cache_root(tmp_path, monkeypatch):
    # A file where a parent directory should be: makedirs fails for any user, root included
    blocker = tmp_path / 'a_file'
    blocker.write_text('')
    path = blocker / 'cache'
    monkeypatch.setenv(_paths.ENV_VAR, str(path))
    return path


def test_cache_record_answers_when_the_cache_cannot_be_created(uncreatable_cache_root, tmp_path):
    # Reading a cached table never needs write access: the two paths come back all the same.
    module = tmp_path / 'pretend_module.py'
    module.write_text('')
    shipped = tmp_path / 'table_2.npz'
    shipped.write_bytes(b'not really an npz')

    read_from, write_to = _paths.cache_record('table_2.npz', str(module))
    assert read_from == str(shipped)
    assert write_to == os.path.join(str(uncreatable_cache_root), 'tables', 'table_2.npz')

    read_from, write_to = _paths.cache_record('never_shipped.npz', str(module))
    assert read_from == write_to == os.path.join(str(uncreatable_cache_root), 'tables', 'never_shipped.npz')


def test_a_shipped_table_loads_when_the_cache_cannot_be_created(uncreatable_cache_root):
    # st_product_table_2.npz ships in the package, so nothing here needs the cache at all
    pt_left, pt_right = st_product_table(2)
    assert pt_left.shape == (4, 4, 4)
    assert pt_right.shape == (4, 4, 4)


def test_a_new_table_is_computed_and_the_failed_save_warns(uncreatable_cache_root, monkeypatch):
    # A failed save only warns: it is the caller's np.savez that fails, inside its own try
    with pytest.warns(UserWarning, match='write-protected'):
        pt_left, pt_right = st_product_table(3)
    assert pt_left.shape == (9, 9, 9)
    assert pt_right.shape == (9, 9, 9)

    # The same table from a cache that can be written is the same table
    monkeypatch.setenv(_paths.ENV_VAR, str(uncreatable_cache_root.parent.parent / 'writable'))
    left_saved, right_saved = st_product_table(3)
    np.testing.assert_array_equal(pt_left, left_saved)
    np.testing.assert_array_equal(pt_right, right_saved)


def test_nothing_is_written_inside_the_installed_package(cache_root):
    package_root = os.path.dirname(os.path.abspath(_paths.__file__))
    for path in (_paths.user_cache_dir(), _paths.scratch_dir(), _paths.table_cache_dir()):
        assert not path.startswith(package_root), f'{path} is inside the package'
