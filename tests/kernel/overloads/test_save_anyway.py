"""Tests for kernel/overloads/save_anyway.py: which file is written, and what it holds.

save_anyway.m calls save(file_name,'variable','-v7.3'). In MATLAB R2025b, save_anyway('run.dat',eye(2)) wrote
run.dat and no run.dat.mat, and save_anyway('noext',eye(2)) wrote noext.mat. So a name with an extension is the
file, and a bare name gains the default extension, which here is .npz. np.savez given a path adds .npz to every
name that does not already end in it, so a name with another extension would be written somewhere else.

The file format is NumPy's archive in place of a MAT-file, under the same variable name.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from spintropy.kernel.overloads.save_anyway import save_anyway

#: The repository scratch tier. `tmp_path` resolves under `/tmp`, which this repository forbids.
REPO_TMP = Path(__file__).resolve().parents[3] / 'tmp'


@pytest.fixture
def scratch() -> Iterator[Path]:
    """A directory of the test's own under the repository's tmp/."""

    REPO_TMP.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='save-anyway-', dir=REPO_TMP) as directory:
        yield Path(directory)


@pytest.mark.parametrize('name', ['run.mat', 'run.dat', 'run.tar.gz'])
def test_a_name_with_an_extension_is_the_file_written(scratch, name):
    """The caller's name, and nothing beside it, and the variable reads back from it."""

    save_anyway(str(scratch / name), np.eye(2))
    assert [p.name for p in scratch.iterdir()] == [name]
    with np.load(scratch / name) as saved:
        np.testing.assert_array_equal(saved['variable'], np.eye(2))


def test_what_is_read_back_from_the_named_path_is_what_went_in(scratch):
    """A name with two dots: the bytes at the named path are the archive, and the array comes back from them."""

    name = scratch / 'run.v2.mat'
    save_anyway(str(name), np.arange(6.0).reshape(2, 3))
    assert name.read_bytes()[:2] == b'PK'
    with np.load(name) as saved:
        assert saved.files == ['variable']
        np.testing.assert_array_equal(saved['variable'], [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])


def test_a_name_ending_in_npz_stays_as_it_is(scratch):
    """The form that always worked."""

    save_anyway(str(scratch / 'run.npz'), np.eye(2))
    assert [p.name for p in scratch.iterdir()] == ['run.npz']
    with np.load(scratch / 'run.npz') as saved:
        np.testing.assert_array_equal(saved['variable'], np.eye(2))


def test_a_bare_name_gains_the_default_extension(scratch):
    """save adds .mat to a bare name, and save_anyway's default is .npz."""

    save_anyway(str(scratch / 'run'), np.eye(2))
    assert [p.name for p in scratch.iterdir()] == ['run.npz']


def test_a_dot_in_a_directory_is_not_an_extension(scratch):
    """Only the last component's extension counts."""

    directory = scratch / 'a.b'
    directory.mkdir()
    save_anyway(str(directory / 'run'), np.eye(2))
    assert [p.name for p in directory.iterdir()] == ['run.npz']


def test_a_dictionary_comes_back_through_allow_pickle(scratch):
    """A MATLAB struct round-trips through load; here the dictionary is stored pickled."""

    save_anyway(str(scratch / 'run.mat'), {'a': 1})
    with pytest.raises(ValueError, match='allow_pickle'):
        with np.load(scratch / 'run.mat') as saved:
            saved['variable']
    with np.load(scratch / 'run.mat', allow_pickle=True) as saved:
        assert saved['variable'].item() == {'a': 1}


def test_a_name_that_is_not_text_is_refused():
    """The .m's grumble."""

    untyped_call: Any = save_anyway
    with pytest.raises(ValueError, match='must be a character string'):
        untyped_call(1, np.eye(2))
