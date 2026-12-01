"""demodata_path() is the seam between the code distribution and the data ones.

`spintropy-lite` deliberately ships none of the demonstration data, so a
missing data group is a ROUTINE state for a correctly-installed library rather
than a broken one. What the user gets in that state is this function's error
message, and it is the only guidance they get -- so it is tested like an API,
because that is what it is.

The accessor lives in `spintropy/demodata/__init__.py`, and the test mirror
excludes every `__init__.py`, so its tests belong here rather than at a
mirrored path.
"""

from __future__ import annotations

import os

import pytest

import spintropy.demodata as demodata
from spintropy.demodata import demodata_path


@pytest.fixture
def empty_tree(tmp_path, monkeypatch):
    """Point the accessor at an empty directory -- what a lite install looks like."""

    monkeypatch.setattr(demodata, '_DEMODATA_DIR', str(tmp_path))
    return tmp_path


def test_resolves_a_real_file():
    path = demodata_path('mat', 'menthol.mat')
    assert os.path.isfile(path)


def test_resolves_a_directory():
    # The Karplus fitters are handed a directory and glob inside it, so a
    # directory must be a legitimate answer and not a failure.
    assert os.path.isdir(demodata_path('gaussian', 'karplus_leu'))


def test_missing_group_names_the_distribution_and_a_pip_command(empty_tree):
    with pytest.raises(FileNotFoundError) as excinfo:
        demodata_path('gaussian', 'standard_systems', 'glycine.log')
    message = str(excinfo.value)
    assert 'spintropy-demodata-gaussian' in message
    assert 'pip install spintropy-demodata-gaussian' in message
    assert 'pip install spintropy' in message


def test_present_group_with_wrong_filename_says_so(empty_tree):
    # Distinguishing "package not installed" from "you typed the name wrong"
    # matters: the two need completely different actions from the reader.
    (empty_tree / 'mat').mkdir()
    with pytest.raises(FileNotFoundError) as excinfo:
        demodata_path('mat', 'no_such_system.mat')
    message = str(excinfo.value)
    assert 'IS installed' in message
    assert 'pip install' not in message


def test_unknown_group_lists_the_real_ones(empty_tree):
    with pytest.raises(FileNotFoundError) as excinfo:
        demodata_path('nonsense', 'x.mat')
    message = str(excinfo.value)
    assert 'no demonstration data group named' in message
    assert 'gaussian' in message


def test_every_group_is_attributed_to_a_distribution():
    # A group with no entry would raise the "no such group" error even though
    # the group exists, which is the most confusing failure available here.
    on_disk = {
        entry.name for entry in os.scandir(demodata._DEMODATA_DIR) if entry.is_dir() and entry.name != '__pycache__'
    }
    assert on_disk == set(demodata._DISTRIBUTIONS), (
        f'on disk but unattributed: {sorted(on_disk - set(demodata._DISTRIBUTIONS))}; '
        f'attributed but absent: {sorted(set(demodata._DISTRIBUTIONS) - on_disk)}'
    )
