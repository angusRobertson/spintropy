"""Tests for fix_path.py: which directories go on sys.path, in what order, and which come off.

fix_path.m makes four `addpath(genpath(<subtree>),'-begin')` calls, etc first and kernel last, so the path
reads kernel, interfaces, experiments, etc. `addpath` moves a directory already on the path to the top, and
genpath leaves out the class folders. `rmpath` removes the directories it is named and nothing else. MATLAB
R2025b showed each of these for the same calls.

The function finds its tree from its own file, so a copy of the module runs here inside a miniature tree under
the repository `tmp/`. `existentials` is stood in for: it inspects the installation, which is its own contract.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import inspect
import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from spintropy import fix_path

existentials_module = importlib.import_module('spintropy.kernel.integrity.existentials')

#: The repository scratch tier. `tmp_path` resolves under `/tmp`, which this repository forbids.
_REPO_TMP = Path(__file__).resolve().parents[1] / 'tmp'

#: What the walk has to find, skip or leave alone.
_TREE = (
    'kernel/utilities',
    'kernel/overloads/ttclass',
    'kernel/overloads/opium',
    'kernel/__pycache__',
    'interfaces/spinxml',
    'experiments/nmr',
    'etc',
    'examples/nmr',
)


@pytest.fixture
def tree(monkeypatch) -> Iterator[Path]:
    """A miniature package holding a copy of the module, with sys.path private to the test."""

    _REPO_TMP.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='fix_path-', dir=_REPO_TMP))
    for directory in _TREE:
        (root / directory).mkdir(parents=True)
    shutil.copyfile(inspect.getfile(fix_path), root / 'fix_path.py')
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(existentials_module, 'existentials', lambda: None)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _run(root: Path, config_style: Any) -> None:
    """Runs the copy of the module that lies in the miniature tree."""

    spec = importlib.util.spec_from_file_location('fix_path_copy', root / 'fix_path.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.fix_path(config_style)


def _entries(root: Path) -> list[str]:
    """The entries of sys.path under the tree's root, relative to it."""

    return [os.path.relpath(p, root) for p in sys.path if p.startswith(str(root) + os.sep)]


@pytest.mark.parametrize('config_style', ['noob', 'reset', 'add'])
def test_kernel_comes_first_and_etc_last(tree, config_style):
    """The four subtrees read as MATLAB's path does after the four -begin calls."""

    _run(tree, config_style)
    order = list(dict.fromkeys(p.split(os.sep)[0] for p in _entries(tree)))
    assert order == ['kernel', 'interfaces', 'experiments', 'etc']
    assert sys.path[0] == str(tree / 'kernel')


def test_a_parent_comes_before_its_children_in_sorted_order(tree):
    """genpath's order within a subtree, which os.walk leaves to the filesystem."""

    _run(tree, 'add')
    assert _entries(tree)[:3] == ['kernel', 'kernel/overloads', 'kernel/utilities']


def test_add_moves_an_entry_already_on_the_path_to_the_top(tree):
    """addpath(...,'-begin') promotes an existing directory, so another's create.py cannot win."""

    kernel = str(tree / 'kernel')
    sys.path[:] = ['/some/other/dir', kernel, *sys.path]
    _run(tree, 'add')
    assert sys.path.index(kernel) < sys.path.index('/some/other/dir')
    assert sys.path.count(kernel) == 1


def test_add_keeps_what_the_path_held_in_its_order(tree):
    """'add' leaves every other entry where it stood, relative to the rest."""

    sys.path[:] = ['/first/dir', '/second/dir']
    _run(tree, 'add')
    assert [p for p in sys.path if not p.startswith(str(tree))] == ['/first/dir', '/second/dir']


@pytest.mark.parametrize('config_style', ['noob', 'add'])
def test_class_folders_stay_off_the_path(tree, config_style):
    """genpath skips @ folders, so the standard library's trace is not shadowed by the tensor-train one."""

    _run(tree, config_style)
    entries = _entries(tree)
    assert 'kernel/overloads' in entries
    assert [p for p in entries if p.startswith('kernel/overloads/')] == []


def test_pycache_stays_off_the_path(tree):
    """A behaviour that worked before the change, kept."""

    _run(tree, 'add')
    assert 'kernel/__pycache__' not in _entries(tree)


def test_remove_takes_off_only_what_fix_path_adds(tree):
    """rmpath is named exact directories, so a sibling and a directory outside the subtrees stay."""

    sibling = str(tree) + '_extras'
    examples = str(tree / 'examples')
    _run(tree, 'add')
    sys.path[:] = [sibling, examples, *sys.path]
    _run(tree, 'remove')
    assert sibling in sys.path
    assert examples in sys.path
    assert _entries(tree) == ['examples']


def test_noob_clears_a_stale_entry_under_the_package(tree):
    """restoredefaultpath removes more than rmpath, so the setup modes still clear the whole package."""

    stale = str(tree / 'examples')
    sys.path[:] = [stale, *sys.path]
    _run(tree, 'noob')
    assert stale not in sys.path


def test_an_unknown_style_is_refused(tree):
    """The .m's otherwise branch."""

    with pytest.raises(ValueError, match='unknown configuration style'):
        _run(tree, 'sideways')


def test_a_style_that_is_not_text_is_refused(tree):
    """The .m's grumble."""

    with pytest.raises(ValueError, match='must be a character string'):
        _run(tree, 1)


@pytest.fixture
def shipped_tree(monkeypatch) -> Iterator[Path]:
    """A copy of the module beside links to the package's four subtrees, so the walk sees what ships."""

    _REPO_TMP.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='fix_path-shipped-', dir=_REPO_TMP))
    package = Path(importlib.import_module('spintropy').__file__ or '').resolve().parent
    links = [root / subtree for subtree in ('kernel', 'interfaces', 'experiments', 'etc')]
    for link in links:
        link.symlink_to(package / link.name, target_is_directory=True)
    shutil.copyfile(inspect.getfile(fix_path), root / 'fix_path.py')
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(existentials_module, 'existentials', lambda: None)
    yield root

    # Take the links off first, so that nothing below can reach the package
    for link in links:
        link.unlink()
    shutil.rmtree(root, ignore_errors=True)


def _found_at(module_name: str) -> str | None:
    """The file a bare import of the name would load, off the present sys.path."""

    spec = importlib.machinery.PathFinder.find_spec(module_name, sys.path)
    return None if spec is None else spec.origin


@pytest.mark.parametrize('config_style', ['noob', 'add'])
def test_on_the_shipped_tree_each_subtree_reads_parent_first_in_sorted_order(shipped_tree, config_style):
    """A pre-order walk with sorted names is a sort on the path's parts, and that holds whatever the tree holds."""

    _run(shipped_tree, config_style)
    entries = _entries(shipped_tree)
    order = list(dict.fromkeys(entry.split(os.sep)[0] for entry in entries))
    assert order == ['kernel', 'interfaces', 'experiments', 'etc']
    for subtree in order:
        walked = [entry for entry in entries if entry.split(os.sep)[0] == subtree]
        assert walked == sorted(walked, key=lambda entry: entry.split(os.sep))


def test_on_the_shipped_tree_the_standard_librarys_trace_is_not_shadowed(shipped_tree):
    """kernel/overloads/ttclass/trace.py stands in an @ folder, which genpath leaves off the path."""

    _run(shipped_tree, 'add')
    origin = _found_at('trace')
    assert origin is not None
    assert not origin.startswith(str(shipped_tree))


def test_on_the_shipped_tree_a_bare_hdot_is_the_one_in_utilities(shipped_tree):
    """On MATLAB's path only kernel/utilities/hdot.m is reachable by name, @ttclass/hdot.m being a method."""

    _run(shipped_tree, 'add')
    assert _found_at('hdot') == str(shipped_tree / 'kernel' / 'utilities' / 'hdot.py')


def test_add_beats_a_same_named_module_earlier_on_the_path(shipped_tree):
    """An earlier directory holding create.py loses, once kernel, already on the path behind it, is moved up."""

    other = Path(tempfile.mkdtemp(prefix='fix_path-other-', dir=_REPO_TMP))
    try:
        (other / 'create.py').write_text('')
        kernel = str(shipped_tree / 'kernel')
        sys.path[:] = [str(other), kernel, *sys.path]
        _run(shipped_tree, 'add')
        assert _found_at('create') == str(shipped_tree / 'kernel' / 'create.py')
    finally:
        shutil.rmtree(other, ignore_errors=True)


def test_add_then_remove_gives_back_the_path_it_started_from(shipped_tree):
    """rmpath undoes addpath, so a sibling of the root and a folder outside the subtrees come through unchanged."""

    sys.path[:] = [str(shipped_tree) + '_extras', str(shipped_tree / 'examples'), *sys.path]
    before = list(sys.path)
    _run(shipped_tree, 'add')
    assert sys.path != before
    _run(shipped_tree, 'remove')
    assert sys.path == before
