"""Tests for kernel/integrity/patrol.py.

Target: src/spintropy/kernel/integrity/patrol.py

`patrol.m` runs the example it picks with
`eval(mfiles(n).name(1:(end-2)))`, which CALLS the example function. `patrol`
does the same: it loads the file and calls the function the file is named
after, so the example body runs. A module that is only loaded runs under its
own name, skips every `if __name__ == '__main__':` block and executes no
example body, and patrol would then loop for ever, importing modules.

**The ground truth is MATLAB's own `patrol.m`** (R2026a), in two probes
that never reach `create()`:

- the upstream file, copied unchanged into a scratch tree beside one fake
  example `examples/sub/fake_example.m` whose body is
  `error(..., ['fake_example ran in ' pwd])`. `patrol('')` printed
  `Patrol over 1 files...`, `Running fake_example.m ...`, and raised
  `fake_example ran in <scratch>/examples/sub`; `pwd` afterwards was still
  `<scratch>/examples/sub`. The same copy beside a one-argument helper
  `y=fake_helper(x)` raised `MATLAB:minrhs` "Not enough input arguments.";
- the live `patrol.m` over the real upstream tree, with a `randi.m` placed first
  on the path that raises, so the loop stops at its first pick.
  `patrol('system_specification')` printed `Patrol over 8 files...` and
  `patrol('dirdiff_test_system')` printed `Patrol over 11 files...`.

The fake-tree tests point patrol at a scratch tree by patching the module's
`__file__`, which is where patrol derives its examples directory from; the
scratch tree lives under the repository `tmp/`, because `tmp_path` resolves
under `/tmp`, which this repository forbids. Every test that enters the loop
caps it by patching `random.randint`, so a regression fails instead of hanging.

The one-argument helper case is a known divergence: `patrol` never picks a
file whose function needs arguments, because the Python examples tree carries
helper modules (hoisted parfor bodies and partial-bound callables) that have
no `.m` at all.
"""

from __future__ import annotations

import importlib
import os
import random
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import pytest

from _paths import ROOT
from spintropy.kernel.integrity.patrol import patrol

#: The module object, whose `__file__` fixes where patrol looks for examples.
_PATROL_MODULE = importlib.import_module('spintropy.kernel.integrity.patrol')

#: The repository scratch tier.
_REPO_TMP = ROOT / 'tmp'

#: A guarded example whose body proves it ran, and where, by raising.
_RAISING_EXAMPLE = (
    'import os\n'
    '\n'
    '\n'
    'def {stem}():\n'
    "    raise RuntimeError('{stem} ran in ' + os.getcwd())\n"
    '\n'
    '\n'
    "if __name__ == '__main__':\n"
    '    {stem}()\n'
)

#: A guarded example that succeeds, logging each run to a file in the working directory.
_LOGGING_EXAMPLE = (
    'def {stem}():\n'
    "    with open('runs.log', 'a', encoding='utf-8') as log:\n"
    "        log.write('{stem}\\n')\n"
    '\n'
    '\n'
    "if __name__ == '__main__':\n"
    '    {stem}()\n'
)

#: A helper in the style of the examples' hoisted parfor bodies: no guard, and it needs an argument.
_HELPER = 'def {stem}(x):\n    return 2 * x\n'


class _LoopCapReached(Exception):
    """Raised by the patched `random.randint` once a test has seen enough picks."""


def _cap_the_loop(monkeypatch: pytest.MonkeyPatch, picks: int) -> None:
    """Let patrol make `picks` random picks, then stop it on the next one."""

    real_randint = random.randint
    made: list[tuple[int, int]] = []

    def capped(a: int, b: int) -> int:
        if len(made) == picks:
            raise _LoopCapReached(f'patrol reached pick {picks + 1}')
        made.append((a, b))
        return real_randint(a, b)

    monkeypatch.setattr(random, 'randint', capped)


def _write(folder: Path, stem: str, template: str) -> Path:
    """Write one fake example module named after its function."""

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{stem}.py'
    path.write_text(template.format(stem=stem), encoding='utf-8')
    return path


@pytest.fixture(autouse=True)
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The pauses a test's patrol asked for, none of them waited out."""

    asked: list[float] = []
    monkeypatch.setattr(plt, 'pause', asked.append)
    return asked


@pytest.fixture
def examples(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """An empty examples directory that patrol walks instead of the real one."""

    _REPO_TMP.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='patrol-', dir=_REPO_TMP))
    examples_dir = scratch / 'examples'
    examples_dir.mkdir()
    monkeypatch.setattr(_PATROL_MODULE, '__file__', str(scratch / 'kernel' / 'integrity' / 'patrol.py'))
    original_cwd = os.getcwd()
    try:
        yield examples_dir
    finally:
        os.chdir(original_cwd)
        shutil.rmtree(scratch, ignore_errors=True)


def test_a_non_string_subject_is_rejected():
    """`grumble`: `if ~ischar(test_subject), error(...)`, before any file is read."""

    with pytest.raises(ValueError, match='test_subject must be a character string'):
        cast(Any, patrol)(1)


def test_an_empty_selection_raises_before_the_loop(examples: Path, monkeypatch: pytest.MonkeyPatch):
    """`if isempty(mfiles), error('the file list is empty.')` -- no pick is ever made."""

    _write(examples / 'sub', 'fake_example', _RAISING_EXAMPLE)
    _cap_the_loop(monkeypatch, picks=0)
    with pytest.raises(ValueError, match='the file list is empty'):
        patrol('__no_such_subject__')


def test_the_picked_example_function_is_called(examples: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    """MATLAB: `patrol('')` over one fake example raised `fake_example ran in ...`.

    `eval(name)` calls the example function, so its error reaches the caller.
    Were the module only imported, the body would never run, and the loop
    would go on picking until the cap stopped it.
    """

    folder = examples / 'sub'
    _write(folder, 'fake_example', _RAISING_EXAMPLE)
    _cap_the_loop(monkeypatch, picks=3)
    with pytest.raises(RuntimeError, match='^fake_example ran in '):
        patrol('')
    out = capsys.readouterr().out.splitlines()
    assert out[0] == 'Patrol over 1 files...'
    assert out[1] == 'Running fake_example.py ...'


def test_the_example_runs_in_its_own_folder(examples: Path, monkeypatch: pytest.MonkeyPatch):
    """MATLAB: `cd(mfiles(n).folder)` before `eval`; `pwd` was the example folder, during and after."""

    folder = examples / 'sub'
    _write(folder, 'fake_example', _RAISING_EXAMPLE)
    _cap_the_loop(monkeypatch, picks=3)
    with pytest.raises(RuntimeError) as raised:
        patrol('')
    assert str(raised.value) == f'fake_example ran in {folder}'
    assert Path(os.getcwd()) == folder


def test_an_import_time_failure_is_reported_and_raised(examples: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    """An example that cannot even be loaded stops patrol with its own error, named first."""

    broken = _write(examples / 'sub', 'fake_example', _RAISING_EXAMPLE)
    broken.write_text('import spintropy_no_such_module_a15\n' + broken.read_text(encoding='utf-8'), encoding='utf-8')
    _cap_the_loop(monkeypatch, picks=3)
    with pytest.raises(ModuleNotFoundError, match='spintropy_no_such_module_a15'):
        patrol('')
    assert capsys.readouterr().out.splitlines()[-1].startswith('Error in fake_example.py: No module named ')


def test_the_loop_runs_one_example_per_pick_until_stopped(examples: Path, monkeypatch: pytest.MonkeyPatch):
    """`while hashes_match` never ends on its own: each pick runs the example exactly once."""

    folder = examples / 'sub'
    _write(folder, 'fake_logger', _LOGGING_EXAMPLE)
    _cap_the_loop(monkeypatch, picks=3)
    with pytest.raises(_LoopCapReached):
        patrol('')
    assert (folder / 'runs.log').read_text(encoding='utf-8').splitlines() == ['fake_logger'] * 3


def test_each_pass_ends_with_the_flush_and_the_one_second_pause(
    examples: Path, monkeypatch: pytest.MonkeyPatch, pauses: list[float]
):
    """`drawnow(); pause(1);` at the end of the loop body: one for each pick that ran."""

    _write(examples / 'sub', 'fake_logger', _LOGGING_EXAMPLE)
    _cap_the_loop(monkeypatch, picks=3)
    with pytest.raises(_LoopCapReached):
        patrol('')
    assert pauses == [1, 1, 1]


def test_a_file_the_syntax_checker_refuses_stops_the_patrol_before_it_runs(
    examples: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    """`error('the built-in syntax checker has something to say')`, on a file edited while the patrol is running."""

    _write(examples / 'sub', 'fake_broken', 'def {stem}(:\n')

    # The selection parses every file once, so this one reaches the loop only if it broke after that
    monkeypatch.setattr(_PATROL_MODULE, '_needs_arguments', lambda entry: False)
    _cap_the_loop(monkeypatch, picks=3)
    with pytest.raises(ValueError, match='^the built-in syntax checker has something to say$'):
        patrol('')
    assert 'Running' not in capsys.readouterr().out


def test_a_file_the_syntax_checker_accepts_is_not_refused(examples: Path, monkeypatch: pytest.MonkeyPatch):
    """The gate reads a good file and lets it through, its failure at run time being its own."""

    _write(examples / 'sub', 'fake_example', _RAISING_EXAMPLE)
    _cap_the_loop(monkeypatch, picks=1)
    with pytest.raises(RuntimeError, match='^fake_example ran in '):
        patrol('')


def test_a_helper_that_needs_arguments_is_never_picked(examples: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    """`patrol`'s own contract, not MATLAB's: MATLAB picks such a file and raises `MATLAB:minrhs`.

    The Python examples tree carries hoisted helpers with no `.m` behind
    them, so a file whose function cannot be called without arguments
    is not an example and is dropped before the count is announced.
    """

    _write(examples / 'sub', 'fake_example', _RAISING_EXAMPLE)
    _write(examples / 'sub', 'fake_helper', _HELPER)
    _cap_the_loop(monkeypatch, picks=3)
    with pytest.raises(RuntimeError, match='^fake_example ran in '):
        patrol('')
    assert capsys.readouterr().out.splitlines()[0] == 'Patrol over 1 files...'


def test_a_selection_of_helpers_alone_is_empty(examples: Path, monkeypatch: pytest.MonkeyPatch):
    """With the helpers dropped, a subject that matches only helpers selects nothing."""

    _write(examples / 'sub', 'fake_helper', _HELPER)
    _cap_the_loop(monkeypatch, picks=0)
    with pytest.raises(ValueError, match='the file list is empty'):
        patrol('fake_helper')


def test_package_init_files_are_not_examples(examples: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    """`dir(... '*.m')` has no counterpart of `__init__.py`; patrol must not count or run one."""

    (examples / 'sub').mkdir()
    (examples / '__init__.py').write_text('', encoding='utf-8')
    (examples / 'sub' / '__init__.py').write_text('', encoding='utf-8')
    _write(examples / 'sub', 'fake_example', _RAISING_EXAMPLE)
    _cap_the_loop(monkeypatch, picks=3)
    with pytest.raises(RuntimeError, match='^fake_example ran in '):
        patrol('')
    assert capsys.readouterr().out.splitlines()[0] == 'Patrol over 1 files...'


def test_a_file_is_selected_by_its_path_or_by_its_content(examples: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    """`contains(content{m},test_subject)||contains(full_name,test_subject)`."""

    _write(examples / 'needle_dir', 'by_path', _RAISING_EXAMPLE)
    by_content = _write(examples / 'other', 'by_content', _RAISING_EXAMPLE)
    by_content.write_text(by_content.read_text(encoding='utf-8') + '# needle\n', encoding='utf-8')
    _write(examples / 'other', 'neither', _RAISING_EXAMPLE)
    _cap_the_loop(monkeypatch, picks=0)
    with pytest.raises(_LoopCapReached):
        patrol('needle')
    assert capsys.readouterr().out.splitlines() == ['Patrol over 2 files...']


def test_the_real_tree_selects_what_matlab_selects(monkeypatch: pytest.MonkeyPatch, capsys):
    """MATLAB, live `patrol.m`, stopped at its first `randi`: `Patrol over 8 files...`.

    The eight are the seven `dnp_liq/jdnp/fig_*` examples and
    `system_specification` itself, which takes no arguments. The Python tree
    also has hoisted helpers whose docstrings name `system_specification`;
    they need arguments, so they are not counted.
    """

    _cap_the_loop(monkeypatch, picks=0)
    with pytest.raises(_LoopCapReached):
        patrol('system_specification')
    assert capsys.readouterr().out.splitlines() == ['Patrol over 8 files...']


def test_the_real_tree_divergence_is_the_one_recorded(monkeypatch: pytest.MonkeyPatch, capsys):
    """MATLAB: `Patrol over 11 files...`; `patrol` selects 10.

    The eleventh is `dirdiff_test_system`, whose function needs `formalism`.
    MATLAB would pick it and raise "Not enough input arguments."; `patrol` drops
    it with the other helpers. This pins that divergence, so that a change to it
    is seen.
    """

    _cap_the_loop(monkeypatch, picks=0)
    with pytest.raises(_LoopCapReached):
        patrol('dirdiff_test_system')
    assert capsys.readouterr().out.splitlines() == ['Patrol over 10 files...']
