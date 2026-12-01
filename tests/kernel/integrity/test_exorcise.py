"""Tests for kernel/integrity/exorcise.py.

Target: src/spintropy/kernel/integrity/exorcise.py

`exorcise.m` requires its operating mode argument and has no default, and
`exorcise` is the same: `def exorcise(mode: str)`.

**The signature is the contract, so the signature is what is asserted.** The
two languages refuse the no-argument call in different places and neither can
be made to fail where the other does: MATLAB raises an undefined-variable error
inside `grumble(mode)`, Python raises `TypeError` at the call boundary. Both
refuse before any repository scanning or Wiki access, which is the point — so
`inspect.signature` is checked directly as well as the raise, since a re-added
default would still make the call succeed and then walk the tree.

Nothing below calls the installed `exorcise` with a valid mode: `'online'`
reaches the network and `'offline'` walks every `.py` in the distribution.
`_grumble` runs first in the body, so the invalid-mode case stops before either.

The syntax pass (`checkcode` → `compile()`) IS run in the offline mode,
but only on a copy of the module inside a one-file fixture distribution under
the repository `tmp/`, where the walk sees nothing else.

Nothing here has been compared against MATLAB.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from spintropy.kernel.integrity.exorcise import exorcise

#: The repository scratch tier. `tmp_path` resolves under `/tmp`, which this repository forbids.
_REPO_TMP = Path(__file__).resolve().parents[3] / 'tmp'

#: A subject file that passes every check before the syntax pass, with its return expression left open.
_SUBJECT = (
    '"""\n'
    'A fixture module for the syntax pass. Syntax:\n'
    '\n'
    '    subject(x)\n'
    '\n'
    'Parameters:\n'
    '\n'
    '    x - anything at all\n'
    '\n'
    'Outputs:\n'
    '\n'
    '    y - the answer\n'
    '\n'
    'https://spindynamics.org/wiki/index.php?title=subject.m\n'
    '"""\n'
    '\n'
    'def subject(x):\n'
    '    _grumble(x)\n'
    '    return {body}\n'
    '\n'
    'def _grumble(x):\n'
    '    return None\n'
)


def test_mode_has_no_default():
    """No default mode, read off the Python signature."""

    parameter = inspect.signature(exorcise).parameters['mode']
    assert parameter.default is inspect.Parameter.empty
    assert parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD


def test_calling_without_a_mode_raises():
    """Python refuses at the call boundary, before any scanning or Wiki access.

    The call is made through an untyped binding on purpose: mypy rejects
    `exorcise()` outright, which is the static half of the same contract, and
    this test is here for the runtime half.
    """

    bare_call: Any = exorcise
    with pytest.raises(TypeError, match="missing 1 required positional argument: 'mode'"):
        bare_call()


def test_grumble_still_rejects_an_invalid_mode():
    """`grumble` requires 'online' or 'offline'."""

    with pytest.raises(ValueError, match="mode can be either 'online' or 'offline'."):
        exorcise('sideways')


def test_grumble_still_rejects_a_non_string_mode():
    """The `~ischar(mode)` half of the same clause."""

    with pytest.raises(ValueError):
        exorcise(1)


@pytest.fixture
def distribution() -> Iterator[Path]:
    """A one-file distribution for a copy of `exorcise` to walk, under the repository `tmp/`.

    The copy sits at `<root>/tool/integrity/exorcise.py`, so the root it derives
    from its own path is `<root>`, and `tool` is not one of the four directories
    it scans. The only file it inspects is `<root>/kernel/subject.py`, which each
    test writes. The real tree cannot be used: `'offline'` walks every `.py` in it.
    """

    _REPO_TMP.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='exorcise-', dir=_REPO_TMP))
    (root / 'tool' / 'integrity').mkdir(parents=True)
    (root / 'kernel').mkdir()
    shutil.copyfile(inspect.getfile(exorcise), root / 'tool' / 'integrity' / 'exorcise.py')
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _exorcise_offline(root: Path, body: str) -> None:
    """Writes the subject with the given return expression and runs the copy offline."""

    _exorcise_source(root, _SUBJECT.format(body=body))


def _exorcise_source(root: Path, source: str, relative: str = 'kernel/subject.py') -> None:
    """Writes the given source as the one file of the distribution and runs the copy offline."""

    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding='utf-8')
    spec = importlib.util.spec_from_file_location('exorcise_copy', root / 'tool' / 'integrity' / 'exorcise.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.exorcise('offline')


def test_offline_passes_a_file_the_syntax_checker_accepts(distribution: Path, capsys: pytest.CaptureFixture[str]):
    """The fixture is clean, so every failure below is the syntax pass and nothing before it."""

    _exorcise_offline(distribution, 'x')
    assert 'Now ye are clean' in capsys.readouterr().out


def test_offline_rejects_a_syntax_error(distribution: Path):
    """`if ~isempty(checkcode(file_name))`, reached in the offline mode as in the online one."""

    with pytest.raises(ValueError, match='the built-in syntax checker has something to say') as raised:
        _exorcise_offline(distribution, 'x +')
    assert isinstance(raised.value.__cause__, SyntaxError)


#: The clean subject, with its return expression filled in.
_CLEAN = _SUBJECT.format(body='x')


def test_a_norm_tag_on_one_line_exempts_the_whole_file(distribution: Path, capsys: pytest.CaptureFixture[str]):
    """`norm_ex` is set once per file, so the bare `norm(` on another line is let through."""

    source = _CLEAN.replace('    return x\n', '    # #NORMOK\n    return norm(x)\n')
    _exorcise_source(distribution, source)
    assert 'Now ye are clean' in capsys.readouterr().out


def test_a_bare_norm_with_no_tag_in_the_file_is_refused(distribution: Path):
    """The pass itself still runs on a file with no tag."""

    with pytest.raises(ValueError, match='unspecified norm type in line'):
        _exorcise_source(distribution, _CLEAN.replace('    return x\n', '    return norm(x)\n'))


def test_a_norm_with_its_type_needs_no_tag(distribution: Path, capsys: pytest.CaptureFixture[str]):
    """An explicit type passes as it always did."""

    _exorcise_source(distribution, _CLEAN.replace('    return x\n', '    return norm(x, 2)\n'))
    assert 'Now ye are clean' in capsys.readouterr().out


def test_two_blank_lines_are_what_the_formatter_writes(distribution: Path, capsys: pytest.CaptureFixture[str]):
    """ruff format puts two blank lines around a top-level def, so the .m's limit of one cannot hold here."""

    _exorcise_source(distribution, _CLEAN.replace('\ndef _grumble', '\n\ndef _grumble'))
    assert 'Now ye are clean' in capsys.readouterr().out


def test_three_blank_lines_are_refused(distribution: Path):
    """One more than the formatter ever writes."""

    with pytest.raises(ValueError, match='three sequential blank lines at line'):
        _exorcise_source(distribution, _CLEAN.replace('\ndef _grumble', '\n\n\ndef _grumble'))


def test_a_main_function_that_never_calls_the_grumbler_is_refused(distribution: Path):
    """The grumbler is defined, and so passes the presence check, but nothing calls it."""

    with pytest.raises(ValueError, match='grumbler call missing from main function body'):
        _exorcise_source(distribution, _CLEAN.replace('    _grumble(x)\n', ''))


def test_a_grumbler_that_is_not_last_is_refused(distribution: Path):
    """Another function defined after it."""

    with pytest.raises(ValueError, match='grumbler function must be last in file'):
        _exorcise_source(distribution, _CLEAN + '\ndef _helper(x):\n    return x\n')


@pytest.mark.parametrize('folder', ['legacy', 'includes', 'overloads'])
def test_the_exempt_folders_need_no_grumbler_call(distribution: Path, capsys: pytest.CaptureFixture[str], folder: str):
    """The .m lists the same three folders."""

    source = _CLEAN.replace('    _grumble(x)\n', '')
    _exorcise_source(distribution, source, f'kernel/{folder}/subject.py')
    assert 'Now ye are clean' in capsys.readouterr().out


def test_the_grumbler_tag_exempts_the_call(distribution: Path, capsys: pytest.CaptureFixture[str]):
    """`grumbler_ex` covers this pass as well."""

    _exorcise_source(distribution, _CLEAN.replace('    _grumble(x)\n', '') + '\n# #NGRUM\n')
    assert 'Now ye are clean' in capsys.readouterr().out


def test_a_function_with_no_arguments_needs_no_grumbler_call(distribution: Path, capsys: pytest.CaptureFixture[str]):
    """`has_input_args` gates the pass, and the Parameters keyword."""

    source = _CLEAN.replace('def subject(x):\n    _grumble(x)\n    return x\n', 'def subject():\n    return 1\n')
    _exorcise_source(distribution, source.replace('Parameters:', 'Inputs'))
    assert 'Now ye are clean' in capsys.readouterr().out


@pytest.mark.parametrize(
    ('removed', 'message'),
    [
        ('Syntax:', 'must contain Syntax section'),
        ('Parameters:', 'must contain Parameters or Arguments section'),
        ('Outputs:', 'must contain Output or Outputs section'),
    ],
)
def test_a_header_missing_a_section_is_refused(distribution: Path, removed: str, message: str):
    """Each section the .m requires, with the word taken out of the docstring."""

    with pytest.raises(ValueError, match=message):
        _exorcise_source(distribution, _CLEAN.replace(removed, 'Words'))


def test_arguments_and_output_are_accepted_spellings(distribution: Path, capsys: pytest.CaptureFixture[str]):
    """The .m takes either word."""

    source = _CLEAN.replace('Parameters:', 'Arguments:').replace('Outputs:', 'Output:')
    _exorcise_source(distribution, source)
    assert 'Now ye are clean' in capsys.readouterr().out


def test_a_function_that_returns_nothing_needs_no_output_section(
    distribution: Path, capsys: pytest.CaptureFixture[str]
):
    """`has_output_args` gates the keyword."""

    source = _CLEAN.replace('    return x\n', '    x.clear()\n').replace('Outputs:', 'Words')
    _exorcise_source(distribution, source)
    assert 'Now ye are clean' in capsys.readouterr().out


def test_the_header_tag_exempts_the_keywords(distribution: Path, capsys: pytest.CaptureFixture[str]):
    """`header_ex` covers this pass as well."""

    _exorcise_source(distribution, _CLEAN.replace('Syntax:', 'Words') + '\n# #NHEAD\n')
    assert 'Now ye are clean' in capsys.readouterr().out


def test_print_is_refused_when_spin_system_is_available(distribution: Path):
    """disp() in a function that receives spin_system is print() here."""

    source = _CLEAN.replace('def subject(x):', 'def subject(spin_system, x):').replace(
        '    return x\n', "    print('hello')\n    return x\n"
    )
    with pytest.raises(ValueError, match=r'print\(\) used when spin_system is available, line'):
        _exorcise_source(distribution, source)


def test_print_is_allowed_with_no_spin_system(distribution: Path, capsys: pytest.CaptureFixture[str]):
    """The pass is gated on the signature."""

    _exorcise_source(distribution, _CLEAN.replace('    return x\n', "    print('hello')\n    return x\n"))
    assert 'Now ye are clean' in capsys.readouterr().out


def test_the_word_print_in_a_docstring_is_not_a_call(distribution: Path, capsys: pytest.CaptureFixture[str]):
    """The .m skips comment lines, where its header lives; a docstring is the header here."""

    source = _CLEAN.replace('def subject(x):', 'def subject(spin_system, x):').replace('Syntax:', 'print() Syntax:')
    _exorcise_source(distribution, source)
    assert 'Now ye are clean' in capsys.readouterr().out


def test_offline_rejects_a_syntax_warning(distribution: Path):
    """`checkcode` errors on any message, so `compile()`'s warnings count as well as its errors."""

    with pytest.raises(ValueError, match='the built-in syntax checker has something to say') as raised:
        _exorcise_offline(distribution, "'\\d'")
    assert isinstance(raised.value.__cause__, SyntaxError)


def test_exorcise_passes_its_own_source(distribution: Path, capsys: pytest.CaptureFixture[str]):
    """It holds ruff's two blank lines, the #NORMOK tag in a string, and a bare `norm(` in a string on another line."""

    source = Path(inspect.getfile(exorcise)).read_text(encoding='utf-8')
    _exorcise_source(distribution, source)
    assert 'Now ye are clean' in capsys.readouterr().out


#: A shipped file with a grumbler, a Syntax header and a spin_system.
_SHIPPED = Path(inspect.getfile(importlib.import_module('spintropy.interfaces.spinjet.py_run'))).read_text('utf-8')


def test_a_shipped_file_passes_as_it_stands(distribution: Path, capsys: pytest.CaptureFixture[str]):
    """The base of the faults below, so that each of them is the one thing the file gets wrong."""

    _exorcise_source(distribution, _SHIPPED)
    assert 'Now ye are clean' in capsys.readouterr().out


@pytest.mark.parametrize(
    ('removed', 'written', 'message'),
    [
        ('    _grumble(spin_system, pyscript, arg_in)\n', '', 'grumbler call missing from main function body'),
        ('Syntax:', 'Words', 'must contain Syntax section'),
        ('Parameters:', 'Words', 'must contain Parameters or Arguments section'),
        ('Outputs:', 'Words', 'must contain Output or Outputs section'),
        ('    # Check consistency\n', "    print('hello')\n", r'print\(\) used when spin_system is available'),
    ],
    ids=['no call', 'no syntax', 'no parameters', 'no outputs', 'print'],
)
def test_a_shipped_file_with_one_fault_is_refused(distribution: Path, removed: str, written: str, message: str):
    """Each of the three stricter passes, on a real file and not a fixture written for it."""

    assert removed in _SHIPPED
    with pytest.raises(ValueError, match=message):
        _exorcise_source(distribution, _SHIPPED.replace(removed, written))


def test_a_shipped_file_with_a_function_after_its_grumbler_is_refused(distribution: Path):
    """`function_lines(end)~=grumble_line`."""

    with pytest.raises(ValueError, match='grumbler function must be last in file'):
        _exorcise_source(distribution, _SHIPPED + '\n\ndef _helper(x):\n    return x\n')
