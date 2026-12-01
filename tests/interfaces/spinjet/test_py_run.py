"""Tests for src/spintropy/interfaces/spinjet/py_run.py.

The subject builds an argv and hands it to ``subprocess.run``. Every claim
here is about that argv, so ``subprocess.run`` is replaced by a recorder and
no Python interpreter is ever launched. The scratch tree the existence check
needs is created under the repository's own ``tmp/``, never under ``/tmp``.

The quote-stripping clause these tests pin is py_run.m's. Its exact
predicate is

    if (numel(a)>1)&&(a(1)=='"')&&(a(end)=='"'), a=a(2:end-1); end

so it strips ONE pair, only double quotes, and only when the string is longer
than one character. Every edge below is that predicate read literally.

These are assertions about py_run and are not parity evidence. The predicate
governs a local variable; here that local IS the delivered argument, while the
.m escapes it, re-wraps it in another pair of quotes and hands it to the shell
to re-parse.

DIV: 8b30c2ea7d641fb0c9e5a7
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

import spintropy.interfaces.spinjet.py_run as py_run_mod
from spintropy import py_run

# the repository scratch tier; the project keeps scratch files out of `/tmp`
_SCRATCH_ROOT = Path(__file__).resolve().parents[3] / 'tmp'

# name of the script the fixture tree provides
SCRIPT_NAME = 'a script'


@pytest.fixture
def xepr_root() -> Iterator[str]:
    """A root_dir holding interfaces/spinjet/Xepr_python/<SCRIPT_NAME>.py.

    The directory name and the script name both contain a space, so the
    argv assertions below also demonstrate that a path with a space stays
    one argv element.
    """

    _SCRATCH_ROOT.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='py run-', dir=_SCRATCH_ROOT))
    script_dir = scratch / 'interfaces' / 'spinjet' / 'Xepr_python'
    script_dir.mkdir(parents=True)
    (script_dir / (SCRIPT_NAME + '.py')).write_text('')
    yield str(scratch)
    shutil.rmtree(scratch, ignore_errors=True)


@pytest.fixture
def recorded_argv(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Replace subprocess.run with a recorder that reports a clean exit."""

    calls: list[list[str]] = []

    def recorder(command_parts, **kwargs):
        calls.append(list(command_parts))
        return subprocess.CompletedProcess(args=command_parts, returncode=0, stdout='', stderr='')

    monkeypatch.setattr(py_run_mod.subprocess, 'run', recorder)
    return calls


def argv_arguments(calls: list[list[str]]) -> list[str]:
    """The argument tail of the single recorded argv."""

    assert len(calls) == 1
    return calls[0][2:]


def test_script_path_is_one_argv_element(xepr_root, recorded_argv):
    """A root_dir and a script name containing spaces stay a single element."""

    py_run({'sys': {'root_dir': xepr_root}}, SCRIPT_NAME, [])
    assert len(recorded_argv) == 1
    assert recorded_argv[0][0] == 'python'
    assert recorded_argv[0][1].endswith(SCRIPT_NAME + '.py')
    assert ' ' in recorded_argv[0][1]
    assert len(recorded_argv[0]) == 2


@pytest.mark.parametrize(
    ('supplied', 'delivered'),
    [
        # the case the clause exists for
        ('"hello world"', 'hello world'),
        # an unquoted argument is untouched
        ('hello world', 'hello world'),
        # numel(a)>1 fails for a lone quote, so it survives
        ('"', '"'),
        # numel(a)==2 passes, and (2:end-1) of a two-character string is empty
        ('""', ''),
        # exactly one pair comes off, never a second
        ('"""hello"""', '""hello""'),
        # single quotes are not in the predicate
        ("'hello world'", "'hello world'"),
        # a leading quote alone is not a pair
        ('"hello', '"hello'),
        # a trailing quote alone is not a pair
        ('hello"', 'hello"'),
        # first and last character, NOT a balanced pair: the clause strips anyway
        ('"a" and "b"', 'a" and "b'),
        # the empty string has numel 0, so nothing is indexed
        ('', ''),
    ],
)
def test_quote_stripping_edges(xepr_root, recorded_argv, supplied, delivered):
    """Each edge of the .m's (numel>1)&&(first=='"')&&(last=='"') predicate."""

    py_run({'sys': {'root_dir': xepr_root}}, SCRIPT_NAME, [supplied])
    assert argv_arguments(recorded_argv) == [delivered]


def test_non_string_arguments_are_stringified_first(xepr_root, recorded_argv):
    """num2str runs before the strip, as it does in the .m."""

    py_run({'sys': {'root_dir': xepr_root}}, SCRIPT_NAME, [42, 3.5])
    assert argv_arguments(recorded_argv) == ['42', '3.5']


def test_arguments_keep_their_order_and_count(xepr_root, recorded_argv):
    """Stripping is per element and does not merge or reorder anything."""

    py_run({'sys': {'root_dir': xepr_root}}, SCRIPT_NAME, ['"one two"', 'three', '"four"'])
    assert argv_arguments(recorded_argv) == ['one two', 'three', 'four']


def test_caller_list_is_not_mutated(xepr_root, recorded_argv):
    """MATLAB structs and cells are value types; the caller's list is not."""

    arg_in = ['"hello world"', 7]
    py_run({'sys': {'root_dir': xepr_root}}, SCRIPT_NAME, arg_in)
    assert arg_in == ['"hello world"', 7]


def test_missing_script_is_rejected(xepr_root, recorded_argv):
    """_grumble refuses a script the fixture tree does not contain."""

    with pytest.raises(ValueError, match='does not exist'):
        py_run({'sys': {'root_dir': xepr_root}}, 'no such script', [])
    assert recorded_argv == []


@pytest.mark.parametrize(
    ('stdout', 'arg_out'),
    [
        ('', []),
        ('\n', ['']),
        ('  \t\n', ['']),
        ('one\n', ['one']),
        ('  one two\n three\n', ['one', 'two', 'three']),
    ],
    ids=['nothing', 'newline', 'blanks', 'one word', 'three words'],
)
def test_output_is_split_as_the_m_splits_it(xepr_root, monkeypatch, stdout, arg_out):
    """`~isempty` comes before `strtrim`, and strsplit('') is {''}: whitespace alone gives one empty string."""

    monkeypatch.setattr(
        py_run_mod.subprocess,
        'run',
        lambda command_parts, **kwargs: subprocess.CompletedProcess(command_parts, 0, stdout=stdout, stderr=''),
    )
    assert py_run({'sys': {'root_dir': xepr_root}}, SCRIPT_NAME, []) == arg_out


def test_non_list_arg_in_is_rejected(xepr_root, recorded_argv):
    """iscell(python_inputs) becomes isinstance(arg_in, list)."""

    with pytest.raises(ValueError, match='should be a list of all inputs'):
        py_run({'sys': {'root_dir': xepr_root}}, SCRIPT_NAME, 'not a list')
    assert recorded_argv == []
