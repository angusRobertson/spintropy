"""Tests for kernel/integrity/sniff.py, with rearm.py, which writes what it reads.

A database rearmed by an interpreter whose default pickle protocol is 5 must give the
all-clear on one whose default is 4, and the other way round, because the smell of a file
says something about the file and nothing about the interpreter. Forcing the default on
pickle's two functions stands in for the two interpreters.

Each test runs on a private tree under pytest's tmp_path: the modules' `__file__` is
patched, because they find their tree and their database from it. Nothing here reads or
writes the database that ships, whose contents change whenever a source file does.
"""

from __future__ import annotations

import hashlib
import importlib
import pickle

import pytest

rearm_module = importlib.import_module('spintropy.kernel.integrity.rearm')
sniff_module = importlib.import_module('spintropy.kernel.integrity.sniff')

ALL_CLEAR = 'sniff: 1 lines of comments,\nsniff: 3 lines of code,\nsniff: everything smells fine.\n'


def smell_of(file_name, text):
    """The smell by its definition: md5 of the name and the hex md5 of the content."""

    content_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
    return hashlib.md5((file_name + content_hash).encode('utf-8')).hexdigest()


def force_default_protocol(monkeypatch, default_protocol):
    """Makes a pickle call that names no protocol behave as on an interpreter with this default."""

    real_dumps, real_dump = pickle.dumps, pickle.dump

    def dumps_at_default(obj, protocol=None):
        return real_dumps(obj, protocol=default_protocol if protocol is None else protocol)

    def dump_at_default(obj, file, protocol=None):
        real_dump(obj, file, protocol=default_protocol if protocol is None else protocol)

    monkeypatch.setattr(pickle, 'dumps', dumps_at_default)
    monkeypatch.setattr(pickle, 'dump', dump_at_default)


@pytest.fixture
def private_tree(tmp_path, monkeypatch):
    """A small tree of subject files, with both modules' own paths pointed into it."""

    integrity = tmp_path / 'kernel' / 'integrity'
    integrity.mkdir(parents=True)
    (tmp_path / 'kernel' / 'first_subject.py').write_text('x = 1\n', encoding='utf-8')
    (integrity / 'second_subject.py').write_text('# a comment\n\ny = 2\n', encoding='utf-8')
    (tmp_path / 'experiments').mkdir()
    (tmp_path / 'experiments' / 'third_subject.py').write_text('z = 3\n', encoding='utf-8')
    monkeypatch.setattr(rearm_module, '__file__', str(integrity / 'rearm.py'))
    monkeypatch.setattr(sniff_module, '__file__', str(integrity / 'sniff.py'))
    return tmp_path


@pytest.mark.parametrize('rearm_protocol, sniff_protocol', [(4, 5), (5, 4)])
def test_a_database_from_one_interpreter_clears_a_tree_on_the_other(
    private_tree, monkeypatch, capsys, rearm_protocol, sniff_protocol
):
    """An unmodified tree gets the all-clear, whichever default protocol wrote the database."""

    with monkeypatch.context() as context:
        force_default_protocol(context, rearm_protocol)
        rearm_module.rearm()
    capsys.readouterr()

    with monkeypatch.context() as context:
        force_default_protocol(context, sniff_protocol)
        sniff_module.sniff('none')

    assert capsys.readouterr().out == ALL_CLEAR


def test_the_smell_is_the_hash_of_the_name_and_the_content(private_tree, capsys):
    """A database built by the definition, with no help from rearm, clears the tree."""

    smells = [
        smell_of('first_subject.py', 'x = 1\n'),
        smell_of('second_subject.py', '# a comment\n\ny = 2\n'),
        smell_of('third_subject.py', 'z = 3\n'),
    ]
    with open(private_tree / 'kernel' / 'integrity' / 'smells.pkl', 'wb') as file:
        pickle.dump(smells, file)

    sniff_module.sniff('none')

    assert capsys.readouterr().out == ALL_CLEAR


def test_a_rearmed_tree_gets_the_all_clear_with_its_line_counts(private_tree, capsys):
    """Blank lines count as neither, and a # line counts as a comment."""

    rearm_module.rearm()
    capsys.readouterr()
    sniff_module.sniff()

    assert capsys.readouterr().out == ALL_CLEAR


def test_a_changed_file_smells_fishy_and_no_all_clear_is_given(private_tree, capsys):
    """The one changed file is named, and the unchanged ones are not."""

    rearm_module.rearm()
    capsys.readouterr()
    changed = private_tree / 'kernel' / 'first_subject.py'
    changed.write_text('x = 2\n', encoding='utf-8')

    sniff_module.sniff('none')

    assert capsys.readouterr().out == f'smells fishy: {changed}\n'


def test_a_renamed_file_smells_fishy(private_tree, capsys):
    """The name is part of the smell, so the same content under a new name is unseen."""

    rearm_module.rearm()
    capsys.readouterr()
    renamed = private_tree / 'kernel' / 'renamed_subject.py'
    (private_tree / 'kernel' / 'first_subject.py').rename(renamed)

    sniff_module.sniff('none')

    assert capsys.readouterr().out == f'smells fishy: {renamed}\n'


def test_a_changed_line_ending_does_not_smell_fishy(private_tree, capsys):
    """A checkout that writes CRLF holds the same lines, and reads as the same file."""

    rearm_module.rearm()
    capsys.readouterr()
    (private_tree / 'kernel' / 'first_subject.py').write_bytes(b'x = 1\r\n')

    sniff_module.sniff('none')

    assert capsys.readouterr().out == ALL_CLEAR


@pytest.mark.parametrize('edited_text', ['  x = 1\n', 'x = 1\n\n'], ids=['indentation', 'blank_line'])
def test_an_edit_of_indentation_or_a_blank_line_smells_fishy(private_tree, capsys, edited_text):
    """In Python indentation is the program, so an edit of it is reported, as a blank line is."""

    rearm_module.rearm()
    capsys.readouterr()
    edited = private_tree / 'kernel' / 'first_subject.py'
    edited.write_text(edited_text, encoding='utf-8')

    sniff_module.sniff('none')

    assert capsys.readouterr().out == f'smells fishy: {edited}\n'


def test_a_tree_with_no_database_is_refused(private_tree):
    """sniff names what is missing and what to run."""

    with pytest.raises(ValueError, match='smells.pkl not found'):
        sniff_module.sniff('none')


@pytest.mark.parametrize('bad_action', ['bad-action', 1, None])
def test_an_action_other_than_none_or_open_is_refused(bad_action):
    """The grumble of sniff.m."""

    with pytest.raises(ValueError, match="action must be 'none' or 'open'"):
        sniff_module.sniff(bad_action)
