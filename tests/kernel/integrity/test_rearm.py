"""Tests for kernel/integrity/rearm.py: the sniffer database it writes.

Each test runs rearm on a private tree under pytest's tmp_path: the module's `__file__`
is patched, because rearm finds its tree and its database from it. Nothing here reads or
writes the database that ships.
"""

from __future__ import annotations

import hashlib
import importlib
import pickle

import pytest

rearm_module = importlib.import_module('spintropy.kernel.integrity.rearm')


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
    """A small tree of subject files, with rearm's own path pointed into it."""

    integrity = tmp_path / 'kernel' / 'integrity'
    integrity.mkdir(parents=True)
    (tmp_path / 'kernel' / 'first_subject.py').write_text('x = 1\n', encoding='utf-8')
    (integrity / 'second_subject.py').write_text('# a comment\ny = 2\n', encoding='utf-8')
    (tmp_path / 'etc').mkdir()
    (tmp_path / 'etc' / 'third_subject.py').write_text('z = 3\n', encoding='utf-8')
    (tmp_path / 'etc' / 'not_python.txt').write_text('ignored\n', encoding='utf-8')
    monkeypatch.setattr(rearm_module, '__file__', str(integrity / 'rearm.py'))
    return tmp_path


def database_of(tree):
    return tree / 'kernel' / 'integrity' / 'smells.pkl'


def test_the_database_holds_one_smell_per_python_file(private_tree, capsys):
    """Each .py under the top-level directories gets md5(name + md5(content)), and nothing else."""

    rearm_module.rearm()
    with open(database_of(private_tree), 'rb') as file:
        smells = pickle.load(file)

    assert sorted(smells) == sorted(
        [
            smell_of('first_subject.py', 'x = 1\n'),
            smell_of('second_subject.py', '# a comment\ny = 2\n'),
            smell_of('third_subject.py', 'z = 3\n'),
        ]
    )
    assert capsys.readouterr().out == 'rearm: sniffer rearmed.\n'


@pytest.mark.parametrize('default_protocol', [4, 5])
def test_the_database_does_not_follow_the_default_pickle_protocol(private_tree, monkeypatch, default_protocol):
    """The smells are the same at either default, and the file is always written at protocol 4."""

    force_default_protocol(monkeypatch, default_protocol)
    rearm_module.rearm()
    written = database_of(private_tree).read_bytes()

    assert sorted(pickle.loads(written)) == sorted(
        [
            smell_of('first_subject.py', 'x = 1\n'),
            smell_of('second_subject.py', '# a comment\ny = 2\n'),
            smell_of('third_subject.py', 'z = 3\n'),
        ]
    )
    assert written[:2] == b'\x80\x04'


def test_rearming_replaces_the_old_database(private_tree):
    """What an earlier rearm recorded of a file that has since changed is gone."""

    subject = private_tree / 'kernel' / 'first_subject.py'
    rearm_module.rearm()
    subject.write_text('x = 2\n', encoding='utf-8')
    rearm_module.rearm()

    with open(database_of(private_tree), 'rb') as file:
        smells = pickle.load(file)

    assert smell_of('first_subject.py', 'x = 2\n') in smells
    assert smell_of('first_subject.py', 'x = 1\n') not in smells
    assert len(smells) == 3
