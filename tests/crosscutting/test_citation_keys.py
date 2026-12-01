"""Tests that the references the package names and the references file it ships agree with each other.

A function of the package names its literature with add_citation decorators, each a key and a few words,
and the details of every key are an entry of the references file that read_bib() reads. Nothing checks a
key when a module is imported, so the two can drift apart silently: a key with no entry, an entry that no
function names, or a paper that a file's own text gives the DOI of while its function does not carry the
key. The decorators are read here from the source text with ast, so no scanned module is imported.

These tests span the whole package, which is why they are not at a mirrored path.
"""

from __future__ import annotations

import ast
import re
from typing import NamedTuple

import pytest
from _paths import PACKAGE

from spintropy import Citations, citation_helper, read_bib

#: The keys of the two references that every function of the package implies, which no decorator need name.
_IMPLIED = ['Hogben2011', 'Robertson2026']

#: A DOI as running text writes it: after the resolver's address or after the word, in either case.
_DOI_AFTER_ITS_PREFIX = re.compile(r'(?:doi\.org/|doi:\s*)(10\.\S+)', re.IGNORECASE)

#: An arXiv identifier as running text writes it: after the address of its abstract.
_ARXIV_AFTER_ITS_ADDRESS = re.compile(r'arxiv\.org/abs/(\S+)', re.IGNORECASE)

#: Each closing bracket and the bracket that opens it.
_OPENED_BY = {')': '(', ']': '[', '}': '{', '>': '<'}

#: The DOIs that the package's text writes and the references file deliberately does not hold, each with why.
#: The first three are written that way in Spinach's own function headers, which the package keeps word for
#: word; the DOI system knows none of them.
_WRITTEN_BUT_NOT_AN_ENTRY = {
    '10.1016/0009-2614(80)80325-2': 'not a registered DOI; the work meant is 10.1016/0009-2614(80)80321-6',
    '10.26434/chemrxiv.15008427': 'registered only with its version suffix, as 10.26434/chemrxiv.15008427/v1',
    '10.1039/c3cp44098k': 'not a registered DOI, and the header names no work to match it to; a placeholder stands in',
    '10.1371/journal.pone.0125830': 'the source of a closing quotation, not of anything the function computes',
    '10.1002/cpa.3160130102': 'the source of a closing quotation, not of anything the function computes',
}


class _Decorator(NamedTuple):
    """One add_citation decorator as the source text holds it."""

    file: str
    owner: str
    top_level: bool
    node: ast.expr


def _literal_pair(node: ast.expr) -> tuple[str, str] | None:
    """The key and the descriptor of a decorator written as two literal character strings, else None."""

    if not isinstance(node, ast.Call) or node.keywords or len(node.args) != 2:
        return None
    if not all(isinstance(argument, ast.Constant) and isinstance(argument.value, str) for argument in node.args):
        return None
    return node.args[0].value, node.args[1].value


def _trimmed(written: str) -> str:
    """An identifier without what follows it in running text.

    A quotation mark ends it, trailing punctuation is stripped, and a closing bracket is stripped only when
    nothing inside the identifier opened it, so that 10.1016/0022-2364(91)90034-Q keeps its parentheses.
    """

    written = re.split('["\'`]', written)[0]
    while written:
        last = written[-1]
        unopened = last in _OPENED_BY and written.count(last) > written.count(_OPENED_BY[last])
        if last in '.,;:!?' or unopened:
            written = written[:-1]
        else:
            break
    return written


@pytest.fixture(scope='module')
def package_files() -> dict[str, str]:
    """The text of every Python file of the package, by its path relative to the package."""

    files = {
        path.relative_to(PACKAGE).as_posix(): path.read_text(encoding='utf-8') for path in sorted(PACKAGE.rglob('*.py'))
    }
    assert len(files) > 1000, 'the scan found too few files to be a scan of the package'
    return files


@pytest.fixture(scope='module')
def decorators(package_files) -> list[_Decorator]:
    """Every add_citation decorator of the package, on a def or a class at any depth."""

    found = []
    for file, text in package_files.items():
        tree = ast.parse(text, filename=file)
        top_level = {id(node) for node in tree.body}
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for decorator in node.decorator_list:
                called = decorator.func if isinstance(decorator, ast.Call) else decorator
                name = called.id if isinstance(called, ast.Name) else getattr(called, 'attr', None)
                if name == 'add_citation':
                    found.append(_Decorator(file, node.name, id(node) in top_level, decorator))
    assert len(found) > 100, 'the scan found too few decorators to be a scan of the package'
    return found


@pytest.fixture(scope='module')
def keys_on_each_file(decorators) -> dict[str, set[str]]:
    """The keys on the decorated top-level defs and classes of each file."""

    keys: dict[str, set[str]] = {}
    for decorator in decorators:
        pair = _literal_pair(decorator.node)
        if decorator.top_level and pair is not None:
            keys.setdefault(decorator.file, set()).add(pair[0])
    return keys


@pytest.fixture(scope='module')
def key_of_each_doi() -> dict[str, str]:
    """The key of every entry that has a DOI, by that DOI in lower case."""

    return {entry['fields']['doi'].lower(): key for key, entry in read_bib().items() if entry['fields'].get('doi')}


@pytest.fixture
def an_empty_record():
    """Citations() is one object for the whole process, so the test starts and ends with it empty."""

    Citations().clear()
    yield
    Citations().clear()


def _outside_the_oracle(package_files: dict[str, str]) -> dict[str, str]:
    """The files of the package that are not its own tests."""

    return {file: text for file, text in package_files.items() if not file.startswith('tests/')}


def test_the_two_implied_references_are_entries_and_are_the_ones_the_record_implies():
    assert [key for key, _ in Citations.implied] == _IMPLIED
    entries = read_bib()
    assert [key for key in _IMPLIED if key not in entries] == []


def test_every_key_that_a_decorator_names_is_an_entry_of_the_references_file(decorators):
    entries = read_bib()
    unknown = []
    for decorator in decorators:
        pair = _literal_pair(decorator.node)
        if pair is not None and pair[0] not in entries:
            unknown.append((decorator.file, decorator.owner, pair[0]))
    assert unknown == []


def test_every_entry_of_the_references_file_is_named_by_a_decorator_or_implied(decorators):
    named = {pair[0] for pair in map(_literal_pair, (decorator.node for decorator in decorators)) if pair is not None}
    unnamed = sorted(set(read_bib()) - named - set(_IMPLIED))
    assert unnamed == []


def test_every_decorator_has_a_literal_key_and_a_short_plain_descriptor_on_one_line(decorators):
    """Two literal character strings; the descriptor at most 60 plain ASCII characters, with no quotation mark."""

    malformed = []
    for decorator in decorators:
        pair = _literal_pair(decorator.node)
        if pair is None:
            malformed.append((decorator.file, decorator.owner, 'not two literal character strings'))
            continue
        key, descriptor = pair
        faults = []
        if not key or key != key.strip() or not key.isascii() or len(key.split()) != 1:
            faults.append('a key that is not one plain word')
        if len(descriptor) > 60:
            faults.append('a descriptor longer than 60 characters')
        if len(descriptor.splitlines()) != 1 or descriptor != descriptor.strip():
            faults.append('a descriptor that is not one line of text')
        if not descriptor.isascii() or not descriptor.isprintable():
            faults.append('a descriptor that is not plain ASCII')
        if '"' in descriptor or "'" in descriptor:
            faults.append('a descriptor with a quotation mark')
        if faults:
            malformed.append((decorator.file, decorator.owner, '; '.join(faults)))
    assert malformed == []


def test_a_doi_or_an_arxiv_identifier_that_a_file_writes_is_among_the_keys_on_its_decorators(
    package_files, keys_on_each_file, key_of_each_doi
):
    """Where a file's own text gives the DOI of an entry, the function in that file carries the entry's key.

    The two implied references need no decorator, so their DOIs are free to appear anywhere.
    """

    key_of_each_eprint = {
        entry['fields']['eprint'].lower(): key for key, entry in read_bib().items() if entry['fields'].get('eprint')
    }
    recognised, missing = 0, []
    for file, text in _outside_the_oracle(package_files).items():
        on_this_file = keys_on_each_file.get(file, set()) | set(_IMPLIED)
        for written in _DOI_AFTER_ITS_PREFIX.findall(text):
            doi = _trimmed(written).lower()
            if doi in key_of_each_doi:
                recognised += 1
                if key_of_each_doi[doi] not in on_this_file:
                    missing.append((file, doi, key_of_each_doi[doi]))
        for written in _ARXIV_AFTER_ITS_ADDRESS.findall(text):
            eprint = re.sub(r'v\d+$', '', _trimmed(written).lower())
            if eprint in key_of_each_eprint:
                recognised += 1
                if key_of_each_eprint[eprint] not in on_this_file:
                    missing.append((file, 'arXiv:' + eprint, key_of_each_eprint[eprint]))
    assert recognised > 100, 'the scan recognised too few identifiers to be a scan of the package'
    assert missing == []


def test_a_doi_of_an_entry_written_in_any_other_form_is_among_the_keys_on_the_file_s_decorators_too(
    package_files, keys_on_each_file, key_of_each_doi
):
    """A publisher's own address, such as .../link/doi/10.1000/example, names the paper as surely as doi.org does."""

    longest_first = sorted(key_of_each_doi, key=len, reverse=True)
    any_known_doi = re.compile('(?<![0-9a-z])(' + '|'.join(map(re.escape, longest_first)) + ')(?![0-9a-z])')
    missing = []
    for file, text in _outside_the_oracle(package_files).items():
        on_this_file = keys_on_each_file.get(file, set()) | set(_IMPLIED)
        for doi in sorted(set(any_known_doi.findall(text.lower()))):
            if key_of_each_doi[doi] not in on_this_file:
                missing.append((file, doi, key_of_each_doi[doi]))
    assert missing == []


def test_every_doi_that_the_package_writes_is_the_doi_of_an_entry_of_the_references_file(
    package_files, key_of_each_doi
):
    """The references file is the list of the literature that the package cites, so no cited DOI is outside it.

    The few that are left out on purpose are named, each with its reason, in _WRITTEN_BUT_NOT_AN_ENTRY.
    """

    recognised, without_an_entry = 0, []
    for file, text in _outside_the_oracle(package_files).items():
        for written in _DOI_AFTER_ITS_PREFIX.findall(text):
            doi = _trimmed(written).lower()
            recognised += 1
            if doi not in key_of_each_doi and doi not in _WRITTEN_BUT_NOT_AN_ENTRY:
                without_an_entry.append((file, doi))
    assert recognised > 100, 'the scan recognised too few identifiers to be a scan of the package'
    assert without_an_entry == []


def test_every_thirtieth_example_is_read_at_the_first_level_without_an_error(an_empty_record):
    """A sample of the examples: each is read, not run, and its keys begin with the two implied ones."""

    examples = sorted(path for path in (PACKAGE / 'examples').rglob('*.py') if path.name != '__init__.py')
    assert len(examples) > 300, 'the scan found too few examples to be a scan of the package'
    failures = []
    for path in examples[::30]:
        example = path.relative_to(PACKAGE).as_posix()
        try:
            source = citation_helper(path, 1)
            keys = Citations().keys(source)
        except Exception as error:
            failures.append((example, repr(error)))
            continue
        if not isinstance(source, str) or keys[:2] != _IMPLIED or len(set(keys)) != len(keys):
            failures.append((example, keys))
    assert failures == []
