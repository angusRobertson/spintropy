"""Tests for src/spintropy/kernel/utilities/read_bib.py.

The header of the function is the contract tested here: an entry of the form @type{key, name = {value},
...} comes back as its type and its field names in lower case, its values as written without the braces or
the quotes around them, and its own text from the @ sign to the closing brace. Text outside the entries is
ignored, @comment and @preamble blocks are skipped, and what the reader does not support raises an error.
The file that ships with the package is read with no argument. There is no read_bib.m in Spinach to mirror.

Coverage: FULL for the forms the header names.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from _paths import PACKAGE

from spintropy import read_bib

#: One entry in the plainest form, used wherever the form of the entry is not what is tested.
_PLAIN_ENTRY = '@article{Doe2020,\n  author = {Doe, Jane},\n  title = {A title},\n  year = {2020},\n}'

#: The shipped entries that state no year, each with why. Every other entry has one.
_WITHOUT_A_YEAR = {
    'Placeholder_c3cp44098k': 'a placeholder for a work that the citing header gives only by an unregistered DOI',
}


def _written(tmp_path: Path, text: str) -> Path:
    """A BibTeX file with the given text, in the test's own directory."""

    path = tmp_path / 'literature.bib'
    path.write_text(text, encoding='utf-8')
    return path


def _one_field(tmp_path: Path, written_value: str) -> str:
    """The value read back from an entry whose one field is written as given, delimiters included."""

    entries = read_bib(_written(tmp_path, '@misc{Key2000,\n  note = ' + written_value + ',\n}\n'))
    assert list(entries) == ['Key2000']
    assert list(entries['Key2000']['fields']) == ['note']
    return entries['Key2000']['fields']['note']


def test_an_entry_comes_back_as_its_type_its_fields_and_its_text(tmp_path):
    entries = read_bib(_written(tmp_path, _PLAIN_ENTRY + '\n'))
    assert entries == {
        'Doe2020': {
            'type': 'article',
            'fields': {'author': 'Doe, Jane', 'title': 'A title', 'year': '2020'},
            'text': _PLAIN_ENTRY,
        }
    }


@pytest.mark.parametrize(
    'written, expected',
    [('article', 'article'), ('ARTICLE', 'article'), ('Article', 'article'), ('InCollection', 'incollection')],
)
def test_the_entry_type_is_lower_cased(tmp_path, written, expected):
    entries = read_bib(_written(tmp_path, '@' + written + '{Doe2020,\n  title = {A title},\n}\n'))
    assert entries['Doe2020']['type'] == expected


def test_field_names_are_lower_cased_and_values_are_not(tmp_path):
    text = '@misc{Doe2020,\n  TITLE = {An UPPER and lower Case Title},\n  archivePrefix = {arXiv},\n  Year = 2020,\n}\n'
    fields = read_bib(_written(tmp_path, text))['Doe2020']['fields']
    assert fields == {'title': 'An UPPER and lower Case Title', 'archiveprefix': 'arXiv', 'year': '2020'}


def test_the_key_keeps_its_own_case(tmp_path):
    entries = read_bib(_written(tmp_path, '@ARTICLE{MixedCase2020,\n  title = {A title},\n}\n'))
    assert list(entries) == ['MixedCase2020']


def test_a_value_is_read_in_braces_in_quotes_and_bare(tmp_path):
    text = '@article{Doe2020,\n  title = {In braces},\n  journal = "In quotes",\n  year = 2011,\n  volume = 208\n}\n'
    fields = read_bib(_written(tmp_path, text))['Doe2020']['fields']
    assert fields == {'title': 'In braces', 'journal': 'In quotes', 'year': '2011', 'volume': '208'}


@pytest.mark.parametrize('last_field', ['year = 2020,\n}', 'year = 2020\n}', 'year = 2020}', 'year = {2020}}'])
def test_the_comma_after_the_last_field_is_optional(tmp_path, last_field):
    entries = read_bib(_written(tmp_path, '@article{Doe2020,\n  title = {A title},\n  ' + last_field + '\n'))
    assert entries['Doe2020']['fields'] == {'title': 'A title', 'year': '2020'}


@pytest.mark.parametrize(
    'value',
    [
        '{Spinach} and the {NMR} of {{deeply} nested} things',
        '{A value protected whole}',
        'A comma, an equals = sign, a hash # sign and an at @ sign',
        'A quotation mark {"} inside braces',
        'An escaped \\& ampersand and 50\\% of it',
    ],
    ids=['nested braces', 'protected whole', 'punctuation', 'a quotation mark', 'escaped characters'],
)
@pytest.mark.parametrize('opening, closing', [('{', '}'), ('"', '"')], ids=['in braces', 'in quotes'])
def test_a_value_is_kept_as_written_inside_its_delimiters(tmp_path, value, opening, closing):
    """Only the outer pair goes: braces inside the value are the value's own."""

    assert _one_field(tmp_path, opening + value + closing) == value


@pytest.mark.parametrize(
    'value',
    ['An opening \\{ brace alone', 'A closing \\} brace alone', 'A pair \\{ of \\} them'],
    ids=['opening', 'closing', 'pair'],
)
@pytest.mark.parametrize('opening, closing', [('{', '}'), ('"', '"')], ids=['in braces', 'in quotes'])
def test_an_escaped_brace_inside_a_value_does_not_count_as_a_brace(tmp_path, value, opening, closing):
    """A backslash escapes the brace after it, so the value ends where its own delimiter closes."""

    assert _one_field(tmp_path, opening + value + closing) == value


def test_an_escaped_brace_does_not_reach_into_the_next_entry(tmp_path):
    text = '@misc{First2000,\n  note = {An opening \\{ brace alone},\n}\n\n@misc{Second2001,\n  note = {Another},\n}\n'
    entries = read_bib(_written(tmp_path, text))
    assert sorted(entries) == ['First2000', 'Second2001']
    assert entries['First2000']['fields'] == {'note': 'An opening \\{ brace alone'}
    assert entries['Second2001']['fields'] == {'note': 'Another'}


def test_a_value_that_spans_lines_keeps_its_words(tmp_path):
    """White space is compared loosely here: the words and their order are what the value promises."""

    value = _one_field(tmp_path, '{A long title\n      that runs over\n      three lines}')
    assert value.split() == ['A', 'long', 'title', 'that', 'runs', 'over', 'three', 'lines']


def test_an_at_sign_inside_a_value_does_not_start_an_entry(tmp_path):
    text = '@misc{Doe2020,\n  note = {Write to jane@example.org about @article{Inner1999, title = {No entry}}},\n}\n'
    entries = read_bib(_written(tmp_path, text))
    assert list(entries) == ['Doe2020']
    assert entries['Doe2020']['fields'] == {
        'note': 'Write to jane@example.org about @article{Inner1999, title = {No entry}}'
    }


def test_text_and_percent_lines_outside_the_entries_are_ignored(tmp_path):
    text = (
        'The literature of the project, kept by hand.\n'
        '% a line that an editor reads as a comment\n'
        '\n' + _PLAIN_ENTRY + '\n'
        '\n'
        'Words after the entry, some {in braces}, and an address: someone@example.org\n'
        '% the end\n'
    )
    entries = read_bib(_written(tmp_path, text))
    assert list(entries) == ['Doe2020']
    assert entries['Doe2020']['text'] == _PLAIN_ENTRY


@pytest.mark.parametrize(
    'block',
    [
        '@comment{An entry inside: @article{Hidden2000, title = {Not an entry}} is not read}',
        '@Comment{jabref-meta: databaseType:bibtex;}',
        '@COMMENT{}',
        '@preamble{"\\newcommand{\\noop}[1]{}"}',
        '@PREAMBLE{ "\\providecommand{\\url}[1]{\\texttt{#1}}" }',
    ],
    ids=['comment with an entry inside', 'comment', 'empty comment', 'preamble', 'preamble in capitals'],
)
def test_comment_and_preamble_blocks_are_skipped(tmp_path, block):
    entries = read_bib(_written(tmp_path, block + '\n\n' + _PLAIN_ENTRY + '\n\n' + block + '\n'))
    assert list(entries) == ['Doe2020']
    assert entries['Doe2020']['fields'] == {'author': 'Doe, Jane', 'title': 'A title', 'year': '2020'}


def test_a_file_with_no_entry_gives_an_empty_dictionary(tmp_path):
    assert read_bib(_written(tmp_path, '')) == {}
    assert read_bib(_written(tmp_path, 'Nothing here but words.\n% and a comment\n@comment{and a block}\n')) == {}


def test_the_text_of_an_entry_is_the_slice_of_the_file_from_its_at_sign_to_its_closing_brace(tmp_path):
    """Spelled awkwardly on purpose, so that nothing but a slice of the file can reproduce it."""

    first = '@Article{Doe2020,\n\tAUTHOR = "Doe, Jane",\n\n  title={A {Nested} title}  ,\n  year = 2020 }'
    second = '@BOOK{ Roe1999 ,title = {Another \\{ one},}'
    before, between, after = 'Words before.\n  ', ' words between\n\n', '\n% words after }\n'
    source = before + first + between + second + after
    entries = read_bib(_written(tmp_path, source))
    assert sorted(entries) == ['Doe2020', 'Roe1999']
    assert entries['Doe2020']['text'] == first
    assert entries['Roe1999']['text'] == second
    for entry in entries.values():
        assert entry['text'].startswith('@')
        assert entry['text'].endswith('}')
        assert source.count(entry['text']) == 1


def test_reading_the_text_of_an_entry_gives_the_entry_again(tmp_path):
    source = (
        'Before.\n@Article{Doe2020,\n\tAUTHOR = "Doe, Jane",\n  title={A {Nested} title}  ,\n  year = 2020 }\nAfter.\n'
    )
    entry = read_bib(_written(tmp_path, source))['Doe2020']
    assert read_bib(_written(tmp_path, entry['text'])) == {'Doe2020': entry}


def test_the_file_is_read_as_utf_8(tmp_path):
    author = 'T\N{LATIN SMALL LETTER O WITH DIAERESIS}rnqvist, \N{LATIN CAPITAL LETTER A WITH RING ABOVE}sa'
    title = 'Spinach \N{EN DASH} a title'
    text = '@article{Tornqvist2026,\n  author = {' + author + '},\n  title = {' + title + '},\n}\n'
    fields = read_bib(_written(tmp_path, text))['Tornqvist2026']['fields']
    assert fields == {'author': author, 'title': title}


def test_a_character_string_and_a_path_object_name_the_same_file(tmp_path):
    path = _written(tmp_path, _PLAIN_ENTRY + '\n')
    assert read_bib(str(path)) == read_bib(path)
    assert read_bib(path) == read_bib(path)


def test_a_duplicate_key_raises(tmp_path):
    text = _PLAIN_ENTRY + '\n\n@book{Doe2020,\n  title = {Another title},\n}\n'
    with pytest.raises(ValueError, match='Doe2020'):
        read_bib(_written(tmp_path, text))


@pytest.mark.parametrize('second_name', ['title', 'TITLE', 'Title'], ids=['same case', 'capitals', 'capitalised'])
def test_a_duplicate_field_raises(tmp_path, second_name):
    """Field names are lower-cased, so the same name in another case is the same field."""

    text = '@article{Doe2020,\n  title = {A title},\n  year = 2020,\n  ' + second_name + ' = {Another title},\n}\n'
    with pytest.raises(ValueError, match='title'):
        read_bib(_written(tmp_path, text))


@pytest.mark.parametrize(
    'text',
    [
        '@article{Doe2020,\n  title = {A title},\n',
        '@article{Doe2020,\n  title = {A title,\n}\n',
        '@article{Doe2020,\n  title = "A title,\n}\n',
        _PLAIN_ENTRY + '\n\n@article{Roe2021,\n  title = {A title},\n',
        '@article{Roe2021,\n  title = {A title},\n\n' + _PLAIN_ENTRY + '\n',
    ],
    ids=['no closing brace', 'an open value', 'an open quote', 'the last entry', 'the first entry'],
)
def test_an_unclosed_entry_raises(tmp_path, text):
    with pytest.raises(ValueError):
        read_bib(_written(tmp_path, text))


@pytest.mark.parametrize(
    'text',
    [
        '@article{,\n  title = {A title},\n}\n',
        '@article{  ,\n  title = {A title},\n}\n',
        '@article{}\n',
        '@article{title = {A title}}\n',
        '@article{title = {A title},\n  year = 2020,\n}\n',
        '@article{\n  title = "A title",\n  year = 2020,\n}\n',
    ],
    ids=['empty key', 'blank key', 'empty entry', 'one field', 'two fields', 'two fields, quoted'],
)
def test_an_entry_with_no_key_raises(tmp_path, text):
    """Where the key should be there is nothing, or a field: neither is a key."""

    with pytest.raises(ValueError):
        read_bib(_written(tmp_path, text))


@pytest.mark.parametrize(
    'block',
    ['@string{jmr = "Journal of Magnetic Resonance"}', '@STRING{jmr = {Journal of Magnetic Resonance}}'],
    ids=['lower case', 'capitals'],
)
def test_a_string_abbreviation_raises(tmp_path, block):
    with pytest.raises(ValueError):
        read_bib(_written(tmp_path, block + '\n\n' + _PLAIN_ENTRY + '\n'))


@pytest.mark.parametrize(
    'joined',
    [
        '"Journal of " # "Magnetic Resonance"',
        '{Journal of } # {Magnetic Resonance}',
        '"Journal of "#"Magnetic Resonance"',
        '"Journal of " # jmr',
        'jmr # " B"',
        '179 # "--194"',
        '179 # 194',
    ],
    ids=['quotes', 'braces', 'unspaced', 'abbreviation last', 'abbreviation first', 'number first', 'numbers'],
)
def test_a_value_joined_with_a_hash_raises(tmp_path, joined):
    text = '@article{Doe2020,\n  title = {A title},\n  journal = ' + joined + ',\n  year = 2020,\n}\n'
    with pytest.raises(ValueError):
        read_bib(_written(tmp_path, text))


def test_a_path_that_names_no_file_raises(tmp_path):
    with pytest.raises(ValueError):
        read_bib(tmp_path / 'absent.bib')
    with pytest.raises(ValueError):
        read_bib(str(tmp_path / 'absent.bib'))
    with pytest.raises(ValueError):
        read_bib(tmp_path)


@pytest.mark.parametrize(
    'path', [42, 2.5, True, ['literature.bib'], {'path': 'literature.bib'}, b'literature.bib'], ids=repr
)
def test_what_is_not_a_path_raises(path):
    with pytest.raises(ValueError):
        read_bib(path)


def test_the_default_is_the_file_that_ships_with_the_package():
    shipped = PACKAGE / 'references.bib'
    assert shipped.is_file()
    assert read_bib() == read_bib(shipped)
    assert read_bib(None) == read_bib(shipped)


def test_the_shipped_file_holds_the_two_references_that_every_function_implies():
    entries = read_bib()
    assert 'Hogben2011' in entries
    assert 'Robertson2026' in entries
    assert entries['Hogben2011']['type'] == 'article'
    assert entries['Hogben2011']['fields']['doi'] == '10.1016/j.jmr.2010.11.008'
    assert entries['Hogben2011']['fields']['year'] == '2011'


def test_every_shipped_entry_has_the_three_items_and_a_year():
    entries = read_bib()
    assert len(entries) > 2
    for key, entry in entries.items():
        assert sorted(entry) == ['fields', 'text', 'type'], key
        assert entry['type'] == entry['type'].lower(), key
        assert all(name == name.lower() for name in entry['fields']), key
        assert entry['text'].startswith('@') and entry['text'].endswith('}'), key
    without_a_year = [key for key, entry in entries.items() if not entry['fields'].get('year', '').strip()]
    assert without_a_year == sorted(_WITHOUT_A_YEAR)
    for key in _WITHOUT_A_YEAR:
        assert 'placeholder' in entries[key]['fields'].get('howpublished', '').lower(), key


def test_every_shipped_doi_is_unique_whatever_its_case():
    keys_by_doi: dict[str, list[str]] = {}
    for key, entry in read_bib().items():
        if 'doi' in entry['fields']:
            keys_by_doi.setdefault(entry['fields']['doi'].lower(), []).append(key)
    assert len(keys_by_doi) > 2
    shared = {doi: keys for doi, keys in keys_by_doi.items() if len(keys) > 1}
    assert shared == {}


def test_every_shipped_entry_reads_the_same_from_its_own_text(tmp_path):
    """The round trip: an entry's text, alone in a file, is that entry again."""

    different = []
    for key, entry in read_bib().items():
        if read_bib(_written(tmp_path, entry['text'])) != {key: entry}:
            different.append(key)
    assert different == []


def test_the_shipped_entries_together_are_the_shipped_file_s_entries(tmp_path):
    """The texts, joined with an empty line between them, read back as the whole dictionary."""

    entries = read_bib()
    joined = '\n\n'.join(entry['text'] for entry in entries.values()) + '\n'
    assert read_bib(_written(tmp_path, joined)) == entries


def test_no_shipped_entry_holds_a_character_that_stands_for_a_lost_one():
    """U+FFFD is what a wrong decoding leaves where a letter was, so a name that holds it is damaged."""

    lost = '\N{REPLACEMENT CHARACTER}'
    damaged = [
        (key, name) for key, entry in read_bib().items() for name, value in entry['fields'].items() if lost in value
    ]
    assert damaged == []


def _family_names(people: str) -> list[str]:
    """The family name of each person in an author or editor field; an organisation in braces has none."""

    persons = [person.strip() for person in re.split(r'\s+and\s+', people) if person.strip()]
    return [
        person.split(',')[0].strip() if ',' in person else person.split()[-1]
        for person in persons
        if not person.startswith('{') and person != 'others'
    ]


def test_no_shipped_family_name_of_four_letters_or_more_is_written_all_in_capitals():
    """Some journals print their authors in capitals, which is their typography and not how the names are spelled."""

    assert _family_names('Hogben, H. J. and Ilya Kuprov and {The NMR Consortium} and others') == ['Hogben', 'Kuprov']
    families = [
        (key, family)
        for key, entry in read_bib().items()
        for people in (entry['fields'].get('author', ''), entry['fields'].get('editor', ''))
        for family in _family_names(people)
    ]
    assert len(families) > len(read_bib())
    in_capitals = [
        (key, family)
        for key, family in families
        if family.isupper() and sum(character.isalpha() for character in family) >= 4
    ]
    assert in_capitals == []


def test_no_shipped_key_is_written_all_in_capitals():
    assert 'SMITH2020'.isupper() and not 'Smith2020'.isupper()
    in_capitals = [key for key in read_bib() if key.isupper()]
    assert in_capitals == []


def test_no_shipped_abbreviated_journal_holds_a_year_in_parentheses():
    """A year after the name of a journal tells two series of it apart in an index, and is not part of its name."""

    abbreviated = {
        key: entry['fields']['shortjournal'] for key, entry in read_bib().items() if 'shortjournal' in entry['fields']
    }
    assert len(abbreviated) > 2
    with_a_year = {key: journal for key, journal in abbreviated.items() if re.search(r'\(\s*\d{4}\s*\)', journal)}
    assert with_a_year == {}
