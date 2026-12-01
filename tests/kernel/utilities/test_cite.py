"""Tests for src/spintropy/kernel/utilities/cite.py.

The header of the function is the contract tested here: it prints the references behind a script that it
reads and does not run, the two that every function of the package implies first, in one of four forms;
with no source it reports the file that called it; a function or a class can be the source; the level
limits how far down the tree of calls it looks; and it returns nothing. The scripts are written to the
test's own directory when the test runs. There is no cite.m in Spinach to mirror.

Coverage: FULL for the four styles, the three kinds of source and the level.
"""

from __future__ import annotations

import io
import runpy
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from spintropy import Citations, add_citation, cite, format_reference, liquid, read_bib

#: cite() seen as a function that might return something, so that a test can assert that it returns nothing
_cite_returning_anything: Callable[..., object] = cite

#: The keys of the two references that every function of the package implies, in the order of printing.
_IMPLIED = ['Hogben2011', 'Robertson2026']

#: The two implied references in the 'doi' style: the second has no DOI, so its key stands in.
_IMPLIED_DOI_LINES = [
    '10.1016/j.jmr.2010.11.008: The original Spinach citation',
    'Robertson2026 (no DOI): The Spintropy citation',
]

#: The paper on Spinach as the two publishers' rules print it.
_SPINACH_PAPER = {
    'acs': (
        'Hogben, H. J.; Krzystyniak, M.; Charnock, G. T. P.; Hore, P. J.; Kuprov, I. '
        'Spinach \N{EN DASH} A software library for simulation of spin dynamics in large spin systems. '
        'J. Magn. Reson. 2011, 208 (2), 179\N{EN DASH}194. DOI: 10.1016/j.jmr.2010.11.008'
    ),
    'sn': (
        'Hogben, H. J., Krzystyniak, M., Charnock, G. T. P., Hore, P. J. & Kuprov, I. '
        'Spinach \N{EN DASH} A software library for simulation of spin dynamics in large spin systems. '
        'J. Magn. Reson. 208, 179\N{EN DASH}194 (2011).'
    ),
}

#: A script that uses no function of the package.
_USES_NOTHING = 'value = 1 + 1\n'

#: A script that names one function of the package, whose building blocks carry references of their own.
_USES_LIQUID = "from spintropy import liquid\n\nfid = liquid(spin_system, pulse_sequence, parameters, 'nmr')\n"

#: A script that states a reference of its own and asks for its references itself; the key is filled in.
_CITES_ITSELF = (
    'from spintropy import add_citation, cite\n'
    '\n'
    '\n'
    "@add_citation('{key}', 'A descriptor of my own')\n"
    'def my_function():\n'
    '    return None\n'
    '\n'
    '\n'
    "cite('doi')\n"
)


@add_citation('Hogben2011', 'Cited by a function of the test module')
def _a_function_with_a_reference_of_its_own():
    """Never called: its decorator is what the tests read."""


@add_citation('Hogben2011', 'Cited by a class of the test module')
class _AClassWithAReferenceOfItsOwn:
    """Never built: its decorator is what the tests read."""


@pytest.fixture(autouse=True)
def _an_empty_record():
    """Citations() is one object for the whole process, so every test starts and ends with it empty."""

    Citations().clear()
    yield
    Citations().clear()


def _script(tmp_path: Path, text: str, name: str = 'script.py') -> Path:
    """A script with the given text, in the test's own directory."""

    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    return path


def _printed(capsys, *arguments, **named) -> str:
    """What one call of cite() prints; the call itself returns nothing."""

    capsys.readouterr()
    assert _cite_returning_anything(*arguments, **named) is None
    return capsys.readouterr().out


def _a_key_with_a_doi() -> str:
    """A reference of the shipped file that has a DOI and that no function implies."""

    return min(key for key, entry in read_bib().items() if key not in _IMPLIED and entry['fields'].get('doi'))


def test_the_bib_style_prints_the_two_implied_entries_with_one_empty_line_between_them(tmp_path, capsys):
    entries = read_bib()
    printed = _printed(capsys, 'bib', str(_script(tmp_path, _USES_NOTHING)))
    assert printed == entries['Hogben2011']['text'] + '\n\n' + entries['Robertson2026']['text'] + '\n'
    assert printed.startswith('@article{Hogben2011,')


def test_the_default_style_is_bib(tmp_path, capsys):
    script = _script(tmp_path, _USES_LIQUID)
    assert _printed(capsys, source=script) == _printed(capsys, 'bib', script)
    assert _printed(capsys, source=script).startswith('@article{Hogben2011,')


def test_the_doi_style_prints_the_doi_and_the_descriptor_and_the_key_where_there_is_no_doi(tmp_path, capsys):
    printed = _printed(capsys, 'doi', str(_script(tmp_path, _USES_NOTHING)))
    assert printed == '\n'.join(_IMPLIED_DOI_LINES) + '\n'


@pytest.mark.parametrize('style', ['acs', 'sn'])
def test_the_acs_and_sn_styles_print_one_line_per_reference(tmp_path, capsys, style):
    lines = _printed(capsys, style, str(_script(tmp_path, _USES_NOTHING))).splitlines()
    assert lines == [_SPINACH_PAPER[style], format_reference(read_bib()['Robertson2026'], style)]


def test_every_style_prints_one_block_per_reference_in_the_order_of_the_record(tmp_path, capsys):
    """The references of a script that names liquid: what cite() files in Citations() is what it prints."""

    entries = read_bib()
    script = _script(tmp_path, _USES_LIQUID)
    by_style = {style: _printed(capsys, style, script) for style in ('bib', 'doi', 'acs', 'sn')}
    (source,) = Citations().sources()
    keys = Citations().keys(source)
    descriptors = Citations().descriptors(source)
    assert keys[:2] == _IMPLIED
    assert len(keys) > 2
    assert len(set(keys)) == len(keys)

    assert by_style['bib'] == '\n\n'.join(entries[key]['text'] for key in keys) + '\n'
    for style in ('acs', 'sn'):
        assert by_style[style].splitlines() == [format_reference(entries[key], style) for key in keys]

    doi_lines = by_style['doi'].splitlines()
    assert len(doi_lines) == len(keys)
    for key, line in zip(keys, doi_lines):
        named = entries[key]['fields'].get('doi') or key + ' (no DOI)'
        assert line.startswith(named + ': '), line
        assert descriptors[key] != []
        assert all(descriptor in line for descriptor in descriptors[key]), line


def test_the_bibtex_that_is_printed_reads_back_as_the_same_entries(tmp_path, capsys):
    entries = read_bib()
    printed = _printed(capsys, 'bib', _script(tmp_path, _USES_LIQUID))
    (source,) = Citations().sources()
    keys = Citations().keys(source)
    printed_file = tmp_path / 'printed.bib'
    printed_file.write_text(printed, encoding='utf-8')
    read_back = read_bib(printed_file)
    assert list(read_back) == keys
    assert read_back == {key: entries[key] for key in keys}


def test_a_path_object_and_a_character_string_name_the_same_script(tmp_path, capsys):
    script = _script(tmp_path, _USES_LIQUID)
    assert _printed(capsys, 'doi', script) == _printed(capsys, 'doi', str(script))


def test_the_script_is_read_and_not_run(tmp_path, capsys):
    script = _script(tmp_path, "raise RuntimeError('this script was run')\n" + _USES_LIQUID)
    plain = _script(tmp_path, _USES_LIQUID, name='plain.py')
    assert _printed(capsys, 'doi', script) == _printed(capsys, 'doi', plain)


def test_asking_twice_prints_the_same_and_one_script_does_not_leak_into_another(tmp_path, capsys):
    uses_liquid = _script(tmp_path, _USES_LIQUID, name='uses_liquid.py')
    uses_nothing = _script(tmp_path, _USES_NOTHING, name='uses_nothing.py')
    first = _printed(capsys, 'doi', uses_liquid)
    assert _printed(capsys, 'doi', uses_nothing) == '\n'.join(_IMPLIED_DOI_LINES) + '\n'
    assert _printed(capsys, 'doi', uses_liquid) == first
    assert len(first.splitlines()) == len(set(first.splitlines()))


def test_the_level_limits_how_far_down_the_tree_of_calls_the_references_come_from(tmp_path, capsys):
    """Each level adds to the one before it, and liquid names none of its own references at the first."""

    script = _script(tmp_path, _USES_LIQUID)
    lines = {level: _printed(capsys, 'acs', script, level).splitlines() for level in (1, 2, 3, None)}
    assert set(lines[1]) <= set(lines[2]) <= set(lines[3]) <= set(lines[None])
    for level in (1, 2, 3, None):
        assert lines[level][0] == _SPINACH_PAPER['acs']
        assert len(lines[level]) >= 2
    assert len(lines[1]) < len(lines[None])


def test_the_level_is_the_same_by_position_and_by_name_and_none_is_the_whole_tree(tmp_path, capsys):
    script = _script(tmp_path, _USES_LIQUID)
    assert _printed(capsys, 'acs', script, 1) == _printed(capsys, 'acs', source=script, level=1)
    assert _printed(capsys, 'acs', script, 10**6) == _printed(capsys, 'acs', script, None)
    assert _printed(capsys, 'acs', script, 10**6) == _printed(capsys, 'acs', source=script, level=None)


def test_with_no_level_given_the_references_come_from_two_levels_down(tmp_path, capsys):
    """The tree of liquid is deeper than two levels, so the default prints fewer lines than the whole tree."""

    script = _script(tmp_path, _USES_LIQUID)
    by_default = _printed(capsys, 'acs', script)
    assert by_default == _printed(capsys, 'acs', script, 2)
    assert by_default == _printed(capsys, 'acs', source=script, level=2)
    whole_tree = _printed(capsys, 'acs', script, None).splitlines()
    assert set(by_default.splitlines()) < set(whole_tree)
    assert _printed(capsys, 'acs', liquid) == _printed(capsys, 'acs', liquid, 2)


@pytest.mark.parametrize('level', [1, 2, None])
def test_the_lines_at_a_level_are_the_keys_that_the_record_reports_at_that_level(tmp_path, capsys, level):
    entries = read_bib()
    script = _script(tmp_path, _USES_LIQUID)
    _printed(capsys, 'acs', script)
    (source,) = Citations().sources()
    lines = _printed(capsys, 'acs', script, level).splitlines()
    assert lines == [format_reference(entries[key], 'acs') for key in Citations().keys(source, level)]


def test_with_no_source_a_script_that_calls_cite_gets_its_own_references(tmp_path, capsys):
    """The script is run here, as a user runs one, and its own decorator shows in what it prints."""

    key = _a_key_with_a_doi()
    script = _script(tmp_path, _CITES_ITSELF.format(key=key), name='cites_itself.py')
    capsys.readouterr()
    runpy.run_path(str(script), run_name='__main__')
    printed = capsys.readouterr().out
    lines = printed.splitlines()
    assert lines[:2] == _IMPLIED_DOI_LINES
    assert read_bib()[key]['fields']['doi'] + ': A descriptor of my own' in lines
    assert 'test module' not in printed
    assert printed == _printed(capsys, 'doi', script)


def test_with_no_source_the_file_that_calls_cite_is_the_one_reported(capsys):
    """This module calls it, so the references that this module states for itself are in the answer."""

    lines = _printed(capsys, 'doi').splitlines()
    assert lines[0].startswith('10.1016/j.jmr.2010.11.008: The original Spinach citation')
    assert 'Cited by a function of the test module' in lines[0]
    assert 'Cited by a class of the test module' in lines[0]
    assert lines[1] == _IMPLIED_DOI_LINES[1]
    assert _printed(capsys, 'doi') == _printed(capsys, 'doi', __file__)


def test_a_function_of_one_s_own_is_a_source(capsys):
    lines = _printed(capsys, 'doi', _a_function_with_a_reference_of_its_own).splitlines()
    assert len(lines) == 2
    assert lines[0].startswith('10.1016/j.jmr.2010.11.008: ')
    assert 'Cited by a function of the test module' in lines[0]
    assert 'Cited by a class of the test module' not in lines[0]
    assert lines[1] == _IMPLIED_DOI_LINES[1]


def test_a_class_is_a_source(capsys):
    lines = _printed(capsys, 'doi', _AClassWithAReferenceOfItsOwn).splitlines()
    assert len(lines) == 2
    assert 'Cited by a class of the test module' in lines[0]
    assert 'Cited by a function of the test module' not in lines[0]
    assert _printed(capsys, 'doi', Citations).splitlines()[:2] == _IMPLIED_DOI_LINES


def test_a_function_of_the_package_is_a_source_and_the_level_reaches_it(capsys):
    """liquid states no reference itself, and the functions it is built from state several."""

    entries = read_bib()
    whole_tree = _printed(capsys, 'sn', liquid, None).splitlines()
    (source,) = Citations().sources()
    assert whole_tree == [format_reference(entries[key], 'sn') for key in Citations().keys(source)]
    assert whole_tree[0] == _SPINACH_PAPER['sn']
    first_level = _printed(capsys, 'sn', liquid, 1).splitlines()
    assert set(first_level) <= set(whole_tree)
    assert len(first_level) < len(whole_tree)


def test_a_key_that_the_references_file_lacks_raises_and_is_named(tmp_path):
    script = _script(tmp_path, _CITES_ITSELF.format(key='NoSuchKey1900').replace("cite('doi')\n", ''))
    for style in ('bib', 'doi', 'acs', 'sn'):
        with pytest.raises(ValueError, match='NoSuchKey1900'):
            cite(style, script)


@pytest.mark.parametrize('style', ['BIB', 'ACS', 'bibtex', 'nature', '', None, 1, ['bib']], ids=repr)
def test_the_grumble_refuses_a_style_it_does_not_know(tmp_path, capsys, style):
    script = _script(tmp_path, _USES_NOTHING)
    with pytest.raises(ValueError):
        cite(style, script)
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize(
    'source',
    [42, 2.5, ['script.py'], {'source': 'script.py'}, object()],
    ids=['a number', 'a fraction', 'a list', 'a dictionary', 'an object'],
)
def test_the_grumble_refuses_a_source_that_is_no_path_function_or_class(capsys, source):
    with pytest.raises(ValueError):
        cite('bib', source)
    assert capsys.readouterr().out == ''


def test_the_grumble_refuses_a_path_that_names_no_file(tmp_path, capsys):
    with pytest.raises(ValueError):
        cite('bib', tmp_path / 'absent.py')
    with pytest.raises(ValueError):
        cite('bib', str(tmp_path / 'absent.py'))
    with pytest.raises(ValueError):
        cite('bib', tmp_path)
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('level', [0, -1, 1.5, 2.0, '1', [1]], ids=repr)
def test_the_grumble_refuses_a_level_that_is_no_positive_integer(tmp_path, capsys, level):
    script = _script(tmp_path, _USES_NOTHING)
    with pytest.raises(ValueError):
        cite('bib', script, level)
    assert capsys.readouterr().out == ''


def test_cite_returns_nothing(tmp_path, capsys):
    script = _script(tmp_path, _USES_NOTHING)
    for style in ('bib', 'doi', 'acs', 'sn'):
        assert _cite_returning_anything(style, script) is None
    assert capsys.readouterr().out != ''


#: A script that moves to another folder, whose path is filled in, before it asks for its own references.
_MOVES_THEN_CITES = "import os\n\nfrom spintropy import cite\n\nos.chdir({folder!r})\ncite('doi')\n"


def test_with_no_source_a_script_that_has_moved_away_from_its_own_relative_path_is_told_so(
    tmp_path, capsys, monkeypatch
):
    """Run by a relative path, a script knows itself by that path, which names nothing once it changes folder."""

    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    _script(tmp_path, _MOVES_THEN_CITES.format(folder=str(elsewhere)), name='moves.py')
    monkeypatch.chdir(tmp_path)
    capsys.readouterr()
    with pytest.raises(ValueError, match='cannot find the file that called it') as refusal:
        runpy.run_path('moves.py', run_name='__main__')

    assert Path.cwd().samefile(elsewhere)
    assert 'moves.py' in str(refusal.value)
    assert 'source must name' not in str(refusal.value)
    assert capsys.readouterr().out == ''


def test_an_output_that_cannot_hold_every_character_gets_a_warning_and_backslash_escapes(tmp_path, monkeypatch):
    """An ASCII console cannot hold the en dash of a range of pages: the lines are written with it escaped."""

    en_dash = '\N{EN DASH}'
    backslash = chr(92)
    escaped_en_dash = f'{backslash}u{ord(en_dash):04x}'
    script = _script(tmp_path, _USES_NOTHING)
    lines = [_SPINACH_PAPER['acs'], format_reference(read_bib()['Robertson2026'], 'acs')]
    assert f'179{en_dash}194' in lines[0]
    assert backslash not in ''.join(lines)

    written = io.BytesIO()
    console = io.TextIOWrapper(written, encoding='ascii')
    monkeypatch.setattr(sys, 'stdout', console)
    with pytest.warns(UserWarning, match='ascii'):
        assert _cite_returning_anything('acs', script) is None
    console.flush()

    printed = written.getvalue()
    assert printed.isascii()
    assert f'179{escaped_en_dash}194'.encode('ascii') in printed
    assert printed.decode('unicode_escape') == '\n'.join(lines) + '\n'
