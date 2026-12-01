"""Tests for src/spintropy/kernel/utilities/citations.py.

Citations() is one record for the whole Python process, so every test here starts from an empty
record and leaves an empty one behind, and none depends on the order in which they run. What the
two implied references are is read from the class, never written out here. There is no Citations.m
in Spinach to mirror.

Coverage: FULL for the branches this module implements.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import spintropy
from spintropy import Citations

#: Two sources that nothing in the package scans.
_SOURCE = 'a_script_for_these_tests.py'
_OTHER_SOURCE = 'another_script_for_these_tests.py'

#: One way of calling each method that takes a source.
_CALLS_WITH_A_SOURCE = {
    'add': lambda record, source: record.add(source, 'Key2001', 'A reason', 'a_function'),
    'records': lambda record, source: record.records(source),
    'keys': lambda record, source: record.keys(source),
    'descriptors': lambda record, source: record.descriptors(source),
    'clear': lambda record, source: record.clear(source),
}

#: One way of calling each method that takes a level.
_CALLS_WITH_A_LEVEL = {
    'add': lambda record, level: record.add(_SOURCE, 'Key2001', 'A reason', 'a_function', level),
    'keys': lambda record, level: record.keys(_SOURCE, level),
    'descriptors': lambda record, level: record.descriptors(_SOURCE, level),
}


@pytest.fixture(autouse=True)
def record():
    """The one record, emptied before the test and again after it."""

    Citations().clear()
    yield Citations()
    Citations().clear()


def _implied_keys() -> list[str]:
    return [key for key, _ in Citations.implied]


def test_every_call_returns_the_same_object(record):
    first = Citations()
    second = Citations()
    assert first is second
    assert first is record
    assert type(first) is Citations
    first.add(_SOURCE, 'Key2001', 'A reason', 'a_function')
    assert second.records(_SOURCE) == [('Key2001', 'A reason', 'a_function', 1)]


def test_the_implied_references_are_two_pairs_of_a_key_and_a_descriptor():
    assert len(Citations.implied) == 2
    assert Citations().implied == Citations.implied
    for pair in Citations.implied:
        assert len(pair) == 2
        assert all(isinstance(part, str) and part for part in pair)
    assert len(set(_implied_keys())) == 2


def test_the_implied_keys_are_entries_of_the_references_that_ship():
    """A key names an entry of that file, and these two are reported for every source there is."""

    text = (Path(spintropy.__file__).parent / 'references.bib').read_text(encoding='utf-8')
    keys_that_ship = re.findall(r'^@\w+\s*\{\s*([^,\s]+)\s*,', text, flags=re.MULTILINE)
    assert len(keys_that_ship) >= 2
    for key in _implied_keys():
        assert keys_that_ship.count(key) == 1


def test_a_source_never_seen_has_the_two_implied_references_and_nothing_else(record):
    assert record.keys('never_seen.py') == _implied_keys()
    assert record.descriptors('never_seen.py') == {key: [descriptor] for key, descriptor in Citations.implied}
    assert list(record.descriptors('never_seen.py')) == _implied_keys()
    assert record.records('never_seen.py') == []


def test_asking_about_a_source_does_not_record_it(record):
    record.keys('never_seen.py')
    record.descriptors('never_seen.py')
    record.records('never_seen.py')
    assert record.sources() == []


def test_keys_are_unique_and_in_the_order_first_recorded(record):
    record.add(_SOURCE, 'Beta2002', 'The first reason', 'function_one')
    record.add(_SOURCE, 'Alpha2001', 'The second reason', 'function_two')
    record.add(_SOURCE, 'Beta2002', 'The third reason', 'function_three')
    record.add(_SOURCE, 'Gamma2003', 'The fourth reason', 'function_four')
    record.add(_SOURCE, 'Alpha2001', 'The second reason', 'function_five')
    assert record.keys(_SOURCE) == [*_implied_keys(), 'Beta2002', 'Alpha2001', 'Gamma2003']


def test_keys_begin_with_the_implied_keys_whatever_was_recorded_first(record):
    first_implied, second_implied = Citations.implied
    record.add(_SOURCE, second_implied[0], second_implied[1], 'function_one')
    record.add(_SOURCE, 'Other2001', 'Another reason', 'function_two')
    record.add(_SOURCE, first_implied[0], first_implied[1], 'function_three')
    assert record.keys(_SOURCE) == [*_implied_keys(), 'Other2001']
    assert list(record.descriptors(_SOURCE)) == [*_implied_keys(), 'Other2001']


def test_descriptors_gives_each_key_its_distinct_descriptors_in_order(record):
    record.add(_SOURCE, 'Beta2002', 'A shared reason', 'function_one')
    record.add(_SOURCE, 'Alpha2001', 'The only reason', 'function_two')
    record.add(_SOURCE, 'Beta2002', 'A second reason', 'function_three')
    record.add(_SOURCE, 'Beta2002', 'A shared reason', 'function_four')
    record.add(_SOURCE, 'Beta2002', 'A first reason, recorded last', 'function_five')
    descriptors = record.descriptors(_SOURCE)
    assert descriptors == {
        **{key: [descriptor] for key, descriptor in Citations.implied},
        'Beta2002': ['A shared reason', 'A second reason', 'A first reason, recorded last'],
        'Alpha2001': ['The only reason'],
    }
    assert list(descriptors) == record.keys(_SOURCE)


@pytest.mark.parametrize('which', [0, 1], ids=['the first implied key', 'the second implied key'])
def test_a_decorated_implied_key_keeps_the_implied_descriptor_first(record, which):
    key, descriptor = Citations.implied[which]
    record.add(_SOURCE, key, 'A further reason', 'function_one')
    record.add(_SOURCE, key, descriptor, 'function_two')
    record.add(_SOURCE, key, 'One more reason', 'function_three')
    assert record.descriptors(_SOURCE)[key] == [descriptor, 'A further reason', 'One more reason']
    assert record.keys(_SOURCE) == _implied_keys()


def test_a_record_deeper_than_the_level_asked_for_is_left_out(record):
    record.add(_SOURCE, 'Shallow2001', 'Named by the script itself', 'function_one', 1)
    record.add(_SOURCE, 'Deep2003', 'Three levels down', 'function_three', 3)
    assert record.keys(_SOURCE, 1) == [*_implied_keys(), 'Shallow2001']
    assert 'Deep2003' not in record.keys(_SOURCE, 2)
    assert 'Deep2003' not in record.descriptors(_SOURCE, 2)
    assert record.keys(_SOURCE, 3) == [*_implied_keys(), 'Shallow2001', 'Deep2003']
    assert record.descriptors(_SOURCE, 3)['Deep2003'] == ['Three levels down']
    assert record.keys(_SOURCE, 4) == record.keys(_SOURCE, 3)
    assert record.keys(_SOURCE) == record.keys(_SOURCE, 3)
    assert record.keys(_SOURCE, None) == record.keys(_SOURCE, 3)
    assert record.descriptors(_SOURCE, None) == record.descriptors(_SOURCE, 3)


def test_the_level_is_applied_to_each_descriptor_of_a_key(record):
    record.add(_SOURCE, 'Key2001', 'A shallow reason', 'function_one', 1)
    record.add(_SOURCE, 'Key2001', 'A deep reason', 'function_two', 3)
    assert record.descriptors(_SOURCE, 2)['Key2001'] == ['A shallow reason']
    assert record.descriptors(_SOURCE, 3)['Key2001'] == ['A shallow reason', 'A deep reason']
    assert record.descriptors(_SOURCE)['Key2001'] == ['A shallow reason', 'A deep reason']


def test_the_implied_keys_are_reported_at_every_level(record):
    record.add(_SOURCE, 'Deep2003', 'Three levels down', 'function_three', 3)
    assert record.keys(_SOURCE, 1) == _implied_keys()
    assert record.descriptors(_SOURCE, 1) == {key: [descriptor] for key, descriptor in Citations.implied}


def test_each_deeper_level_adds_keys_and_takes_none_away(record):
    levels = [3, 1, 4, 1, 5, 2]
    for number, level in enumerate(levels):
        record.add(_SOURCE, f'Key{number}', f'Reason number {number}', f'function_{number}', level)

    previous = _implied_keys()
    for asked in range(1, max(levels) + 2):
        current = record.keys(_SOURCE, asked)
        assert [key for key in current if key in previous] == previous
        assert set(current) - set(_implied_keys()) == {
            f'Key{number}' for number, level in enumerate(levels) if level <= asked
        }
        previous = current

    assert record.keys(_SOURCE, max(levels)) == record.keys(_SOURCE)
    assert record.keys(_SOURCE) == [*_implied_keys(), *(f'Key{number}' for number in range(len(levels)))]


@pytest.mark.parametrize(
    'levels', [(3, 1), (1, 3), (2, 2), (5, 2, 4)], ids=['deeper first', 'deeper last', 'equal', 'three']
)
def test_the_same_reference_from_the_same_function_is_one_record_at_the_smallest_level(record, levels):
    for level in levels:
        record.add(_SOURCE, 'Key2001', 'A reason', 'a_function', level)
    assert record.records(_SOURCE) == [('Key2001', 'A reason', 'a_function', min(levels))]


def test_a_reference_found_again_at_a_shallower_level_is_reported_at_that_level(record):
    record.add(_SOURCE, 'Key2001', 'A reason', 'a_function', 3)
    assert 'Key2001' not in record.keys(_SOURCE, 1)
    record.add(_SOURCE, 'Key2001', 'A reason', 'a_function', 1)
    assert 'Key2001' in record.keys(_SOURCE, 1)
    record.add(_SOURCE, 'Key2001', 'A reason', 'a_function', 4)
    assert 'Key2001' in record.keys(_SOURCE, 1)


def test_a_repeated_record_keeps_its_first_place_in_the_order(record):
    record.add(_SOURCE, 'First2001', 'A reason', 'function_one', 3)
    record.add(_SOURCE, 'Second2002', 'Another reason', 'function_two', 1)
    record.add(_SOURCE, 'First2001', 'A reason', 'function_one', 1)
    assert record.records(_SOURCE) == [
        ('First2001', 'A reason', 'function_one', 1),
        ('Second2002', 'Another reason', 'function_two', 1),
    ]
    assert record.keys(_SOURCE) == [*_implied_keys(), 'First2001', 'Second2002']


def test_another_key_descriptor_or_function_makes_a_record_of_its_own(record):
    record.add(_SOURCE, 'Key2001', 'A reason', 'function_one')
    record.add(_SOURCE, 'Key2001', 'A reason', 'function_two')
    record.add(_SOURCE, 'Key2001', 'Another reason', 'function_one')
    record.add(_SOURCE, 'Key2002', 'A reason', 'function_one')
    assert record.records(_SOURCE) == [
        ('Key2001', 'A reason', 'function_one', 1),
        ('Key2001', 'A reason', 'function_two', 1),
        ('Key2001', 'Another reason', 'function_one', 1),
        ('Key2002', 'A reason', 'function_one', 1),
    ]


def test_records_are_tuples_in_the_order_recorded_and_the_level_is_one_unless_given(record):
    record.add(_SOURCE, 'Beta2002', 'The first reason', 'function_one')
    record.add(_SOURCE, 'Alpha2001', 'The second reason', 'function_two', 2)
    record.add(_SOURCE, 'Gamma2003', 'The third reason', 'function_three', level=4)
    records = record.records(_SOURCE)
    assert records == [
        ('Beta2002', 'The first reason', 'function_one', 1),
        ('Alpha2001', 'The second reason', 'function_two', 2),
        ('Gamma2003', 'The third reason', 'function_three', 4),
    ]
    assert type(records) is list
    assert all(type(entry) is tuple for entry in records)


def test_what_a_caller_does_to_an_answer_does_not_reach_the_record(record):
    """An answer is the caller's to change: emptying it, or adding to it, must not alter what was recorded."""

    record.add(_SOURCE, 'Key2001', 'A reason', 'a_function')
    implied_key = _implied_keys()[0]

    records = record.records(_SOURCE)
    keys = record.keys(_SOURCE)
    descriptors = record.descriptors(_SOURCE)
    sources = record.sources()
    records.clear()
    keys.clear()
    descriptors['Key2001'].append('A reason nobody recorded')
    descriptors[implied_key].append('A reason nobody recorded')
    descriptors.clear()
    sources.clear()

    assert record.records(_SOURCE) == [('Key2001', 'A reason', 'a_function', 1)]
    assert record.keys(_SOURCE) == [*_implied_keys(), 'Key2001']
    assert record.descriptors(_SOURCE)['Key2001'] == ['A reason']
    assert record.descriptors(_SOURCE)[implied_key] == [Citations.implied[0][1]]
    assert record.descriptors('never_seen.py')[implied_key] == [Citations.implied[0][1]]
    assert record.sources() == [_SOURCE]


def test_sources_lists_each_source_that_holds_a_record_once(record):
    assert record.sources() == []
    record.add(_OTHER_SOURCE, 'Key2001', 'A reason', 'function_one')
    record.add(_SOURCE, 'Key2001', 'A reason', 'function_one')
    record.add(_OTHER_SOURCE, 'Key2002', 'Another reason', 'function_two')
    assert sorted(record.sources()) == sorted([_SOURCE, _OTHER_SOURCE])
    assert type(record.sources()) is list


def test_the_records_of_one_source_do_not_reach_another(record):
    record.add(_SOURCE, 'Key2001', 'A reason', 'a_function')
    assert record.records(_OTHER_SOURCE) == []
    assert record.keys(_OTHER_SOURCE) == _implied_keys()


@pytest.mark.parametrize('cleared', [_SOURCE, 'all', 'None'], ids=['a script', 'the word all', 'the word None'])
def test_clear_with_a_source_forgets_that_source_and_no_other(record, cleared):
    record.add(cleared, 'Key2001', 'A reason', 'function_one')
    record.add(_OTHER_SOURCE, 'Key2002', 'Another reason', 'function_two', 2)
    record.clear(cleared)
    assert record.records(cleared) == []
    assert record.keys(cleared) == _implied_keys()
    assert record.sources() == [_OTHER_SOURCE]
    assert record.records(_OTHER_SOURCE) == [('Key2002', 'Another reason', 'function_two', 2)]

    record.clear(cleared)
    assert record.sources() == [_OTHER_SOURCE]


@pytest.mark.parametrize('arguments', [(), (None,)], ids=['no argument', 'None'])
def test_clear_without_a_source_forgets_every_source(record, arguments):
    record.add(_SOURCE, 'Key2001', 'A reason', 'function_one')
    record.add(_OTHER_SOURCE, 'Key2002', 'Another reason', 'function_two')
    record.clear(*arguments)
    assert record.sources() == []
    assert record.records(_SOURCE) == []
    assert record.records(_OTHER_SOURCE) == []
    assert record.keys(_SOURCE) == _implied_keys()

    record.clear(*arguments)
    assert record.sources() == []


def test_a_source_recorded_again_after_a_clear_starts_from_nothing(record):
    record.add(_SOURCE, 'Old2001', 'A reason', 'function_one', 3)
    record.clear(_SOURCE)
    record.add(_SOURCE, 'New2002', 'Another reason', 'function_two', 2)
    assert record.records(_SOURCE) == [('New2002', 'Another reason', 'function_two', 2)]


@pytest.mark.parametrize('method', list(_CALLS_WITH_A_SOURCE))
@pytest.mark.parametrize(
    'source',
    ['', 5, b'a_script.py', ['a_script.py'], Path('a_script.py')],
    ids=['empty', 'a number', 'bytes', 'a list', 'a path object'],
)
def test_a_source_that_is_not_a_non_empty_string_is_refused(record, method, source):
    with pytest.raises(ValueError):
        _CALLS_WITH_A_SOURCE[method](record, source)
    assert record.sources() == []


@pytest.mark.parametrize('method', [name for name in _CALLS_WITH_A_SOURCE if name != 'clear'])
def test_only_clear_can_be_called_with_no_source(record, method):
    with pytest.raises(ValueError):
        _CALLS_WITH_A_SOURCE[method](record, None)
    assert record.sources() == []


@pytest.mark.parametrize('method', list(_CALLS_WITH_A_LEVEL))
@pytest.mark.parametrize('level', [0, True, 1.5, -1, '2'], ids=['zero', 'True', 'one and a half', 'negative', 'text'])
def test_a_level_that_is_not_a_positive_integer_is_refused(record, method, level):
    with pytest.raises(ValueError):
        _CALLS_WITH_A_LEVEL[method](record, level)
    assert record.sources() == []


def test_a_record_cannot_be_added_with_no_level(record):
    """None means every level when reading; a reference is always found at one level."""

    with pytest.raises(ValueError):
        record.add(_SOURCE, 'Key2001', 'A reason', 'a_function', None)
    assert record.sources() == []


@pytest.mark.parametrize('position', [0, 1, 2], ids=['key', 'descriptor', 'used_by'])
@pytest.mark.parametrize('value', ['', 5, None, b'text'], ids=['empty', 'a number', 'nothing', 'bytes'])
def test_add_refuses_a_key_a_descriptor_or_a_function_name_that_is_not_a_non_empty_string(record, position, value):
    arguments = ['Key2001', 'A reason', 'a_function']
    arguments[position] = value
    with pytest.raises(ValueError):
        record.add(_SOURCE, *arguments)
    assert record.sources() == []
    assert record.records(_SOURCE) == []
