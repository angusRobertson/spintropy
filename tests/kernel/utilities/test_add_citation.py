"""Tests for src/spintropy/kernel/utilities/add_citation.py.

The decorator promises three things, and each test holds it to one of them: the citation attribute
reads from top to bottom as the decorators are written, the decorated object is the very object it
was given and not a wrapper around it, and only the object's own attribute is read, never one that
a base class carries. There is no add_citation.m in Spinach to mirror.

Coverage: FULL for the branches this module implements.
"""

from __future__ import annotations

import builtins
import dataclasses
import inspect
import io
import os
import pickle
import re
from pathlib import Path

import pytest

import spintropy
from spintropy import add_citation

#: The two references of the example in the function's own header, in the order it writes them.
_UPPER = ('Hogben2011', 'The original Spinach citation')
_LOWER = ('Goodwin2015', 'Auxiliary matrix algebra')


@add_citation(*_UPPER)
@add_citation(*_LOWER)
def _cited_at_module_level(first: int, second: int = 2) -> int:
    """A decorated function that pickle can find again by its name."""

    return first + second


def _plain_at_module_level(first: int, second: int = 2) -> int:
    """The same function with no decorator, and a name of the same length."""

    return first + second


@dataclasses.dataclass(frozen=True)
class _Frozen:
    """An object that has attributes of its own and accepts no new one."""

    value: int = 0


class _Slotted:
    """An object with no attributes of its own at all."""

    __slots__ = ()


def _keys_of_the_references_that_ship() -> list[str]:
    """The key of every entry in the file of references that ships with the package."""

    text = (Path(spintropy.__file__).parent / 'references.bib').read_text(encoding='utf-8')
    entries = re.findall(r'^@(\w+)\s*\{\s*([^,\s]+)\s*,', text, flags=re.MULTILINE)
    return [key for kind, key in entries if kind.lower() not in ('comment', 'preamble', 'string')]


def test_one_decorator_gives_a_list_that_holds_its_one_tuple():
    @add_citation(*_UPPER)
    def cited():
        return None

    assert cited.citation == [_UPPER]
    assert type(cited.citation) is list
    assert type(cited.citation[0]) is tuple


def test_two_stacked_decorators_read_from_top_to_bottom():
    """The example of the function's own header."""

    @add_citation('Hogben2011', 'The original Spinach citation')
    @add_citation('Goodwin2015', 'Auxiliary matrix algebra')
    def my_function(spin_system, parameters):
        return spin_system, parameters

    assert my_function.citation == [
        ('Hogben2011', 'The original Spinach citation'),
        ('Goodwin2015', 'Auxiliary matrix algebra'),
    ]


def test_three_stacked_decorators_read_from_top_to_bottom():
    @add_citation('First2001', 'The first reason')
    @add_citation('Second2002', 'The second reason')
    @add_citation('Third2003', 'The third reason')
    def cited():
        return None

    assert cited.citation == [
        ('First2001', 'The first reason'),
        ('Second2002', 'The second reason'),
        ('Third2003', 'The third reason'),
    ]
    assert all(type(pair) is tuple for pair in cited.citation)


def test_one_key_cited_for_two_reasons_keeps_both_tuples_in_order():
    @add_citation('Hogben2011', 'The first reason')
    @add_citation('Hogben2011', 'The second reason')
    def cited():
        return None

    assert cited.citation == [('Hogben2011', 'The first reason'), ('Hogben2011', 'The second reason')]


def test_the_decorator_hands_back_the_very_object_it_was_given():
    def cited(first: int, second: int = 2) -> int:
        """Add two numbers."""

        return first + second

    before = (
        cited.__name__,
        cited.__qualname__,
        cited.__module__,
        cited.__doc__,
        cited.__code__,
        dict(cited.__annotations__),
        inspect.signature(cited),
    )
    returned = add_citation(*_UPPER)(cited)
    after = (
        returned.__name__,
        returned.__qualname__,
        returned.__module__,
        returned.__doc__,
        returned.__code__,
        dict(returned.__annotations__),
        inspect.signature(returned),
    )
    assert returned is cited
    assert after == before
    assert inspect.isfunction(returned)
    assert returned(1) == 3
    assert returned(1, second=5) == 6


def test_the_citation_attribute_is_the_only_thing_the_decorator_adds():
    def cited():
        return None

    cited.unit = 'hertz'
    add_citation(*_UPPER)(cited)
    assert vars(cited) == {'unit': 'hertz', 'citation': [_UPPER]}


@pytest.mark.parametrize('protocol', range(pickle.HIGHEST_PROTOCOL + 1))
def test_a_decorated_function_pickles_by_reference_as_it_did_before(protocol):
    """The bytes name the function and nothing else, so they match the undecorated function's but for the name."""

    payload = pickle.dumps(_cited_at_module_level, protocol)
    restored = pickle.loads(payload)
    assert restored is _cited_at_module_level
    assert restored.citation == [_UPPER, _LOWER]
    assert pickle.loads(pickle.dumps(_plain_at_module_level, protocol)) is _plain_at_module_level
    assert payload.replace(b'_cited_at_module_level', b'_plain_at_module_level') == pickle.dumps(
        _plain_at_module_level, protocol
    )


def test_a_class_is_decorated_as_a_function_is():
    class Model:
        def __init__(self, value):
            self.value = value

    returned = add_citation(*_UPPER)(add_citation(*_LOWER)(Model))
    assert returned is Model
    assert inspect.isclass(Model)
    assert Model.__name__ == 'Model'
    assert Model.citation == [_UPPER, _LOWER]
    assert Model(3).value == 3


def test_a_class_written_under_stacked_decorators_reads_from_top_to_bottom():
    @add_citation('First2001', 'The first reason')
    @add_citation('Second2002', 'The second reason')
    @add_citation('Third2003', 'The third reason')
    class Model:
        pass

    assert Model.citation == [
        ('First2001', 'The first reason'),
        ('Second2002', 'The second reason'),
        ('Third2003', 'The third reason'),
    ]


def test_a_subclass_decorated_on_its_own_does_not_start_from_the_list_of_its_base_class():
    @add_citation('Base2001', 'What the base class is cited for')
    @add_citation('Base2002', 'What else the base class is cited for')
    class Base:
        pass

    @add_citation('Sub2003', 'What the subclass is cited for')
    class Sub(Base):
        pass

    assert Sub.citation == [('Sub2003', 'What the subclass is cited for')]
    assert vars(Sub)['citation'] == [('Sub2003', 'What the subclass is cited for')]


def test_decorating_a_subclass_leaves_the_list_of_its_base_class_as_it_was():
    @add_citation('Base2001', 'What the base class is cited for')
    class Base:
        pass

    list_of_the_base = Base.citation

    @add_citation('Sub2002', 'What the subclass is cited for')
    @add_citation('Sub2003', 'What else the subclass is cited for')
    class Sub(Base):
        pass

    assert Base.citation is list_of_the_base
    assert Base.citation == [('Base2001', 'What the base class is cited for')]
    assert Sub.citation == [
        ('Sub2002', 'What the subclass is cited for'),
        ('Sub2003', 'What else the subclass is cited for'),
    ]


def test_one_decorator_used_on_two_functions_gives_each_a_list_of_its_own():
    def first():
        return None

    def second():
        return None

    shared = add_citation('Shared2001', 'What both are cited for')
    shared(first)
    shared(second)
    add_citation('Extra2002', 'What only the first is cited for')(first)
    assert first.citation == [
        ('Extra2002', 'What only the first is cited for'),
        ('Shared2001', 'What both are cited for'),
    ]
    assert second.citation == [('Shared2001', 'What both are cited for')]


def test_every_key_of_the_references_that_ship_is_accepted():
    """A key is the key of an entry in that file, so the decorator must take every one the file defines."""

    keys = _keys_of_the_references_that_ship()
    assert len(keys) >= 2
    assert len(set(keys)) == len(keys)
    for key in keys:

        @add_citation(key, 'What the reference is cited for')
        def cited():
            return None

        assert cited.citation == [(key, 'What the reference is cited for')]


def test_a_key_that_no_file_of_references_defines_is_accepted_and_no_file_is_read(monkeypatch):
    """The key is looked up when the references are printed, so that importing a decorated module reads nothing."""

    assert 'NoSuchReferenceAnywhere1999' not in _keys_of_the_references_that_ship()

    def refuse_to_open(*arguments, **options):
        raise AssertionError('add_citation opened a file')

    with monkeypatch.context() as patch:
        patch.setattr(builtins, 'open', refuse_to_open)
        patch.setattr(io, 'open', refuse_to_open)
        patch.setattr(os, 'open', refuse_to_open)

        @add_citation('NoSuchReferenceAnywhere1999', 'A reference that nobody has written down')
        def cited():
            return None

    assert cited.citation == [('NoSuchReferenceAnywhere1999', 'A reference that nobody has written down')]


@pytest.mark.parametrize(
    'key',
    [5, None, b'Hogben2011', ('Hogben2011',), '', 'Hogben 2011', ' Hogben2011', 'Hogben2011 ', 'Hogben\n2011'],
    ids=[
        'a number',
        'nothing',
        'bytes',
        'a tuple',
        'empty',
        'a space inside',
        'a space in front',
        'a space behind',
        'a line break',
    ],
)
def test_the_grumble_refuses_a_key_that_is_not_one_word_of_text(key):
    with pytest.raises(ValueError, match='key'):
        add_citation(key, 'The original Spinach citation')


@pytest.mark.parametrize(
    'descriptor',
    [5, None, b'A reason', ['A reason'], '', '   ', 'Two\nlines', 'Two\rlines', 'Two\r\nlines', 'A line that ends\n'],
    ids=[
        'a number',
        'nothing',
        'bytes',
        'a list',
        'empty',
        'blank',
        'a line feed',
        'a carriage return',
        'both line breaks',
        'a line break at the end',
    ],
)
def test_the_grumble_refuses_a_descriptor_that_is_not_one_line_of_text(descriptor):
    with pytest.raises(ValueError, match='descriptor'):
        add_citation('Hogben2011', descriptor)


def test_a_refusal_comes_before_anything_is_decorated():
    def untouched():
        return None

    with pytest.raises(ValueError):
        add_citation('Hogben2011', 'Two\nlines')(untouched)
    assert not hasattr(untouched, 'citation')


@pytest.mark.parametrize(
    'target',
    [len, 5, 'text', object(), [].append, _Slotted(), int, _Frozen()],
    ids=[
        'a builtin function',
        'a number',
        'text',
        'a bare object',
        'a bound method',
        'an object with empty slots',
        'a builtin type',
        'a frozen dataclass',
    ],
)
def test_an_object_that_cannot_take_an_attribute_is_refused_with_a_type_error(target):
    with pytest.raises(TypeError):
        add_citation(*_UPPER)(target)
    assert not hasattr(target, 'citation')


def test_a_class_whose_own_citation_attribute_is_not_a_list_is_refused_and_left_as_it_was():
    """The class uses the name for something of its own, which is neither read as references nor replaced."""

    class Paper:
        citation = 'some text'

    with pytest.raises(TypeError, match='not a list'):
        add_citation(*_UPPER)(Paper)
    assert Paper.citation == 'some text'
