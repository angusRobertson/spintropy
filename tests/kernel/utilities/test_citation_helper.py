"""Tests for src/spintropy/kernel/utilities/citation_helper.py.

Every script here is written into pytest's temporary folder when its test runs, and none is ever
run: each carries a line that would end the interpreter if it were. What a function of the package
cites is read from the function itself, so no test depends on which references the package gives to
which function; where a test needs a function that certainly cites something, a fixture decorates
one for the length of that test. There is no citation_helper.m in Spinach to mirror.

Coverage: FULL for the branches this module implements.
"""

from __future__ import annotations

import codecs
import os
import sys
import types
import warnings
from pathlib import Path

import pytest

import spintropy
from spintropy import Citations, add_citation, citation_helper, create, krylov, liquid, relaxation

#: Ends the interpreter if a script is ever run instead of read.
_NEVER_RUN = "raise SystemExit('this script must not run')"

#: A body that uses three functions of the package: two at its top level and one inside a function.
_USED_BY_THE_SHARED_BODY = ('create', 'krylov', 'liquid')
_SHARED_BODY = """\
spin_system = create(['1H'], [1.0])


def run(spin_system):
    return krylov(spin_system, liquid)
"""

#: A local variable called krylov, which is not the function of that name.
_LOCAL_VARIABLES = {
    'assigned in a function': """\
def run():
    krylov = 3
    return krylov + 1
""",
    'a parameter of a function': """\
def run(krylov):
    return krylov + 1
""",
    'a loop variable in a function': """\
def run(values):
    total = 0
    for krylov in values:
        total += krylov
    return total
""",
    'a name in the body of a class': """\
class Settings:
    krylov = 3
    doubled = krylov * 2
""",
}

#: The same local variable, read from a scope inside the function that owns it.
_LOCAL_VARIABLES_READ_FROM_INSIDE = {
    'by a nested function': """\
def run():
    krylov = 3

    def inner():
        return krylov + 1

    return inner()
""",
    'by a lambda': """\
def run():
    krylov = 3
    return (lambda: krylov + 1)()
""",
    'by a comprehension': """\
def run():
    krylov = 3
    return [krylov + number for number in range(3)]
""",
}

#: Ways for a script to use one function of the package: the import lines, then the body. The module that
#: defines the function, the package that holds that module and the module's own name are read from the function.
_WAYS_TO_USE = {
    'by its name': ('from spintropy import {name}', 'answer = {name}(3)'),
    'without calling it': ('from spintropy import {name}', 'solver = {name}'),
    'under another name': ('from spintropy import {name} as other', 'answer = other(3)'),
    'through the package': ('import spintropy', 'answer = spintropy.{name}(3)'),
    'through the package under another name': ('import spintropy as sp', 'answer = sp.{name}(3)'),
    'from the module that defines it': ('from {module} import {name}', 'answer = {name}(3)'),
    'through the module that defines it': ('import {module}', 'answer = {module}.{name}(3)'),
    'through that module under another name': ('import {module} as defining', 'answer = defining.{name}(3)'),
    'through that module, imported from its package': ('from {parent} import {leaf}', 'answer = {leaf}.{name}(3)'),
    'imported inside a function': ('', 'def run():\n    from spintropy import {name}\n\n    return {name}(3)'),
    'inside a function': ('from spintropy import {name}', 'def run():\n    return {name}(3)'),
    'inside a method': (
        'from spintropy import {name}',
        'class Model:\n    def run(self):\n        return {name}(3)',
    ),
    'inside a generator expression': (
        'from spintropy import {name}',
        'answers = list({name}(number) for number in (1, 2))',
    ),
    'inside a comprehension in a function': (
        'from spintropy import {name}',
        'def run():\n    return [{name}(number) for number in (1, 2)]',
    ),
    'inside a comprehension': ('from spintropy import {name}', 'answers = [{name}(number) for number in (1, 2)]'),
}

#: Ways for a script to put a literal add_citation on its own function: the import line, then the decorator.
_WAYS_TO_DECORATE = {
    'by its name': ('from spintropy import add_citation', "@add_citation('Stated2001', 'What this script adds')"),
    'through the package': ('import spintropy', "@spintropy.add_citation('Stated2001', 'What this script adds')"),
    'through the package under another name': (
        'import spintropy as sp',
        "@sp.add_citation('Stated2001', 'What this script adds')",
    ),
    'under another name': (
        'from spintropy import add_citation as reference',
        "@reference('Stated2001', 'What this script adds')",
    ),
    'with its arguments named': (
        'from spintropy import add_citation',
        "@add_citation(key='Stated2001', descriptor='What this script adds')",
    ),
}

#: Ways for a script to bind a name at its own top level.
_OWN_BINDINGS = {
    'a function': 'def krylov(value):\n    return value',
    'a class': 'class krylov:\n    pass',
    'an assignment': 'krylov = abs',
    'an import from elsewhere': 'import math as krylov',
    'a loop variable': 'for krylov in (abs, abs):\n    pass',
}


@pytest.fixture(autouse=True)
def an_empty_record():
    """Citations() is one record for the whole process, so each test starts and ends with it empty."""

    Citations().clear()
    yield
    Citations().clear()


@pytest.fixture
def given_references(monkeypatch):
    """krylov and create each cite, for one test, a reference that the other does not.

    Which references the package gives these two is not for the tests to know. The decorator itself
    adds one to each, so that a script naming either is certain to cite something, and what a scan
    must find is still read from the function. The attribute is put back when the test ends.
    """

    for function, key in ((krylov, 'OnlyKrylov2001'), (create, 'OnlyCreate2002')):
        monkeypatch.setattr(function, 'citation', list(getattr(function, 'citation', [])), raising=False)
        add_citation(key, f'Given to {function.__name__} for one test')(function)


def _implied_keys() -> list[str]:
    return [key for key, _ in Citations.implied]


def _own_records(*cited_objects, level: int = 1) -> list[tuple[str, str, str, int]]:
    """What a scan must file for these objects at one level, read from the objects themselves."""

    return [
        (key, descriptor, cited.__name__, level)
        for cited in cited_objects
        for key, descriptor in getattr(cited, 'citation', [])
    ]


def _own_keys(*cited_objects) -> set[str]:
    return {key for cited in cited_objects for key, _ in getattr(cited, 'citation', [])}


def _script(imports: str, body: str) -> str:
    """The text of a script: its import lines, the line that keeps it from running, and its body."""

    return '\n\n'.join(part for part in (imports, _NEVER_RUN, body) if part) + '\n'


def _write(folder: Path, name: str, text: str) -> Path:
    """Write one script into pytest's temporary folder, to be read and never run."""

    path = folder / name
    path.write_text(text, encoding='utf-8')
    return path


def _scan_without_a_warning(source, level=None) -> str:
    """Scan a source that gives citation_helper nothing to warn about, and fail if it warns."""

    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        return citation_helper(source, level)


def _user_warnings(caught) -> list[str]:
    return [str(warning.message) for warning in caught if issubclass(warning.category, UserWarning)]


def _package_modules() -> set[str]:
    return {name for name in list(sys.modules) if name.split('.')[0] == 'spintropy'}


@pytest.mark.usefixtures('given_references')
@pytest.mark.parametrize('used, unused', [(create, krylov), (krylov, create)], ids=['create', 'krylov'])
def test_of_two_imported_names_only_the_one_the_script_uses_counts(tmp_path, used, unused):
    text = _script('from spintropy import krylov, create', f'answer = {used.__name__}(3)')
    script = _write(tmp_path, 'one_of_two.py', text)
    only_the_unused_one_cites = _own_keys(unused) - _own_keys(used) - set(_implied_keys())
    assert only_the_unused_one_cites

    name = _scan_without_a_warning(script, 1)
    assert sorted(Citations().records(name)) == sorted(_own_records(used))
    assert set(Citations().keys(name)) == set(_implied_keys()) | _own_keys(used)
    assert Citations().keys(name)[:2] == _implied_keys()
    assert not only_the_unused_one_cites & set(Citations().keys(name))

    assert citation_helper(script) == name
    named_by_the_script = [entry for entry in Citations().records(name) if entry[3] == 1]
    assert sorted(named_by_the_script) == sorted(_own_records(used))


@pytest.mark.usefixtures('given_references')
def test_a_name_that_is_imported_and_never_used_does_not_count(tmp_path):
    script = _write(tmp_path, 'unused.py', _script('from spintropy import krylov, create', 'total = 1 + 2'))
    name = _scan_without_a_warning(script)
    assert Citations().records(name) == []
    assert Citations().keys(name) == _implied_keys()
    assert name not in Citations().sources()


@pytest.mark.usefixtures('given_references')
def test_the_script_is_read_and_never_run(tmp_path):
    """Running it would leave a file behind and then end the interpreter; the use to find comes after both."""

    mark = tmp_path / 'the_script_ran.txt'
    body = f"open({str(mark)!r}, 'w').close()\n\n{_NEVER_RUN}\n\nspin_system = create(['1H'], [1.0])"
    script = _write(tmp_path, 'leaves_a_mark.py', f'from spintropy import create\n\n{body}\n')
    name = _scan_without_a_warning(script, 1)
    assert not mark.exists()
    assert _own_records(create)
    assert sorted(Citations().records(name)) == sorted(_own_records(create))


@pytest.mark.usefixtures('given_references')
def test_a_star_import_finds_what_the_explicit_import_of_the_used_names_finds(tmp_path):
    assert set(_USED_BY_THE_SHARED_BODY) <= set(spintropy.__all__)
    explicit_import = f'from spintropy import {", ".join(_USED_BY_THE_SHARED_BODY)}'
    explicit = _write(tmp_path, 'explicit.py', _script(explicit_import, _SHARED_BODY))
    star = _write(tmp_path, 'star.py', _script('from spintropy import *', _SHARED_BODY))

    for level in (1, 2, None):
        explicit_name = citation_helper(explicit, level)
        star_name = citation_helper(star, level)
        assert sorted(Citations().records(star_name)) == sorted(Citations().records(explicit_name))
        assert set(Citations().keys(star_name, level)) == set(Citations().keys(explicit_name, level))

    named_by_the_script = [entry for entry in Citations().records(star_name) if entry[3] == 1]
    assert sorted(named_by_the_script) == sorted(_own_records(create, krylov, liquid))
    assert _own_records(create, krylov)


def test_a_star_import_that_the_script_makes_no_use_of_costs_nothing(tmp_path):
    """Of the names it brings in, none is looked at, so no module of the package is imported for it."""

    script = _write(tmp_path, 'star_unused.py', _script('from spintropy import *', 'total = 1 + 2'))
    before = _package_modules()
    name = _scan_without_a_warning(script)
    assert _package_modules() == before
    assert Citations().records(name) == []
    assert Citations().keys(name) == _implied_keys()


@pytest.mark.usefixtures('given_references')
@pytest.mark.parametrize('binding', list(_OWN_BINDINGS))
def test_under_a_star_import_a_name_that_the_script_binds_itself_is_its_own(tmp_path, binding):
    assert 'krylov' in spintropy.__all__
    body = f'{_OWN_BINDINGS[binding]}\n\n\nanswer = krylov(3)'
    script = _write(tmp_path, 'binds_its_own.py', _script('from spintropy import *', body))
    name = _scan_without_a_warning(script, 1)
    assert Citations().records(name) == []


@pytest.mark.usefixtures('given_references')
@pytest.mark.parametrize('import_line', ['from spintropy import krylov', 'from spintropy import *'])
@pytest.mark.parametrize('variable', list(_LOCAL_VARIABLES))
def test_a_local_variable_with_the_name_of_a_function_is_not_a_use_of_it(tmp_path, import_line, variable):
    shadowed = _write(tmp_path, 'shadowed.py', _script(import_line, _LOCAL_VARIABLES[variable]))
    name = _scan_without_a_warning(shadowed, 1)
    assert Citations().records(name) == []

    body = f'{_LOCAL_VARIABLES[variable]}\n\nanswer = krylov(3)'
    used_as_well = _write(tmp_path, 'used_as_well.py', _script(import_line, body))
    name = _scan_without_a_warning(used_as_well, 1)
    assert _own_records(krylov)
    assert sorted(Citations().records(name)) == sorted(_own_records(krylov))


@pytest.mark.usefixtures('given_references')
@pytest.mark.parametrize('import_line', ['from spintropy import krylov', 'from spintropy import *'])
@pytest.mark.parametrize('variable', list(_LOCAL_VARIABLES_READ_FROM_INSIDE))
def test_a_local_variable_read_from_a_scope_inside_its_function_is_not_a_use(tmp_path, import_line, variable):
    """The variable belongs to the function that assigns it, wherever inside that function it is read."""

    script = _write(tmp_path, 'read_from_inside.py', _script(import_line, _LOCAL_VARIABLES_READ_FROM_INSIDE[variable]))
    name = _scan_without_a_warning(script, 1)
    assert _own_records(krylov)
    assert Citations().records(name) == []


@pytest.mark.usefixtures('given_references')
@pytest.mark.parametrize('way', list(_WAYS_TO_USE))
def test_a_function_counts_however_the_script_reaches_it(tmp_path, way):
    parent, _, leaf = krylov.__module__.rpartition('.')
    names = {'name': krylov.__name__, 'module': krylov.__module__, 'parent': parent, 'leaf': leaf}
    imports, body = (part.format(**names) for part in _WAYS_TO_USE[way])
    script = _write(tmp_path, 'reaches_it.py', _script(imports, body))
    name = _scan_without_a_warning(script, 1)
    assert _own_records(krylov)
    assert sorted(Citations().records(name)) == sorted(_own_records(krylov))
    assert set(Citations().keys(name)) == set(_implied_keys()) | _own_keys(krylov)


@pytest.mark.parametrize('level', [1, None], ids=['to level one', 'to the end'])
def test_a_literal_decorator_in_the_script_is_filed_at_level_one_under_its_function(tmp_path, level):
    """Read from the text, it gives what the decorators would give the function if the script ran."""

    body = """\
@add_citation('Upper2001', 'The upper decorator')
@add_citation('Lower2002', 'The lower decorator')
def my_step(value):
    return value


@add_citation('Class2003', 'What the class is cited for')
class MyModel:
    pass
"""
    script = _write(tmp_path, 'states_its_own.py', _script('from spintropy import add_citation', body))
    name = citation_helper(script, level)
    records = Citations().records(name)

    @add_citation('Upper2001', 'The upper decorator')
    @add_citation('Lower2002', 'The lower decorator')
    def my_step(value):
        return value

    assert [entry for entry in records if entry[2] == 'my_step'] == _own_records(my_step)
    assert [entry for entry in records if entry[2] == 'my_step'] == [
        ('Upper2001', 'The upper decorator', 'my_step', 1),
        ('Lower2002', 'The lower decorator', 'my_step', 1),
    ]
    assert [entry for entry in records if entry[2] == 'MyModel'] == [
        ('Class2003', 'What the class is cited for', 'MyModel', 1)
    ]
    assert {'Upper2001', 'Lower2002', 'Class2003'} <= set(Citations().keys(name, 1))

    the_rest = [entry for entry in records if entry[2] not in ('my_step', 'MyModel') and entry[3] == 1]
    assert sorted(the_rest) == sorted(_own_records(add_citation))


@pytest.mark.parametrize('way', list(_WAYS_TO_DECORATE))
def test_a_literal_decorator_is_read_however_the_script_writes_it(tmp_path, way):
    imports, decorator = _WAYS_TO_DECORATE[way]
    body = f'{decorator}\ndef my_step(value):\n    return value'
    script = _write(tmp_path, 'writes_it.py', _script(imports, body))
    name = citation_helper(script, 1)
    assert ('Stated2001', 'What this script adds', 'my_step', 1) in Citations().records(name)


def test_a_decorator_that_is_not_written_with_literals_gives_one_warning(tmp_path):
    body = """\
KEY = 'Computed2001'


@add_citation(KEY, 'Cannot be read from the text')
def my_step(value):
    return value


@add_citation('Literal2002', 'Can be read from the text')
def my_other_step(value):
    return value
"""
    script = _write(tmp_path, 'computes_its_key.py', _script('from spintropy import add_citation', body))
    with pytest.warns(UserWarning) as caught:
        name = citation_helper(script, 1)

    assert len(_user_warnings(caught)) == 1
    assert 'my_step' in _user_warnings(caught)[0]
    assert 'Computed2001' not in Citations().keys(name)
    assert ('Literal2002', 'Can be read from the text', 'my_other_step', 1) in Citations().records(name)
    assert not [entry for entry in Citations().records(name) if entry[2] == 'my_step']


@pytest.mark.usefixtures('given_references')
def test_everything_that_could_not_be_looked_at_is_reported_in_one_warning(tmp_path):
    assert not hasattr(spintropy, 'no_such_name_at_all')
    body = """\
REASON = 'Cannot be read from the text'


@add_citation('First2001', REASON)
def my_first_step(value):
    return no_such_name_at_all(value)


@add_citation('Second2002', REASON)
def my_second_step(value):
    return create(value)
"""
    imports = 'from spintropy import add_citation, create, no_such_name_at_all'
    script = _write(tmp_path, 'three_troubles.py', _script(imports, body))
    with pytest.warns(UserWarning) as caught:
        name = citation_helper(script, 1)

    assert len(_user_warnings(caught)) == 1
    for trouble in ('my_first_step', 'my_second_step', 'no_such_name_at_all'):
        assert trouble in _user_warnings(caught)[0]
    assert sorted(Citations().records(name)) == sorted(_own_records(add_citation, create))


@pytest.mark.usefixtures('given_references')
def test_a_name_that_cannot_be_imported_is_reported_in_a_warning_and_left_out(tmp_path):
    assert not hasattr(spintropy, 'no_such_name_at_all')
    imports = 'from spintropy import create, no_such_name_at_all'
    script = _write(tmp_path, 'names_too_much.py', _script(imports, 'answer = no_such_name_at_all(create(3))'))
    with pytest.warns(UserWarning, match='no_such_name_at_all') as caught:
        name = citation_helper(script, 1)

    assert len(_user_warnings(caught)) == 1
    assert _own_records(create)
    assert sorted(Citations().records(name)) == sorted(_own_records(create))


def test_each_level_adds_to_the_one_before(tmp_path):
    """liquid and relaxation stand on many building blocks, so their tree is deep whatever they cite themselves."""

    body = 'answer = liquid(spin_system, pulse_sequence, parameters)\nrates = relaxation(spin_system)'
    script = _write(tmp_path, 'deep_tree.py', _script('from spintropy import liquid, relaxation', body))
    name = citation_helper(script, None)
    record = Citations()

    level_one, level_two, every_level = (set(record.keys(name, level)) for level in (1, 2, None))
    assert level_one <= level_two <= every_level
    assert level_one < every_level
    assert level_one == set(_implied_keys()) | _own_keys(liquid, relaxation)
    for level in (1, 2, None):
        assert record.keys(name, level)[:2] == _implied_keys()

    named_by_the_script = [entry for entry in record.records(name) if entry[3] == 1]
    assert sorted(named_by_the_script) == sorted(_own_records(liquid, relaxation))


def test_a_scan_to_a_level_files_what_a_scan_to_the_end_files_down_to_that_level(tmp_path):
    body = 'answer = liquid(spin_system, pulse_sequence, parameters)\nrates = relaxation(spin_system)'
    script = _write(tmp_path, 'deep_tree.py', _script('from spintropy import liquid, relaxation', body))
    name = citation_helper(script, None)
    to_the_end = Citations().records(name)
    deepest = max(entry[3] for entry in to_the_end)
    assert deepest > 1

    for level in range(1, deepest + 2):
        assert citation_helper(script, level) == name
        down_to_the_level = [entry for entry in to_the_end if entry[3] <= level]
        assert sorted(Citations().records(name)) == sorted(down_to_the_level)
        assert Citations().keys(name) == Citations().keys(name, level)

    assert sorted(Citations().records(name)) == sorted(to_the_end)


def test_with_no_level_given_the_scan_stops_at_level_two_and_none_runs_to_the_end(tmp_path):
    """The tree of liquid and relaxation is deeper than two levels, so the default and the end differ."""

    body = 'answer = liquid(spin_system, pulse_sequence, parameters)\nrates = relaxation(spin_system)'
    script = _write(tmp_path, 'deep_tree.py', _script('from spintropy import liquid, relaxation', body))
    name = citation_helper(script)
    by_default = sorted(Citations().records(name))
    assert max(entry[3] for entry in by_default) == 2

    assert citation_helper(script, 2) == name
    assert sorted(Citations().records(name)) == by_default
    assert citation_helper(script, level=2) == name
    assert sorted(Citations().records(name)) == by_default

    assert citation_helper(script, None) == name
    to_the_end = sorted(Citations().records(name))
    assert max(entry[3] for entry in to_the_end) > 2
    assert by_default == [entry for entry in to_the_end if entry[3] <= 2]

    assert max(entry[3] for entry in Citations().records(citation_helper(liquid))) == 2


def test_a_script_that_names_one_function_cites_what_that_function_cites(tmp_path):
    script = _write(tmp_path, 'names_one.py', _script('from spintropy import liquid', 'answer = liquid(3)'))
    from_the_script = sorted(Citations().records(citation_helper(script, None)))
    from_the_function = sorted(Citations().records(citation_helper(liquid, None)))
    assert from_the_script == from_the_function
    assert len({entry[3] for entry in from_the_function}) > 1


@pytest.mark.usefixtures('given_references')
@pytest.mark.parametrize('level', [1, None], ids=['to level one', 'to the end'])
def test_a_function_of_the_package_as_the_source_files_its_own_references_at_level_one(level):
    name = citation_helper(krylov, level)
    assert name == f'{krylov.__module__}.{krylov.__qualname__}'
    assert _own_records(krylov)
    assert [entry for entry in Citations().records(name) if entry[3] == 1] == _own_records(krylov)
    assert all(entry[3] >= 1 for entry in Citations().records(name))
    if level == 1:
        assert Citations().records(name) == _own_records(krylov)
        assert Citations().keys(name) == [*_implied_keys(), *(key for key, _ in krylov.citation)]


@pytest.mark.parametrize('level', [1, None], ids=['to level one', 'to the end'])
def test_a_function_or_a_class_written_here_as_the_source_files_its_own_references(level):
    @add_citation('Upper2001', 'The upper decorator')
    @add_citation('Lower2002', 'The lower decorator')
    def my_step(value):
        return value

    @add_citation('Class2003', 'What the class is cited for')
    class MyModel:
        pass

    name = citation_helper(my_step, level)
    assert name == f'{my_step.__module__}.{my_step.__qualname__}'
    assert [entry for entry in Citations().records(name) if entry[3] == 1] == [
        ('Upper2001', 'The upper decorator', 'my_step', 1),
        ('Lower2002', 'The lower decorator', 'my_step', 1),
    ]

    name = citation_helper(MyModel, level)
    assert name == f'{MyModel.__module__}.{MyModel.__qualname__}'
    assert [entry for entry in Citations().records(name) if entry[3] == 1] == [
        ('Class2003', 'What the class is cited for', 'MyModel', 1)
    ]


def test_a_class_of_the_package_as_the_source_is_named_by_its_module_and_its_own_name():
    name = citation_helper(Citations, 1)
    assert name == f'{Citations.__module__}.{Citations.__qualname__}'
    assert Citations().records(name) == _own_records(Citations)


def test_a_subclass_as_the_source_files_the_references_of_its_own_decorator_only():
    @add_citation('Base2001', 'What the base class is cited for')
    class Base:
        pass

    @add_citation('Sub2002', 'What the subclass is cited for')
    class Decorated(Base):
        pass

    name = citation_helper(Decorated, 1)
    assert Citations().records(name) == [('Sub2002', 'What the subclass is cited for', 'Decorated', 1)]


def test_a_subclass_with_no_decorator_of_its_own_has_no_references_of_its_own():
    """A class does not inherit the list of its base class, so only a decorator on the class itself counts."""

    @add_citation('Base2001', 'What the base class is cited for')
    class Base:
        pass

    class Undecorated(Base):
        pass

    name = citation_helper(Undecorated, 1)
    assert Citations().records(name) == []
    assert Citations().keys(name) == _implied_keys()


@pytest.mark.usefixtures('given_references')
def test_a_second_scan_of_a_file_replaces_the_first(tmp_path):
    first_body = "@add_citation('First2001', 'Stated before the edit')\ndef my_step(value):\n    return create(value)"
    second_body = "@add_citation('Second2002', 'Stated after the edit')\ndef my_step(value):\n    return krylov(value)"
    script = _write(tmp_path, 'edited.py', _script('from spintropy import add_citation, create', first_body))
    name = citation_helper(script, 1)
    assert sorted(Citations().records(name)) == sorted(
        [('First2001', 'Stated before the edit', 'my_step', 1), *_own_records(add_citation, create)]
    )

    _write(tmp_path, 'edited.py', _script('from spintropy import add_citation, krylov', second_body))
    assert citation_helper(script, 1) == name
    assert sorted(Citations().records(name)) == sorted(
        [('Second2002', 'Stated after the edit', 'my_step', 1), *_own_records(add_citation, krylov)]
    )
    assert 'First2001' not in Citations().keys(name)
    assert not (_own_keys(create) - _own_keys(krylov, add_citation)) & set(Citations().keys(name))
    assert Citations().sources().count(name) == 1


@pytest.mark.usefixtures('given_references')
def test_a_second_scan_of_an_unchanged_file_changes_nothing(tmp_path):
    script = _write(
        tmp_path, 'unchanged.py', _script('from spintropy import krylov, create', 'answer = krylov(create(3))')
    )
    name = citation_helper(script, 1)
    first = Citations().records(name)
    assert citation_helper(script, 1) == name
    assert Citations().records(name) == first
    assert sorted(first) == sorted(_own_records(krylov, create))


@pytest.mark.usefixtures('given_references')
def test_the_scan_of_one_file_leaves_the_records_of_another_alone(tmp_path):
    first = _write(tmp_path, 'first.py', _script('from spintropy import create', 'answer = create(3)'))
    second = _write(tmp_path, 'second.py', _script('from spintropy import krylov', 'answer = krylov(3)'))
    first_name = citation_helper(first, 1)
    second_name = citation_helper(second, 1)
    assert first_name != second_name
    assert sorted(Citations().records(first_name)) == sorted(_own_records(create))
    assert sorted(Citations().records(second_name)) == sorted(_own_records(krylov))
    assert sorted(Citations().sources()) == sorted([first_name, second_name])


@pytest.mark.usefixtures('given_references')
def test_a_module_from_outside_the_package_is_not_read(tmp_path):
    _write(tmp_path, 'helper_module.py', _script('from spintropy import krylov', 'answer = krylov(3)'))
    script = _write(tmp_path, 'uses_a_helper.py', _script('import helper_module', 'answer = helper_module.answer'))
    name = _scan_without_a_warning(script)
    assert Citations().records(name) == []
    assert 'helper_module' not in sys.modules


@pytest.mark.usefixtures('given_references')
def test_the_name_of_a_file_is_its_absolute_path(tmp_path, monkeypatch):
    script = _write(tmp_path, 'named.py', _script('from spintropy import create', 'answer = create(3)'))
    from_text = citation_helper(str(script), 1)
    from_a_path_object = citation_helper(script, 1)
    monkeypatch.chdir(tmp_path)
    from_a_relative_path = citation_helper('named.py', 1)

    assert type(from_text) is str
    assert from_text == os.path.abspath(str(script))
    assert from_a_path_object == from_text
    assert os.path.isabs(from_a_relative_path)
    assert os.path.samefile(from_a_relative_path, script)
    assert from_text in Citations().sources()


def test_a_script_that_is_not_python_is_refused(tmp_path):
    script = _write(tmp_path, 'broken.py', 'from spintropy import create\n\nspin_system = create(\n')
    with pytest.raises(ValueError):
        citation_helper(script)
    with pytest.raises(ValueError):
        citation_helper(script, 1)


def test_a_file_that_does_not_exist_is_refused(tmp_path):
    with pytest.raises(ValueError):
        citation_helper(tmp_path / 'no_such_script.py')
    with pytest.raises(ValueError):
        citation_helper(str(tmp_path / 'no_such_script.py'))
    with pytest.raises(ValueError):
        citation_helper('')
    assert Citations().sources() == []


def test_a_folder_is_refused(tmp_path):
    with pytest.raises(ValueError):
        citation_helper(tmp_path)
    assert Citations().sources() == []


@pytest.mark.parametrize(
    'source',
    [5, None, ['a_script.py'], {'source': 'a_script.py'}, object(), os],
    ids=['a number', 'nothing', 'a list', 'a dictionary', 'a bare object', 'a module'],
)
def test_a_source_that_is_not_a_path_a_function_or_a_class_is_refused(source):
    with pytest.raises(ValueError):
        citation_helper(source)
    assert Citations().sources() == []


@pytest.mark.usefixtures('given_references')
@pytest.mark.parametrize('level', [0, True, 1.5, -1, '2'], ids=['zero', 'True', 'one and a half', 'negative', 'text'])
def test_a_level_that_is_not_a_positive_integer_is_refused(tmp_path, level):
    script = _write(tmp_path, 'well_formed.py', _script('from spintropy import create', 'answer = create(3)'))
    with pytest.raises(ValueError):
        citation_helper(script, level)
    with pytest.raises(ValueError):
        citation_helper(krylov, level)
    assert Citations().sources() == []


#: Ways to save a script that are not plain UTF-8: the bytes in front of it, its first line, and its encoding.
_WAYS_TO_SAVE = {
    'with a byte-order mark': (codecs.BOM_UTF8, '', 'utf-8'),
    'in Latin-1 with a coding line': (b'', '# -*- coding: latin-1 -*-', 'latin-1'),
}

#: A name that a walrus binds inside a comprehension, which belongs to the scope around the comprehension.
_WALRUS_IN_A_COMPREHENSION = {
    'at the top of the file': """\
doubled = [(krylov := number * 2) for number in range(3)]
last = krylov + 1
""",
    'in a function': """\
def run(values):
    squares = [(krylov := number * number) for number in values]
    return krylov
""",
}

#: How many terms the one expression of a script has that is nested too deeply to be followed.
_TERMS_IN_THE_LONG_CHAIN = 1500


@pytest.fixture
def a_module_that_cannot_be_parsed(tmp_path, monkeypatch):
    """A module of the package, for one test, whose function cites a reference and whose file is not Python.

    The module is entered in sys.modules only, which is put back when the test ends, and its file is in
    the test's own folder, so nothing is written into the package.
    """

    name = f'{spintropy.__name__}.a_module_made_for_one_test'
    assert name not in sys.modules
    module_file = _write(tmp_path, 'a_module_made_for_one_test.py', 'def broken(:\n')

    def unreadable_step(value):
        return value

    unreadable_step.__module__ = name
    add_citation('OnlyUnreadable2003', 'Given to a function whose module cannot be read')(unreadable_step)

    module = types.ModuleType(name)
    module.__file__ = str(module_file)
    setattr(module, 'unreadable_step', unreadable_step)
    monkeypatch.setitem(sys.modules, name, module)

    return module


@pytest.mark.usefixtures('given_references')
@pytest.mark.parametrize('way', list(_WAYS_TO_SAVE))
def test_a_script_is_read_as_python_reads_it_however_it_is_saved(tmp_path, way):
    """Python compiles both files. Saved in Latin-1, the letter in the comment is a byte that is not UTF-8."""

    in_front, first_line, encoding = _WAYS_TO_SAVE[way]
    comment = '# K\N{LATIN SMALL LETTER O WITH DIAERESIS}ckenberger is named in this comment'
    imports = '\n'.join(line for line in (first_line, comment, 'from spintropy import krylov') if line)
    script = tmp_path / 'saved_otherwise.py'
    script.write_bytes(in_front + _script(imports, 'answer = krylov(3)').encode(encoding))
    compile(script.read_bytes(), str(script), 'exec')

    name = _scan_without_a_warning(script, 1)
    assert _own_records(krylov)
    assert sorted(Citations().records(name)) == sorted(_own_records(krylov))


@pytest.mark.usefixtures('given_references')
@pytest.mark.parametrize('place', list(_WALRUS_IN_A_COMPREHENSION))
def test_under_a_star_import_a_name_that_a_walrus_binds_in_a_comprehension_is_the_script_s_own(tmp_path, place):
    assert 'krylov' in spintropy.__all__
    script = _write(tmp_path, 'walrus.py', _script('from spintropy import *', _WALRUS_IN_A_COMPREHENSION[place]))
    name = _scan_without_a_warning(script, 1)
    assert _own_records(krylov)
    assert Citations().records(name) == []


@pytest.mark.usefixtures('given_references')
def test_under_a_star_import_a_name_that_a_function_makes_global_is_the_script_s_own(tmp_path):
    """The function declares the name global and assigns it, so the top of the file reads the script's variable."""

    assert 'krylov' in spintropy.__all__
    body = 'def setup():\n    global krylov\n    krylov = [1, 2, 3]\n\n\nsetup()\ntotal = len(krylov)'
    script = _write(tmp_path, 'makes_a_global.py', _script('from spintropy import *', body))
    name = _scan_without_a_warning(script, 1)
    assert _own_records(krylov)
    assert Citations().records(name) == []


@pytest.mark.usefixtures('given_references')
def test_an_import_from_elsewhere_in_one_function_is_not_a_use_of_the_unused_import_in_another(tmp_path):
    """The first function imports krylov from the package and never uses it; the second uses another krylov."""

    body = """\
def first():
    from spintropy import krylov


def second():
    from math import cos as krylov

    return krylov(1)
"""
    script = _write(tmp_path, 'two_imports_of_one_name.py', _script('', body))
    name = _scan_without_a_warning(script, 1)
    assert _own_records(krylov)
    assert Citations().records(name) == []


@pytest.mark.usefixtures('given_references')
def test_a_star_import_from_the_module_that_defines_a_function_finds_the_function(tmp_path):
    assert krylov.__module__ != spintropy.__name__
    script = _write(
        tmp_path, 'star_of_a_module.py', _script(f'from {krylov.__module__} import *', 'answer = krylov(3)')
    )
    name = _scan_without_a_warning(script, 1)
    assert _own_records(krylov)
    assert sorted(Citations().records(name)) == sorted(_own_records(krylov))


@pytest.mark.usefixtures('given_references')
def test_under_a_star_import_an_annotation_with_no_value_does_not_hide_the_function(tmp_path):
    """At the top of a file 'krylov: object' binds nothing, so the call below it is of the package's krylov."""

    assert 'krylov' in spintropy.__all__
    script = _write(tmp_path, 'annotates.py', _script('from spintropy import *', 'krylov: object\nanswer = krylov(3)'))
    name = _scan_without_a_warning(script, 1)
    assert _own_records(krylov)
    assert sorted(Citations().records(name)) == sorted(_own_records(krylov))


def test_a_literal_decorator_with_an_empty_key_gives_one_warning(tmp_path):
    body = "@add_citation('', 'words')\ndef my_step(value):\n    return value"
    script = _write(tmp_path, 'empty_key.py', _script('from spintropy import add_citation', body))
    with pytest.warns(UserWarning) as caught:
        name = citation_helper(script, 1)

    assert len(_user_warnings(caught)) == 1
    assert 'my_step' in _user_warnings(caught)[0]
    assert sorted(Citations().records(name)) == sorted(_own_records(add_citation))


def test_a_script_nested_too_deeply_to_be_followed_is_refused_by_the_name_of_its_file(tmp_path):
    """The one sum has more terms than Python allows calls within calls; the refusal names the file, as any other."""

    assert sys.getrecursionlimit() < _TERMS_IN_THE_LONG_CHAIN
    chain = ' + '.join(repr(str(number)) for number in range(_TERMS_IN_THE_LONG_CHAIN))
    script = _write(tmp_path, 'long_chain.py', _script('from spintropy import krylov', f'labels = {chain}'))
    with pytest.raises(ValueError) as refusal:
        citation_helper(script, 1)

    assert str(script) in str(refusal.value)
    assert Citations().sources() == []


@pytest.mark.usefixtures('given_references')
@pytest.mark.parametrize('level', [2, None], ids=['to level two', 'to the end'])
def test_a_module_of_the_package_that_cannot_be_parsed_is_reported_and_the_rest_is_kept(
    tmp_path, a_module_that_cannot_be_parsed, level
):
    """The script itself is well formed; what cannot be read is a module that one of its functions lives in."""

    module = a_module_that_cannot_be_parsed
    imports = f'from {module.__name__} import unreadable_step\nfrom spintropy import krylov'
    script = _write(tmp_path, 'reaches_it.py', _script(imports, 'answer = unreadable_step(krylov(3))'))
    with pytest.warns(UserWarning) as caught:
        name = citation_helper(script, level)

    assert len(_user_warnings(caught)) == 1
    assert module.__file__ in _user_warnings(caught)[0]
    named_by_the_script = [entry for entry in Citations().records(name) if entry[3] == 1]
    assert _own_records(krylov)
    assert sorted(named_by_the_script) == sorted(_own_records(krylov, module.unreadable_step))
