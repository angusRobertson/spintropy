"""Static guard on the basis-option spelling upstream ``basis.m`` enforces.

Upstream renamed three ``bas`` fields and made three state filters
per-substance, and ``basis.m`` ERRORS on the retired names:

    bas.level          -> bas.inter_level
    bas.space_level    -> bas.prox_level
    bas.longitudinals  -> bas.longitudinal     one cell array per chemical substance
    bas.projections       (same name)          one element per chemical substance
    bas.zero_quantum      (same name)          one cell array per chemical substance

No behavioural test would notice most of what can go wrong with that spelling,
because the mirror tests of the examples assert no basis dimension and the slow
examples run in no batch soon:

- a swapped rename (``level`` -> ``prox_level``), which reads naturally;
- a ``longitudinal`` value left unwrapped, which only a ``basis()`` call would
  refuse;
- a later port that brings back ``bas['space_level']``;
- ``relaxation_parafluorotoluene`` regaining the ``inter_cutoff`` override or the
  ``zero_quantum`` filter that upstream removed from it.

So this module reads source, never runs it. Over ``src/spintropy/{examples,etc,tests}``
and ``tests/``, every dict literal carrying a ``'formalism'`` key and every
``bas['<key>'] = <value>`` assignment is a basis SPEC SITE, and:

1. no site uses ``level``, ``space_level`` or ``longitudinals``;
2. a ``projections`` value is a list literal, a list comprehension or a call;
3. a ``longitudinal`` or ``zero_quantum`` value is a list literal whose elements
   are all list literals;
4. where the approximation is a string literal in the same spec, the level names
   agree with it both ways, as ``basis.m`` checks them:

   - (a) ``prox_level`` appears only with IK-1/IK-2 and ``inter_level`` only with
     IK-0/1/2/DNP/SBS, which is its "Disallow inapplicable approximations" block.
     For a dict literal the approximation is its own ``'approximation'`` entry. For
     a subscript assignment it is the last ``bas['approximation'] = '<literal>'`` or
     ``bas = {..., 'approximation': '<literal>'}`` on the straight-line path back
     from the assignment through its enclosing blocks, stopping at the function.
   - (b) the depths its "Check bas.inter_level" and "Check bas.prox_level" blocks
     demand are present: ``inter_level`` for IK-0/1/DNP/SBS and ``prox_level`` for
     IK-1/2. A spec's keys are its own dict literal plus every ``bas['<key>']``
     assigned, and every ``bas = {...}`` literal written, in the same function.

   Half (a) alone cannot see an IK-2 spec whose ``prox_level`` was respelled
   ``inter_level``, because ``basis.m`` allows ``inter_level`` on IK-2. Half (b)
   can;
5. ``relaxation_parafluorotoluene.py`` builds ``bas`` as exactly
   ``{'formalism': 'sphten-liouv', 'approximation': 'none'}`` and assigns no
   ``sys['tols']``.

A deliberate negative test has to spell a retired or malformed option to prove
``basis()`` refuses it. A site whose innermost enclosing function calls
``pytest.raises`` is therefore exempt from rules 1-4, and so is a site in a
module-level table (``T = {...}``, ``T[k] = ...``, ``T.update(...)``) that a
function calling ``pytest.raises`` reads -- the parametrised refusal table in
``tests/kernel/test_basis.py``. An exemption can never
cover a shipped example or an ``etc`` file, and that is asserted too. The
checker is mutation-tested below on inline sources, so it cannot pass by
finding nothing.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

import pytest

from _paths import ROOT

#: retired name -> the name upstream basis.m's error message gives it
RETIRED = {'level': 'inter_level', 'space_level': 'prox_level', 'longitudinals': 'longitudinal'}

#: basis.m "Disallow inapplicable approximations"
APPLICABLE = {
    'inter_level': frozenset({'IK-0', 'IK-1', 'IK-2', 'IK-DNP', 'IK-SBS'}),
    'prox_level': frozenset({'IK-1', 'IK-2'}),
}

#: basis.m "Check bas.inter_level" / "Check bas.prox_level"
REQUIRED = {
    'IK-0': frozenset({'inter_level'}),
    'IK-1': frozenset({'inter_level', 'prox_level'}),
    'IK-2': frozenset({'prox_level'}),
    'IK-DNP': frozenset({'inter_level'}),
    'IK-SBS': frozenset({'inter_level'}),
}

NESTED_FILTERS = ('longitudinal', 'zero_quantum')
OPTION_KEYS = frozenset(RETIRED) | frozenset(APPLICABLE) | frozenset(NESTED_FILTERS) | {'projections'}
NEW_KEYS = ('inter_level', 'prox_level', 'longitudinal', 'projections', 'zero_quantum')

SCAN_DIRS = ('src/spintropy/examples', 'src/spintropy/etc', 'src/spintropy/tests', 'tests')
NEVER_EXEMPT_DIRS = ('src/spintropy/examples/', 'src/spintropy/etc/')
PARAFLUOROTOLUENE = 'src/spintropy/examples/esr_liq_pulsed/relaxation_parafluorotoluene.py'


@dataclass(frozen=True)
class SpecSite:
    """One basis option written into a spec."""

    path: str
    line: int
    form: str
    key: str
    value: ast.expr
    approximation: str | None
    exempt: bool


def _parent_links(tree: ast.AST) -> dict[ast.AST, tuple[ast.AST, str, int | None]]:
    """Each node's parent, the parent's field holding it, and its index in that field."""
    links: dict[ast.AST, tuple[ast.AST, str, int | None]] = {}
    for parent in ast.walk(tree):
        for field, content in ast.iter_fields(parent):
            if isinstance(content, list):
                for index, child in enumerate(content):
                    if isinstance(child, ast.AST):
                        links[child] = (parent, field, index)
            elif isinstance(content, ast.AST):
                links[content] = (parent, field, None)
    return links


def _bas_key(node: ast.AST) -> str | None:
    """The string key of a ``bas['<key>']`` subscript, else None."""
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == 'bas'
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    ):
        return node.slice.value
    return None


def _dict_entry(node: ast.Dict, key: str) -> ast.expr | None:
    """The value of a string-keyed entry in a dict literal, else None."""
    for k, v in zip(node.keys, node.values):
        if isinstance(k, ast.Constant) and k.value == key:
            return v
    return None


def _dict_keys(node: ast.Dict) -> set[str]:
    """The string keys of a dict literal."""
    return {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}


def _literal_string(node: ast.expr | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _sets_approximation(stmt: ast.stmt) -> tuple[bool, str | None]:
    """(whether the statement sets the spec's approximation, the literal it sets or None)."""
    if not isinstance(stmt, ast.Assign):
        return False, None
    for target in stmt.targets:
        if _bas_key(target) == 'approximation':
            return True, _literal_string(stmt.value)
        if isinstance(target, ast.Name) and target.id == 'bas':
            if isinstance(stmt.value, ast.Dict):
                return True, _literal_string(_dict_entry(stmt.value, 'approximation'))
            return True, None
    return False, None


def _approximation_before(stmt: ast.stmt, links) -> str | None:
    """The last literal approximation on the straight-line path back from ``stmt``."""
    node: ast.AST = stmt
    while node in links:
        parent, field, index = links[node]
        block = getattr(parent, field)
        if isinstance(node, ast.stmt) and isinstance(block, list) and index is not None:
            for earlier in reversed(block[:index]):
                touched, approximation = _sets_approximation(earlier)
                if touched:
                    return approximation
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module, ast.ClassDef)):
            return None
        node = parent
    return None


def _calls_pytest_raises(function: ast.AST) -> bool:
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'raises'
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == 'pytest'
        for node in ast.walk(function)
    )


def _enclosing_scope(node: ast.AST, links, tree: ast.Module) -> ast.AST:
    """The innermost function containing ``node``, else the module."""
    while node in links:
        node = links[node][0]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node
    return tree


def _table_names(statement: ast.stmt) -> set[str]:
    """Module-level names a statement writes into: ``T = ...``, ``T[k] = ...`` or ``T.update(...)``."""
    names = set()
    targets = statement.targets if isinstance(statement, ast.Assign) else []
    if isinstance(statement, ast.AnnAssign):
        targets = [statement.target]
    for target in targets:
        base = target.value if isinstance(target, ast.Subscript) else target
        if isinstance(base, ast.Name):
            names.add(base.id)
    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
        receiver = statement.value.func
        if isinstance(receiver, ast.Attribute) and isinstance(receiver.value, ast.Name):
            names.add(receiver.value.id)
    return names


def _in_negative_test(node: ast.AST, links) -> bool:
    """True when the site feeds a negative test.

    Either the innermost enclosing function calls pytest.raises, or the site sits
    in a module-level table that a function calling pytest.raises reads, which is
    the shape of a parametrised refusal table.
    """
    while node in links:
        parent, field, _ = links[node]
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return _calls_pytest_raises(parent)
        if isinstance(parent, ast.Module) and field == 'body':
            tables = _table_names(node)
            return bool(tables) and any(
                isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
                and _calls_pytest_raises(function)
                and any(isinstance(name, ast.Name) and name.id in tables for name in ast.walk(function))
                for function in parent.body
            )
        node = parent
    return False


def spec_sites(source: str, path: str) -> list[SpecSite]:
    """Every basis option written into a dict literal with 'formalism' or into ``bas['<key>'] = ...``."""
    tree = ast.parse(source, filename=path)
    links = _parent_links(tree)
    sites: list[SpecSite] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict) and _dict_entry(node, 'formalism') is not None:
            approximation = _literal_string(_dict_entry(node, 'approximation'))
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value in OPTION_KEYS:
                    sites.append(
                        SpecSite(path, k.lineno, 'dict', k.value, v, approximation, _in_negative_test(node, links))
                    )
        if isinstance(node, ast.Assign):
            for target in node.targets:
                key = _bas_key(target)
                if key is not None and key in OPTION_KEYS:
                    sites.append(
                        SpecSite(
                            path,
                            node.lineno,
                            'subscript',
                            key,
                            node.value,
                            _approximation_before(node, links),
                            _in_negative_test(node, links),
                        )
                    )
    return sites


def violations(sites: list[SpecSite]) -> list[str]:
    """Rules 1-4 of the module docstring, over non-exempt sites."""
    found = []
    for s in sites:
        if s.exempt:
            continue
        where = f'{s.path}:{s.line} ({s.form})'
        if s.key in RETIRED:
            found.append(f'{where}: retired key {s.key!r}; upstream basis.m renamed it {RETIRED[s.key]!r}')
        if s.key == 'projections' and not isinstance(s.value, (ast.List, ast.ListComp, ast.Call)):
            found.append(
                f'{where}: projections must be a list with one element per substance, got {ast.unparse(s.value)}'
            )
        if s.key in NESTED_FILTERS and not (
            isinstance(s.value, ast.List) and all(isinstance(e, ast.List) for e in s.value.elts)
        ):
            found.append(f'{where}: {s.key} must be a list of lists (one per substance), got {ast.unparse(s.value)}')
        if s.key in APPLICABLE and s.approximation is not None and s.approximation not in APPLICABLE[s.key]:
            found.append(f'{where}: {s.key} is not applicable to approximation {s.approximation!r}')
    return found


def missing_levels(source: str, path: str) -> list[str]:
    """Rule 4(b): every spec with a literal IK approximation names the depths basis.m requires for it."""
    tree = ast.parse(source, filename=path)
    links = _parent_links(tree)
    keys_in_scope: dict[ast.AST, set[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            key = _bas_key(target)
            if key is not None:
                keys_in_scope.setdefault(_enclosing_scope(node, links, tree), set()).add(key)
            if isinstance(target, ast.Name) and target.id == 'bas' and isinstance(node.value, ast.Dict):
                keys_in_scope.setdefault(_enclosing_scope(node, links, tree), set()).update(_dict_keys(node.value))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict) and _dict_entry(node, 'formalism') is not None:
            approximation = _literal_string(_dict_entry(node, 'approximation'))
            have = _dict_keys(node)
        elif isinstance(node, ast.Assign) and any(_bas_key(t) == 'approximation' for t in node.targets):
            approximation = _literal_string(node.value)
            have = set()
        else:
            continue
        have = have | keys_in_scope.get(_enclosing_scope(node, links, tree), set())
        if approximation not in REQUIRED or _in_negative_test(node, links):
            continue
        missing = sorted(REQUIRED[approximation] - have)
        if missing:
            found.append(f'{path}:{node.lineno}: approximation {approximation!r} needs {missing}, which the spec lacks')
    return found


def parafluorotoluene_violations(source: str) -> list[str]:
    """Rule 5: relaxation_parafluorotoluene builds the full basis and assigns no sys['tols']."""
    tree = ast.parse(source)
    found = []
    specs = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == 'bas':
                specs.append(node.value)
            if _bas_key(target) is not None:
                found.append(f'line {node.lineno}: bas is extended by subscript after the literal')
            root = target
            while isinstance(root, ast.Subscript):
                if (
                    isinstance(root.value, ast.Name)
                    and root.value.id == 'sys'
                    and _literal_string(root.slice) == 'tols'
                ):
                    found.append(
                        f"line {node.lineno}: sys['tols'] is assigned (upstream 78252fc2 removed the override)"
                    )
                root = root.value
    if len(specs) != 1:
        found.append(f'{len(specs)} assignments to bas, expected exactly 1')
    for spec in specs:
        try:
            value = ast.literal_eval(spec)
        except ValueError:
            value = None
        if value != {'formalism': 'sphten-liouv', 'approximation': 'none'}:
            found.append(f'bas is {ast.unparse(spec)}, expected the full basis of upstream 78252fc2')
    return found


def _scan() -> tuple[int, list[SpecSite], list[str]]:
    files = sorted(p for d in SCAN_DIRS for p in (ROOT / d).rglob('*.py') if '__pycache__' not in p.parts)
    sites: list[SpecSite] = []
    missing: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding='utf-8')
        # A spec site needs the text 'formalism' (dict form) or 'bas' (subscript form)
        if 'formalism' not in source and 'bas' not in source:
            continue
        sites.extend(spec_sites(source, rel))
        missing.extend(missing_levels(source, rel))
    return len(files), sites, missing


@pytest.fixture(scope='module')
def scanned() -> tuple[int, list[SpecSite], list[str]]:
    return _scan()


def test_the_scan_reaches_every_new_option_in_both_forms(scanned):
    """Non-vacuity: an empty scan must never read as a clean bill of health.

    The file floor is far below the real count on purpose, so a change that retires
    modules does not have to relax it.
    """
    nfiles, sites, _ = scanned
    assert nfiles > 1000, f'only {nfiles} files scanned -- a scan root is wrong'
    live = [s for s in sites if not s.exempt]
    for key in NEW_KEYS:
        assert any(s.key == key for s in live), f'no {key!r} site found anywhere'
    assert {s.form for s in live} == {'dict', 'subscript'}


def test_no_spec_uses_a_retired_option_name(scanned):
    bad = [v for v in violations(scanned[1]) if 'retired key' in v]
    assert not bad, '\n'.join(bad)


def test_projections_is_one_list_per_substance(scanned):
    bad = [v for v in violations(scanned[1]) if 'projections must be' in v]
    assert not bad, '\n'.join(bad)


def test_longitudinal_and_zero_quantum_are_lists_of_lists(scanned):
    bad = [v for v in violations(scanned[1]) if 'must be a list of lists' in v]
    assert not bad, '\n'.join(bad)


def test_level_names_are_applicable_to_the_approximation(scanned):
    bad = [v for v in violations(scanned[1]) if 'is not applicable to approximation' in v]
    assert not bad, '\n'.join(bad)


def test_every_ik_spec_carries_the_levels_basis_requires(scanned):
    assert not scanned[2], '\n'.join(scanned[2])


def test_no_example_or_etc_spec_is_exempt(scanned):
    """The negative-test exemption is for tests only; shipped code is always checked."""
    exempt = [f'{s.path}:{s.line}' for s in scanned[1] if s.exempt and s.path.startswith(NEVER_EXEMPT_DIRS)]
    assert not exempt, '\n'.join(exempt)


def test_relaxation_parafluorotoluene_is_full_system_and_full_basis():
    source = (ROOT / PARAFLUOROTOLUENE).read_text(encoding='utf-8')
    bad = parafluorotoluene_violations(source)
    assert not bad, '\n'.join(bad)


@pytest.mark.parametrize(
    ('source', 'expected'),
    [
        ("bas = {}\nbas['space_level'] = 1\n", 'retired key'),
        ("bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'level': 2}\n", 'retired key'),
        ("bas = {}\nbas['approximation'] = 'IK-0'\nbas['prox_level'] = 4\n", 'is not applicable'),
        ("bas = {'formalism': 'zeeman-liouv', 'approximation': 'none', 'prox_level': 1}\n", 'is not applicable'),
        (
            "def f(x):\n    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0'}\n"
            "    if x:\n        bas['prox_level'] = 1\n",
            'is not applicable',
        ),
        ("bas = {}\nbas['longitudinal'] = ['15N']\n", 'must be a list of lists'),
        ("bas = {'formalism': 'sphten-liouv', 'zero_quantum': [[0, 1], 2]}\n", 'must be a list of lists'),
        ("bas = {}\nbas['projections'] = +1\n", 'projections must be'),
        (
            "CASES = {'a': {'formalism': 'sphten-liouv', 'level': 2}}\n"
            "def test_accepted():\n    basis(None, CASES['a'])\n",
            'retired key',
        ),
    ],
    ids=[
        'space_level',
        'level-in-dict',
        'swapped-ik0',
        'prox-on-none',
        'swapped-nested-block',
        'unwrapped-longitudinal',
        'flat-zero-quantum-entry',
        'bare-projections',
        'table-read-by-a-positive-test',
    ],
)
def test_the_checker_catches_the_mutants_it_exists_for(source, expected):
    found = violations(spec_sites(source, 'mutant.py'))
    assert any(expected in v for v in found), found


@pytest.mark.parametrize(
    'source',
    [
        "bas = {}\nbas['approximation'] = 'IK-2'\nbas['prox_level'] = 1\nbas['projections'] = [+1]\n",
        "bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-1', 'inter_level': 4, 'prox_level': 1}\n",
        "bas = {'formalism': 'sphten-liouv', 'longitudinal': [['15N'], []], 'zero_quantum': [[[0, 1]]]}\n",
        "def test_refused():\n    bas = {'formalism': 'sphten-liouv', 'level': 2}\n"
        '    with pytest.raises(ValueError):\n        basis(None, bas)\n',
        "def f(x):\n    if x:\n        bas['approximation'] = 'IK-0'\n    bas['prox_level'] = 1\n",
        "CASES = {'a': {'formalism': 'sphten-liouv', 'level': 2}}\n"
        "CASES['b'] = {'formalism': 'sphten-liouv', 'space_level': 1}\n"
        "@pytest.mark.parametrize('case', sorted(CASES))\ndef test_refused(case):\n"
        '    with pytest.raises(ValueError):\n        basis(None, CASES[case])\n',
    ],
    ids=[
        'ik2-subscript',
        'ik1-dict',
        'nested-filters',
        'negative-test-exempt',
        'no-straight-line-literal',
        'refusal-table-exempt',
    ],
)
def test_the_checker_passes_what_basis_accepts(source):
    assert violations(spec_sites(source, 'good.py')) == []


@pytest.mark.parametrize(
    ('source', 'expected'),
    [
        ("bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'inter_level': 1}\n", "['prox_level']"),
        ("def f():\n    bas = {}\n    bas['approximation'] = 'IK-0'\n    bas['prox_level'] = 4\n", "['inter_level']"),
        (
            "bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-1', 'inter_level': 4}\n",
            "['prox_level']",
        ),
    ],
    ids=['swapped-ik2-dict', 'swapped-ik0-subscript', 'ik1-without-prox'],
)
def test_the_required_level_check_catches_a_swap_applicability_cannot(source, expected):
    found = missing_levels(source, 'mutant.py')
    assert any(expected in v for v in found), found


@pytest.mark.parametrize(
    'source',
    [
        "def f():\n    bas = {'formalism': 'sphten-liouv'}\n"
        "    bas['approximation'] = 'IK-2'\n    bas['prox_level'] = 1\n",
        "bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-1', 'inter_level': 4, 'prox_level': 1}\n",
        "bas = {'formalism': 'zeeman-liouv', 'approximation': 'none'}\n",
        "def test_refused():\n    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0'}\n"
        '    with pytest.raises(ValueError):\n        basis(None, bas)\n',
    ],
    ids=['ik2-across-statements', 'ik1-complete', 'none-needs-nothing', 'negative-test-exempt'],
)
def test_the_required_level_check_passes_complete_specs(source):
    assert missing_levels(source, 'good.py') == []


def test_the_parafluorotoluene_check_catches_both_removed_hunks():
    h4 = "sys['tols'] = {'inter_cutoff': 1e5}\nbas = {'formalism': 'sphten-liouv', 'approximation': 'none'}\n"
    h5 = "bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'zero_quantum': [[[0, 1, 2, 4]]]}\n"
    assert any("sys['tols']" in v for v in parafluorotoluene_violations(h4))
    assert any('expected the full basis' in v for v in parafluorotoluene_violations(h5))
