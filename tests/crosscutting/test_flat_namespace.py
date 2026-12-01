"""Invariants of the flat `from spintropy import ...` namespace.

`src/spintropy/_lazy.py` explains why the namespace is flat: because Spinach
is one-function-per-file, a re-export inside a subpackage makes a name mean
the module or the function depending on import order, and CPython picks the
module SILENTLY. Hoisting to the top level removes the ambiguity only while
three things stay true, so each is checked here rather than assumed:

  1. no exported name shares a name with a subpackage of `spintropy`;
  2. every export resolves to something that is not a module;
  3. no subpackage __init__.py re-exports anything -- the moment one does,
     `spintropy.kernel.spin` becomes ambiguous again.

A fourth is checked for the static twin, `__init__.pyi`: it must name the
same modules the runtime table does. A stub that lies is worse than none,
because the editor follows it in silence.

Coverage: SCOPE31-PARTIAL -- these are namespace invariants, not coverage of
any one implementation file.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import types

import pytest

import spintropy
from _paths import PACKAGE, ROOT

EXPORTS: dict[str, str] = spintropy._EXPORTS


def test_export_table_is_populated():
    """Non-vacuity guard: every other test here iterates this table.

    The floor is deliberately far below the real count (579 at the time of
    writing) rather than just under it. It exists to catch a generator that
    emitted almost nothing, and a floor set close to the current number has
    to be edited every time a change legitimately retires a module -- which is
    an edit that looks exactly like relaxing a failing assertion.
    """
    assert len(EXPORTS) > 500, f'only {len(EXPORTS)} exports -- the generated table looks truncated'


def test_no_export_shadows_a_subpackage():
    """The property that makes the flat layout safe in the first place."""
    subpackages = {p.name for p in PACKAGE.iterdir() if p.is_dir() and (p / '__init__.py').exists()}
    assert subpackages, 'no subpackages found -- the package root is wrong'
    clash = sorted(set(EXPORTS) & subpackages)
    assert not clash, f'these exports share a name with a subpackage, so importing one would be ambiguous: {clash}'


def test_every_export_resolves_and_is_never_a_module():
    """A module bound where a function is expected is the silent failure."""
    modules, missing = [], []
    for name in sorted(EXPORTS):
        try:
            value = getattr(spintropy, name)
        except Exception as exc:  # noqa: BLE001
            missing.append(f'{name}: {type(exc).__name__}: {exc}')
            continue
        if isinstance(value, types.ModuleType):
            modules.append(f'{name} -> {value.__name__}')

    assert not missing, 'exports that failed to resolve:\n  ' + '\n  '.join(missing)
    assert not modules, (
        'these exports resolved to MODULES rather than the function or class '
        'of that name, which is the bug the flat namespace exists to '
        'prevent:\n  ' + '\n  '.join(modules)
    )


def test_no_subpackage_init_binds_a_name_over_its_own_submodule():
    """A subpackage __init__ must not bind a name a sibling module owns.

    This is the exact shape of the bug the flat namespace exists to prevent.
    `from spintropy.kernel.spin import spin` inside kernel/__init__.py binds
    the FUNCTION onto the package, shadowing the submodule of the same name,
    and until that line runs the same expression yields the MODULE instead --
    silently, because CPython falls back to sys.modules.

    Imports that cannot shadow anything are fine and are not flagged:
    kernel/backend/__init__.py legitimately publishes NumpyBackend, and
    demodata/__init__.py imports os. Neither name is a module in its package.
    """
    offenders = []
    for path in sorted(PACKAGE.rglob('__init__.py')):
        # Skip the generated root
        if path.parent == PACKAGE:
            continue
        if 'examples' in path.relative_to(PACKAGE).parts:
            continue

        siblings = {p.stem for p in path.parent.glob('*.py') if p.name != '__init__.py'}
        siblings |= {p.name for p in path.parent.iterdir() if p.is_dir() and (p / '__init__.py').exists()}

        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for alias in node.names:
                bound = alias.asname or alias.name.split('.')[0]
                if bound in siblings:
                    offenders.append(
                        f'{path.relative_to(ROOT)}: binds {bound!r}, which is also a submodule of that package'
                    )

    assert not offenders, (
        'these __init__ bindings shadow a submodule of the same name, which '
        'makes the attribute mean the module or the object depending on '
        'import order; hoist into the flat namespace instead '
        '(scripts/gen_exports.py):\n  ' + '\n  '.join(offenders)
    )


def test_generated_init_is_up_to_date():
    """The table is generated -- a hand-edit or a new module must be caught."""
    result = subprocess.run(
        [sys.executable, 'scripts/gen_exports.py', 'check'], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, f'{result.stdout.strip()}\n{result.stderr.strip()}'


def _stub_table() -> dict[str, str]:
    """Parse `__init__.pyi` back into {export name: defining submodule}.

    Parsed from the artefact rather than re-derived from the generator, so
    this compares the file the editor actually reads against the table the
    interpreter actually uses.
    """
    stub = PACKAGE / '__init__.pyi'
    assert stub.exists(), f'{stub.relative_to(ROOT)} is missing -- run scripts/gen_exports.py build'

    table = {}
    for node in ast.parse(stub.read_text()).body:
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                table[alias.asname or alias.name] = node.module.removeprefix('spintropy.')
    return table


def test_stub_names_the_same_modules_as_the_runtime_table():
    """The editor and the interpreter must agree on where a name lives.

    `__init__.py` resolves through PEP 562 `__getattr__`, which no static
    analyser can follow -- without the stub, pyright types every export as
    bare `object` and go-to-definition has nothing to jump to. The stub
    restores that only for as long as it tells the truth.
    """
    stub = _stub_table()
    assert stub, 'the stub declares no re-exports'

    missing = sorted(set(EXPORTS) - set(stub))
    extra = sorted(set(stub) - set(EXPORTS))
    wrong = sorted(
        f'{n}: stub says {stub[n]}, table says {EXPORTS[n]}' for n in set(stub) & set(EXPORTS) if stub[n] != EXPORTS[n]
    )

    assert not missing, f'exports absent from __init__.pyi, so they stay unnavigable: {missing}'
    assert not extra, f'__init__.pyi re-exports names the runtime does not have: {extra}'
    assert not wrong, 'the stub points at the wrong module:\n  ' + '\n  '.join(wrong)


def test_stub_declares_no_module_getattr():
    """A `__getattr__` in the stub would type every unknown name as `Any`.

    That would silently swallow exactly what the generator's collision check
    exists to make loud: a name missing from the table would type-check
    everywhere and fail only at runtime.
    """
    tree = ast.parse((PACKAGE / '__init__.pyi').read_text())
    declared = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert '__getattr__' not in declared, (
        '__init__.pyi declares __getattr__, which makes every unknown '
        'attribute type as Any and hides a missing export from the checker'
    )


def test_the_stub_is_not_importable_at_runtime():
    """The runtime must keep resolving lazily; the .pyi is for checkers only.

    Guards the property the whole design rests on: `_lazy.py` resolves on
    every access so that `monkeypatch` keeps working. If the stub's eager
    imports ever reached the interpreter, `import spintropy` would drag in
    ~600 modules and the package's genuine cycles would bite.
    """
    assert callable(spintropy.__getattr__), 'the runtime lost its lazy resolver'

    # A subprocess, because by now this session has imported a great deal of
    # the package and sys.modules here would say nothing about a cold start.
    probe = 'import sys, spintropy; print(len([m for m in sys.modules if m.startswith("spintropy.")]))'
    result = subprocess.run([sys.executable, '-c', probe], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    loaded = int(result.stdout.strip())
    assert loaded < 20, f'importing spintropy eagerly loaded {loaded} submodules -- the lazy namespace has regressed'


@pytest.mark.parametrize('name', ['assume', 'create', 'operator', 'spin', 'orientation', 'coherence', 'thermalize'])
def test_the_reconciled_duplicates_have_exactly_one_home(name):
    """Each of these names is defined in exactly one module.

    A second copy beside the one the export table names, in `kernel/states/`
    or `kernel/utilities/`, say, would make the table ambiguous, and two
    copies of one function drift apart.
    """
    matches = sorted(
        p.relative_to(PACKAGE).as_posix()
        for p in PACKAGE.rglob(f'{name}.py')
        if 'examples' not in p.relative_to(PACKAGE).parts and 'overloads' not in p.relative_to(PACKAGE).parts
    )
    assert len(matches) == 1, f'{name} is defined in {len(matches)} places: {matches}'
    assert EXPORTS[name] == matches[0][: -len('.py')].replace('/', '.')


def test_a_top_level_export_reads_the_function_on_every_lookup(monkeypatch):
    """Importing a module at the top of the package binds it there, under the name of the export it defines."""
    monkeypatch.delitem(vars(spintropy), 'fix_path', raising=False)
    monkeypatch.delitem(sys.modules, 'spintropy.fix_path', raising=False)
    first, second = spintropy.fix_path, spintropy.fix_path
    assert isinstance(first, types.FunctionType)
    assert second is first
