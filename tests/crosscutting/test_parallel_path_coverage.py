"""Every serial-vs-parallel test must be guarded on a pool being reachable.

A test that calls ``parfor(..., serial=False)`` and asserts on the result is
claiming to compare two execution paths. Where ``parfor()`` cannot reach its
parallel path it silently runs the serial one, so such a test compares the
serial path against itself and passes green having proved nothing.

The environments where that happens are the normal ones, not exotic:

- ``SPINTROPY_SERIAL=1`` — exported by default by the development tooling's
  batch runners, by one of them only outside sequential mode
- a one-core ``taskset`` mask, which is what the parallel-mode batch runner
  gives each example, so ``poolsize()`` is 1
- being inside a worker process already, where nested pools are refused

This test exists so that an unguarded test cannot pass silently.

The guard to apply is ``needs_a_pool`` from ``tests/conftest.py``.

**What this does not catch.** Only an explicit ``serial=False`` (or a
parametrized ``serial`` whose values include False) counts as a claim on the
parallel path. A ``parfor()`` call that omits ``serial=`` also defaults to
False, but those sites are overwhelmingly assertions about path-independent
properties — an input that must raise, a returned shape, an empty item range
— and flagging them would bury the real defect under noise. A test that
compares two paths while omitting ``serial=`` on the parallel one would slip
through; write ``serial=False`` explicitly and it will not.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

TESTS_ROOT = Path(__file__).resolve().parent.parent

# A decorator counts as a guard if its source mentions any of these
GUARD_TOKENS = ('needs_a_pool', 'skipif', 'pool_is_available', 'poolsize')


def _decorator_names(node: ast.AST) -> str:
    """Flatten a node's decorator list to searchable text."""
    return ' '.join(ast.unparse(d) for d in getattr(node, 'decorator_list', []))


def _module_guard_text(tree: ast.Module) -> str:
    """Module-level pytestmark assignments, flattened to searchable text."""
    out = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'pytestmark' for t in node.targets):
            out.append(ast.unparse(node.value))
    return ' '.join(out)


def _cannot_parallelise(call: ast.Call) -> bool:
    """Does this call site provably take the serial path whatever the gate?

    ``parfor()`` computes ``n_workers = min(poolsize(), len(items))`` and
    requires ``n_workers > 1``, so an item range of length 0 or 1 is serial on
    any machine. Tests that deliberately exercise those edges pass
    ``serial=False`` and assert a path-independent result; they need no pool and
    must not be reported.
    """
    if not call.args:
        return False
    items = call.args[1] if len(call.args) > 1 else None
    if items is None:
        return False

    # A literal empty or single-element sequence
    if isinstance(items, (ast.List, ast.Tuple)) and len(items.elts) <= 1:
        return True

    # range(0) / range(1)
    if isinstance(items, ast.Call) and isinstance(items.func, ast.Name) and items.func.id == 'range':
        if len(items.args) == 1 and isinstance(items.args[0], ast.Constant):
            value = items.args[0].value
            return isinstance(value, int) and value <= 1
    return False


def _parfor_calls(fn: ast.AST) -> list[ast.Call]:
    """Every parfor(...) call inside this function that could parallelise."""
    return [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == 'parfor'
        and not _cannot_parallelise(n)
    ]


def _takes_the_parallel_path(fn: ast.FunctionDef) -> bool:
    """Does this test ask parfor() for the parallel path?

    Two shapes are recognised: a literal ``serial=False``, and a ``serial=<name>``
    fed by a parametrize list that contains False. A test that only ever
    passes ``serial=True`` needs no guard, because it never claims to
    parallelise.

    An omitted ``serial=`` is deliberately NOT treated as a claim, even though
    it defaults to False. Those call sites are overwhelmingly tests of
    path-independent properties — an input that must raise, a returned shape,
    an empty item range — and they hold whichever path runs. Flagging them
    would bury the defect this test exists to catch under noise. The cost of
    that choice is stated in the module docstring.
    """
    serial_args = [kw.value for call in _parfor_calls(fn) for kw in call.keywords if kw.arg == 'serial']

    # Shape 1: a literal serial=False
    if any(isinstance(v, ast.Constant) and v.value is False for v in serial_args):
        return True

    # Shape 2: serial=<name>, parametrized over a list containing False
    if any(isinstance(v, ast.Name) for v in serial_args):
        decorators = _decorator_names(fn)
        if 'parametrize' in decorators and 'False' in decorators:
            return True

    return False


def _collect_unguarded() -> list[str]:
    """Every test function that claims a parallel path without a pool guard."""
    offenders = []
    for path in sorted(TESTS_ROOT.rglob('test_*.py')):
        source = path.read_text()

        # Cheap reject: files that never mention parfor cannot offend
        if 'parfor' not in source:
            continue

        tree = ast.parse(source)
        module_guard = _module_guard_text(tree)

        # (function node, guard text inherited from its class, if any)
        candidates: list[tuple[ast.FunctionDef, str]] = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                candidates.append((node, ''))
            elif isinstance(node, ast.ClassDef):
                class_body = ast.Module(body=node.body, type_ignores=[])
                class_guard = _decorator_names(node) + ' ' + _module_guard_text(class_body)
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef):
                        candidates.append((sub, class_guard))

        for fn, class_guard in candidates:
            if not fn.name.startswith('test_'):
                continue
            if not _takes_the_parallel_path(fn):
                continue
            guard_text = ' '.join((_decorator_names(fn), class_guard, module_guard))
            if not any(token in guard_text for token in GUARD_TOKENS):
                offenders.append(f'{path.relative_to(TESTS_ROOT)}::{fn.name}')
    return offenders


def test_every_parallel_path_assertion_is_guarded_on_a_pool():
    """No test may assert on parfor(serial=False) without a pool guard.

    If this fails, the named tests pass green under SPINTROPY_SERIAL=1 while
    proving nothing. Fix by importing needs_a_pool from tests/conftest.py and
    decorating each one -- not by deleting the assertion.
    """
    offenders = _collect_unguarded()
    assert not offenders, (
        "these tests assert on parfor()'s parallel path but are not guarded on a pool "
        'being reachable, so they run the serial path twice under SPINTROPY_SERIAL=1 '
        'or a one-core mask:\n  ' + '\n  '.join(offenders)
    )


def test_the_checker_catches_an_unguarded_parallel_assertion(tmp_path, monkeypatch):
    """Negative control: the detector must actually fire.

    Without this, a checker that silently matched nothing would pass forever
    and the guard above would be decorative.
    """
    offender = tmp_path / 'test_offender.py'
    offender.write_text(
        'from spintropy import parfor\n'
        '\n'
        'def _body(n):\n'
        '    return n\n'
        '\n'
        'def test_unguarded():\n'
        '    assert parfor(_body, range(4), (), serial=False) == list(range(4))\n'
    )
    monkeypatch.setitem(globals(), 'TESTS_ROOT', tmp_path)
    assert _collect_unguarded() == ['test_offender.py::test_unguarded']


def test_the_checker_accepts_a_guarded_parallel_assertion(tmp_path, monkeypatch):
    """Negative control, the other way: a guarded test must not be reported."""
    ok = tmp_path / 'test_guarded.py'
    ok.write_text(
        'from conftest import needs_a_pool\n'
        'from spintropy import parfor\n'
        '\n'
        'def _body(n):\n'
        '    return n\n'
        '\n'
        '@needs_a_pool\n'
        'def test_guarded():\n'
        '    assert parfor(_body, range(4), (), serial=False) == list(range(4))\n'
    )
    monkeypatch.setitem(globals(), 'TESTS_ROOT', tmp_path)
    assert _collect_unguarded() == []


def test_a_serial_only_test_needs_no_guard(tmp_path, monkeypatch):
    """serial=True never claims a parallel path, so it must not be flagged."""
    serial = tmp_path / 'test_serial_only.py'
    serial.write_text(
        'from spintropy import parfor\n'
        '\n'
        'def _body(n):\n'
        '    return n\n'
        '\n'
        'def test_serial():\n'
        '    assert parfor(_body, range(4), (), serial=True) == list(range(4))\n'
    )
    monkeypatch.setitem(globals(), 'TESTS_ROOT', tmp_path)
    assert _collect_unguarded() == []


if __name__ == '__main__':
    pytest.main([__file__])
