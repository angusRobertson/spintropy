"""Tests for the flat-namespace machinery in src/spintropy/_lazy.py.

Two properties matter here, and each has a test that fails when it does not
hold:

  * a resolved name must never be a module (the silent `IMPORT_FROM`
    fallback that makes `spin` stop being callable);
  * a resolved name must not be cached, or monkeypatching the defining
    module stops working and patched objects leak between tests.

Coverage: FULL for _lazy.py.
"""

from __future__ import annotations

import types

import pytest

import spintropy
from spintropy._lazy import lazy_exports


def test_unknown_name_raises_attribute_error():
    """The attribute protocol requires AttributeError, not KeyError."""
    with pytest.raises(AttributeError, match='no attribute'):
        spintropy.no_such_spinach_function


def test_unknown_name_is_reported_with_the_package():
    with pytest.raises(AttributeError) as excinfo:
        spintropy.definitely_not_here
    assert 'spintropy' in str(excinfo.value)


def test_a_table_entry_whose_module_lacks_the_name_raises_import_error():
    """A stale table must fail loudly, and say how to fix itself."""
    getattr_, _dir, _all = lazy_exports('spintropy', {'not_defined_anywhere': 'kernel.assume'})
    with pytest.raises(ImportError) as excinfo:
        getattr_('not_defined_anywhere')
    message = str(excinfo.value)
    assert 'kernel.assume' in message
    assert 'gen_exports.py' in message


def test_resolved_name_is_the_function_not_the_module():
    """The whole point: `spin` must be callable, not spintropy.kernel.spin."""
    spin = spintropy.spin
    assert not isinstance(spin, types.ModuleType), 'spin resolved to a module -- the IMPORT_FROM fallback has returned'
    assert callable(spin)
    assert spin.__module__ == 'spintropy.kernel.spin'


def test_from_import_agrees_with_attribute_access():
    from spintropy import spin as via_from

    assert via_from is spintropy.spin


def test_resolution_is_not_cached(monkeypatch):
    """Rebinding the defining module MUST be visible through the flat name.

    With the resolved object cached on `spintropy`, monkeypatch could not
    reach the copy and patched functions would leak into later tests.
    """
    import spintropy.kernel.assume as assume_mod

    sentinel = object()

    # Touch it first, so a cache -- if one existed -- would already be warm.
    before = spintropy.assume
    assert before is assume_mod.assume

    monkeypatch.setattr(assume_mod, 'assume', sentinel)
    assert spintropy.assume is sentinel, (
        'the flat namespace cached the old object and stopped tracking '
        'its module; monkeypatching cannot work through a second binding'
    )

    monkeypatch.undo()
    assert spintropy.assume is assume_mod.assume


def test_dir_and_all_agree_and_are_not_empty():
    assert spintropy.__all__, 'the export table is empty'
    assert sorted(dir(spintropy)) == sorted(spintropy.__all__)
    # Non-vacuity: the floor sits far below the real table on purpose, to catch a generator that produced
    # almost nothing; a floor tracking the current count would be lowered on every legitimate retirement
    assert len(spintropy.__all__) > 500, f'only {len(spintropy.__all__)} exports -- the table looks truncated'


def test_table_is_consulted_rather_than_the_package_namespace():
    """A name absent from the table must not resolve even if it exists."""
    getattr_, _dir, exported = lazy_exports('spintropy', {'assume': 'kernel.assume'})
    assert exported == ['assume']
    with pytest.raises(AttributeError):
        getattr_('spin')
