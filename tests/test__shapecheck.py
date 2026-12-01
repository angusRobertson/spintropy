"""Tests for the runtime shape-check tier's own state machine.

What the tier CATCHES is tested in `tests/crosscutting/test_shapecheck.py`,
in subprocesses, because the hook is a property of a whole interpreter run.
This file tests only `install()`/`uninstall()` bookkeeping, and it is careful
to leave the hook uninstalled: the import hook instruments modules as they are
loaded, so leaving it on here would silently instrument whatever the remaining
2600-odd tests happen to import first.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from spintropy import _shapecheck


@pytest.fixture(autouse=True)
def _restore_hook_state() -> Iterator[None]:
    """Guarantee the hook is off after every test in this module."""

    before = _shapecheck._hook
    try:
        yield
    finally:
        _shapecheck.uninstall()
        _shapecheck._hook = before


def test_starts_uninstalled() -> None:
    """Importing the module must not install anything by itself."""

    # A module-level side effect would instrument the package on mere import
    assert _shapecheck._hook is None


def test_install_then_uninstall_round_trips() -> None:
    """install() takes a handle, uninstall() gives it back."""

    _shapecheck.install()
    assert _shapecheck._hook is not None

    _shapecheck.uninstall()
    assert _shapecheck._hook is None


def test_install_is_idempotent() -> None:
    """A second install() must not stack a second meta-path finder."""

    _shapecheck.install()
    first = _shapecheck._hook

    _shapecheck.install()

    # Same handle, so every function is decorated once rather than twice
    assert _shapecheck._hook is first


def test_uninstall_without_install_is_harmless() -> None:
    """uninstall() on a clean module is a no-op, not an error."""

    _shapecheck.uninstall()
    assert _shapecheck._hook is None


def test_pytest_configure_installs() -> None:
    """The `-p spintropy._shapecheck` entry point is what turns the tier on."""

    _shapecheck.pytest_configure(config=None)
    assert _shapecheck._hook is not None
