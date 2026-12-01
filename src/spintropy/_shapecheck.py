"""
Runtime type and array-shape checking over the whole package.

This is the tier `_grumble` and mypy cannot reach between them. `_grumble`
checks the arguments of the one function that bothered to write a check; mypy
checks every call in the tree but is blind to array shapes. This decorates
EVERY function in `spintropy` with jaxtyping's `@jaxtyped` plus beartype, so
that annotations are enforced on entry and on return, including the extents of
an array and whether two arrays agree with each other.

It is off unless asked for, because it costs ~22 microseconds per call and that
is ruinous in a tight inner loop. Turn it on for a test run:

    .venv/bin/python -m pytest -p spintropy._shapecheck -m physics -q

or programmatically, before importing anything else from the package:

    from spintropy import _shapecheck

    _shapecheck.install()

`install()` MUST run before the modules it is to instrument are imported --
the hook works by rewriting them as they are loaded, so anything already in
`sys.modules` is untouched. Under pytest the `-p` form guarantees this: plugin
configuration happens before collection imports any test module.

Requires `jaxtyping`, a base dependency, and `beartype`, which is in the `dev`
extra rather than the base dependencies. Nothing in the shipped package imports
this module.

This module has no MATLAB counterpart.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

# The one package the hook is installed over
_PACKAGE = 'spintropy'

# The checker jaxtyping delegates the non-shape part of each annotation to.
# beartype rather than typeguard because it is the faster of the two and this
# runs on every call in the package.
_TYPECHECKER = 'beartype.beartype'

# Module-level handle so a second install() is a no-op rather than a second
# meta-path finder doing the same rewriting twice
_hook: Any = None


def install() -> None:
    """Install the import hook. Call before importing the modules to check."""

    global _hook

    # Installing twice would decorate twice, at twice the cost
    if _hook is not None:
        return

    # Deferred so that importing this module without the dev extra installed
    # fails with a clear message rather than at an arbitrary later import
    try:
        from jaxtyping import install_import_hook
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError(
            'runtime shape checking needs jaxtyping and beartype, which are in '
            "the dev extra: uv pip install -e '.[dev]' --python .venv/bin/python"
        ) from err

    _hook = install_import_hook(_PACKAGE, _TYPECHECKER)


def uninstall() -> None:
    """Remove the import hook. Modules already imported stay instrumented."""

    global _hook

    # Nothing to do if it was never installed
    if _hook is None:
        return

    _hook.uninstall()
    _hook = None


def pytest_configure(config: Any) -> None:
    """pytest entry point, reached by `-p spintropy._shapecheck`."""

    # Runs before collection imports any test module, which is the ordering
    # the import hook requires
    install()
