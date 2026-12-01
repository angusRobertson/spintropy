"""MATLAB compatibility helpers.

Functions in this package emulate MATLAB behaviour that Python has no
equivalent for, or has a subtly different equivalent for. They are not ports
of Spinach source files -- there is no `.m` in Spinach behind any of them,
because each stands in for a MATLAB builtin or language construct.

Admission rule: a member of this package formats a value or constructs a
range, and carries no machinery of its own. `parfor` is deliberately NOT here
-- it is the MATLAB-shaped door onto a real process-pool scheduler, and lives
with that scheduler in `kernel/utilities/parallel.py`.

This module is intentionally EMPTY. Do not add re-exports here: Spinach is
one-function-per-file, so binding a function onto its subpackage shadows the
submodule of the same name, and `tests/crosscutting/test_flat_namespace.py`
fails on any import that does so. Names reach the top level through
`scripts/gen_exports.py`, so `from spintropy import num2str` works with no
line in this file.
"""

from __future__ import annotations
