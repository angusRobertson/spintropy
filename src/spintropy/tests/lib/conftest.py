"""
Keep pytest from running Spinach's assertion helpers as if they were tests.

The helpers in this directory are one-function-per-file and named
``test_close``, ``test_true``, ``test_spin_system`` -- names that match
pytest's default collection pattern for BOTH files and functions. Collected,
they are called with no arguments and error at fixture resolution.

They are library code that the physics tests import, never tests themselves,
so the names stay and collection stops here instead.

pytest has TWO collection surfaces and this closes only one of them. The
other is the imported NAME: ``from ...test_close import test_close`` binds a
module-level ``test_close`` in every consumer, which pytest collects there.
That is fixed at the definition site by ``test_close.__test__ = False``,
which travels with the object into every importer.

This file is kept for the two things it does that ``__test__`` cannot -- it
stops three helper modules being reported as test files containing no tests,
and it keeps ``create()`` and ``basis()`` out of the collection phase.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

# Every module in this directory is a helper, so the glob is '*.py' rather
# than an enumeration that would have to be maintained alongside the files.
collect_ignore_glob = ['*.py']
