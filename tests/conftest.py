"""Spintropy test configuration."""

from __future__ import annotations

import importlib
import shutil
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

# Put the tests root on the path explicitly rather than relying on the import
# mode, so that `from _reference import ...` resolves the same way from every
# depth of the mirrored tree
_TESTS_ROOT = str(Path(__file__).parent)
if _TESTS_ROOT not in sys.path:
    sys.path.insert(0, _TESTS_ROOT)


def pool_is_available() -> bool:
    """Whether ``parfor()`` can actually reach its parallel path here.

    This restates, deliberately and in one place, the conditions of the
    machine and of the session that ``parfor()`` itself tests before it
    takes its parallel path: ``is_serial()`` (``SPINTROPY_SERIAL=1``, a
    worker process, or at most one CPU) and a pool width of two or more,
    which ``poolsize()`` gives. A serial-vs-parallel test that runs where
    any of them fails does not compare two paths — it runs the serial path
    twice and passes green.

    That is not a hypothetical environment. The development tooling's
    batch runners export ``SPINTROPY_SERIAL=1`` by default outside
    sequential mode, and a one-core ``taskset`` mask has the same effect
    through ``is_serial()`` and ``poolsize()``.

    The width is session state: ``poolsize()`` is capped by the worker
    count that ``sys['parallel']`` gave the last ``create()``. This is read
    once, when ``needs_a_pool`` is applied at collection, before any test
    has run a ``create()``, so the width it sees is the CPU count, and the
    autouse fixture ``_no_worker_count_asked_for`` puts every test back in a
    session that asked for no worker count. Three conditions of ``parfor()``
    are not restated, because they belong to the call rather than to the
    machine: its ``serial`` argument, an item count of at least two, and
    not being reached from another call's progress or reduction callback.
    """
    from spintropy import poolsize
    from spintropy.kernel.utilities.parallel import is_serial

    return (not is_serial()) and (poolsize() > 1)


#: Decorator for a parallel-path assertion that cannot run.
#:
#: These tests build a cheap stand-in by monkeypatching a library function in
#: the parent and rely on the worker seeing it. No parent-side patch reaches a
#: worker: the pool is created once per session, and its workers are started
#: with ``forkserver``, which re-imports every module from disk. For each test
#: marked here, the claim that the serial and parallel paths agree is NOT
#: TESTED, so it is a hard skip with a stated reason rather than a silent
#: fallback to the serial path. To retire one, rebuild the test on real
#: inputs -- inputs a worker can construct for itself from the broadcast --
#: rather than on a patch.
worker_cannot_see_a_patch = pytest.mark.skip(
    reason='the parallel path cannot see a parent-side monkeypatch: the pool is per session '
    'and its workers re-import from disk. The serial-vs-parallel claim here is untested; '
    'rebuild the test on real inputs to restore it (tests/conftest.py).',
)


#: Decorator for any test whose claim depends on the parallel path being taken.
#: Apply it to EVERY test that passes ``serial=False`` to ``parfor()`` and then
#: asserts on the result — not merely to the one test that proves forking
#: happens. ``tests/crosscutting/test_parallel_path_coverage.py`` fails if a
#: test is left unguarded.
needs_a_pool = pytest.mark.skipif(
    not pool_is_available(),
    reason='parfor() cannot reach its parallel path here (SPINTROPY_SERIAL, a worker process, or one CPU)',
)


@pytest.fixture(autouse=True)
def _no_worker_count_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts in a session whose ``create()`` asked for no worker count.

    The worker count ``create()`` takes from ``sys['parallel']`` is session
    state: ``poolsize()`` reads it, so it sizes every later parallel loop in
    the process, ``evolution()``'s column blocks and ``optimcon()``'s ensemble
    blocks. Without this, a test whose ``create()`` asks for one worker makes
    every later ``parfor()`` in the run serial. The value before the test is
    put back after it.
    """
    monkeypatch.setattr(importlib.import_module('spintropy.kernel.utilities.poolsize'), '_REQUESTED_WIDTH', None)


#: Root of the repository scratch tier. `tmp/` at the repo root, never `/tmp`:
#: the system disk carrying `/tmp` is chronically near-full on the development
#: machine and is shared, and one dumped cache table is enough to take it down.
_SCRATCH_ROOT = Path(__file__).resolve().parents[1] / 'tmp'


@pytest.fixture
def isolated_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A `SPINTROPY_CACHE` directory that is EMPTY for every test, under `tmp/`.

    Two requirements pull in opposite directions here and both are hard.

    The cache must not land in `/tmp`, so `tmp_path` cannot be used: pytest
    resolves its base through `tempfile.gettempdir()`, which is `/tmp` on the
    development machine, and the repository forbids writing there.

    The cache must also be EMPTY at the start of each test, which a fixed
    directory under `tmp/` is not. With a fixed directory the first run builds
    every table and every run afterwards is served from disk, so the build work
    stops being exercised the moment it has run once. A test asserting that a
    fresh build reproduces the shipped record would, from its second run onward,
    assert that a file it had written itself still said what it said.

    A fresh directory per test buys back that coverage and removes the ordering
    dependence between tests in the same module along with it.
    """
    # A plain clone has no tmp/ yet, and mkdtemp does not make its parent
    _SCRATCH_ROOT.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='cache-', dir=_SCRATCH_ROOT))
    monkeypatch.setenv('SPINTROPY_CACHE', str(scratch))
    yield scratch
    shutil.rmtree(scratch, ignore_errors=True)
