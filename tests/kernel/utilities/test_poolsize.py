"""The width of the session pool, as poolsize() reports it.

Target: src/spintropy/kernel/utilities/poolsize.py

Spinach's ``poolsize.m`` returns ``p.NumWorkers`` of the running pool, zero
when there is none and zero inside a worker, and ``create.m`` starts that
pool with ``min(sys.parallel{2}, c.NumWorkers)`` workers. Spintropy starts its
pool at the first parallel loop instead, so ``poolsize()`` answers the width
that pool has, or will be started with: the worker count the last
``create()`` was given while no pool ran, capped by the CPUs this process may
run on, or those CPUs when no worker count was given; and zero in a worker.

The CPUs are modelled through ``os.sched_getaffinity``, which the count reads,
and the worker count is given to ``create()``, as a script gives it, so that
nothing here depends on where the package keeps the count.
"""

from __future__ import annotations

import os
import time

import pytest

from conftest import needs_a_pool
from spintropy import create, parfor, poolsize
from spintropy.kernel.utilities import parallel


def _model_cpus(monkeypatch, n_cpus):
    """This process may run on n_cpus CPUs, outside a pool worker, with parallel runs allowed."""

    monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
    monkeypatch.delenv('SPINTROPY_WORKER', raising=False)
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(n_cpus)))


def _create_asking_for(parallel_spec):
    """create() two coupled protons, with sys['parallel'] set to the value given unless that is None."""

    sys_spec = {'magnet': 5.9, 'isotopes': ['1H', '1H'], 'output': 'hush'}
    if parallel_spec is not None:
        sys_spec['parallel'] = parallel_spec
    return create(sys_spec, {'zeeman': {'scalar': [1.0, 2.0]}, 'coupling': {'scalar': [[None, 10.0], [None, None]]}})


def _pid_of_item(item):
    """A parfor body: the process that ran this item, after long enough for every worker to be handed some."""

    time.sleep(0.05)
    return os.getpid()


@pytest.fixture
def no_pool():
    """No session pool before the test or after it, so that create() sets the worker count."""

    parallel._shutdown_pool()
    yield
    parallel._shutdown_pool()


def test_with_no_worker_count_it_is_the_cpus_and_follows_them(no_pool, monkeypatch):
    """The default asks for no count, so the CPUs decide."""

    _model_cpus(monkeypatch, 6)
    _create_asking_for(None)
    assert poolsize() == 6

    # A CPU set narrowed after create() narrows the answer
    _model_cpus(monkeypatch, 3)
    assert poolsize() == 3


@pytest.mark.parametrize('asked, width', [(1, 1), (2, 2), (5, 5), (6, 6), (240, 6)])
def test_after_a_create_given_n_it_is_n_capped_by_the_cpus(no_pool, monkeypatch, asked, width):
    """min(N, CPUs), the width create.m starts its pool with after its cap by c.NumWorkers, which create() records."""

    _model_cpus(monkeypatch, 6)
    spin_system = _create_asking_for(['processes', asked])

    assert poolsize() == width
    assert spin_system['sys']['parallel'] == ['processes', width]


def test_local_is_counted_as_processes(no_pool, monkeypatch):
    """MATLAB's older name of the process profile carries its count too."""

    _model_cpus(monkeypatch, 6)
    _create_asking_for(['local', 2])
    assert poolsize() == 2


def test_the_cap_is_read_when_asked_so_it_follows_the_cpus(no_pool, monkeypatch):
    """Four workers asked for: four on six CPUs, three when the CPU set narrows to three, four again on eight."""

    _model_cpus(monkeypatch, 6)
    _create_asking_for(['processes', 4])
    widths = [poolsize()]
    for n_cpus in (3, 8):
        _model_cpus(monkeypatch, n_cpus)
        widths.append(poolsize())

    assert widths == [4, 3, 4]


def test_each_create_before_the_pool_starts_sets_the_width_again(no_pool, monkeypatch):
    """No pool runs until a loop starts one, so the last create() decides, and one with no count gives the CPUs."""

    _model_cpus(monkeypatch, 6)
    widths = []
    for parallel_spec in (['processes', 2], ['processes', 4], None, ['local', 1]):
        _create_asking_for(parallel_spec)
        widths.append(poolsize())

    assert widths == [2, 4, 6, 1]


def test_in_a_worker_it_is_zero_whatever_the_worker_count(no_pool, monkeypatch):
    """poolsize.m returns zero inside parfor or spmd: a worker is not itself a pool."""

    _model_cpus(monkeypatch, 6)
    _create_asking_for(['processes', 3])
    assert poolsize() == 3

    monkeypatch.setenv('SPINTROPY_WORKER', '1')
    assert poolsize() == 0


@needs_a_pool
def test_while_a_pool_runs_it_is_that_pools_width(no_pool):
    """p.NumWorkers of the running pool: what the loop really ran on, whatever a later create() asks for."""

    _create_asking_for(['processes', 2])
    pids = set(parfor(_pid_of_item, range(8), serial=False))

    # The loop ran in two workers, and poolsize() says two
    assert os.getpid() not in pids
    assert len(pids) == 2
    assert poolsize() == 2
    assert parallel._POOL_WIDTH == 2

    # A later create() re-uses the pool, so the answer stays the pool's width
    for parallel_spec in (['processes', 5], None, ['local', 1]):
        spin_system = _create_asking_for(parallel_spec)
        assert spin_system['sys']['parallel'] == ['processes', 2]
        assert poolsize() == 2


def test_a_test_that_leaves_a_worker_count_behind(no_pool, monkeypatch):
    """The first of a pair that runs in this order: create() is given one worker, and nothing here takes it back."""

    _model_cpus(monkeypatch, 6)
    _create_asking_for(['processes', 1])
    assert poolsize() == 1
    assert parallel._pool_width() == 1


def test_the_next_test_starts_with_no_worker_count(monkeypatch):
    """The second of the pair: the test configuration took the count back, so the CPUs decide the pool again."""

    _model_cpus(monkeypatch, 6)
    assert poolsize() == 6
    assert parallel._pool_width() == 6
