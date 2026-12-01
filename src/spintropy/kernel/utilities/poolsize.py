"""
Returns the current parallel pool size. Syntax:

    n = poolsize()

Parameters:

    none

Outputs:

    n  -  number of workers in the current
          parallel pool

Note: the session pool is started by the first parallel loop,
      so this returns the number of workers that pool has, or
      will have: the worker count sys['parallel'] gave the last
      create() before the pool started, capped by the number of
      CPUs this process may run on, or that number of CPUs when
      no worker count was given. When called from within a
      parallel worker, returns zero.

Translated from poolsize.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=poolsize.m

"""

from __future__ import annotations

import os
import multiprocessing

from spintropy import isworkernode

# The worker count the last create() in this client asked for, from
# sys['parallel'], or None when it asked for none and the CPUs decide.
# create() sets it only while no session pool is running.
_REQUESTED_WIDTH: int | None = None


def poolsize() -> int:
    """Returns the number of workers in the session pool.

    The session pool is started by the first parallel ``parfor()``,
    so this is the width that pool has, or will be started with: the
    worker count ``sys['parallel']`` gave the last ``create()`` before
    the pool started, capped by the number of CPUs this process may
    run on, or that number of CPUs when no worker count was given.
    Returns 0 inside a worker process, which has no pool of its own,
    and 0 if the CPU count cannot be determined.

    Returns
    -------
    int
        Number of workers in the session pool.
    """

    # A worker is not itself a pool
    if isworkernode():
        return 0

    # The CPUs decide the width, unless create() was asked for fewer workers
    # DIV: 13de32de710447ad3feb82
    n_cpus = _cpu_count()
    if _REQUESTED_WIDTH is None:
        return n_cpus
    return min(_REQUESTED_WIDTH, n_cpus)


def _cpu_count() -> int:
    """The number of CPUs this process may run on, or 0 when it cannot be
    determined. It sizes the threads of the client, which the worker count
    in sys['parallel'] does not limit."""

    # Get the number of available CPUs
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        # macOS does not have sched_getaffinity
        n = multiprocessing.cpu_count()
    except Exception:
        n = 0

    return n


def _request_pool_width(workers: int | None) -> None:
    """Set the worker count the session pool is started with, at most
    workers and never more than the CPUs, or the CPUs when workers is
    None. create() calls it only while no session pool is running."""
    global _REQUESTED_WIDTH

    # Read by poolsize(), and so by the first parallel loop that starts the pool
    _REQUESTED_WIDTH = workers
