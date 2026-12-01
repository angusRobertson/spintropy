"""Tests for examples/benchmarks/parallelization_2.py (SCOPE31-PARTIAL).

The example sweeps a core count n over `[2 4 8 ... 1024]`, keeps the counts no
larger than `feature('numcores')`, and times one 200-step Hilbert-space
evolution of the pyrene cation per count on an n-worker pool. Two properties
are pinned here:

- The sweep is capped where MATLAB's `feature('numcores')` caps it, which
  reads 16 on the development machine unpinned and follows a narrower mask down
  to 1. `os.cpu_count()` counts every logical CPU and ignores the affinity mask
  -- 32 on that machine under any pin -- so a sweep capped by it would time
  n=32 unpinned, and run five evolutions under a one-CPU pin where MATLAB runs
  nothing.
- Each "n cores" timing runs on n BLAS threads. Writing `OMP_NUM_THREADS`
  into the environment after OpenBLAS has initialised changes nothing, so every
  line would time the same configuration.

The example records no capture. Its outputs are timings and the core count
timed last, which belong to the machine a run lands on and not to the package,
so the parity comparison does not compare it, and an example it does not
compare declares no outputs. Every test here runs the example with capture
switched on, so a capture shows wherever it happens.

The MATLAB values of `feature('numcores')` below were each measured on the
development machine; the one-CPU value and the empty loop variable were
measured under R2026a, `taskset -c 10`:

    MATLAB detected: 16 physical cores.
    MATLAB detected: 32 logical cores.
    MATLAB was assigned: 1 logical cores by the OS.
    MATLAB is using: 1 logical cores.
    numcores=1
    sweep size=[1 0]
    after loop: exist=1 class=double size=[0 0] isempty=1

The evolution itself is replaced by a recorder, so nothing is timed and no
propagation runs; the spin system, Hamiltonian and initial state are built for
real (under two seconds). SPINTROPY_SERIAL=1 is set, so a simulated wide mask
can never open a process pool.

Coverage: the core-count sweep, the thread limit it applies, and the absence of
a capture.
"""

from __future__ import annotations

import os
import pathlib

import pytest
import threadpoolctl

import spintropy.kernel.utilities.spinach_capture as capture_module
from _paths import ROOT
from spintropy.examples.benchmarks import parallelization_2 as module


def _sibling_groups() -> set[str]:
    """Distinct hyperthread sibling lists in this machine: one per physical core."""
    root = pathlib.Path('/sys/devices/system/cpu')
    return {path.read_text().strip() for path in root.glob('cpu[0-9]*/topology/thread_siblings_list')}


# The MATLAB values were measured on the development machine: 32 logical CPUs, 16 physical cores
ON_LUNYBOX = os.cpu_count() == 32 and len(_sibling_groups()) == 16
needs_lunybox = pytest.mark.skipif(
    not ON_LUNYBOX, reason='feature(numcores) was measured on the development machine (32 CPUs, 16 cores)'
)

# feature('numcores') as MATLAB reported it on the development machine, by affinity mask
# fmt: off
MATLAB_NUMCORES = [
    (set(range(32)),     16, 'unpinned'),
    (set(range(28)),     16, 'taskset -c 0-27'),
    ({0, 1, 2, 3},        4, 'taskset -c 0-3'),
    ({6, 7, 8},           3, 'taskset -c 6-8'),
    ({0, 1},              2, 'taskset -c 0-1'),
    ({8, 9},              2, 'taskset -c 8-9 (R2025b)'),
    ({16, 17},            2, 'taskset -c 16-17'),
    ({24, 25},            2, 'taskset -c 24-25'),
    ({10},                1, 'taskset -c 10: this module docstring'),
]
# fmt: on

LINE = ' cores, execution time '


def _blas_threads_by_library() -> dict[str, int]:
    """Thread count of every loaded BLAS, keyed by its file; scipy's is loaded first."""
    import scipy.linalg  # noqa: F401

    return {
        info['filepath']: info['num_threads'] for info in threadpoolctl.threadpool_info() if info['user_api'] == 'blas'
    }


@pytest.fixture(autouse=True)
def _restore_omp_num_threads():
    """Undo any write to OMP_NUM_THREADS, so a regression cannot leak into later tests."""
    before = os.environ.get('OMP_NUM_THREADS')
    yield
    if before is None:
        os.environ.pop('OMP_NUM_THREADS', None)
    else:
        os.environ['OMP_NUM_THREADS'] = before


def _run(monkeypatch, capsys, mask):
    """Run the example under a simulated affinity mask, recording each evolution and any capture.

    Capture is switched on into an empty buffer of its own, which nothing is
    armed to write out, so the buffer holds whatever the example declared.
    """

    calls = []
    captured: dict[str, object] = {}

    def recording_evolution(spin_system, L, coil, rho, timestep, nsteps, output):
        blas = [info['num_threads'] for info in threadpoolctl.threadpool_info() if info['user_api'] == 'blas']
        calls.append({'timing': (timestep, nsteps, output), 'blas_threads': blas})

    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(mask))
    monkeypatch.setattr(module, 'evolution', recording_evolution)
    monkeypatch.setattr(capture_module, '_BUFFER', captured)
    monkeypatch.setattr(capture_module, '_REGISTERED', True)
    monkeypatch.setenv('SPINTROPY_CAPTURE', str(ROOT / 'tmp' / 'parallelization_2-capture-never-written.npz'))

    module.parallelization_2()

    lines = [line for line in capsys.readouterr().out.splitlines() if LINE in line]
    return calls, captured, lines


@needs_lunybox
@pytest.mark.parametrize(('mask', 'numcores', 'source'), MATLAB_NUMCORES, ids=[row[2] for row in MATLAB_NUMCORES])
def test_the_sweep_is_capped_where_matlab_caps_it(monkeypatch, capsys, mask, numcores, source):
    """ncores(ncores<=feature('numcores')), as the .m caps its sweep, on each measured mask."""

    calls, captured, lines = _run(monkeypatch, capsys, mask)

    expected = [n for n in [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024] if n <= numcores]
    assert [line.split(LINE)[0] for line in lines] == [str(n) for n in expected]
    assert [call['timing'] for call in calls] == [(5e-9, 200, 'observable')] * len(expected)
    assert captured == {}


def test_a_one_cpu_pin_runs_nothing_and_captures_nothing(monkeypatch, capsys):
    """Pinned to one CPU MATLAB's sweep is 1x0, so the loop never runs.

    The example is not compared, so it captures nothing at all.
    """

    calls, captured, lines = _run(monkeypatch, capsys, {10})

    assert calls == []
    assert lines == []
    assert captured == {}, f'the example captured {sorted(captured)}'


def test_a_sweep_that_runs_captures_nothing(monkeypatch, capsys):
    """The example declares no outputs: a sweep that times two core counts records no capture.

    Its outputs are timings and the core count timed last, properties of the
    machine rather than of the package, so the parity comparison does not
    compare it. The mask is four CPUs, so the sweep is 2 and 4 wherever the
    machine has four physical cores or more.
    """

    calls, captured, lines = _run(monkeypatch, capsys, {0, 1, 2, 3})

    assert calls, 'the sweep ran no evolution, so the example never reached the end of its loop'
    assert len(lines) == len(calls)
    assert captured == {}, f'the example captured {sorted(captured)}'


def test_each_timing_runs_on_n_threads(monkeypatch, capsys):
    """Each timing labelled "n cores" runs on exactly n BLAS threads, lifted after.

    MATLAB rebuilds an n-worker pool before each timing. An OMP_NUM_THREADS
    write after OpenBLAS has loaded is ignored, which would leave every timing
    on the thread count fixed at import. The environment must not be written
    either, since a child process would inherit the last value. The mask is
    four CPUs, so the sweep is short whatever caps it.
    """

    before_env = os.environ.get('OMP_NUM_THREADS')
    before_blas = _blas_threads_by_library()

    calls, _, lines = _run(monkeypatch, capsys, {0, 1, 2, 3})

    assert calls, 'the sweep ran no evolution, so nothing was measured'
    for line, call in zip(lines, calls, strict=True):
        n = int(line.split(LINE)[0])
        assert call['blas_threads'], 'no BLAS library is loaded, so nothing was measured'
        assert call['blas_threads'] == [n] * len(call['blas_threads']), line
    assert os.environ.get('OMP_NUM_THREADS') == before_env
    assert _blas_threads_by_library() == before_blas
