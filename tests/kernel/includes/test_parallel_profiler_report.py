"""Tests for kernel/includes/parallel_profiler_report.py.

In parallel_profiler_report.m the dafuq branch ends in `save(filename,'parpool_history')`, and MATLAB's save raises
when the file cannot be written (R2025b: "Cannot create 'x.mat' because '...' does not exist."), which stops the
caller. So a directory that is not there raises here too, and no line says the profile was saved.
"""

from __future__ import annotations

import pickle
import time
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from spintropy.kernel.includes.parallel_profiler_report import parallel_profiler_report

#: The repository scratch tier. `tmp_path` resolves under `/tmp`, which this repository forbids.
REPO_TMP = Path(__file__).resolve().parents[3] / 'tmp'


@pytest.fixture
def scratch() -> Iterator[Path]:
    """A directory of the test's own under the repository's tmp/."""

    REPO_TMP.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='profiler-report-', dir=REPO_TMP) as directory:
        yield Path(directory)


def _spin_system(scratch_dir: Path) -> dict:
    """The fields the include reads, with the console on and the detailed profile asked for."""

    return {'sys': {'output': 1, 'enable': ['dafuq'], 'scratch': str(scratch_dir)}}


def test_a_directory_that_is_not_there_raises(scratch, capsys):
    """save() raises in the .m, so the write error reaches the caller and nothing claims success."""

    state = {'start_time': 0.0, 'detailed': True}
    with pytest.raises(OSError):
        parallel_profiler_report(_spin_system(scratch / 'no_such_dir'), state)
    assert 'dafuq saved as' not in capsys.readouterr().out


def test_a_directory_that_is_there_holds_the_profile(scratch, capsys):
    """A directory that exists gets one pickle of the state, and the line that names it."""

    state = {'start_time': 0.0, 'detailed': True}
    parallel_profiler_report(_spin_system(scratch), state)
    saved = list(scratch.glob('*_parallel_profile.pkl'))
    assert len(saved) == 1
    assert f'dafuq saved as {saved[0]}' in capsys.readouterr().out
    with open(saved[0], 'rb') as handle:
        assert pickle.load(handle)['detailed'] is True


def test_without_dafuq_nothing_is_written(scratch):
    """The branch stays gated on the enable list, as `ismember('dafuq',...)` gates it."""

    spin_system = _spin_system(scratch)
    spin_system['sys']['enable'] = []
    parallel_profiler_report(spin_system, {'start_time': 0.0, 'detailed': True})
    assert list(scratch.iterdir()) == []


def test_the_brief_report_fills_the_state(scratch):
    """The two results the include hands back, on the state dict."""

    state = {'start_time': 0.0, 'detailed': False}
    parallel_profiler_report(_spin_system(scratch), state)
    assert state['nbytes'].shape == (2,)
    assert state['walltime'] > 0


@pytest.mark.parametrize(
    ('walltime', 'expected'),
    [(12.3456789, '12.3457'), (0.00123456, '0.0012346'), (3.0, '3')],
)
def test_the_run_time_is_printed_as_num2str_prints_it(scratch, capsys, monkeypatch, walltime, expected):
    """The .m prints num2str(walltime): '%.<d>g' with d = max(1, floor(log10|x|)+1) + 4, integers as integers."""

    monkeypatch.setattr(time, 'time', lambda: walltime)
    spin_system = _spin_system(scratch)
    spin_system['sys']['enable'] = []
    parallel_profiler_report(spin_system, {'start_time': 0.0, 'detailed': False})
    assert f'parallel stage run time: {expected} seconds' in capsys.readouterr().out
