"""Tests for kernel/integrity/smack.py.

Target: src/spintropy/kernel/integrity/smack.py

`smack.m` is five destructive statements, and `smack` maps them onto
three Python ones: `_shutdown_pool()` for the pool and its jobs, `gc.collect()`
for the handles and the workspace, and a per-device CuPy pool release for the
GPUs. What is asserted is that mapping, the order the `.m` performs it in, and
the zero-device reading of `gpuDeviceCount`.

The destructive calls are replaced by recorders, because a real `smack()`
would terminate the session pool of the pytest process. The one call left real
is `_gpu_device_count()`, which must answer 0, not raise, where CuPy finds no
device it can open.

Nothing here has been compared against MATLAB.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import spintropy.kernel.integrity.smack as smack_module
import spintropy.kernel.utilities.parallel as parallel
from spintropy import smack


class _FakeCudaRuntimeError(Exception):
    """Stands in for `cupy.cuda.runtime.CUDARuntimeError`."""


def _fake_cupy(events: list[str], device_count: int | None) -> SimpleNamespace:
    """A CuPy stand-in that records device selection and pool releases, in order."""

    current = {'device': None}

    def get_device_count() -> int:
        if device_count is None:
            raise _FakeCudaRuntimeError('cudaErrorNoDevice: no CUDA-capable device is detected')
        return device_count

    class Device:
        def __init__(self, n: int) -> None:
            self.n = n

        def __enter__(self) -> Device:
            current['device'] = self.n
            return self

        def __exit__(self, *exc_info: object) -> None:
            current['device'] = None

    def pool(kind: str) -> SimpleNamespace:
        return SimpleNamespace(free_all_blocks=lambda: events.append(f'{kind} {current["device"]}'))

    runtime = SimpleNamespace(getDeviceCount=get_device_count, CUDARuntimeError=_FakeCudaRuntimeError)
    return SimpleNamespace(
        cuda=SimpleNamespace(runtime=runtime, Device=Device),
        get_default_memory_pool=lambda: pool('memory'),
        get_default_pinned_memory_pool=lambda: pool('pinned'),
    )


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replaces the pool shutdown and the collector with recorders sharing one event list."""

    recorded: list[str] = []
    monkeypatch.setattr(smack_module, '_shutdown_pool', lambda: recorded.append('pool'))
    monkeypatch.setattr(smack_module, 'gc', SimpleNamespace(collect=lambda: recorded.append('collect')))
    return recorded


def test_the_pool_is_the_session_pool():
    """`delete(gcp('nocreate'))`: the name smack calls is parallel.py's own shutdown, not a copy."""

    assert smack_module._shutdown_pool is parallel._shutdown_pool


def test_smack_follows_the_order_of_the_m_file(events: list[str], monkeypatch: pytest.MonkeyPatch):
    """Pool, then workspace, then every GPU, each device releasing both pools while it is current."""

    monkeypatch.setattr(smack_module, 'HAS_CUPY', True)
    monkeypatch.setattr(smack_module, 'cupy', _fake_cupy(events, 2), raising=False)
    smack()
    assert events == ['pool', 'collect', 'memory 0', 'pinned 0', 'memory 1', 'pinned 1']


def test_no_cupy_resets_no_gpu(events: list[str], monkeypatch: pytest.MonkeyPatch):
    """gpuDeviceCount is zero without GPU arithmetic, so the reset loop never runs."""

    monkeypatch.setattr(smack_module, 'HAS_CUPY', False)
    smack()
    assert events == ['pool', 'collect']


def test_a_cuda_runtime_error_counts_as_no_device(events: list[str], monkeypatch: pytest.MonkeyPatch):
    """CuPy raises where gpuDeviceCount returns zero, and the raise is what is translated."""

    monkeypatch.setattr(smack_module, 'HAS_CUPY', True)
    monkeypatch.setattr(smack_module, 'cupy', _fake_cupy(events, None), raising=False)
    assert smack_module._gpu_device_count() == 0
    smack()
    assert events == ['pool', 'collect']


def test_smack_prints_nothing(events: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    """`smack.m` reports nothing, and neither does `smack`."""

    monkeypatch.setattr(smack_module, 'HAS_CUPY', False)
    smack()
    assert capsys.readouterr().out == ''


def test_the_real_device_count_is_a_non_negative_int():
    """The one unpatched call: on a box with no usable device it must answer 0, not raise."""

    count = smack_module._gpu_device_count()
    assert isinstance(count, int) and count >= 0
