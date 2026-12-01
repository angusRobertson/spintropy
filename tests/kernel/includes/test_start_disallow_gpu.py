"""Tests for start_disallow_gpu: it edits sys.enable and nothing else."""

from __future__ import annotations

from spintropy.kernel.backend import get_backend
from spintropy.kernel.includes.start_disallow_gpu import start_disallow_gpu


def _system(enable: list[str]) -> dict:
    """The smallest spin system the function reads, with its output silenced."""

    # The report goes nowhere, and sys.enable is the policy under test
    return {'sys': {'enable': enable, 'output': 'hush'}}


def test_gpu_is_removed_and_reported_as_having_been_wanted() -> None:
    """A system with 'gpu' loses it, keeps its other switches, and the answer says it had it."""

    # Every 'gpu' goes, as setdiff takes them all
    spin_system = _system(['gpu', 'caching', 'gpu'])
    assert start_disallow_gpu(spin_system) is True
    assert spin_system['sys']['enable'] == ['caching']


def test_a_system_without_gpu_is_left_alone() -> None:
    """A system with no 'gpu' keeps its list, and the answer says it had none."""

    # Nothing to remove, and nothing to restore later
    spin_system = _system(['caching'])
    assert start_disallow_gpu(spin_system) is False
    assert spin_system['sys']['enable'] == ['caching']


def test_the_active_backend_is_not_replaced() -> None:
    """The .m changes only the policy, so the backend object survives the call."""

    # The same object before and after: nothing is built or swapped
    before = get_backend()
    start_disallow_gpu(_system(['gpu']))
    assert get_backend() is before
