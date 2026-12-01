"""Tests for end_disallow_gpu: it restores sys.enable, and needs no GPU library to do so."""

from __future__ import annotations

import sys

import pytest

from spintropy.kernel.backend import get_backend
from spintropy.kernel.includes.end_disallow_gpu import end_disallow_gpu
from spintropy.kernel.includes.start_disallow_gpu import start_disallow_gpu


def _system(enable: list[str]) -> dict:
    """The smallest spin system the pair reads, with its output silenced."""

    # The report goes nowhere, and sys.enable is the policy under test
    return {'sys': {'enable': enable, 'output': 'hush'}}


def test_the_pair_restores_gpu_where_no_gpu_library_can_be_imported(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pair runs with the CuPy backend unimportable, because it never builds one."""

    # A None entry in sys.modules makes that module's import raise ImportError
    monkeypatch.setitem(sys.modules, 'spintropy.kernel.backend._cupy_backend', None)
    spin_system = _system(['gpu', 'caching'])
    before = get_backend()

    # The policy goes and comes back, and the active backend is the same object throughout
    user_wanted_gpu = start_disallow_gpu(spin_system)
    assert spin_system['sys']['enable'] == ['caching']
    end_disallow_gpu(spin_system, user_wanted_gpu)
    assert spin_system['sys']['enable'] == ['caching', 'gpu']
    assert get_backend() is before


def test_gpu_is_not_added_when_the_user_did_not_want_it() -> None:
    """A system that had no 'gpu' before the pair has none after it."""

    # The answer from start_disallow_gpu was False
    spin_system = _system(['caching'])
    end_disallow_gpu(spin_system, False)
    assert spin_system['sys']['enable'] == ['caching']


def test_the_call_is_refused_without_a_prior_start() -> None:
    """None stands for the .m's undefined user_wanted_gpu, and takes its error."""

    # The message is the .m's
    with pytest.raises(ValueError, match='end_disallow_gpu must be preceded by start_disallow_gpu command'):
        end_disallow_gpu(_system(['caching']), None)
