"""Tests for examples/nmr_liquids/cosy90_rotenone.py: the algorithmic options.

The .m sets only `sys.enable={'zte','greedy'}` and no proximity cutoff override, so
the tolerances take their defaults. `create()` is replaced by a recorder that
stops the example there.

Coverage: PARTIAL -- the options handed to `create()`.
"""

from __future__ import annotations

import pytest

import spintropy.examples.nmr_liquids.cosy90_rotenone as module


class _ReachedCreate(Exception):
    """Raised by the recording create(): nothing after it is needed here."""


@pytest.fixture
def system(monkeypatch):
    """The `sys` dictionary the example hands to create()."""
    record: dict = {}

    def recording_create(sys, inter):
        record['sys'] = sys
        raise _ReachedCreate()

    monkeypatch.setattr(module, 'create', recording_create)
    with pytest.raises(_ReachedCreate):
        module.cosy90_rotenone()
    return record['sys']


def test_the_example_sets_no_tolerance_override(system):
    assert 'tols' not in system


def test_zero_track_elimination_and_the_greedy_option_are_enabled(system):
    assert system['enable'] == ['zte', 'greedy']


def test_the_proximity_tolerance_is_the_m_s_safe_default_and_nothing_reads_it_for_this_system(monkeypatch):
    # tolerances.m's else branch gives 100 Angstrom; with no coordinates no dipolar coupling exists to cut
    record: dict = {}
    real_create = module.create

    def recording_create(sys, inter):
        record['spin_system'] = real_create(sys, inter)
        record['inter'] = inter
        raise _ReachedCreate()

    monkeypatch.setattr(module, 'create', recording_create)
    with pytest.raises(_ReachedCreate):
        module.cosy90_rotenone()
    assert record['spin_system']['tols']['prox_cutoff'] == 100
    assert 'coordinates' not in record['inter']
