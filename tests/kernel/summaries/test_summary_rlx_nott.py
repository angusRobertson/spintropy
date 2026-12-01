"""Tests for kernel/summaries/summary_rlx_nott.py.

Target: src/spintropy/kernel/summaries/summary_rlx_nott.py

The function prints four rates. What needs pinning is that `create` reaches it,
behind the gate `create.m` uses, and prints nothing for a deck without the rates.

Coverage: the printed table, both sides of the gate in `create`, and the grumble.
`create`'s own validation refuses a deck with only some of the four rates, so the
partial cases of the gate are not reachable through it.
"""

from __future__ import annotations

import pytest

from spintropy import create, summary_rlx_nott

TITLE = '=== Nottingham DNP relaxation theory ==='


def _deck() -> tuple[dict, dict]:
    """Two electrons and a proton, as Nottingham DNP theory demands, printing to the console."""

    sys = {'magnet': 3.4, 'isotopes': ['E', 'E', '1H'], 'disable': ['hygiene']}
    inter = {'zeeman': {'scalar': [2.0, 2.1, 0.0]}}
    return sys, inter


def test_create_prints_the_table_when_all_four_rates_are_given(capsys):
    sys, inter = _deck()
    inter.update(
        {
            'relaxation': ['nottingham'],
            'rlx_keep': 'secular',
            'equilibrium': 'zero',
            'nott_r1e': 1e2,
            'nott_r2e': 1e5,
            'nott_r1n': 0.1,
            'nott_r2n': 1e3,
        }
    )
    create(sys, inter)
    text = capsys.readouterr().out
    assert TITLE in text
    assert 'Electron R1: 100 Hz' in text
    assert 'Nuclear R1:  0.1 Hz' in text


def test_create_prints_no_table_without_the_rates(capsys):
    sys, inter = _deck()
    create(sys, inter)
    assert TITLE not in capsys.readouterr().out


def test_grumble_refuses_a_non_dict():
    with pytest.raises(ValueError, match='spin_system must be a structure'):
        summary_rlx_nott([])
