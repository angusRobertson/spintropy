"""Tests for examples/optimal_control/state_transfer_coop.py: the printed outcome states.

The .m prints `disp(full([outcome_a outcome_b (outcome_a+outcome_b)/2 rho_targ]))`,
the complex columns whole. The optimisation is replaced by stand-ins whose final
states carry an imaginary part, and the printed table is read.

Coverage: PARTIAL -- the printed table only.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.examples.optimal_control.state_transfer_coop as module


@pytest.fixture
def printed(monkeypatch, capsys):
    """Run the example on stand-ins and return what it printed."""
    unit_state = sps.csc_matrix(np.array([[0.0], [1.0], [0.0]]))
    final_a = sps.csc_matrix(np.array([[0.1 + 0.0j, 0.25 + 0.5j], [0.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, 0.0 + 0.0j]]))
    final_b = sps.csc_matrix(np.array([[0.1 + 0.0j, 0.5 - 0.75j], [0.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, 0.0 + 0.0j]]))
    data = {'traj_data': [[{'forward': final_a}], [{'forward': final_b}]]}
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'state', lambda *args: unit_state)
    monkeypatch.setattr(module, 'assume', lambda spin_system, label: spin_system)
    monkeypatch.setattr(module, 'hamiltonian', lambda *args, **kwargs: (0, 0))
    monkeypatch.setattr(module, 'orientation', lambda *args: 0)
    monkeypatch.setattr(module, 'carrier', lambda *args: 0)
    monkeypatch.setattr(module, 'rotframe', lambda *args: 0)
    monkeypatch.setattr(module, 'operator', lambda *args: 0)
    monkeypatch.setattr(module, 'optimcon', lambda spin_system, control: spin_system)
    monkeypatch.setattr(module, 'fmaxnewton', lambda *args: (None, data))
    module.state_transfer_coop()
    return capsys.readouterr().out


def test_the_imaginary_parts_of_the_outcomes_are_printed(printed):
    assert '0.5j' in printed
    assert '0.75j' in printed


def test_the_average_column_carries_the_mean_imaginary_part(printed):
    assert '-0.125j' in printed
