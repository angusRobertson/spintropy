"""Tests for examples/spin_chemistry/singlet_yield_nz_2.py: the printed table.

The .m prints `num2str([fields' decay_rf' decay_nz'],'%14.6g')`. With a format
string, MATLAB R2025b, measured, returns a character matrix without the leading
blank columns that every row shares, so the table starts at its widest number.
The decay calculation is replaced by a stand-in and the printed rows are read.

Coverage: PARTIAL -- the printed table only.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.spin_chemistry.singlet_yield_nz_2 as module


@pytest.fixture
def rows(monkeypatch, capsys):
    """Run the example with a constant point calculation and return the printed table rows."""
    monkeypatch.setattr(module, '_scrp_decay', lambda field, k_rec, tau_c, theory: 2.5)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    module.singlet_yield_nz_2()
    plt.close('all')
    return capsys.readouterr().out.splitlines()[1:]


def test_the_table_has_a_row_per_field(rows):
    assert len(rows) == 10


def test_the_table_starts_at_its_widest_number(rows):
    # The widest first-column entry is five characters wide
    assert rows[0].startswith('0.005')
    assert rows[-1].startswith(' 1.34')


def test_the_widest_entry_of_the_first_column_is_flush_left(rows):
    assert min(len(row) - len(row.lstrip(' ')) for row in rows) == 0


def test_the_trimmed_table_is_what_matlab_prints():
    # The character matrix R2025b returned for num2str([0.002 0.5 0.5; 0.01 0.5 0.5; 0.075 0.5 0.5],'%14.6g')
    table = np.array([[0.002, 0.5, 0.5], [0.01, 0.5, 0.5], [0.075, 0.5, 0.5]])
    assert module._trimmed_table(table).splitlines() == [
        '0.002           0.5           0.5',
        ' 0.01           0.5           0.5',
        '0.075           0.5           0.5',
    ]
