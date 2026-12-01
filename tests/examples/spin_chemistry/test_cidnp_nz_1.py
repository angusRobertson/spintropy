"""Tests for examples/spin_chemistry/cidnp_nz_1.py: the printed table.

The .m prints `num2str([fields' pol_rf' pol_nz'],'%14.6g')`. With a format
string, MATLAB R2025b, measured, returns a character matrix without the leading
blank columns that every row shares, so the table starts at its widest number.
The geminate calculation is replaced by a stand-in and the printed rows are
read.

Coverage: PARTIAL -- the printed table only.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.spin_chemistry.cidnp_nz_1 as module


@pytest.fixture
def rows(monkeypatch, capsys):
    """Run the example with a constant point calculation and return the printed table rows."""
    monkeypatch.setattr(module, '_geminate_pol', lambda field, k_rec, tau_c, theory: 0.5)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    module.cidnp_nz_1()
    plt.close('all')
    return capsys.readouterr().out.splitlines()[1:]


def test_the_table_has_a_row_per_field(rows):
    assert len(rows) == 7


def test_the_table_starts_at_its_widest_number(rows):
    # The widest first-column entry is five characters wide
    assert rows[0].startswith('0.002')
    assert rows[-1].startswith('0.075')

    # A four-character entry keeps one of the shared blanks' worth of padding
    assert rows[2].startswith(' 0.01')


def test_each_row_keeps_the_column_widths_of_the_format(rows):
    # %14.6g right-justifies every column in fourteen characters, the first less its trimmed blanks
    assert rows[0] == '0.002' + f'{0.5:14.6g}' + f'{0.5:14.6g}'


def test_the_trimmed_table_is_what_matlab_prints():
    # The character matrix R2025b returned for num2str([0.002 0.5 0.5; 0.01 0.5 0.5; 0.075 0.5 0.5],'%14.6g')
    table = np.array([[0.002, 0.5, 0.5], [0.01, 0.5, 0.5], [0.075, 0.5, 0.5]])
    assert module._trimmed_table(table).splitlines() == [
        '0.002           0.5           0.5',
        ' 0.01           0.5           0.5',
        '0.075           0.5           0.5',
    ]
