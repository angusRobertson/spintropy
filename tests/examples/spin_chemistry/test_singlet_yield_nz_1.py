"""Tests for examples/spin_chemistry/singlet_yield_nz_1.py: the two printed tables.

The .m prints each table with `num2str([...],'%14.6g')`. With a format string,
MATLAB R2025b, measured, returns a character matrix without the leading blank
columns that every row shares. The cage calculation is replaced by a stand-in
and the printed rows are read.

Coverage: PARTIAL -- the printed tables only.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.spin_chemistry.singlet_yield_nz_1 as module


@pytest.fixture
def tables(monkeypatch, capsys):
    """Run the example with a constant point calculation; return the field table and the drain table."""
    monkeypatch.setattr(module, '_cage_pair', lambda field, k_cage, tau_c, theory: 0.5)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    module.singlet_yield_nz_1()
    plt.close('all')
    lines = capsys.readouterr().out.splitlines()
    return lines[1:16], lines[17:22]


def test_the_field_table_has_fifteen_rows_and_the_drain_table_five(tables):
    assert [len(table) for table in tables] == [15, 5]


def test_the_drain_table_starts_at_its_widest_number(tables):
    # The drain rates are five characters wide at most, so no row keeps a leading blank
    drains = tables[1]
    assert drains[0].startswith('1e+06')
    assert all(not row.startswith(' ') for row in drains)


def test_the_field_table_is_trimmed_to_its_widest_number(tables):
    # The widest field is ten characters wide, so four of the fourteen blanks go and some rows keep the rest
    fields = tables[0]
    assert min(len(row) - len(row.lstrip(' ')) for row in fields) == 0
    assert fields[0] == f'{0.0005:14.6g}'[4:] + f'{0.5:14.6g}' + f'{0.5:14.6g}'


def test_the_trimmed_table_is_what_matlab_prints():
    # The character matrix R2025b returned for num2str([0.002 0.5 0.5; 0.01 0.5 0.5; 0.075 0.5 0.5],'%14.6g')
    table = np.array([[0.002, 0.5, 0.5], [0.01, 0.5, 0.5], [0.075, 0.5, 0.5]])
    assert module._trimmed_table(table).splitlines() == [
        '0.002           0.5           0.5',
        ' 0.01           0.5           0.5',
        '0.075           0.5           0.5',
    ]
