"""Tests for kernel/summaries/summary_coordinates.py: the number format of the coordinate columns.

summary_coordinates.m formats each coordinate with num2str(x,'%+5.3f    '). num2str prints a negative zero
as a positive one and a complex array whose imaginary parts are all zero as real, so neither '-0.000' nor a
'j' suffix can appear in the table.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import summary_coordinates


def _spin_system(coordinates) -> dict:
    """A one-spin system printing to the console, whose only spin has the given coordinates."""
    return {
        'comp': {'nspins': 1, 'isotopes': ['1H'], 'labels': [None]},
        'inter': {'coordinates': [coordinates]},
        'sys': {'output': 1},
    }


def _row_tokens(capsys) -> list[str]:
    """The words of the spin's row, without report's call-stack prefix."""
    lines = capsys.readouterr().out.splitlines()
    row = [line for line in lines if '1H' in line and 'Spin' not in line][0]
    return row.split(']', 1)[1].split()


def test_a_negative_zero_coordinate_prints_as_a_positive_zero(capsys):
    summary_coordinates(_spin_system(np.array([-0.0, 1.0, 2.0])), 'coordinates')
    assert _row_tokens(capsys) == ['1', '1H', '+0.000', '+1.000', '+2.000']


def test_a_zero_imaginary_complex_coordinate_prints_as_real(capsys):
    summary_coordinates(_spin_system(np.array([1.5 + 0j, 0 + 0j, 0 + 0j])), 'coordinates')
    assert _row_tokens(capsys) == ['1', '1H', '+1.500', '+0.000', '+0.000']


def test_a_real_coordinate_row_is_unchanged(capsys):
    summary_coordinates(_spin_system(np.array([0.5, -1.25, 2.0])), 'coordinates')
    assert _row_tokens(capsys) == ['1', '1H', '+0.500', '-1.250', '+2.000']


def test_the_printout_cannot_tell_a_narrowed_or_negative_zero_coordinate_from_its_plain_twin(capsys):
    """num2str prints each of these as the same number, so the table holds the same characters."""
    summary_coordinates(_spin_system(np.array([1.5, 0.0, 0.0])), 'coordinates')
    plain = capsys.readouterr().out
    for twin in [
        np.array([1.5, -0.0, -0.0]),
        np.array([1.5 + 0j, 0j, 0j]),
        np.array([1.5 + 0j, complex(-0.0, 0.0), 0j]),
    ]:
        summary_coordinates(_spin_system(twin), 'coordinates')
        assert capsys.readouterr().out == plain


def test_a_non_structure_is_refused():
    with pytest.raises(ValueError, match='spin_system must be a structure'):
        summary_coordinates('not a dict', 'coordinates')
