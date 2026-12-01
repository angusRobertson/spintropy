"""Tests for spinach2hiper: the CSV it writes reads byte for byte as MATLAB's writetable writes it on Linux.

Target: src/spintropy/interfaces/hiper/spinach2hiper.py

Measured on MATLAB R2025b: writetable writes a double with 15 significant digits
and no trailing zeros ('0', '25.5', '5.72957795130823') and ends each line with a
line feed.
"""

from __future__ import annotations

import numpy as np

from spintropy import spinach2hiper


def test_the_csv_is_written_with_fifteen_significant_digits_and_line_feeds(tmp_path) -> None:
    """Values go out as %.15g and rows end in a line feed, not a carriage return and line feed."""
    stem = str(tmp_path / 'pulse')
    spinach2hiper(stem, np.array([25.0, 25.5]), np.array([0.1, 1.0 / 3.0]), 0.0, 1e-9)
    raw = (tmp_path / 'pulse.csv').read_bytes()
    assert b'\r' not in raw
    lines = raw.decode().split('\n')
    assert lines[0] == 'time_ns,freq_MHz,phase_deg,amplitude'
    assert lines[1] == '0,0,5.72957795130823,25'
    assert lines[2] == '1,0,19.0985931710274,25.5'
    assert lines[3] == ''


def test_large_and_small_amplitudes_read_as_writetable_wrote_them(tmp_path) -> None:
    """The fourth column of each row is what writetable wrote for that double on R2025b."""
    stem = str(tmp_path / 'pulse')
    amplitudes = np.array([1e-05, 1e20, 1e15, 123456789012345678.0])
    spinach2hiper(stem, amplitudes, np.zeros(4), 0.0, 1e-9)
    lines = (tmp_path / 'pulse.csv').read_text().split('\n')
    assert lines[1:5] == ['0,0,0,1e-05', '1,0,0,1e+20', '2,0,0,1e+15', '3,0,0,1.23456789012346e+17']
