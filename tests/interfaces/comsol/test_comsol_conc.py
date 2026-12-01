"""Tests for comsol_conc: concentrations are read onto the mesh, and its two messages go through report().

Target: src/spintropy/interfaces/comsol/comsol_conc.py
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import comsol_conc


def _write_concentrations(path) -> str:
    """A COMSOL text export with two vertices and two substances."""

    # Header lines as the reader skips them, then one row per vertex
    lines = [
        '% Model: demo',
        '% Nodes: 2',
        '% line 3',
        '% line 4',
        '% line 5',
        '% line 6',
        '0.0 0.0 0.0 1.5 2.5',
        '1.0 2.0 0.0 3.5 4.5',
    ]
    file_name = str(path / 'conc.txt')
    with open(file_name, 'w') as handle:
        handle.write('\n'.join(lines) + '\n')
    return file_name


def _spin_system(output) -> dict:
    """A spin system holding the two-vertex mesh of the file."""
    return {'sys': {'output': output}, 'mesh': {'x': np.array([0.0, 1.0]), 'y': np.array([0.0, 2.0])}}


def test_concentrations_are_stored_per_vertex_and_substance(tmp_path) -> None:
    """The concentration matrix has one row per vertex and one column per substance."""
    result = comsol_conc(_spin_system('hush'), _write_concentrations(tmp_path))
    assert np.array_equal(result['mesh']['c'], [[1.5, 2.5], [3.5, 4.5]])


def test_the_messages_are_silent_when_the_spin_system_is_hushed(tmp_path, capsys: pytest.CaptureFixture) -> None:
    """report() honours sys['output'] = 'hush', as the .m's report() does."""
    comsol_conc(_spin_system('hush'), _write_concentrations(tmp_path))
    assert capsys.readouterr().out == ''


def test_the_messages_go_to_the_console_through_report(tmp_path, capsys: pytest.CaptureFixture) -> None:
    """Both messages are printed when output goes to the console."""
    comsol_conc(_spin_system(1), _write_concentrations(tmp_path))
    printed = capsys.readouterr().out
    assert '2 concentration readouts' in printed
    assert 'for 2 substances' in printed


def test_the_messages_follow_a_file_identifier(tmp_path, capsys: pytest.CaptureFixture) -> None:
    """report() writes to the file sys['output'] names, and comsol_conc.m's two messages are report() calls."""
    with open(tmp_path / 'log.txt', 'w') as sink:
        comsol_conc(_spin_system(sink), _write_concentrations(tmp_path))
    assert capsys.readouterr().out == ''
    logged = (tmp_path / 'log.txt').read_text().splitlines()
    assert len(logged) == 2
    assert logged[0].endswith('2 concentration readouts')
    assert logged[1].endswith('for 2 substances')
