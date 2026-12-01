"""Missing-data tests for src/spintropy/examples/kinetics/glucose_exsy_b.py.

glucose_exsy_b.m reads its experimental spectrum with

    load('glucose_expt_b.mat','spec');

so a run without the file stops there, with an error that names the file. The example lets the FileNotFoundError of
demodata_path, which names the file, reach the caller before any figure is drawn. The simulation is replaced by a
stand-in, since what is under test is what happens after it.

Coverage: SCOPE31-PARTIAL -- this pins the example's handling of its data file, with the data and without it. The
physics of the example is checked against MATLAB by the corpus.
"""

from __future__ import annotations

import importlib

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy import atranspose

example = importlib.import_module('spintropy.examples.kinetics.glucose_exsy_b')


@pytest.fixture
def stand_ins(monkeypatch):
    """Replace the simulation and the drawing, and record what reaches plot_2d and spinach_capture."""
    recorded: dict[str, list] = {'plots': [], 'capture': []}
    monkeypatch.setattr(example, 'create', lambda sys, inter: {'sys': sys, 'inter': inter})
    monkeypatch.setattr(example, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(example, 'state', lambda *args: 'rho0')
    monkeypatch.setattr(example, 'liquid', lambda *args: {'cos': np.ones((8, 8)), 'sin': np.zeros((8, 8))})
    monkeypatch.setattr(example, 'apodisation', lambda spin_system, fid, windows: fid)
    monkeypatch.setattr(example, 'keep_rank', lambda matrix, rank: matrix)
    monkeypatch.setattr(example, 'plot_2d', lambda spin_system, spectrum, *args: recorded['plots'].append(spectrum))
    monkeypatch.setattr(example, 'spinach_capture', lambda **captured: recorded['capture'].append(captured))
    monkeypatch.setattr(plt, 'show', lambda: None)
    yield recorded
    plt.close('all')


def test_a_missing_data_file_raises_the_error_that_names_it(stand_ins, monkeypatch, tmp_path):
    """load() in the .m stops at the file it cannot find, before any figure, and nothing is captured."""
    monkeypatch.setattr('spintropy.demodata._DEMODATA_DIR', str(tmp_path))

    with pytest.raises(FileNotFoundError, match='glucose_expt_b.mat'):
        example.glucose_exsy_b()

    assert stand_ins['plots'] == []
    assert stand_ins['capture'] == []


def test_the_data_file_is_read_and_both_spectra_reach_the_plot_and_the_capture(stand_ins, monkeypatch):
    """With the file present, the two contour plots and the capture receive the simulated and the measured spectrum."""
    # The field the .m loads, in the shape of the simulated spectrum, all its values different
    spec = np.arange(1024.0 * 1024.0).reshape(1024, 1024)
    monkeypatch.setattr('scipy.io.loadmat', lambda path: {'spec': spec})

    example.glucose_exsy_b()

    assert len(stand_ins['plots']) == 2
    captured = stand_ins['capture'][0]
    np.testing.assert_array_equal(captured['expt_spec'], atranspose(spec))
    np.testing.assert_array_equal(stand_ins['plots'][1], captured['expt_spec'])
    np.testing.assert_array_equal(stand_ins['plots'][0], captured['spectrum'])
