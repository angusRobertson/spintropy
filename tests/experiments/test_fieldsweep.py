"""
The grid load of fieldsweep.

Target: src/spintropy/experiments/fieldsweep.py
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import scipy.io

from spintropy import basis, create, matload
from spintropy.experiments import fieldsweep as fieldsweep_module


class _GridLoaded(Exception):
    """Stops the experiment at its grid load."""


def test_the_grid_is_loaded_through_matload_as_float64_columns(monkeypatch, tmp_path):
    """The grid columns are doubles, as MATLAB's load returns them, and keep the stored values."""
    loaded = []

    def recording_matload(path):
        loaded.append((path, matload(path)))
        raise _GridLoaded

    monkeypatch.setattr(fieldsweep_module, 'matload', recording_matload)
    monkeypatch.setattr(fieldsweep_module, '_grumble', lambda spin_system, parameters: None)
    sys_spec = {
        'magnet': 0.33,
        'isotopes': ['E'],
        'output': 'hush',
        'disable': ['hygiene'],
        'parallel': ['processes', 1],
        'parprops': [],
        'scratch': str(tmp_path),
        'enable': [],
    }
    inter = {'zeeman': {'matrix': [np.diag([2.0, 2.0, 2.2])]}}
    spin_system = basis(create(sys_spec, inter), {'formalism': 'zeeman-hilb', 'approximation': 'none'})

    with pytest.raises(_GridLoaded):
        fieldsweep_module.fieldsweep(
            spin_system,
            {'grid': 'leb_2ang_rank_11', 'window': [0.3, 0.4], 'npoints': 64, 'spins': ['E'], 'mw_freq': 9.5e9},
        )

    path, grid = loaded[0]
    assert os.path.basename(path).startswith('leb_2ang_rank_11')
    for column in ('alphas', 'betas', 'gammas', 'weights'):
        assert grid[column].dtype == np.float64
    assert np.array_equal(grid['alphas'], scipy.io.loadmat(path)['alphas'])
