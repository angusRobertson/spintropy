"""
Every loader of a grid goes through matload.

scipy.io.loadmat without mat_dtype returns integer-valued columns as uint8, where
MATLAB's load returns double, and numpy's cos of uint8 is float16. Every stored value
in such a column is 0 or 1 today, so this is a guard on the loader and not on a number.

Target: src/spintropy/matlab/matload.py
"""

from __future__ import annotations

from pathlib import Path

import pytest
import spintropy

PACKAGE = Path(spintropy.__file__).parent
LOADERS = [
    'kernel/contexts/powder.py',
    'kernel/contexts/singlerot.py',
    'kernel/contexts/doublerot.py',
    'kernel/contexts/floquet.py',
    'experiments/eqmag.py',
    'experiments/fieldsweep.py',
    'experiments/hyperpol/masdnp.py',
    'kernel/optimcon/mas_drifts.py',
    'examples/fundamentals/quadratures/grid_diagrams.py',
    'examples/fundamentals/quadratures/grid_leb_vs_etc.py',
    'examples/giant_spin/nuclear_relaxation_1.py',
]


@pytest.mark.parametrize('loader', LOADERS)
def test_a_grid_loader_calls_matload_and_not_loadmat(loader):
    source = (PACKAGE / loader).read_text()
    assert 'matload(' in source
    assert 'loadmat(' not in source
