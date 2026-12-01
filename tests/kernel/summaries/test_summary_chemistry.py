"""Rate-table tests for kernel/summaries/summary_chemistry.py.

Examples such as glucose_exsy_a write inter['chem']['rates'] as a nested
Python list — MATLAB gets a matrix for free because its literals are
matrices — and the rate table must print it as it prints a matrix.

Two things are checked here:

  * create() normalises chem.rates at absorption, so every consumer downstream
    receives a matrix rather than having to coerce defensively; and

  * _find_column_major reproduces MATLAB's [rows,cols,vals]=find(...) ORDER.
    find() walks column-major, numpy's nonzero() walks row-major, so a
    row-major walk prints the same numbers in a different sequence.

A column-oriented chem.parts entry is checked as well: summary_chemistry.m
formats num2str(parts{n}(:)'), a row, and summary_chemistry's list of spins
must read the same whatever the orientation of the entry.

Coverage: SCOPE31-PARTIAL — this pins the rate table and the spin list
described above. It is not full coverage of src/spintropy/kernel/summaries/summary_chemistry.py.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.summaries.summary_chemistry import _find_column_major, summary_chemistry


# A two-subsystem exchange matrix, as aziridine_exsy_1.py writes it: a nested
# list, every entry nonzero, so the traversal order is fully observable.
KPLUS, KMINUS = 4.0, 20.0
RATES_LIST = [[-KPLUS, KMINUS], [KPLUS, -KMINUS]]

# MATLAB: [rows,cols,vals]=find([-4 20; 4 -20]) walks down column 1, then
# column 2, giving rows=[1;2;1;2], cols=[1;1;2;2], vals=[-4;4;20;-20].
# Zero-based, as _find_column_major returns them.
MATLAB_FIND_ORDER = [(0, 0, -KPLUS), (1, 0, KPLUS), (0, 1, KMINUS), (1, 1, -KMINUS)]


def test_nested_list_does_not_raise():
    """A nested list, as the examples write the rates, gives MATLAB's find order without raising."""
    assert _find_column_major(RATES_LIST) == MATLAB_FIND_ORDER


def test_column_major_order_matches_matlab_find():
    """numpy nonzero() is row-major; MATLAB find() is column-major."""
    table = _find_column_major(np.array(RATES_LIST))
    assert table == MATLAB_FIND_ORDER

    row_major = [(0, 0, -KPLUS), (0, 1, KMINUS), (1, 0, KPLUS), (1, 1, -KMINUS)]
    assert table != row_major, 'a row-major walk would print MATLAB the rows in the wrong sequence'


def test_sparse_input_agrees_with_dense_and_is_not_densified(monkeypatch):
    """Sparse rate matrices take the same order without a toarray() call."""
    sparse = sps.csr_matrix(np.array(RATES_LIST))

    def explode(*args, **kwargs):
        raise AssertionError('summary_chemistry must not densify a rate matrix')

    monkeypatch.setattr(type(sparse), 'toarray', explode)
    assert _find_column_major(sparse) == MATLAB_FIND_ORDER


def test_zeros_are_skipped_like_find():
    """find() returns only the nonzeros, whatever the matrix shape."""
    assert _find_column_major(np.zeros((3, 3))) == []
    assert _find_column_major(sps.csr_matrix((3, 3))) == []


def test_none_is_empty_like_matlab_empty_matrix():
    """create() stores None where create.m stores []; find([]) is empty."""
    assert _find_column_major(None) == []


def _printed_summary(parts, capsys):
    """What summary_chemistry prints for a system with these chemical subsystems."""
    summary_chemistry({'sys': {'output': 1}, 'chem': {'parts': parts}})
    return capsys.readouterr().out


# Converting a one-element array to an integer is deprecated by numpy and raises
# in later releases, so here it counts as the failure it is about to become.
@pytest.mark.filterwarnings('error::DeprecationWarning')
@pytest.mark.parametrize(
    'parts',
    [
        pytest.param([[0, 1, 2, 3, 4], [5, 6]], id='row_list'),
        pytest.param([np.arange(5), np.arange(5, 7)], id='row_array'),
        pytest.param([[[0], [1], [2], [3], [4]], [[5], [6]]], id='column_list'),
        pytest.param([np.arange(5).reshape(5, 1), np.arange(5, 7).reshape(2, 1)], id='column_array'),
    ],
)
def test_spin_list_is_a_row_whatever_the_orientation_of_the_entry(parts, capsys):
    """Row or column, the spins (1:5) and (6:7) print as the rows `1  2  3  4  5` and `6  7`."""
    printed = _printed_summary(parts, capsys)
    assert 'chemical subsystem 1 contains spins: 1  2  3  4  5\n' in printed
    assert 'chemical subsystem 2 contains spins: 6  7\n' in printed


def test_a_single_column_entry_prints_no_spin_list(capsys):
    """The list is printed only for two or more chemical subsystems."""
    assert _printed_summary([np.arange(5).reshape(5, 1)], capsys) == ''


def test_a_matrix_entry_flattens_column_major(capsys):
    """parts{n}(:)' walks down the columns; numpy's default ravel walks the rows."""
    printed = _printed_summary([np.array([[0, 2], [1, 3]]), [4]], capsys)
    assert 'chemical subsystem 1 contains spins: 1  2  3  4\n' in printed
    assert 'chemical subsystem 2 contains spins: 5\n' in printed


def test_a_column_prints_byte_for_byte_what_its_transpose_prints(capsys):
    """x(:)' does not depend on the orientation of a vector, and keeps its order unsorted."""
    chem_of_rows = {'parts': [[3, 0], [1, 2]], 'rates': np.array(RATES_LIST)}
    chem_of_columns = {'parts': [[[3], [0]], [[1], [2]]], 'rates': np.array(RATES_LIST)}

    summary_chemistry({'sys': {'output': 1}, 'chem': chem_of_rows})
    printed_rows = capsys.readouterr().out
    summary_chemistry({'sys': {'output': 1}, 'chem': chem_of_columns})
    printed_columns = capsys.readouterr().out

    assert printed_columns == printed_rows
    assert 'chemical subsystem 1 contains spins: 4  1\n' in printed_rows


def test_create_normalises_rates_to_a_matrix():
    """chem.rates must reach the spin_system as a matrix, not a list.

    Fixing this at the point of absorption is what keeps every downstream
    consumer (summary_chemistry, kinetics, ...) from having to coerce for
    itself.
    """
    from spintropy import create

    sys_spec = {'isotopes': ['1H', '1H'], 'magnet': 14.1, 'output': 'hush'}
    inter = {
        'zeeman': {'scalar': [0.0, 1.0]},
        'coupling': {'scalar': [[0.0, 0.0], [0.0, 0.0]]},
        'chem': {'parts': [[0], [1]], 'rates': RATES_LIST, 'concs': [KMINUS, KPLUS]},
    }

    spin_system = create(sys_spec, inter)
    rates = spin_system['chem']['rates']

    assert not isinstance(rates, list), 'create() must not leave chem.rates as a Python list'
    assert rates.shape == (2, 2)
    assert rates[0, 1] == pytest.approx(KMINUS)
