"""Contract tests for examples/fundamentals/clebsch_gordan/cg_test_large.py.

The example checks `clebsch_gordan()` against a table of 10,000
Clebsch-Gordan coefficients with large quantum numbers, up to several
hundred, which Mathematica computed in arbitrary precision. For each row it
computes the coefficient from the row's first six columns, `L,M,L1,M1,L2,M2`,
compares it with the seventh, and raises as soon as the two differ by 2*eps
or more. Running the whole table is the example corpus's job, so these tests
run the example on the first rows of the shipped table, handed to it by a
stand-in `loadmat`, with a spy on `clebsch_gordan` and `spinach_capture`
replaced by a recorder.

Most rows of the table give a difference of exactly zero, so a capture of
any of them would read like the last row's. One run therefore has the spy
return, for each row's quantum numbers, Mathematica's own value, and for the
last row's the next float above it: there the last row's difference is the
only one that is not zero, whatever order the rows are run in. The other
runs call the real `clebsch_gordan`.

What each check fails on:

- **The loop index is not an output.** After `for n=1:size(cg_test_table,1)`
  MATLAB's `n` is the number of rows, and after `for n in range(...)`
  Python's is one less, so a captured index compares the two languages' loop
  conventions and not the coefficients. Only `difference` is recorded.
- **The captured difference is the last row's**, as MATLAB's `difference` is
  after its loop, and with the real coefficients it is below 2*eps.
- **Every row is computed, in order, from its own first six columns**, and
  compared with its own seventh.
- **A row that disagrees with the table raises**, with the difference and
  FAIL in the message, and nothing is captured.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.io import loadmat

import spintropy.examples.fundamentals.clebsch_gordan.cg_test_large as module
from spintropy import clebsch_gordan
from spintropy.demodata import demodata_path

# The table the example ships with
TABLE_FILE = 'cg_test_table_large.mat'

# How many of its rows the example is run on
ROWS = 25

# The example's pass threshold: 2*eps, as in the .m
THRESHOLD = 2 * np.finfo(float).eps


def shipped_rows():
    """The first ROWS rows of the shipped table: six quantum numbers, then Mathematica's coefficient."""
    return loadmat(demodata_path('mat', TABLE_FILE))['cg_test_table'][:ROWS].copy()


def marked_coefficients(table):
    """Mathematica's coefficient for each row's quantum numbers, the last row's moved up to the next float."""
    coefficients = {tuple(row[:6]): row[6] for row in table}
    last_row = tuple(table[-1, :6])
    coefficients[last_row] = np.nextafter(coefficients[last_row], np.inf)
    return coefficients


def install_stand_ins(patcher, table, coefficients=None):
    """Hand the example `table` in place of the shipped one, and return the record of what it did.

    The record holds the path the example asked `loadmat` for, the arguments
    of every `clebsch_gordan` call, and every capture. Each call goes to the
    real `clebsch_gordan`, unless `coefficients` gives what a call returns for
    each row's quantum numbers.
    """
    record: dict = {'paths': [], 'calls': [], 'captures': []}

    def fake_loadmat(path):
        record['paths'].append(str(path))
        return {'cg_test_table': np.array(table, copy=True)}

    def spy_clebsch_gordan(*args):
        record['calls'].append(args)
        if coefficients is None:
            return clebsch_gordan(*args)
        return coefficients[tuple(args)]

    def fake_capture(**outputs):
        record['captures'].append(dict(outputs))

    patcher.setattr(module, 'loadmat', fake_loadmat)
    patcher.setattr(module, 'clebsch_gordan', spy_clebsch_gordan)
    patcher.setattr(module, 'spinach_capture', fake_capture)
    return record


@pytest.fixture(scope='module')
def real_run():
    """One run of the example over the first ROWS rows of the shipped table, with the real coefficients."""
    table = shipped_rows()
    with pytest.MonkeyPatch.context() as patcher:
        record = install_stand_ins(patcher, table)
        module.cg_test_large()
    return table, record


@pytest.fixture(scope='module')
def marked_run():
    """One run over the same rows in which only the last row's difference is not zero."""
    table = shipped_rows()
    with pytest.MonkeyPatch.context() as patcher:
        record = install_stand_ins(patcher, table, marked_coefficients(table))
        module.cg_test_large()
    return table, record


class TestWhatIsCaptured:
    """The example declares the last row's difference as its result, and not its loop index."""

    def test_the_capture_is_made_once(self, real_run):
        _, record = real_run
        assert len(record['captures']) == 1

    def test_only_the_difference_is_captured(self, real_run):
        _, record = real_run
        assert set(record['captures'][0]) == {'difference'}

    def test_the_captured_difference_is_the_last_rows(self, marked_run):
        table, record = marked_run
        captured = record['captures'][0]['difference']
        assert captured == abs(table[-1, 6] - marked_coefficients(table)[tuple(table[-1, :6])])
        assert captured > 0.0

    def test_the_real_last_difference_is_captured_below_the_threshold(self, real_run):
        table, record = real_run
        captured = record['captures'][0]['difference']
        assert captured == abs(table[-1, 6] - clebsch_gordan(*table[-1, :6]))
        assert captured < THRESHOLD


class TestWhatTheLoopDoes:
    """Each row's coefficient is computed from its own quantum numbers."""

    def test_the_example_reads_the_large_table(self, real_run):
        _, record = real_run
        assert len(record['paths']) == 1
        assert record['paths'][0].endswith(TABLE_FILE)

    def test_every_row_is_computed_in_order_from_its_first_six_columns(self, real_run):
        table, record = real_run
        assert len(record['calls']) == ROWS
        for arguments, row in zip(record['calls'], table):
            assert np.array_equal(np.array(arguments, dtype=float), row[:6])

    def test_the_rows_run_have_distinct_quantum_numbers(self, real_run):
        """Guard on the premise: the stand-in's coefficients, keyed by quantum numbers, are one per row."""
        table, _ = real_run
        assert len({tuple(row[:6]) for row in table}) == ROWS

    def test_every_row_run_agrees_with_mathematica(self, real_run):
        """Guard on the premise: each row the example is run on passes its threshold."""
        table, _ = real_run
        for row in table:
            assert abs(row[6] - clebsch_gordan(*row[:6])) < THRESHOLD


class TestADisagreementRaises:
    """`error([num2str(difference) ' - FAIL'])` stops the example at the first row that disagrees."""

    def test_a_row_off_by_a_billionth_raises_before_anything_is_captured(self, monkeypatch):
        table = shipped_rows()[:5]
        table[2, 6] += 1e-9
        record = install_stand_ins(monkeypatch, table)
        with pytest.raises(RuntimeError, match=' - FAIL$'):
            module.cg_test_large()
        assert len(record['calls']) == 3
        assert record['captures'] == []


class TestTheCaptureDoesNotDependOnTheLoopCount:
    """An identity that holds whatever the loop's base: running the last row twice changes nothing captured."""

    def test_a_table_of_one_row_and_of_that_row_twice_capture_the_same(self, monkeypatch):
        one_row = shipped_rows()[-1:]
        two_rows = np.vstack([one_row, one_row])
        captures = []
        for table in (one_row, two_rows):
            record = install_stand_ins(monkeypatch, table)
            module.cg_test_large()
            captures.append(record['captures'][0])
        assert set(captures[0]) == set(captures[1])
        for key in captures[0]:
            assert np.array_equal(np.asarray(captures[0][key]), np.asarray(captures[1][key]))
