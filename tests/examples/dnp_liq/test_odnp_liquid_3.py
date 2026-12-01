"""Tests for examples/dnp_liq/odnp_liquid_3.py: the answer stays complex.

`dnp_freq_scan` returns a complex column, and MATLAB promotes the preallocated `answer` when one is assigned into it,
so its capture of `answer` is complex. A numpy buffer never promotes: a column assigned into a real one loses its
imaginary part. The steady-state solves cost half a minute and are tested elsewhere, so `liquid` and the housekeeping
around it are stand-ins here, and what is pinned is what the example does with the columns. One test runs the first
field's real solve, which takes under a second, and reads it against elements of MATLAB's answer.

Coverage: PARTIAL - this pins the storage of `answer`, not the physics of the example.
"""

from __future__ import annotations

import warnings
from unittest import mock

import numpy as np
import pytest

from spintropy.examples.dnp_liq import odnp_liquid_3 as module

NUMBER_OF_OFFSETS = 512
NUMBER_OF_FIELDS = 64


@pytest.fixture
def run_the_example(monkeypatch):
    """Runs the example with `liquid` returning `column(n)` at the n-th field, and stand-ins for the figure, its axes
    and its colour bar; gives the captured and plotted arrays."""

    def run(column):
        fields = []
        captured = {}
        plot = mock.MagicMock()
        axes = mock.MagicMock()
        plot.gca.return_value = axes

        def fake_create(system, interactions):
            fields.append(system['magnet'])
            return {'field_index': len(fields) - 1}

        def fake_liquid(spin_system, sequence, parameters, mode):
            assert sequence is module.dnp_freq_scan
            assert mode == 'esr'
            return column(spin_system['field_index'])

        monkeypatch.setattr(module, 'create', fake_create)
        monkeypatch.setattr(module, 'basis', lambda spin_system, basis_spec: spin_system)
        monkeypatch.setattr(module, 'state', lambda *arguments: None)
        monkeypatch.setattr(module, 'operator', lambda *arguments: None)
        monkeypatch.setattr(module, 'liquid', fake_liquid)
        monkeypatch.setattr(module, 'spinach_capture', lambda **keys: captured.update(keys))
        monkeypatch.setattr(module, 'plt', plot)
        monkeypatch.setattr(module, 'kfigure', mock.MagicMock())
        monkeypatch.setattr(module, 'kcolourbar', mock.MagicMock())
        module.odnp_liquid_3()
        return captured['answer'], axes.imshow.call_args.args[0], fields

    return run


def _complex_column(n):
    """A column distinct in every field, offset and part."""
    offsets = np.arange(NUMBER_OF_OFFSETS, dtype=float)
    return (n + 1.0) * offsets + 1j * (n + 2.0) * offsets


def test_a_columns_imaginary_part_reaches_the_capture(run_the_example):
    answer, _, _ = run_the_example(_complex_column)
    assert answer.shape == (NUMBER_OF_OFFSETS, NUMBER_OF_FIELDS)
    assert np.iscomplexobj(answer)
    for n in range(NUMBER_OF_FIELDS):
        np.testing.assert_array_equal(answer[:, n], _complex_column(n))


def test_a_real_columns_values_are_unchanged(run_the_example):
    answer, _, _ = run_the_example(lambda n: _complex_column(n).real)
    for n in range(NUMBER_OF_FIELDS):
        np.testing.assert_array_equal(answer[:, n].real, _complex_column(n).real)
    assert not np.any(answer.imag)


def test_the_plot_draws_the_real_part(run_the_example):
    answer, drawn, _ = run_the_example(_complex_column)
    assert not np.iscomplexobj(drawn)
    np.testing.assert_array_equal(drawn, answer.real)


def test_the_columns_follow_the_field_grid(run_the_example):
    _, _, fields = run_the_example(_complex_column)
    np.testing.assert_array_equal(fields, np.linspace(1, 10, NUMBER_OF_FIELDS))


def test_one_real_solve_reaches_the_answer_whole(monkeypatch):
    """The first field's real `liquid`, with zeros for the other 63: no column is cast, and it holds MATLAB's values."""
    real_liquid = module.liquid
    real_create = module.create
    real_basis = module.basis
    captured = {}
    built = {}
    calls = []

    def first_create(system, interactions):
        if 'create' not in built:
            built['create'] = real_create(system, interactions)
        return built['create']

    def first_basis(spin_system, basis_spec):
        if 'basis' not in built:
            built['basis'] = real_basis(spin_system, basis_spec)
        return built['basis']

    def first_liquid(spin_system, sequence, parameters, mode):
        calls.append(mode)
        if len(calls) == 1:
            return real_liquid(spin_system, sequence, parameters, mode)
        return np.zeros(NUMBER_OF_OFFSETS, dtype=complex)

    monkeypatch.setattr(module, 'create', first_create)
    monkeypatch.setattr(module, 'basis', first_basis)
    monkeypatch.setattr(module, 'liquid', first_liquid)
    monkeypatch.setattr(module, 'spinach_capture', lambda **keys: captured.update(keys))
    monkeypatch.setattr(module, 'plt', mock.MagicMock())
    monkeypatch.setattr(module, 'kfigure', mock.MagicMock())
    monkeypatch.setattr(module, 'kcolourbar', mock.MagicMock())

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        module.odnp_liquid_3()

    # A cast of a complex column into a real buffer is what numpy warns about
    assert [w for w in seen if type(w.message).__name__ == 'ComplexWarning'] == []
    assert np.iscomplexobj(captured['answer'])

    # These are elements of `answer(:,1)` in MATLAB's run of the example, and its imaginary parts are below 3e-17
    matlab_column = {
        0: 6.276869151090705e-07,
        100: -2.5815815756809995e-05,
        255: 1.2416632314727634e-06,
        256: 1.241465635986061e-06,
        400: -9.159254415584933e-06,
        426: -0.00016472488744847657,
        511: 5.634637206514704e-07,
    }
    for index, value in matlab_column.items():
        assert captured['answer'][index, 0].real == pytest.approx(value, rel=1e-8, abs=1e-15)
    assert np.max(np.abs(captured['answer'][:, 0].imag)) < 1e-15
