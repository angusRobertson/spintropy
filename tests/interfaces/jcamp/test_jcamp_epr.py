"""Byte-parity and contract tests for interfaces/jcamp/jcamp_epr.py.

The expected bytes are those MATLAB R2025b's jcamp_epr.m wrote for the same
parameters and arrays, kept as the SHA-256 of each file: field sweeps on an
irregular and on a linspace axis, an ENDOR scan, HYSCORE time and frequency
grids, and one-dimensional time and frequency results.

What is easy to lose: a scan is a row and becomes a column trace, a time or
frequency result is stored [F2,F1], and the number of dimensions comes from a
different parameter for each kind.
"""

from __future__ import annotations

import hashlib

from typing import Any

import numpy as np
import pytest

from spintropy import ft_axis, mlinspace
from spintropy.interfaces.jcamp.jcamp_epr import jcamp_epr

SPIN_SYSTEM = {'inter': {'magnet': 0.33}}
SCALES = [1e-200, 1e-5, 1, 1e5, 1e200]
SCAN = np.array([1 + 2j, -3 + 4j, 5 - 6j, -7 - 8j])
FIELD = {'b_axis': np.array([0.3, 0.31, 0.333, 0.34]), 'mw_freq': 9e9}
HYSCORE = {'sweep': 20e6, 'offset': 0, 'nsteps': [3, 4], 'zerofill': [5, 6]}


def info(**fields):
    emr: dict[str, Any] = {'title': 'EMR result', 'origin': 'Spinach parity', 'owner': 'Public domain', 'filename': ''}
    emr.update({'detection': 'PULSE', 'method': 'ENDOR', 'description': 'Test physical parameters', 'metadata': []})
    emr.update(fields)
    return emr


def lcg_draws(count, skip=0):
    """Draws of the Park-Miller generator, exact in doubles, scaled as the reference run scaled them."""
    state = 19930101
    values = np.zeros(count)
    for n in range(skip + count):
        state = (state * 16807) % 2147483647
        if n >= skip:
            values[n - skip] = (state / 2147483647 - 0.5) * SCALES[(n - skip) % 5]
    return values


def sha256(text):
    return hashlib.sha256(text.encode('ascii')).hexdigest()


def pairs(text):
    """The numeric rows of every table, read without the exporter."""
    rows = []
    active = False
    for line in text.split('\r\n'):
        if line.startswith('##'):
            active = line.startswith(('##XYDATA=', '##XYPOINTS=', '##DATA TABLE='))
        elif active and line != '' and not line.startswith('$$'):
            rows.append([float(item) for item in line.replace(',', ' ').split()])
    return np.array(rows)


class TestTheTextIsWhatMatlabWrote:
    def test_a_field_sweep_on_irregular_coordinates(self):
        text = jcamp_epr(SPIN_SYSTEM, FIELD, SCAN, 'field', info(detection='CW', method='SPECTRUM'))
        assert sha256(text) == '545cd0103771119ae9470a224176f5f1ddefbbd1d79dc4a7a4e53af79210bb29'

    def test_a_field_sweep_on_a_linspace_axis_with_two_named_components(self):
        y = lcg_draws(64)
        parameters = {'b_axis': mlinspace(0.3, 0.36, 64).reshape(1, -1), 'mw_freq': 9.4321e9}
        emr = info(detection='CW', method='SPECTRUM', metadata=[['.MODULATION AMPLITUDE', 1e-4]])
        text = jcamp_epr(SPIN_SYSTEM, parameters, {'absorption': y.reshape(1, -1), 'dispersion': -2 * y}, 'field', emr)
        assert sha256(text) == '353d90331393126c7d1c3573e696daa2c4cac4077fa690ab3e07726008875914'

    def test_an_endor_scan(self):
        parameters = {'n_frq': np.array([-20e6, -2e6, 3e6, 40e6])}
        text = jcamp_epr(SPIN_SYSTEM, parameters, SCAN.real, 'endor', info())
        assert sha256(text) == '342944d28169cd845c2c7444ab0b686d8c9f9ff444175818efc8820e23a3e3f1'

    def test_a_hyscore_time_grid(self):
        values = np.arange(1.0, 13.0).reshape(4, 3, order='F')
        text = jcamp_epr(SPIN_SYSTEM, HYSCORE, values, 'time', info(method='HYSCORE'))
        assert sha256(text) == '811e80f487531c64818681cbeef10da5aabce2dc54db2661db1a5fe810b45371'

    def test_a_hyscore_frequency_grid(self):
        parameters = {'sweep': [20e6, 15e6], 'offset': [0, 1e6], 'nsteps': [3, 4], 'zerofill': [5, 6]}
        values = np.arange(1, 31).reshape(6, 5, order='F') + 1j * np.arange(30, 0, -1).reshape(6, 5, order='F')
        text = jcamp_epr(SPIN_SYSTEM, parameters, values, 'frequency', info(method='HYSCORE'))
        assert sha256(text) == '1bb21e3aaff1df76e10f6b7fbe023e5331d24fe740c13c4ed83c7c74ae274008'

    def test_a_pulse_acquisition(self):
        parameters = {'sweep': 8e6, 'offset': 1e6, 'npoints': 5, 'zerofill': 5}
        fid = np.arange(1, 6) - 1j * np.arange(5, 0, -1)
        text = jcamp_epr(SPIN_SYSTEM, parameters, fid, 'time', info(method='FID'))
        assert sha256(text) == 'a27de8d8b36e093ee70cd2bf8f58a79df0c91ebda31ec04760c1a7a053e05b9d'

    def test_a_processed_spectrum_of_128_points(self):
        parameters = {'sweep': 2.5e8, 'offset': 1e7, 'npoints': 128, 'zerofill': 128}
        spectrum = lcg_draws(128, skip=64).reshape(-1, 1)
        text = jcamp_epr(SPIN_SYSTEM, parameters, spectrum, 'frequency', info(method='SPECTRUM'))
        assert sha256(text) == '6be200e94b05bd1c9d9dc4c073f78a14845d2f939ce194e59aeb1e707bdf2161'

    def test_the_head_of_a_field_sweep_line_by_line(self):
        text = jcamp_epr(SPIN_SYSTEM, FIELD, SCAN, 'field', info(detection='CW', method='SPECTRUM'))
        assert text.split('\r\n')[:14] == [
            '##TITLE=EMR result',
            '##JCAMP-DX=5.01',
            '##DATA TYPE=EMR SIMULATION',
            '##DATA CLASS=NTUPLES',
            '##ORIGIN=Spinach parity',
            '##OWNER=Public domain',
            '##.DETECTION MODE=CW',
            '##.METHOD=SPECTRUM',
            '##.SIMULATION SOURCE=Spinach',
            '##.SIMULATION PARAMETERS=Test physical parameters',
            '##$MODEL FIELD TESLA=0.33000000000000002',
            '##.MICROWAVE FREQUENCY=9000000000',
            '##NTUPLES=EMR SIMULATION',
            '##VAR_NAME=Magnetic field, Signal/REAL, Signal/IMAGINARY, PAGE NUMBER',
        ]


class TestScans:
    def test_a_row_scan_becomes_a_column_trace_on_the_returned_coordinates(self):
        table = pairs(jcamp_epr(SPIN_SYSTEM, FIELD, SCAN, 'field', info(detection='CW', method='SPECTRUM')))
        assert np.array_equal(table[:, 0], np.concatenate([FIELD['b_axis']] * 2))
        assert np.array_equal(table[:, 1], np.concatenate([SCAN.real, SCAN.imag]))

    def test_a_row_is_one_dimensional_or_one_by_n(self):
        emr = info(detection='CW', method='SPECTRUM')
        flat = jcamp_epr(SPIN_SYSTEM, FIELD, SCAN, 'field', emr)
        parameters = {'b_axis': FIELD['b_axis'].reshape(1, -1), 'mw_freq': 9e9}
        wide = jcamp_epr(SPIN_SYSTEM, parameters, SCAN.reshape(1, -1), 'field', emr)
        assert flat == wide

    def test_the_field_sweep_records_the_microwave_frequency_before_the_caller_s_records(self):
        emr = info(detection='CW', method='SPECTRUM', metadata=[['$NOTE', 'kept']])
        text = jcamp_epr(SPIN_SYSTEM, FIELD, SCAN.real, 'field', emr)
        assert '##.MICROWAVE FREQUENCY=9000000000\r\n##$NOTE=kept\r\n' in text
        assert '##XUNITS=TESLA\r\n' in text and '##XLABEL=Magnetic field\r\n' in text
        assert emr['metadata'] == [['$NOTE', 'kept']]

    def test_an_endor_scan_keeps_signed_coordinates_and_records_no_microwave_frequency(self):
        parameters: dict[str, Any] = {'n_frq': np.array([-20e6, -2e6, 3e6, 40e6]), 'mw_freq': 9e9}
        text = jcamp_epr(SPIN_SYSTEM, parameters, SCAN.real, 'endor', info())
        assert '.MICROWAVE FREQUENCY' not in text
        assert '##XUNITS=HERTZ\r\n' in text and '##XLABEL=RF frequency\r\n' in text
        assert np.array_equal(pairs(text), np.column_stack([parameters['n_frq'], SCAN.real]))

    @pytest.mark.parametrize('kind, name', [('field', 'b_axis'), ('endor', 'n_frq')])
    @pytest.mark.parametrize(
        'axis',
        [
            np.arange(4),
            np.arange(4.0).reshape(-1, 1),
            np.zeros(0),
            np.array([0.3, np.nan, 0.32, 0.33]),
            np.array([0.3, np.inf, 0.32, 0.33]),
            np.arange(4.0) + 0j,
            [0.3, 0.31, 0.32, 0.33],
        ],
    )
    def test_the_scan_coordinate_is_a_non_empty_finite_real_floating_point_row(self, kind, name, axis):
        with pytest.raises(ValueError, match='the scan coordinate must be a non-empty finite real floating-point row'):
            jcamp_epr(SPIN_SYSTEM, {name: axis, 'mw_freq': 9e9}, SCAN.real, kind, info())

    @pytest.mark.parametrize(
        'signal', [np.array([[1.0], [2.0], [3.0], [4.0]]), np.arange(3.0), np.arange(4), [1.0, 2.0, 3.0, 4.0], None]
    )
    def test_a_scan_signal_is_a_floating_point_row_matching_the_coordinate(self, signal):
        with pytest.raises(ValueError, match='scan signals must be floating-point rows matching the scan coordinate'):
            jcamp_epr(SPIN_SYSTEM, FIELD, signal, 'field', info(detection='CW', method='SPECTRUM'))

    def test_every_named_scan_is_checked(self):
        signal = {'a': np.arange(4.0), 'b': np.arange(5.0)}
        with pytest.raises(ValueError, match='scan signals must be floating-point rows matching the scan coordinate'):
            jcamp_epr(SPIN_SYSTEM, FIELD, signal, 'field', info(detection='CW', method='SPECTRUM'))


class TestTimeAndFrequency:
    def test_a_two_dimensional_time_grid_is_stored_f2_by_f1(self):
        values = np.arange(12.0).reshape(4, 3)
        text = jcamp_epr(SPIN_SYSTEM, HYSCORE, values, 'time', info(method='HYSCORE'))
        assert (
            '##VAR_NAME=F2 time, F1 time, Signal\r\n' in text and '##UNITS=SECOND, SECOND, ARBITRARY UNITS\r\n' in text
        )
        table = pairs(text)
        assert np.array_equal(table[:, 0], np.concatenate([np.arange(4) / 20e6] * 3))
        assert np.array_equal(table[:, 1], values.reshape(-1, order='F'))

    def test_a_two_dimensional_frequency_grid_uses_ft_axis_with_physical_parameters(self):
        parameters = {'sweep': [20e6, 15e6], 'offset': [0, 1e6], 'zerofill': [5, 6]}
        values = np.arange(30.0).reshape(6, 5)
        text = jcamp_epr(SPIN_SYSTEM, parameters, values, 'frequency', info(method='HYSCORE'))
        assert '##VAR_NAME=F2 frequency, F1 frequency, Signal\r\n' in text
        assert '##UNITS=HERTZ, HERTZ, ARBITRARY UNITS\r\n' in text
        assert '##PAGE=X2=' + '%.17G' % ft_axis(0, 20e6, 5)[1] + '\r\n' in text
        table = pairs(text)
        assert np.array_equal(table[:, 0], np.concatenate([ft_axis(1e6, 15e6, 6)] * 5))

    def test_the_dimension_count_of_a_time_result_is_npoints_and_nsteps_only_without_it(self):
        fid = np.arange(1.0, 6.0)
        parameters = {'sweep': 8e6, 'npoints': 5, 'nsteps': [3, 4]}
        assert '##XLABEL=F1 time\r\n' in jcamp_epr(SPIN_SYSTEM, parameters, fid, 'time', info(method='FID'))
        del parameters['npoints']
        with pytest.raises(ValueError, match='neither a column \\(N, 1\\) nor a row \\(1, N\\)'):
            jcamp_epr(SPIN_SYSTEM, parameters, fid, 'time', info(method='FID'))
        text = jcamp_epr(SPIN_SYSTEM, parameters, np.ones((4, 3)), 'time', info(method='HYSCORE'))
        assert '##VAR_NAME=F2 time, F1 time, Signal\r\n' in text

    def test_the_dimension_count_of_a_frequency_result_is_zerofill(self):
        parameters = {'sweep': 8e6, 'offset': 1e6, 'npoints': [4, 4], 'zerofill': 8}
        text = jcamp_epr(SPIN_SYSTEM, parameters, np.arange(1.0, 6.0), 'frequency', info(method='SPECTRUM'))
        assert '##XLABEL=F1 frequency\r\n' in text and '##XUNITS=HERTZ\r\n' in text
        assert np.array_equal(pairs(text)[:, 0], ft_axis(1e6, 8e6, 5))

    def test_a_time_result_needs_no_offset(self):
        text = jcamp_epr(SPIN_SYSTEM, {'sweep': 8e6, 'npoints': 5}, np.arange(1.0, 6.0), 'time', info(method='FID'))
        assert np.array_equal(pairs(text)[:, 0], np.arange(5) / 8e6)

    def test_a_one_dimensional_array_with_two_dimensions_is_refused(self):
        parameters = {'sweep': 8e6, 'offset': 0, 'zerofill': [4, 4]}
        with pytest.raises(ValueError, match='a signal with two dimensions must have both'):
            jcamp_epr(SPIN_SYSTEM, parameters, np.ones(4), 'frequency', info(method='HYSCORE'))

    def test_a_single_column_with_two_dimensions_is_refused_by_the_writer(self):
        with pytest.raises(ValueError, match='page x/y must be equally sized real floating-point columns'):
            jcamp_epr(SPIN_SYSTEM, HYSCORE, np.ones((4, 1)), 'time', info(method='HYSCORE'))


class TestRefusals:
    @pytest.mark.parametrize('kind', ['Field', 'cw', '', None, 5])
    def test_the_kind(self, kind):
        with pytest.raises(ValueError, match='parameters must be a dict and kind field, endor, time, or frequency'):
            jcamp_epr(SPIN_SYSTEM, FIELD, SCAN, kind, info())

    def test_the_parameters_are_a_dict(self):
        with pytest.raises(ValueError, match='parameters must be a dict and kind field, endor, time, or frequency'):
            jcamp_epr(SPIN_SYSTEM, [0.3, 0.4], SCAN, 'field', info())

    def test_an_empty_component_dict(self):
        with pytest.raises(ValueError, match='signal must be a non-empty dict of components'):
            jcamp_epr(SPIN_SYSTEM, FIELD, {}, 'field', info())

    @pytest.mark.parametrize('count', [[1, 2, 3], []])
    def test_one_or_two_dimensions(self, count):
        with pytest.raises(ValueError, match='time/frequency EPR arrays must have one or two physical dimensions'):
            jcamp_epr(SPIN_SYSTEM, {'sweep': 8e6, 'npoints': count}, np.ones((2, 2, 2)), 'time', info(method='FID'))

    @pytest.mark.parametrize(
        'sweep', ['wide', [8e6, 8e6, 8e6], [], 0, -8e6, [8e6, 0], np.inf, np.nan, 8e6j, True, None]
    )
    def test_the_sweep(self, sweep):
        parameters = {'sweep': sweep, 'nsteps': [3, 4]}
        with pytest.raises(ValueError, match='sweep must have one positive finite real width per dimension'):
            jcamp_epr(SPIN_SYSTEM, parameters, np.ones((4, 3)), 'time', info(method='HYSCORE'))

    @pytest.mark.parametrize('offset', ['centre', [0, 0, 0], [], np.inf, 1j, None])
    def test_the_offset(self, offset):
        parameters = {'sweep': 8e6, 'offset': offset, 'zerofill': [4, 4]}
        with pytest.raises(ValueError, match='offset must have one finite real value per dimension'):
            jcamp_epr(SPIN_SYSTEM, parameters, np.ones((4, 4)), 'frequency', info(method='HYSCORE'))

    @pytest.mark.parametrize('signal', [np.arange(5), np.zeros(0), [1.0, 2.0], None])
    def test_a_component_is_a_non_empty_floating_point_array(self, signal):
        with pytest.raises(ValueError, match='signal components must be non-empty floating-point arrays'):
            jcamp_epr(SPIN_SYSTEM, {'sweep': 8e6, 'npoints': 5}, signal, 'time', info(method='FID'))

    @pytest.mark.parametrize('shape, zerofill', [((2,), 2), ((2, 4), [4, 4]), ((4, 2), [4, 4]), ((4, 1), [4, 4])])
    def test_a_frequency_dimension_of_fewer_than_three_points(self, shape, zerofill):
        parameters = {'sweep': 8e6, 'offset': 0, 'zerofill': zerofill}
        with pytest.raises(ValueError, match='frequency dimensions require at least three points'):
            jcamp_epr(SPIN_SYSTEM, parameters, np.ones(shape), 'frequency', info(method='SPECTRUM'))

    def test_the_metadata_dict_is_checked_by_jcamp_signal(self):
        emr = info()
        del emr['description']
        with pytest.raises(ValueError, match='info must contain ownership, filename, detection, method'):
            jcamp_epr(SPIN_SYSTEM, {'sweep': 8e6, 'npoints': 5}, np.arange(1.0, 6.0), 'time', emr)


class TestTheFile:
    def test_a_file_name_writes_the_returned_text(self, tmp_path):
        target = tmp_path / 'scan.jdx'
        emr = info(detection='CW', method='SPECTRUM', filename=str(target))
        text = jcamp_epr(SPIN_SYSTEM, FIELD, SCAN, 'field', emr)
        assert target.read_bytes() == text.encode('ascii')
