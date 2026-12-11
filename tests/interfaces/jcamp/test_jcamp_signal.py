"""Byte-parity and contract tests for interfaces/jcamp/jcamp_signal.py.

jcamp_signal names the simulated method and the model field, hands the arrays
to jcamp_grid, and the blocks to jcamp_export. The expected bytes are those
MATLAB R2025b's jcamp_signal.m wrote for the same axes and arrays: a
non-uniform complex delay trace, a complex two-dimensional map, and a real
three-dimensional map with two named components. They are kept as the SHA-256
of each file.
"""

from __future__ import annotations

import hashlib

from typing import Any

import numpy as np
import pytest

from spintropy import mlinspace
from spintropy.interfaces.jcamp.jcamp_signal import jcamp_signal

SPIN_SYSTEM = {'inter': {'magnet': 0.33}}
SCAN = np.array([1 + 2j, -3 + 4j, 5 - 6j, -7 - 8j])
DELAYS = np.array([0, 1e-8, 4e-8, 9e-8])


def info(**fields):
    emr: dict[str, Any] = {'title': 'EMR result', 'origin': 'Spinach parity', 'owner': 'Public domain', 'filename': ''}
    emr.update({'detection': 'PULSE', 'method': 'ELDOR', 'description': 'Test physical parameters', 'metadata': []})
    emr.update(fields)
    return emr


def lcg_after(state, skip):
    """The Park-Miller generator, exact in doubles, after a number of draws."""

    def draw():
        nonlocal state
        state = (state * 16807) % 2147483647
        return state / 2147483647

    for _ in range(skip):
        draw()
    return draw


def sha256(text):
    return hashlib.sha256(text.encode('ascii')).hexdigest()


class TestTheTextIsWhatMatlabWrote:
    def test_a_non_uniform_delay_axis(self):
        text = jcamp_signal(SPIN_SYSTEM, [DELAYS], SCAN, ['SECOND'], ['DEER delay'], info())
        assert sha256(text) == '75f6275cdaa97da739fdc3c459602dbadb2be5b3654dc219306915b65bdea21b'

    def test_a_complex_map_of_two_dimensions(self):
        draw = lcg_after(19930101, 64 + 128)
        values = np.zeros(15, dtype=complex)
        for n in range(15):
            real = (draw() - 0.5) * 10
            values[n] = complex(real, (draw() - 0.5) * 1e-3)
        values = values.reshape(5, 3, order='F')
        axes = [mlinspace(0, 1e-6, 5), np.array([10.0, 20.0, 45.0])]
        names = ['Echo time', 'Rotation angle']
        text = jcamp_signal(SPIN_SYSTEM, axes, values, ['SECOND', 'DEGREE'], names, info(method='GONIOMETER'))
        assert sha256(text) == '0645fe27c0fc85330f9a520fdfd1e84b7a1020b953edee7a9e5904467727f38f'

    def test_a_real_map_of_three_dimensions_with_two_named_components(self):
        signal = {
            'first': (np.arange(1, 25) / 7).reshape(2, 3, 4, order='F'),
            'second': (np.arange(24, 0, -1) * np.pi).reshape(2, 3, 4, order='F'),
        }
        axes = [np.array([0.1, 0.2]), np.array([1.0, 2.0, 4.0]), np.array([0.0, 1.0, 2.0, 3.0])]
        units = ['TESLA', 'KELVIN', 'WATT']
        names = ['Field', 'Temperature', 'Power']
        text = jcamp_signal(SPIN_SYSTEM, axes, signal, units, names, info(method='IMAGING'))
        assert sha256(text) == 'e7716e95efb1d011ed83d9212681589ad9215825392917decd5fb40f9296df95'

    def test_the_head_of_the_delay_trace_line_by_line(self):
        text = jcamp_signal(SPIN_SYSTEM, [DELAYS], SCAN, ['SECOND'], ['DEER delay'], info())
        assert text.split('\r\n')[:13] == [
            '##TITLE=EMR result',
            '##JCAMP-DX=5.01',
            '##DATA TYPE=EMR SIMULATION',
            '##DATA CLASS=NTUPLES',
            '##ORIGIN=Spinach parity',
            '##OWNER=Public domain',
            '##.DETECTION MODE=PULSE',
            '##.METHOD=ELDOR',
            '##.SIMULATION SOURCE=Spinach',
            '##.SIMULATION PARAMETERS=Test physical parameters',
            '##$MODEL FIELD TESLA=0.33000000000000002',
            '##NTUPLES=EMR SIMULATION',
            '##VAR_NAME=DEER delay, Signal/REAL, Signal/IMAGINARY, PAGE NUMBER',
        ]


class TestMetadata:
    def test_the_caller_s_records_follow_the_generated_ones(self):
        emr = info(metadata=[['.MODULATION AMPLITUDE', 1e-4], ['$NOTE', 'kept']])
        text = jcamp_signal(SPIN_SYSTEM, [DELAYS], SCAN.real, ['SECOND'], ['Delay'], emr)
        expected = '##$MODEL FIELD TESLA=0.33000000000000002\r\n##.MODULATION AMPLITUDE=0.0001\r\n##$NOTE=kept\r\n'
        assert expected in text
        assert emr['metadata'] == [['.MODULATION AMPLITUDE', 1e-4], ['$NOTE', 'kept']]

    def test_the_model_field_is_the_spin_system_s(self):
        text = jcamp_signal({'inter': {'magnet': 3.4}}, [DELAYS], SCAN.real, ['SECOND'], ['Delay'], info())
        assert '##$MODEL FIELD TESLA=3.3999999999999999\r\n' in text

    def test_a_generated_record_cannot_be_given_twice(self):
        emr = info(metadata=[['.METHOD', 'FID']])
        with pytest.raises(ValueError, match='metadata labels must be unique'):
            jcamp_signal(SPIN_SYSTEM, [DELAYS], SCAN.real, ['SECOND'], ['Delay'], emr)

    @pytest.mark.parametrize('field, value', [('method', 'DEER'), ('detection', 'ECHO'), ('description', 5)])
    def test_the_method_detection_and_description_are_checked_by_the_writer(self, field, value):
        with pytest.raises(ValueError):
            jcamp_signal(SPIN_SYSTEM, [DELAYS], SCAN.real, ['SECOND'], ['Delay'], info(**{field: value}))


class TestTheFile:
    def test_an_empty_file_name_writes_nothing(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        jcamp_signal(SPIN_SYSTEM, [DELAYS], SCAN, ['SECOND'], ['Delay'], info())
        assert list(tmp_path.iterdir()) == []

    def test_a_file_name_writes_the_returned_text(self, tmp_path):
        target = tmp_path / 'deer.jdx'
        text = jcamp_signal(SPIN_SYSTEM, [DELAYS], SCAN, ['SECOND'], ['Delay'], info(filename=str(target)))
        assert target.read_bytes() == text.encode('ascii')


class TestRefusals:
    @pytest.mark.parametrize('spin_system', [None, [], 'system'])
    def test_the_spin_system_is_a_dict(self, spin_system):
        with pytest.raises(ValueError, match='spin_system must be a spin system dict'):
            jcamp_signal(spin_system, [DELAYS], SCAN, ['SECOND'], ['Delay'], info())

    @pytest.mark.parametrize(
        'missing', ['title', 'origin', 'owner', 'filename', 'detection', 'method', 'description', 'metadata']
    )
    def test_info_has_its_eight_fields(self, missing):
        emr = info()
        del emr[missing]
        with pytest.raises(ValueError, match='info must contain ownership, filename, detection, method'):
            jcamp_signal(SPIN_SYSTEM, [DELAYS], SCAN, ['SECOND'], ['Delay'], emr)

    def test_info_is_a_dict(self):
        with pytest.raises(ValueError, match='info must contain ownership, filename, detection, method'):
            jcamp_signal(SPIN_SYSTEM, [DELAYS], SCAN, ['SECOND'], ['Delay'], [])

    @pytest.mark.parametrize(
        'fields',
        [{'filename': None}, {'filename': 5}, {'metadata': None}, {'metadata': [('A', 1)]}, {'metadata': [['A']]}],
    )
    def test_the_file_name_is_a_string_and_the_metadata_a_list_of_pairs(self, fields):
        with pytest.raises(ValueError, match='must be a string and metadata a list of'):
            jcamp_signal(SPIN_SYSTEM, [DELAYS], SCAN, ['SECOND'], ['Delay'], info(**fields))

    def test_an_axis_that_does_not_match_the_signal(self):
        with pytest.raises(ValueError, match='signal component dimensions must match the supplied axes'):
            jcamp_signal(SPIN_SYSTEM, [DELAYS], np.arange(5.0), ['SECOND'], ['Time'], info())

    def test_display_units_are_refused(self):
        with pytest.raises(ValueError, match='xunits must match the declared NMR or EMR data type'):
            jcamp_signal(SPIN_SYSTEM, [DELAYS], SCAN, ['MICROSECONDS'], ['Delay'], info())
