"""Byte-parity and contract tests for interfaces/jcamp/jcamp_nmr.py.

The expected bytes are those MATLAB R2025b's jcamp_nmr.m wrote for the same
parameters and arrays, kept as the SHA-256 of each file: one-, two- and
three-dimensional results, States and four-component structures, mixed
domains, and singleton dimensions.

jcamp_nmr calls two functions that have tests of their own, spin() and ft_axis,
and the byte tests run on both as they are. spin() returns the gyromagnetic
ratios MATLAB's isotope table returned in the run that wrote the files, and
ft_axis builds its axis on MATLAB's linspace, so the observation frequencies and
the last digits of the frequency coordinates are MATLAB's too.

What is easy to lose: the array order ([F2,F1] in two dimensions, [F1,F2,F3] in
three) against the physical order of the parameters and domains, and which
axis decides the data type.
"""

from __future__ import annotations

import hashlib

from typing import Any

import numpy as np
import pytest

from spintropy import ft_axis, spin
from spintropy.interfaces.jcamp.jcamp_nmr import jcamp_nmr

SPIN_SYSTEM = {'inter': {'magnet': 14.1}}
SCALES = [1e-200, 1e-5, 1, 1e5, 1e200]
PROTON = {'spins': ['1H'], 'sweep': 800, 'offset': 100}
TRIPLE = {'spins': ['15N', '13C', '1H'], 'sweep': [100, 200, 800], 'offset': [10, 20, 100]}
QUADRATURE = np.arange(1, 5) + 1j * np.arange(4, 0, -1)


def info(**fields):
    record: dict[str, Any] = {
        'title': 'Pulse acquire',
        'origin': 'Spinach parity',
        'owner': 'Public domain',
        'filename': '',
    }
    record.update({'sequence': 'Pulse acquire', 'metadata': [['.SOLVENT NAME', 'D2O']], 'delay': [0, 0]})
    record['acquisition'] = 'SIMULTANEOUS'
    record.update(fields)
    return record


def lcg_fid():
    """The 64-point FID of the reference run, and the generator state after it."""
    state = 20261126

    def draw():
        nonlocal state
        state = (state * 16807) % 2147483647
        return state / 2147483647

    for _ in range(80):
        draw()
    fid = np.zeros(64, dtype=complex)
    for n in range(64):
        real = (draw() - 0.5) * SCALES[n % 5]
        fid[n] = complex(real, (draw() - 0.5) * 10)
    return fid, draw


def case_n12():
    return PROTON, lcg_fid()[0], ['time']


def case_n13():
    return PROTON, np.arange(1.0, 6.0), ['frequency']


def case_n14():
    return PROTON, np.arange(1.0, 7.0).reshape(-1, 1), ['frequency']


def case_n15():
    fid = lcg_fid()[0]
    return {'spins': ['13C'], 'sweep': 12345.678, 'offset': -321.5}, np.real(np.concatenate([fid, fid])), ['frequency']


def states_values():
    return np.arange(1, 13).reshape(4, 3, order='F') + 1j * np.arange(13, 25).reshape(4, 3, order='F')


def case_n16():
    values = states_values()
    parameters = {'spins': ['13C', '1H'], 'sweep': [200, 800], 'offset': [20, 100]}
    return parameters, {'pos': values, 'neg': -values}, ['time', 'time']


def case_n17():
    return PROTON, np.real(states_values()), ['frequency', 'frequency']


def case_n18():
    return PROTON, states_values(), ['time', 'frequency']


def case_n19():
    values = np.arange(1, 25).reshape(2, 3, 4, order='F') + 1j * np.arange(25, 49).reshape(2, 3, 4, order='F')
    fid = {'pos_pos': values, 'pos_neg': 2 * values, 'neg_pos': 3 * values, 'neg_neg': 4 * values}
    return TRIPLE, fid, ['time', 'time', 'time']


def case_n20():
    return TRIPLE, np.arange(1.0, 61.0).reshape(3, 4, 5, order='F'), ['frequency', 'frequency', 'frequency']


def case_n21():
    draw = lcg_fid()[1]
    values = np.zeros(16 * 8, dtype=complex)
    for n in range(values.size):
        real = (draw() - 0.5) * SCALES[n % 5]
        values[n] = complex(real, (draw() - 0.5) * 1e-3)
    parameters = {'spins': ['19F', '31P'], 'sweep': [5000.5, 333.3], 'offset': [-1234.5, 77]}
    return parameters, values.reshape(16, 8, order='F'), ['frequency', 'time']


def case_n23():
    return PROTON, QUADRATURE.reshape(1, -1), ['time', 'time']


def case_n24():
    values = np.arange(1, 7).reshape(2, 3, order='F') + 1j * np.arange(6, 0, -1).reshape(2, 3, order='F')
    return TRIPLE, values, ['time', 'time', 'time']


# The SHA-256 of the bytes MATLAB R2025b's jcamp_nmr.m wrote for each case
MATLAB_SHA256 = {
    'n12': (case_n12, '7e7fb8eedda97304464188c833995dc85048fc331d006ffcdd3093ede593f48d'),
    'n13': (case_n13, '1678b8faac8aa2f3a287ca482087ab58fce91bb7280cb712c6e5247b70f027a9'),
    'n14': (case_n14, '9444fdbf8829319e0596c8eeb6d56be98e4862c15de6c933e851e42a4f1efacd'),
    'n15': (case_n15, '98fd1a0efba44a7344b41a465fff8f46d381a240be980d73eb3cd144a0111a39'),
    'n16': (case_n16, 'c2b7cd5add1b571face7d6ef593876990d64c43a4b84446a538f5a3809bd024f'),
    'n17': (case_n17, '103f10f0901bacf850724f1fc7ad83bff9669cda6189f0d98e1dbb0a9b70be35'),
    'n18': (case_n18, '6ab1de2ebda1009df4aab556baa405920097ccaa60636b1834545670fae17074'),
    'n19': (case_n19, '38e928fd04671a00ad68e6b0a9a991ca1f825bc5dc4de61c4088fe36c3f49a2f'),
    'n20': (case_n20, '1623a4991d35d5fb7727ad2f3f0fe5edd1fb1152a8119da18aba32d203147569'),
    'n21': (case_n21, 'd949094564ee8099582ce7dcdeb6e85cb6aa12e1c18096d3427bab41e801608a'),
    'n23': (case_n23, '9d7de83b7b31c1b9f0c0434f79473729deb295341baba03fbf04951661355e4b'),
    'n24': (case_n24, 'ef9dd474ab1ce740e9e163a6a76c5c9f55c8b54741c8780973d5e762d29e2466'),
}


class TestTheTextIsWhatMatlabWrote:
    @pytest.mark.parametrize('name', sorted(MATLAB_SHA256))
    def test_the_bytes_have_matlabs_sha256(self, name):
        build, expected = MATLAB_SHA256[name]
        parameters, signal, domains = build()
        text = jcamp_nmr(SPIN_SYSTEM, parameters, signal, domains, info())
        assert hashlib.sha256(text.encode('ascii')).hexdigest() == expected

    def test_the_head_of_a_two_dimensional_states_fid_line_by_line(self):
        parameters, signal, domains = case_n16()
        text = jcamp_nmr(SPIN_SYSTEM, parameters, signal, domains, info())
        assert text.split('\r\n')[:29] == [
            '##TITLE=Pulse acquire',
            '##JCAMP-DX=5.01',
            '##DATA TYPE=LINK',
            '##ORIGIN=Spinach parity',
            '##OWNER=Public domain',
            '##BLOCKS=2',
            '##TITLE=Pulse acquire/pos',
            '##JCAMP-DX=5.01',
            '##DATA TYPE=NMR FID',
            '##DATA CLASS=NTUPLES',
            '##ORIGIN=Spinach parity',
            '##OWNER=Public domain',
            '##BLOCK_ID=1',
            '##.OBSERVE FREQUENCY=600.34244629356863',
            '##.OBSERVE NUCLEUS=^1H',
            '##.PULSE SEQUENCE=Pulse acquire',
            '##$AXIS NUCLEI=13C, 1H',
            '##$AXIS OBSERVE MHZ=150.97931815925241, 600.34244629356863',
            '##$AXIS OFFSETS HZ=20, 100',
            '##$AXIS DOMAINS=time, time',
            '##.DELAY=(0, 0)',
            '##.ACQUISITION MODE=SIMULTANEOUS',
            '##.SOLVENT NAME=D2O',
            '##$SPINACH COMPONENT=pos',
            '##NTUPLES=NMR FID',
            '##VAR_NAME=F2 1H time, F1 13C time, Real signal, Imaginary signal',
            '##SYMBOL=X1, X2, R, I',
            '##VAR_TYPE=INDEPENDENT, INDEPENDENT, DEPENDENT, DEPENDENT',
            '##VAR_FORM=AFFN, AFFN, AFFN, AFFN',
        ]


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


class TestAxesAndLayout:
    def test_a_time_axis_starts_at_zero_with_dwell_one_over_sweep(self):
        fid = np.array([1 + 2j, -3 + 4j, 5 - 6j, -7 - 8j, 9 + 10j])
        table = pairs(jcamp_nmr(SPIN_SYSTEM, PROTON, fid, ['time'], info()))
        assert np.array_equal(table[:, 0], np.concatenate([np.arange(5) / 800] * 2))
        assert np.array_equal(table[:, 1], np.concatenate([fid.real, fid.imag]))

    @pytest.mark.parametrize('npoints', [3, 4, 5, 6, 64, 129])
    def test_a_frequency_axis_is_ft_axis(self, npoints):
        spectrum = np.arange(1.0, npoints + 1)
        parameters = {'spins': ['1H'], 'sweep': 12345.678, 'offset': -321.5}
        table = pairs(jcamp_nmr(SPIN_SYSTEM, parameters, spectrum, ['frequency'], info()))
        assert np.array_equal(table[:, 0], ft_axis(-321.5, 12345.678, npoints))
        assert np.array_equal(table[:, 1], spectrum)

    def test_the_observation_frequency_follows_the_isotope_and_the_field(self):
        text = jcamp_nmr(SPIN_SYSTEM, TRIPLE, np.zeros((2, 2, 2)), ['time', 'time', 'time'], info())
        observe = [abs(spin(name)[1] * 14.1 / (2 * np.pi)) * 1e-6 for name in ['15N', '13C', '1H']]
        assert '##.OBSERVE FREQUENCY=' + '%.17G' % observe[2] + '\r\n' in text
        assert '##$AXIS OBSERVE MHZ=' + ', '.join('%.17G' % value for value in observe) + '\r\n' in text
        assert '##.OBSERVE NUCLEUS=^1H\r\n' in text and '##$AXIS NUCLEI=15N, 13C, 1H\r\n' in text

    def test_two_dimensions_are_stored_f2_by_f1(self):
        parameters = {'spins': ['13C', '1H'], 'sweep': [200, 800], 'offset': [20, 100]}
        values = np.arange(12.0).reshape(4, 3)
        text = jcamp_nmr(SPIN_SYSTEM, parameters, values, ['time', 'time'], info())
        assert '##VAR_NAME=F2 1H time, F1 13C time, Signal\r\n' in text
        assert '##PAGE=X2=0.0050000000000000001\r\n' in text
        table = pairs(text)
        assert np.array_equal(table[:, 0], np.concatenate([np.arange(4) / 800] * 3))
        assert np.array_equal(table[:, 1], values.reshape(-1, order='F'))

    def test_three_dimensions_are_stored_f1_by_f2_by_f3(self):
        values = np.arange(24.0).reshape(2, 3, 4)
        text = jcamp_nmr(SPIN_SYSTEM, TRIPLE, values, ['time', 'time', 'time'], info())
        assert '##VAR_NAME=F1 15N time, F2 13C time, F3 1H time, Signal\r\n' in text
        assert '##PAGE=X2=' + '%.17G' % (1 / 200) + ', X3=' + '%.17G' % (1 / 800) + '\r\n' in text
        table = pairs(text)
        assert np.array_equal(table[:, 0], np.concatenate([np.arange(2) / 100] * 12))
        assert np.array_equal(table[:, 1], values.reshape(-1, order='F'))

    def test_scalar_specifications_apply_to_every_dimension(self):
        text = jcamp_nmr(SPIN_SYSTEM, PROTON, np.ones((4, 3)), ['frequency', 'frequency'], info())
        assert '##$AXIS NUCLEI=1H, 1H\r\n' in text and '##$AXIS OFFSETS HZ=100, 100\r\n' in text
        table = pairs(text)
        assert np.array_equal(table[:, 0], np.concatenate([ft_axis(100, 800, 4)] * 3))

    def test_named_components_are_linked_blocks(self):
        signal = {'cos': np.ones((4, 3)), 'sin': 2 * np.ones((4, 3))}
        text = jcamp_nmr(SPIN_SYSTEM, PROTON, signal, ['time', 'time'], info())
        assert '##BLOCKS=2\r\n' in text
        assert '##TITLE=Pulse acquire/cos\r\n' in text and '##TITLE=Pulse acquire/sin\r\n' in text
        assert '##$SPINACH COMPONENT=sin\r\n' in text

    @pytest.mark.parametrize(
        'domains, kind, units',
        [
            (['time', 'time'], 'NMR FID', 'SECONDS, SECONDS'),
            (['frequency', 'frequency'], 'NMR SPECTRUM', 'HZ, HZ'),
            (['time', 'frequency'], 'NMR SPECTRUM', 'HZ, SECONDS'),
            (['frequency', 'time'], 'NMR FID', 'SECONDS, HZ'),
        ],
    )
    def test_the_first_array_axis_decides_the_data_type(self, domains, kind, units):
        text = jcamp_nmr(SPIN_SYSTEM, PROTON, np.ones((4, 3)), domains, info())
        assert f'##DATA TYPE={kind}\r\n' in text
        assert f'##UNITS={units}, ARBITRARY UNITS\r\n' in text
        assert '##$AXIS DOMAINS=' + ', '.join(domains) + '\r\n' in text

    def test_the_delays_are_recorded_only_with_a_time_dimension(self):
        timed = jcamp_nmr(SPIN_SYSTEM, PROTON, np.ones((4, 3)), ['time', 'frequency'], info(delay=[1.5, 20]))
        assert '##.DELAY=(1.5, 20)\r\n##.ACQUISITION MODE=SIMULTANEOUS\r\n' in timed
        record = info()
        del record['delay'], record['acquisition']
        spectral = jcamp_nmr(SPIN_SYSTEM, PROTON, np.ones((4, 3)), ['frequency', 'frequency'], record)
        assert '.DELAY' not in spectral and '.ACQUISITION MODE' not in spectral
        with pytest.raises(ValueError, match='time-domain export requires'):
            jcamp_nmr(SPIN_SYSTEM, PROTON, np.ones((4, 3)), ['time', 'frequency'], record)

    def test_the_caller_s_records_follow_the_generated_ones_and_are_not_changed(self):
        record = info()
        text = jcamp_nmr(SPIN_SYSTEM, PROTON, np.ones(4), ['time'], record)
        assert '##.ACQUISITION MODE=SIMULTANEOUS\r\n##.SOLVENT NAME=D2O\r\n' in text
        assert record['metadata'] == [['.SOLVENT NAME', 'D2O']]

    @pytest.mark.parametrize('sweep', [[200, 800], (200, 800), np.array([200.0, 800.0]), np.array([[200, 800]])])
    def test_a_numeric_vector_is_a_list_a_tuple_or_an_array(self, sweep):
        parameters = {'spins': ['13C', '1H'], 'sweep': sweep, 'offset': [20, 100]}
        text = jcamp_nmr(SPIN_SYSTEM, parameters, np.ones((4, 3)), ['time', 'time'], info())
        assert '##PAGE=X2=0.0050000000000000001\r\n' in text


class TestSingletonDimensions:
    def test_a_single_row_with_two_domains_is_one_page_per_point(self):
        text = jcamp_nmr(SPIN_SYSTEM, PROTON, QUADRATURE.reshape(1, -1), ['time', 'time'], info())
        assert text.count('##PAGE=') == 8 and '##VAR_DIM=1, 4, 1, 1\r\n' in text

    # MATLAB R2025b refuses this input with the same message
    @pytest.mark.parametrize('domains', [['time', 'time'], ['time', 'time', 'time']])
    def test_a_single_column_with_more_than_one_domain_is_refused(self, domains):
        with pytest.raises(ValueError, match='page x/y must be equally sized real floating-point columns'):
            jcamp_nmr(SPIN_SYSTEM, PROTON, QUADRATURE.reshape(-1, 1), domains, info())

    def test_a_one_dimensional_array_with_more_than_one_domain_is_refused(self):
        with pytest.raises(ValueError, match='neither a column \\(N, 1\\) nor a row \\(1, N\\)'):
            jcamp_nmr(SPIN_SYSTEM, PROTON, QUADRATURE, ['time', 'time'], info())
        with pytest.raises(ValueError, match='a signal with more than one domain must have every dimension'):
            jcamp_nmr(SPIN_SYSTEM, PROTON, QUADRATURE, ['frequency', 'frequency'], info())

    def test_a_column_is_one_dimensional_or_n_by_one_with_one_domain(self):
        flat = jcamp_nmr(SPIN_SYSTEM, PROTON, QUADRATURE, ['time'], info())
        tall = jcamp_nmr(SPIN_SYSTEM, PROTON, QUADRATURE.reshape(-1, 1), ['time'], info())
        assert flat == tall

    def test_a_row_with_one_domain_is_refused(self):
        with pytest.raises(ValueError, match='a one-dimensional signal must be a column vector'):
            jcamp_nmr(SPIN_SYSTEM, PROTON, np.arange(1.0, 6.0).reshape(1, -1), ['time'], info())


class TestTheFile:
    def test_an_empty_file_name_writes_nothing(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        jcamp_nmr(SPIN_SYSTEM, PROTON, QUADRATURE, ['time'], info())
        assert list(tmp_path.iterdir()) == []

    def test_a_file_name_writes_the_returned_text(self, tmp_path):
        target = tmp_path / 'proton.jdx'
        text = jcamp_nmr(SPIN_SYSTEM, PROTON, QUADRATURE, ['time'], info(filename=str(target)))
        assert target.read_bytes() == text.encode('ascii')


def refuse(message, parameters=PROTON, signal=QUADRATURE, domains=('time',), record=None, spin_system=SPIN_SYSTEM):
    with pytest.raises(ValueError, match=message):
        jcamp_nmr(spin_system, parameters, signal, list(domains), info() if record is None else record)


class TestRefusals:
    def test_the_two_dicts(self):
        refuse('spin_system and parameters must be dicts', spin_system=None)
        refuse('spin_system and parameters must be dicts', parameters=[800, 100])

    @pytest.mark.parametrize('domains', [[], ['time'] * 4, ['Time'], ['time', 5], ['freq']])
    def test_the_domains(self, domains):
        refuse('domains must contain one to three time/frequency strings', domains=domains)

    def test_the_domains_are_a_list(self):
        with pytest.raises(ValueError, match='domains must contain one to three time/frequency strings'):
            jcamp_nmr(SPIN_SYSTEM, PROTON, QUADRATURE, 'time', info())

    @pytest.mark.parametrize('missing', ['title', 'origin', 'owner', 'filename', 'sequence', 'metadata'])
    def test_info_has_its_six_fields(self, missing):
        record = info()
        del record[missing]
        refuse('info must contain title, origin, owner, filename, sequence, and metadata', record=record)

    @pytest.mark.parametrize('fields', [{'filename': None}, {'metadata': None}, {'metadata': [('A', 1)]}])
    def test_the_file_name_and_the_metadata(self, fields):
        refuse('must be a string and metadata a list of', record=info(**fields))

    @pytest.mark.parametrize('sequence', [42, '', '   ', None])
    def test_the_pulse_sequence_is_described_in_text(self, sequence):
        refuse('must be a non-empty pulse-sequence string', record=info(sequence=sequence))

    @pytest.mark.parametrize('missing', ['delay', 'acquisition'])
    def test_a_time_dimension_needs_its_delays_and_mode(self, missing):
        record = info()
        del record[missing]
        refuse('time-domain export requires', record=record)

    @pytest.mark.parametrize(
        'field, value',
        [
            ('sweep', 'wide'),
            ('sweep', [800, 800]),
            ('sweep', []),
            ('sweep', np.inf),
            ('sweep', 800j),
            ('sweep', np.ones((2, 2))),
            ('sweep', True),
            ('offset', np.nan),
            ('offset', [0, 0, 0]),
            ('offset', None),
        ],
    )
    def test_sweep_and_offset(self, field, value):
        parameters = dict(PROTON)
        parameters[field] = value
        refuse('sweep and offset must have one finite real entry per physical dimension', parameters=parameters)

    @pytest.mark.parametrize('sweep', [0, -800, [800, 0]])
    def test_a_sweep_that_is_not_positive(self, sweep):
        parameters = dict(PROTON)
        parameters['sweep'] = sweep
        refuse('sweep widths must be positive', parameters=parameters, signal=np.ones((4, 3)), domains=['time'] * 2)

    @pytest.mark.parametrize('spins', [['E'], ['H1'], ['1H', '13C'], [], '1H', [1], ['1h'], ['1H ']])
    def test_the_nuclei(self, spins):
        parameters = dict(PROTON)
        parameters['spins'] = spins
        refuse('spins must contain nuclear isotope names', parameters=parameters)

    def test_an_empty_component_dict(self):
        refuse('signal must be a non-empty dict of components', signal={})

    @pytest.mark.parametrize('signal', [np.arange(5), np.zeros(0), [1.0, 2.0], None])
    def test_a_component_is_a_non_empty_floating_point_array(self, signal):
        refuse('signal components must be non-empty floating-point arrays', signal=signal)

    def test_components_of_different_shapes(self):
        signal = {'pos': np.zeros((4, 3)), 'neg': np.zeros((3, 4))}
        refuse('signal component dimensions must match the supplied axes', signal=signal, domains=['time', 'time'])

    @pytest.mark.parametrize(
        'shape, domains',
        [
            ((2,), ['frequency']),
            ((4, 2), ['frequency', 'time']),
            ((2, 4), ['time', 'frequency']),
            ((3, 3), ['frequency'] * 3),
        ],
    )
    def test_a_frequency_dimension_of_fewer_than_three_points(self, shape, domains):
        refuse('frequency dimensions require at least three points', signal=np.ones(shape), domains=domains)

    def test_a_time_dimension_may_have_two_points(self):
        text = jcamp_nmr(SPIN_SYSTEM, PROTON, np.ones((4, 2)), ['time', 'frequency'], info())
        assert '##VAR_DIM=4, 2, 4\r\n' in text

    def test_a_generated_record_cannot_be_given_twice(self):
        refuse('metadata labels must be unique', record=info(metadata=[['.PULSE SEQUENCE', 'other']]))
