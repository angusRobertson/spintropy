"""Tests for src/spintropy/interfaces/b2spinach.py.

The Bruker experiment directory is written here from the documented format
-- a JCAMP-DX acqus file plus a raw fid or ser file -- so that the parameter
parser, the digital-filter group-delay table, the 1024-byte block padding
and the column-major fid assembly can be exercised without a vendor data
set. Every expected value is computed by hand from the bytes laid down,
never by calling the reader.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import b2spinach, spin

# A minimal but complete acqus, one JCAMP line per entry. TD is the number
# of REAL points, so this is a four-complex-point fid.
ACQUS_DEFAULTS = {
    'TD': '8',
    'SW': '10',
    'SFO1': '500.13',
    'BF1': '500',
    'NUC1': '<1H>',
    'PULPROG': '<zg30>',
    'BYTORDA': '0',
    'DTYPA': '0',
    'NC': '0',
    'GRPDLY': '67.98',
}


def write_jcamp(path, params, extra_lines=()):
    """Write a Bruker JCAMP-DX parameter file from raw parameter text."""
    lines = ['##TITLE= Parameter file', '$$ written by the test']
    for name, value in params.items():
        lines.append('##$' + name + '= ' + value)
    lines.extend(extra_lines)
    lines.append('##END=')
    path.write_text('\n'.join(lines) + '\n')


def write_binary(path, samples, dtype='<i4', pad_to=256):
    """Write one 1024-byte-block-padded fid slot per row of samples."""
    slots = []
    for slot in samples:
        if pad_to is None:
            padded = list(slot)
        else:
            padded = list(slot) + [0] * (pad_to - len(slot))
        slots.append(np.array(padded, dtype=np.dtype(dtype)))
    path.write_bytes(b''.join(slot.tobytes() for slot in slots))


def make_dataset(tmp_path, acqus=None, indirect=None, samples=((1, 2, 3, 4, 5, 6, 7, 8),), dtype='<i4', pad_to=256):
    """Build a Bruker experiment directory and return its path."""
    directory = tmp_path / '1'
    directory.mkdir()
    params = dict(ACQUS_DEFAULTS)
    params.update(acqus or {})
    write_jcamp(directory / 'acqus', params)
    for depth, size in enumerate(indirect or [], start=2):
        write_jcamp(directory / ('acqu' + str(depth) + 's'), {'TD': str(size)})
    write_binary(directory / ('fid' if not indirect else 'ser'), samples, dtype=dtype, pad_to=pad_to)
    return str(directory)


class TestTheOneDimensionalHappyPath:
    """A four-point 1D fid read out of a padded, little-endian int32 file."""

    def test_the_fid_is_assembled_with_the_bruker_sign_convention(self, tmp_path):
        """Consecutive stored points are real, imaginary, real, imaginary."""

        bdata = b2spinach(make_dataset(tmp_path))
        expected = np.array([[1 - 2j], [3 - 4j], [5 - 6j], [7 - 8j]])
        assert bdata['fid'].shape == (4, 1)
        assert np.array_equal(bdata['fid'], expected)

    def test_an_unpadded_file_reads_the_same_way(self, tmp_path):
        """A file of exactly TD points is accepted through the second stride."""

        bdata = b2spinach(make_dataset(tmp_path, pad_to=None))
        assert np.array_equal(bdata['fid'], np.array([[1 - 2j], [3 - 4j], [5 - 6j], [7 - 8j]]))
        assert bdata['fids_in_file'] == 1

    def test_the_derived_parameters(self, tmp_path):
        """npoints, arraydim, at and sw_ppm follow from TD, SW and SFO1."""

        bdata = b2spinach(make_dataset(tmp_path))
        assert bdata['ndims_data'] == 1
        assert bdata['arraydim'] == 1
        assert bdata['npoints'] == 4
        assert bdata['sw_ppm'] == 10.0
        assert bdata['sfrq'] == pytest.approx(500.13)
        assert bdata['at'] == pytest.approx(4.0 / (10.0 * 500.13))
        assert bdata['pulprog'] == 'zg30'
        assert bdata['nucleus'] == '1H'

    def test_the_observe_nucleus_carries_its_magnetogyric_ratio(self, tmp_path):
        """gamma is spin()'s answer for NUC1, not a second table."""

        bdata = b2spinach(make_dataset(tmp_path))
        assert bdata['gamma'] == spin('1H')[1]

    def test_the_binary_scaling_exponent_is_applied(self, tmp_path):
        """NC=-3 divides every stored sample by eight."""

        bdata = b2spinach(make_dataset(tmp_path, acqus={'NC': '-3'}))
        assert np.array_equal(bdata['fid'], np.array([[1 - 2j], [3 - 4j], [5 - 6j], [7 - 8j]]) / 8.0)

    def test_the_directory_name_comes_back(self, tmp_path):
        """dirname is the string the caller passed, untouched."""

        inpath = make_dataset(tmp_path)
        assert b2spinach(inpath)['dirname'] == inpath


class TestTheSpectrumEdge:
    """spec_start comes from procs when there is one, and from acqus otherwise."""

    def test_without_procs_the_carrier_offset_is_used(self, tmp_path):
        """1e6*(SFO1/BF1-1) minus the scaled half-width."""

        bdata = b2spinach(make_dataset(tmp_path))
        expected = 1e6 * (500.13 / 500.0 - 1.0) - 0.5 * 10.0 * 500.13 / 500.0
        assert bdata['spec_start'] == pytest.approx(expected)
        assert 'procs' not in bdata

    def test_with_procs_the_offset_field_wins(self, tmp_path):
        """OFFSET is the upper edge, so the lower edge is OFFSET minus SW."""

        inpath = make_dataset(tmp_path)
        procs_dir = tmp_path / '1' / 'pdata' / '1'
        procs_dir.mkdir(parents=True)
        write_jcamp(procs_dir / 'procs', {'OFFSET': '12.5'})
        bdata = b2spinach(inpath)
        assert bdata['procs']['OFFSET'] == 12.5
        assert bdata['spec_start'] == pytest.approx(2.5)


class TestTheDigitalFilterGroupDelay:
    """Four branches, taken in the order the acqus fields are tested."""

    def test_analogue_filtering_has_no_group_delay(self, tmp_path):
        """DIGMOD=0 wins over a stale DECIM and DSPFVS pair."""

        acqus = {'DIGMOD': '0', 'GRPDLY': '-1', 'DECIM': '32', 'DSPFVS': '11'}
        assert b2spinach(make_dataset(tmp_path, acqus=acqus))['digshift'] == 0

    def test_modern_hardware_reports_the_delay_directly(self, tmp_path):
        """GRPDLY is used verbatim when it is not the -1 sentinel."""

        assert b2spinach(make_dataset(tmp_path))['digshift'] == pytest.approx(67.98)

    @pytest.mark.parametrize(
        ('decim', 'dspfvs', 'expected'),
        [
            ('32', '10', 70.0156250000),
            ('32', '11', 72.750),
            ('32', '12', 72.138),
            ('2', '10', 44.7500000000),
            ('2048', '11', 72.031),
        ],
    )
    def test_the_legacy_table_is_indexed_by_decim_and_firmware(self, tmp_path, decim, dspfvs, expected):
        """Row from DECIM, column from DSPFVS-10; both transcribed from the .m."""

        acqus = {'GRPDLY': '-1', 'DECIM': decim, 'DSPFVS': dspfvs}
        assert b2spinach(make_dataset(tmp_path, acqus=acqus))['digshift'] == pytest.approx(expected)

    def test_the_thirteen_firmware_family_uses_its_closed_form(self, tmp_path):
        """3 - 1/(2*DECIM), which is 2.984375 at DECIM=32."""

        acqus = {'GRPDLY': '-1', 'DECIM': '32', 'DSPFVS': '13'}
        assert b2spinach(make_dataset(tmp_path, acqus=acqus))['digshift'] == pytest.approx(2.984375)

    def test_a_hole_in_the_table_is_an_error(self, tmp_path):
        """DECIM=192 has no DSPFVS 12 entry."""

        acqus = {'GRPDLY': '-1', 'DECIM': '192', 'DSPFVS': '12'}
        with pytest.raises(ValueError, match='unknown DECIM and DSPFVS combination'):
            b2spinach(make_dataset(tmp_path, acqus=acqus))

    def test_an_unlisted_decimation_factor_is_an_error(self, tmp_path):
        """5 is not one of the twenty-one tabulated factors."""

        acqus = {'GRPDLY': '-1', 'DECIM': '5', 'DSPFVS': '11'}
        with pytest.raises(ValueError, match='unknown DECIM value'):
            b2spinach(make_dataset(tmp_path, acqus=acqus))

    def test_decim_without_dspfvs_is_an_error(self, tmp_path):
        """The table cannot be indexed without a firmware version."""

        with pytest.raises(ValueError, match='DECIM without DSPFVS'):
            b2spinach(make_dataset(tmp_path, acqus={'GRPDLY': '-1', 'DECIM': '32'}))

    def test_an_unknown_firmware_version_is_an_error(self, tmp_path):
        """Only 10, 11, 12 and 13 are handled."""

        acqus = {'GRPDLY': '-1', 'DECIM': '32', 'DSPFVS': '9'}
        with pytest.raises(ValueError, match='unknown DSPFVS value'):
            b2spinach(make_dataset(tmp_path, acqus=acqus))

    def test_data_without_digital_filtering(self, tmp_path):
        """DECIM=1 falls through every branch to zero."""

        acqus = {'GRPDLY': '-1', 'DECIM': '1', 'DSPFVS': '11'}
        assert b2spinach(make_dataset(tmp_path, acqus=acqus))['digshift'] == 0


class TestTheBinaryLayout:
    """Byte order, data type and the block size each type is padded to."""

    def test_big_endian_data(self, tmp_path):
        """BYTORDA=1 selects the big-endian reading of the same bytes."""

        inpath = make_dataset(tmp_path, acqus={'BYTORDA': '1'}, dtype='>i4')
        assert np.array_equal(b2spinach(inpath)['fid'], np.array([[1 - 2j], [3 - 4j], [5 - 6j], [7 - 8j]]))

    def test_single_precision_floats_pad_to_256_points(self, tmp_path):
        """DTYPA=1 is float32 in 256-point blocks: 1024 bytes per block."""

        inpath = make_dataset(tmp_path, acqus={'DTYPA': '1'}, dtype='<f4', pad_to=256)
        assert np.array_equal(b2spinach(inpath)['fid'], np.array([[1 - 2j], [3 - 4j], [5 - 6j], [7 - 8j]]))

    def test_double_precision_floats_pad_to_128_points(self, tmp_path):
        """DTYPA=2 is float64 in 128-point blocks: also 1024 bytes."""

        inpath = make_dataset(tmp_path, acqus={'DTYPA': '2'}, dtype='<f8', pad_to=128)
        assert np.array_equal(b2spinach(inpath)['fid'], np.array([[1 - 2j], [3 - 4j], [5 - 6j], [7 - 8j]]))

    def test_an_unknown_byte_order_is_an_error(self, tmp_path):
        with pytest.raises(ValueError, match='unknown BYTORDA value'):
            b2spinach(make_dataset(tmp_path, acqus={'BYTORDA': '2'}))

    def test_an_unknown_data_type_is_an_error(self, tmp_path):
        with pytest.raises(ValueError, match='unknown DTYPA value'):
            b2spinach(make_dataset(tmp_path, acqus={'DTYPA': '3'}))

    def test_a_file_length_matching_neither_stride_is_an_error(self, tmp_path):
        """Seven stored points is neither a whole block nor a whole fid."""

        inpath = make_dataset(tmp_path, samples=((1, 2, 3, 4, 5, 6, 7),), pad_to=None)
        with pytest.raises(ValueError, match='does not match the acqus parameters'):
            b2spinach(inpath)

    def test_a_missing_binary_file_is_an_error(self, tmp_path):
        inpath = make_dataset(tmp_path)
        (tmp_path / '1' / 'fid').unlink()
        with pytest.raises(ValueError, match='file not found'):
            b2spinach(inpath)


class TestMultipleDimensions:
    """The ser file holds one padded fid slot per column, in file order."""

    @staticmethod
    def slots(count, npoints_real=4):
        """Slot n carries 10*n+1 ... 10*n+npoints_real."""
        return tuple(tuple(10 * n + k + 1 for k in range(npoints_real)) for n in range(count))

    @staticmethod
    def expected(count):
        """Column n of the fid matrix, computed by hand from the slots."""
        return np.array(
            [
                [(10 * n + 1) - 1j * (10 * n + 2) for n in range(count)],
                [(10 * n + 3) - 1j * (10 * n + 4) for n in range(count)],
            ]
        )

    def test_a_two_dimensional_data_set(self, tmp_path):
        """Three fids of two complex points each, column-major in the file."""

        inpath = make_dataset(tmp_path, acqus={'TD': '4'}, indirect=[3], samples=self.slots(3))
        bdata = b2spinach(inpath)
        assert bdata['ndims_data'] == 2
        assert bdata['arraydim'] == 3
        assert bdata['fids_in_file'] == 3
        assert bdata['acqu2s']['TD'] == 3
        assert np.array_equal(bdata['fid'], self.expected(3))

    def test_a_four_dimensional_data_set_multiplies_the_indirect_sizes(self, tmp_path):
        """arraydim is TD(acqu2s)*TD(acqu3s)*TD(acqu4s)."""

        inpath = make_dataset(tmp_path, acqus={'TD': '4'}, indirect=[2, 2, 2], samples=self.slots(8))
        bdata = b2spinach(inpath)
        assert bdata['ndims_data'] == 4
        assert bdata['arraydim'] == 8
        assert np.array_equal(bdata['fid'], self.expected(8))

    def test_a_preallocated_acquisition_keeps_every_slot(self, tmp_path):
        """Four slots against a declared TD of three is not an error."""

        inpath = make_dataset(tmp_path, acqus={'TD': '4'}, indirect=[3], samples=self.slots(4))
        bdata = b2spinach(inpath)
        assert bdata['arraydim'] == 3
        assert bdata['fids_in_file'] == 4
        assert np.array_equal(bdata['fid'], self.expected(4))

    def test_a_short_file_without_a_nuslist_is_an_error(self, tmp_path):
        inpath = make_dataset(tmp_path, acqus={'TD': '4'}, indirect=[3], samples=self.slots(2))
        with pytest.raises(ValueError, match='fewer fids than the status parameters declare'):
            b2spinach(inpath)

    def test_a_short_file_with_a_nuslist_is_a_sparse_sampling_schedule(self, tmp_path):
        """The nuslist explains the deficit, so the import goes through."""

        inpath = make_dataset(tmp_path, acqus={'TD': '4'}, indirect=[3], samples=self.slots(2))
        (tmp_path / '1' / 'nuslist').write_text('0 1\n2 5\n')
        bdata = b2spinach(inpath)
        assert bdata['fids_in_file'] == 2
        assert np.array_equal(bdata['fid'], self.expected(2))
        assert np.array_equal(bdata['nus_list'], np.array([[0.0, 1.0], [2.0, 5.0]]))

    def test_five_dimensional_data_is_refused(self, tmp_path):
        inpath = make_dataset(tmp_path, acqus={'TD': '4'}, indirect=[3], samples=self.slots(3))
        write_jcamp(tmp_path / '1' / 'acqu5s', {'TD': '2'})
        with pytest.raises(ValueError, match='more than four dimensions'):
            b2spinach(inpath)


class TestTheParameterFileParser:
    """read_jcamp's four value shapes, exercised through the acqus dictionary."""

    def test_the_value_shapes(self, tmp_path):
        """Scalars, arrays, strings, string lists and comment stripping."""

        directory = tmp_path / '1'
        directory.mkdir()
        params = dict(ACQUS_DEFAULTS)
        params.update(
            {
                'D': '(0..3)\n0 1.5 2 -3e-2',
                'SOLVENT': '<CDCl3>',
                'NUCLEI': '<1H> <13C>',
                'AQSEQ': '0 $$ this comment is cut off',
                'ORIGIN': 'Bruker BioSpin GmbH',
            }
        )
        write_jcamp(directory / 'acqus', params)
        write_binary(directory / 'fid', ((1, 2, 3, 4, 5, 6, 7, 8),))
        acqus = b2spinach(str(directory))['acqus']

        # A lone number is a scalar, several numbers are an array
        assert acqus['TD'] == 8
        assert np.array_equal(acqus['D'], np.array([0.0, 1.5, 2.0, -3e-2]))

        # A single bracketed token is a string, several are a list
        assert acqus['SOLVENT'] == 'CDCl3'
        assert acqus['NUCLEI'] == ['1H', '13C']

        # An inline comment is cut before the value is read
        assert acqus['AQSEQ'] == 0.0

        # Text that is not a number stays text
        assert acqus['ORIGIN'] == 'Bruker BioSpin GmbH'

        # Lines that are not private parameters are ignored
        assert 'TITLE' not in acqus
        assert 'END' not in acqus

    def test_a_parameter_line_without_a_value_is_an_error(self, tmp_path):
        directory = tmp_path / '1'
        directory.mkdir()
        (directory / 'acqus').write_text('##$TD\n')
        write_binary(directory / 'fid', ((1, 2),))
        with pytest.raises(ValueError, match='parameter line without a value'):
            b2spinach(str(directory))


class TestTheListFiles:
    """read_list's unit suffixes, column count and failure modes."""

    def test_the_time_unit_suffixes(self, tmp_path):
        """n, u, m and s are nano, micro, milli and plain seconds."""

        inpath = make_dataset(tmp_path)
        (tmp_path / '1' / 'vdlist').write_text('10m\n20u\n1s\n5n\n2\n\n')
        vd_list = b2spinach(inpath)['vd_list']
        assert np.allclose(vd_list, np.array([[1e-2], [2e-5], [1.0], [5e-9], [2.0]]))

    def test_the_gradient_amplitudes_are_scaled_to_tesla_per_metre(self, tmp_path):
        """difflist is in G/cm, so the factor is 0.01."""

        inpath = make_dataset(tmp_path)
        (tmp_path / '1' / 'difflist').write_text('5\n10\n')
        assert np.allclose(b2spinach(inpath)['grad_amps'], np.array([[0.05], [0.10]]))

    def test_the_difflist_txt_fallback(self, tmp_path):
        inpath = make_dataset(tmp_path)
        (tmp_path / '1' / 'difflist.txt').write_text('5\n10\n')
        assert np.allclose(b2spinach(inpath)['grad_amps'], np.array([[0.05], [0.10]]))

    def test_the_variable_counter_list(self, tmp_path):
        inpath = make_dataset(tmp_path)
        (tmp_path / '1' / 'vclist').write_text('2\n4\n')
        assert np.array_equal(b2spinach(inpath)['vc_list'], np.array([[2.0], [4.0]]))

    def test_a_multi_column_schedule_keeps_one_column_per_dimension(self, tmp_path):
        inpath = make_dataset(tmp_path)
        (tmp_path / '1' / 'nuslist').write_text('0 0\n1 3\n2 7\n')
        assert np.array_equal(b2spinach(inpath)['nus_list'], np.array([[0.0, 0.0], [1.0, 3.0], [2.0, 7.0]]))

    def test_a_ragged_list_file_is_an_error(self, tmp_path):
        inpath = make_dataset(tmp_path)
        (tmp_path / '1' / 'nuslist').write_text('0 0\n1\n')
        with pytest.raises(ValueError, match='inconsistent number of columns'):
            b2spinach(inpath)

    def test_an_empty_list_file_is_an_error(self, tmp_path):
        inpath = make_dataset(tmp_path)
        (tmp_path / '1' / 'vdlist').write_text('\n  \n')
        with pytest.raises(ValueError, match='list file is empty'):
            b2spinach(inpath)

    def test_an_uninterpretable_entry_is_an_error(self, tmp_path):
        inpath = make_dataset(tmp_path)
        (tmp_path / '1' / 'vdlist').write_text('10m\nnonsense\n')
        with pytest.raises(ValueError, match='cannot interpret list file entry'):
            b2spinach(inpath)


class TestGrumble:
    """The three consistency checks, in the order the .m makes them."""

    def test_a_non_string_path_is_refused(self):
        with pytest.raises(ValueError, match='must be a character string'):
            b2spinach(42)

    def test_a_missing_directory_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match='does not exist'):
            b2spinach(str(tmp_path / 'nowhere'))

    def test_a_directory_without_an_acqus_file_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match='no acqus file in'):
            b2spinach(str(tmp_path))
