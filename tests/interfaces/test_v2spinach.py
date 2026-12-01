"""Tests for src/spintropy/interfaces/v2spinach.py.

The Varian experiment directory is written here from its documented
layout - a binary `fid` container and a text `procpar` file - so that the
multi-trace, multi-block-header and parameter-parsing arithmetic can be
exercised without a vendor dataset; the expected complex samples are
computed by hand from the values laid down, never by calling the reader.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from spintropy import v2spinach

# Varian data-file header: six int32, two int16, one int32
FILE_HEADER = '>iiiiii'

# One block header is 28 bytes: four int16, one int32, four float32
BLOCK_HEADER_BYTES = 28

# Pack code, bytes per point and block status bits of each stored sample type
SAMPLE_TYPES = {'float32': ('f', 4, 1 << 3), 'int32': ('i', 4, 1 << 2), 'int16': ('h', 2, 0)}

# The six parameters that v2spinach reads unconditionally from procpar
MINIMAL_PROCPAR = [
    ('arraydim', [1.0]),
    ('sfrq', [500.0]),
    ('at', [0.5]),
    ('sw', [5000.0]),
    ('rfp', [0.0]),
    ('rfl', [1000.0]),
]


def write_varian_fid(
    directory, nblocks, ntraces, npts, nbheaders, data_type='float32', tbytes=None, bbytes=None, status=None
):
    """Write a synthetic Varian fid file and return the samples written.

    Sample s of trace t of block m carries the value 100*m + 10*t + s, so
    that every element of the file is distinguishable from every other.
    """
    samples = [[[100.0 * m + 10.0 * t + s for s in range(npts)] for t in range(ntraces)] for m in range(nblocks)]
    pack_code, ebytes, status_bits = SAMPLE_TYPES[data_type]
    if tbytes is None:
        tbytes = ebytes * npts
    if bbytes is None:
        bbytes = ntraces * tbytes + BLOCK_HEADER_BYTES * nbheaders
    with open(directory / 'fid', 'wb') as f:
        f.write(struct.pack(FILE_HEADER, nblocks, ntraces, npts, ebytes, tbytes, bbytes))
        f.write(struct.pack('>hh', 0, 0))
        f.write(struct.pack('>i', nbheaders))
        for m in range(nblocks):
            # The block status bits select the stored sample type
            header = struct.pack('>hhhh', 0, status_bits if status is None else status, m + 1, 0)
            header += struct.pack('>i', 1) + struct.pack('>ffff', 0.0, 0.0, 0.0, 0.0)
            assert len(header) == BLOCK_HEADER_BYTES
            f.write(header)

            # Any further block headers are padding that the reader must skip
            f.write(b'\x00' * (BLOCK_HEADER_BYTES * (nbheaders - 1)))

            flat = [value for trace in samples[m] for value in trace]
            if pack_code != 'f':
                flat = [int(value) for value in flat]
            f.write(struct.pack('>' + pack_code * (ntraces * npts), *flat))
    return samples


def procpar_text(params):
    """Render a procpar file body from a list of (name, value) pairs.

    A value that is a list of numbers becomes a basic-type-1 parameter and
    a value that is a string or a list of strings a basic-type-2 one; the
    three-line name/value/enumeration layout is the one v2spinach reads.
    """
    lines = []
    for par_name, par_value in params:
        if isinstance(par_value, str):
            par_value = [par_value]
        if isinstance(par_value[0], str):
            lines.append(par_name + ' 2 2 0 0 0 0 0 0 0 0')
            lines.append(str(len(par_value)) + ' "' + par_value[0] + '"')
            lines.extend(['"' + extra + '"' for extra in par_value[1:]])
        else:
            lines.append(par_name + ' 1 1 0 0 0 0 0 0 0 0')
            lines.append(' '.join([str(len(par_value))] + [repr(number) for number in par_value]))
        lines.append('0')
    return '\n'.join(lines) + '\n'


def write_experiment(directory, extra_params=(), procpar_body=None, **fid_kwargs):
    """Write a complete experiment directory and return the fid samples."""
    fid_kwargs.setdefault('nblocks', 1)
    fid_kwargs.setdefault('ntraces', 1)
    fid_kwargs.setdefault('npts', 8)
    fid_kwargs.setdefault('nbheaders', 1)
    samples = write_varian_fid(directory, **fid_kwargs)
    if procpar_body is None:
        procpar_body = procpar_text(MINIMAL_PROCPAR + list(extra_params))
    (directory / 'procpar').write_text(procpar_body)
    return samples


def expected_column(samples, m, t, npts):
    """Interleaved real/imaginary pairs of one trace, computed by hand."""
    trace = samples[m][t]
    return np.array([trace[2 * k] + 1j * trace[2 * k + 1] for k in range(npts // 2)])


class TestSingleTrace:
    """The legacy single-trace, single-header case must be unchanged."""

    def test_it_returns_one_column_per_block(self, tmp_path):
        samples = write_experiment(tmp_path, nblocks=3, ntraces=1, npts=8, nbheaders=1)
        vdata = v2spinach(str(tmp_path))
        assert vdata['fid'].shape == (4, 3)
        for m in range(3):
            assert np.allclose(vdata['fid'][:, m], expected_column(samples, m, 0, 8))

    def test_it_reports_the_header_fields(self, tmp_path):
        write_experiment(tmp_path, nblocks=2, ntraces=1, npts=4, nbheaders=1)
        vdata = v2spinach(str(tmp_path))
        assert vdata['nblocks'] == 2
        assert vdata['ntraces'] == 1
        assert vdata['np'] == 4
        assert vdata['ebytes'] == 4
        assert vdata['tbytes'] == 16
        assert vdata['nbheaders'] == 1
        assert vdata['dirname'] == str(tmp_path)


class TestMultipleTraces:
    """One column per trace, in file order."""

    def test_the_fid_has_ntraces_times_nblocks_columns(self, tmp_path):
        write_experiment(tmp_path, nblocks=3, ntraces=2, npts=8, nbheaders=1)
        vdata = v2spinach(str(tmp_path))
        assert vdata['fid'].shape == (4, 6)

    def test_every_trace_lands_in_its_own_column(self, tmp_path):
        samples = write_experiment(tmp_path, nblocks=3, ntraces=2, npts=8, nbheaders=1)
        vdata = v2spinach(str(tmp_path))
        for m in range(3):
            for t in range(2):
                column = vdata['fid'][:, m * 2 + t]
                assert np.allclose(column, expected_column(samples, m, t, 8))


class TestExtraBlockHeaders:
    """nbheaders > 1 means further 28-byte headers that carry no samples."""

    def test_the_extra_headers_are_skipped(self, tmp_path):
        samples = write_experiment(tmp_path, nblocks=3, ntraces=2, npts=8, nbheaders=2)
        vdata = v2spinach(str(tmp_path))
        assert vdata['fid'].shape == (4, 6)
        for m in range(3):
            for t in range(2):
                column = vdata['fid'][:, m * 2 + t]
                assert np.allclose(column, expected_column(samples, m, t, 8))

    def test_a_skipped_header_is_not_read_as_data(self, tmp_path):
        # The padding is all zeros; reading it as samples would put a zero
        # column at the front and shift everything that follows
        write_experiment(tmp_path, nblocks=2, ntraces=1, npts=8, nbheaders=3)
        vdata = v2spinach(str(tmp_path))
        assert vdata['fid'][0, 0] == pytest.approx(0.0 + 1j * 1.0)
        assert vdata['fid'][0, 1] == pytest.approx(100.0 + 1j * 101.0)


class TestSampleTypes:
    """The block status bits select float32, int32 or int16 samples."""

    @pytest.mark.parametrize('data_type', ['float32', 'int32', 'int16'])
    def test_every_stored_type_reads_back(self, tmp_path, data_type):
        samples = write_experiment(tmp_path, nblocks=2, ntraces=2, npts=8, data_type=data_type)
        vdata = v2spinach(str(tmp_path))
        for m in range(2):
            for t in range(2):
                column = vdata['fid'][:, m * 2 + t]
                assert np.allclose(column, expected_column(samples, m, t, 8))


class TestFidHeaderChecks:
    """The header is checked for internal consistency before anything is read."""

    def test_it_rejects_a_trace_size_that_disagrees_with_the_point_count(self, tmp_path):
        write_experiment(tmp_path, nblocks=1, ntraces=1, npts=8, tbytes=64, bbytes=92)
        with pytest.raises(ValueError, match='inconsistent trace and block sizes'):
            v2spinach(str(tmp_path))

    def test_it_rejects_a_block_size_that_disagrees_with_the_trace_size(self, tmp_path):
        write_experiment(tmp_path, nblocks=1, ntraces=1, npts=8, bbytes=99)
        with pytest.raises(ValueError, match='inconsistent trace and block sizes'):
            v2spinach(str(tmp_path))

    def test_it_rejects_a_truncated_block(self, tmp_path):
        write_experiment(tmp_path, nblocks=1, ntraces=1, npts=8)
        full_file = (tmp_path / 'fid').read_bytes()
        (tmp_path / 'fid').write_bytes(full_file[:-8])
        with pytest.raises(ValueError, match='unexpected end of the fid file.'):
            v2spinach(str(tmp_path))


class TestProcparParsing:
    """Every parameter in procpar is returned, numbers as arrays and text as strings."""

    def test_it_reads_a_numeric_parameter(self, tmp_path):
        write_experiment(tmp_path, extra_params=[('gzlvl1', [1.0, 2.0, 3.0])])
        vdata = v2spinach(str(tmp_path))
        assert np.allclose(vdata['procpar']['gzlvl1'], [1.0, 2.0, 3.0])
        assert np.allclose(vdata['procpar']['sfrq'], [500.0])

    def test_a_numeric_parameter_may_continue_across_lines(self, tmp_path):
        body = procpar_text(MINIMAL_PROCPAR) + 'gzlvl1 1 1 0 0 0 0 0 0 0 0\n5 1.0 2.0\n3.0 4.0\n5.0\n0\n'
        write_experiment(tmp_path, procpar_body=body)
        vdata = v2spinach(str(tmp_path))
        assert np.allclose(vdata['procpar']['gzlvl1'], [1.0, 2.0, 3.0, 4.0, 5.0])

    def test_a_single_string_is_stored_as_a_string(self, tmp_path):
        write_experiment(tmp_path, extra_params=[('seqfil', 'Oneshot')])
        vdata = v2spinach(str(tmp_path))
        assert vdata['procpar']['seqfil'] == 'Oneshot'

    def test_several_strings_are_stored_as_a_list(self, tmp_path):
        write_experiment(tmp_path, extra_params=[('array', ['gzlvl1', 'd2', 'phase'])])
        vdata = v2spinach(str(tmp_path))
        assert vdata['procpar']['array'] == ['gzlvl1', 'd2', 'phase']

    def test_a_string_may_span_several_lines(self, tmp_path):
        body = procpar_text(MINIMAL_PROCPAR) + 'comment 2 2 0 0 0 0 0 0 0 0\n1 "first\nsecond"\n0\n'
        write_experiment(tmp_path, procpar_body=body)
        vdata = v2spinach(str(tmp_path))
        assert vdata['procpar']['comment'] == 'first\nsecond'

    def test_stray_empty_lines_are_skipped(self, tmp_path):
        body = '\n\n' + procpar_text(MINIMAL_PROCPAR) + '\n\n'
        write_experiment(tmp_path, procpar_body=body)
        vdata = v2spinach(str(tmp_path))
        assert np.allclose(vdata['procpar']['at'], [0.5])

    def test_it_refuses_an_unknown_basic_type(self, tmp_path):
        body = procpar_text(MINIMAL_PROCPAR) + 'oddball 1 3 0 0 0 0 0 0 0 0\n1 1.0\n0\n'
        write_experiment(tmp_path, procpar_body=body)
        with pytest.raises(ValueError, match='unknown basic type in procpar parameter oddball'):
            v2spinach(str(tmp_path))

    def test_it_refuses_a_string_with_no_closing_quote(self, tmp_path):
        body = procpar_text(MINIMAL_PROCPAR) + 'comment 2 2 0 0 0 0 0 0 0 0\n1 "unterminated\n'
        write_experiment(tmp_path, procpar_body=body)
        with pytest.raises(ValueError, match='unexpected end of the procpar file.'):
            v2spinach(str(tmp_path))


class TestDerivedParameters:
    """The spectral parameters computed from procpar."""

    def test_it_computes_the_unconditional_parameters(self, tmp_path):
        write_experiment(tmp_path, nblocks=1, ntraces=1, npts=8)
        vdata = v2spinach(str(tmp_path))
        assert vdata['npoints'] == 4
        assert np.allclose(vdata['arraydim'], [1.0])
        assert np.allclose(vdata['sfrq'], [500.0])
        assert np.allclose(vdata['at'], [0.5])

        # sw/sfrq = 5000/500 and (rfp-rfl)/sfrq = (0-1000)/500
        assert np.allclose(vdata['sw_ppm'], [10.0])
        assert np.allclose(vdata['spec_start'], [-2.0])

    def test_the_optional_parameters_are_absent_by_default(self, tmp_path):
        write_experiment(tmp_path)
        vdata = v2spinach(str(tmp_path))
        for key in ['ni', 'grad_amps', 'big_delta', 'small_delta', 'gamma', 'dosy_const']:
            assert key not in vdata

    def test_it_reports_the_indirect_dimension_when_present(self, tmp_path):
        write_experiment(tmp_path, extra_params=[('ni', [64.0])])
        vdata = v2spinach(str(tmp_path))
        assert np.allclose(vdata['ni'], [64.0])

    def test_gradient_amplitudes_come_from_gcal(self, tmp_path):
        write_experiment(tmp_path, extra_params=[('gzlvl1', [1000.0, 2000.0]), ('gcal_', [0.002])])
        vdata = v2spinach(str(tmp_path))
        assert np.allclose(vdata['grad_amps'], [0.01 * 0.002 * 1000.0, 0.01 * 0.002 * 2000.0])

    def test_gradient_amplitudes_fall_back_to_dac_to_g(self, tmp_path):
        write_experiment(tmp_path, extra_params=[('gzlvl1', [1000.0]), ('DAC_to_G', [0.003])])
        vdata = v2spinach(str(tmp_path))
        assert np.allclose(vdata['grad_amps'], [0.01 * 0.003 * 1000.0])

    def test_gcal_wins_over_dac_to_g(self, tmp_path):
        extra = [('gzlvl1', [1000.0]), ('gcal_', [0.002]), ('DAC_to_G', [0.003])]
        write_experiment(tmp_path, extra_params=extra)
        vdata = v2spinach(str(tmp_path))
        assert np.allclose(vdata['grad_amps'], [0.01 * 0.002 * 1000.0])

    def test_it_reports_the_diffusion_delays_when_present(self, tmp_path):
        write_experiment(tmp_path, extra_params=[('del', [0.1]), ('gt1', [0.002])])
        vdata = v2spinach(str(tmp_path))
        assert np.allclose(vdata['big_delta'], [0.1])
        assert np.allclose(vdata['small_delta'], [0.002])

    def test_it_computes_the_stejskal_tanner_factor(self, tmp_path):
        extra = [('dosygamma', [2.675e8]), ('dosytimecubed', [1.5e-6])]
        write_experiment(tmp_path, extra_params=extra)
        vdata = v2spinach(str(tmp_path))
        assert np.allclose(vdata['gamma'], [2.675e8])
        assert np.allclose(vdata['dosy_const'], [(2.675e8**2) * 1.5e-6])

    def test_gamma_without_the_time_factor_gives_no_dosy_const(self, tmp_path):
        write_experiment(tmp_path, extra_params=[('dosygamma', [2.675e8])])
        vdata = v2spinach(str(tmp_path))
        assert np.allclose(vdata['gamma'], [2.675e8])
        assert 'dosy_const' not in vdata


class TestGrumble:
    """Consistency enforcement mirrors the .m grumble subfunction."""

    def test_it_refuses_a_non_string_path(self):
        with pytest.raises(ValueError, match='inpath must be a character string.'):
            v2spinach(42)

    def test_it_refuses_a_directory_that_does_not_exist(self, tmp_path):
        missing = tmp_path / 'no_such_experiment'
        with pytest.raises(ValueError, match='does not exist.'):
            v2spinach(str(missing))

    def test_it_refuses_a_directory_with_no_fid_file(self, tmp_path):
        (tmp_path / 'procpar').write_text(procpar_text(MINIMAL_PROCPAR))
        with pytest.raises(ValueError, match='no fid file in'):
            v2spinach(str(tmp_path))

    def test_it_refuses_a_directory_with_no_procpar_file(self, tmp_path):
        write_varian_fid(tmp_path, nblocks=1, ntraces=1, npts=8, nbheaders=1)
        with pytest.raises(ValueError, match='no procpar file in'):
            v2spinach(str(tmp_path))


class TestBlockStatusSaturation:
    """`bitget(uint16(vdata.block(n).status),1:16)`, as v2spinach.m reads the status word.

    The status word is read as a signed `int16`, and MATLAB's `uint16()`
    **saturates** rather than wrapping: measured on R2025b,
    `uint16(-32760)` and `uint16(int16(-32760))` are both `0`. A negative
    status therefore makes every bit of `bitstatus` read false.

    A cast emulated with `status & 0xFFFF` is two's complement **wrap**, so a
    negative status would keep its low bits and could select a different
    sample type from the one MATLAB selects -- a silently
    different fid rather than an error. Bit 16 is not a documented Varian
    status flag, so this is unreachable on a valid file; it is pinned because
    the two casts are not the same function and only one of them is the `.m`.
    """

    def test_a_negative_status_clears_every_bit(self, tmp_path):
        # -32768 sets bit 16 alone, so the file stays a self-consistent int16
        # experiment and only the sign of the status word is in question
        write_experiment(tmp_path, nblocks=1, ntraces=1, npts=8, data_type='int16', status=-32768)
        vdata = v2spinach(str(tmp_path))

        assert vdata['block'][0]['status'] == -32768
        assert vdata['block'][0]['bitstatus'] == [0] * 16

    def test_a_positive_status_still_selects_its_sample_type(self, tmp_path):
        """The control: saturation must not disturb the reachable statuses."""

        write_experiment(tmp_path, nblocks=1, ntraces=1, npts=8, data_type='float32')
        vdata = v2spinach(str(tmp_path))

        assert vdata['block'][0]['bitstatus'][3] == 1
