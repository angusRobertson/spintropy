"""
Imports time-domain NMR data recorded by Varian and Agilent inst-
ruments: reads the binary fid file and the procpar parameter file
from the experiment directory. Syntax:

    vdata = v2spinach(inpath)

Parameters:

    inpath  -  character string with the path to the experiment
               directory containing fid and procpar files

Outputs:

    vdata['fid']         - matrix of complex free induction decays,
                           one per column, in the order they appear
                           in the file: traces within a data block
                           run first, data blocks run second

    vdata['procpar']     - dictionary with every parameter found in
                           the procpar file: numeric parameters as
                           arrays, string parameters as strings or
                           lists thereof

    vdata['dirname']     - experiment directory name

    vdata['nblocks']     - number of data blocks in the fid file

    vdata['ntraces']     - number of traces in each data block

    vdata['np']          - stored points per trace, real and imagi-
                           nary parts counted separately

    vdata['ebytes']      - bytes per stored data point

    vdata['tbytes']      - bytes per trace

    vdata['bbytes']      - bytes per data block

    vdata['version_id']  - VnmrJ version identifier

    vdata['status']      - fid file status bitfield

    vdata['nbheaders']   - number of block headers per data block

    vdata['block']       - list of block header dictionaries with
                           keys: scale, status, bitstatus, index,
                           mode, ctcount, lpval, rpval, lvl, and tlt

    vdata['npoints']     - complex points per trace

    vdata['arraydim']    - number of elements in the parameter array

    vdata['sfrq']        - spectrometer frequency, MHz

    vdata['at']          - acquisition time, seconds

    vdata['sw_ppm']      - spectral width, ppm

    vdata['spec_start']  - lower edge of the spectrum, ppm

    vdata['ni']          - increment count of the indirect dimensi-
                           on, present when procpar specifies it

    vdata['grad_amps']   - diffusion gradient amplitudes, T/m, pre-
                           sent when procpar holds a gradient array
                           and a gradient calibration factor

    vdata['big_delta']   - diffusion delay, seconds, present when
                           procpar specifies it

    vdata['small_delta'] - diffusion encoding gradient duration,
                           seconds, present when procpar specifies it

    vdata['gamma']       - magnetogyric ratio used by the diffusion
                           sequence, rad/(s*T), present when procpar
                           specifies it

    vdata['dosy_const']  - Stejskal-Tanner time factor: gamma^2 mul-
                           tiplied by the effective delta^2*(DELTA-
                           delta/3) term of the pulse sequence, pre-
                           sent when procpar specifies it; the sig-
                           nal attenuation in a pulsed field gradi-
                           ent experiment is exp(-dosy_const*g^2*D)
                           where g is the gradient amplitude in T/m
                           and D is the diffusion coefficient
                           in m^2/s

Adapted from the varianimport() function of the GNAT package by:

    Dr. Mathias Nilsson
    School of Chemistry, University of Manchester,
    Oxford Road, Manchester M13 9PL, UK

Translated from v2spinach.m

MATLAB implementation author(s):

    mathias.nilsson@manchester.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=v2spinach.m

"""

from __future__ import annotations

import os
import re
import struct

import numpy as np


def _grumble(inpath: str) -> None:
    """Consistency enforcement."""
    if not isinstance(inpath, str):
        raise ValueError('inpath must be a character string.')
    if not os.path.isdir(inpath):
        raise ValueError('directory ' + inpath + ' does not exist.')
    if not os.path.isfile(os.path.join(inpath, 'fid')):
        raise ValueError('no fid file in ' + inpath)
    if not os.path.isfile(os.path.join(inpath, 'procpar')):
        raise ValueError('no procpar file in ' + inpath)


def _scan_floats(val_line: str | None) -> list[float]:
    """Leading run of numbers on a line, the way sscanf(line,'%f') reads it."""
    if val_line is None:
        raise ValueError('unexpected end of the procpar file.')
    values = []
    for token in val_line.split():
        try:
            values.append(float(token))
        except ValueError:
            break
    return values


def _scan_count(val_line: str | None) -> int:
    """Leading integer on a line, the way sscanf(line,'%d',1) reads it."""
    if val_line is None:
        raise ValueError('unexpected end of the procpar file.')
    tokens = val_line.split()
    if not tokens:
        return 0
    leading_integer = re.match(r'[+-]?[0-9]+', tokens[0])
    if leading_integer is None:
        return 0
    return int(leading_integer.group())


def _basic_type(descr: list[str]) -> float | None:
    """Third field of a parameter description line, the way textscan reads it."""
    if len(descr) < 3:
        return None
    try:
        float(descr[1])
        return float(descr[2])
    except ValueError:
        return None


def _read_procpar(par_path: str) -> dict:
    """Parse a Varian procpar file into a dictionary of parameters."""

    # Read the procpar file
    with open(par_path, 'r') as par_file:
        par_lines = par_file.read().split('\n')

    # Line cursor; None stands in for the -1 that fgetl returns at the end
    procpar: dict = {}
    cursor = 0

    def get_line() -> str | None:
        nonlocal cursor
        if cursor >= len(par_lines):
            return None
        cursor = cursor + 1
        return par_lines[cursor - 1]

    # Loop over the parameters
    while True:
        # Read the parameter description line
        name_line = get_line()

        # Exit the loop at the end of the file
        if name_line is None:
            break

        # Skip stray empty lines
        if not name_line.strip():
            continue

        # Get the parameter name and the basic type
        descr = name_line.split()
        par_name = descr[0]
        basic_type = _basic_type(descr)

        # Read the value line
        val_line = get_line()

        # Branch on the basic type
        if basic_type == 1:
            # Read the value count and the values
            numbers = _scan_floats(val_line)
            val_count = int(numbers[0])
            par_vals = numbers[1:]

            # Read further lines if the values continue
            while len(par_vals) < val_count:
                val_line = get_line()
                par_vals = par_vals + _scan_floats(val_line)

            # Store the numeric parameter
            procpar[par_name] = np.array(par_vals, dtype=float)

        elif basic_type == 2:
            # Read the value count
            val_count = _scan_count(val_line)

            # Loop over the string values
            str_vals = []
            for k in range(val_count):
                # Move on to the next line
                if k > 0:
                    val_line = get_line()

                # Append lines until the closing quote arrives
                while val_line is None or val_line.count('"') < 2:
                    next_line = get_line()
                    if next_line is None:
                        raise ValueError('unexpected end of the procpar file.')
                    val_line = next_line if val_line is None else val_line + '\n' + next_line

                # Extract the text between the outermost quotes
                quote_pos = [n for n, character in enumerate(val_line) if character == '"']
                str_vals.append(val_line[(quote_pos[0] + 1) : quote_pos[-1]])

            # Store single strings as characters, string arrays as lists
            if val_count == 1:
                procpar[par_name] = str_vals[0]
            else:
                procpar[par_name] = str_vals

        else:
            # Complain and bomb out
            raise ValueError('unknown basic type in procpar parameter ' + par_name)

        # Skip the enumeration line
        get_line()

    return procpar


def v2spinach(inpath: str) -> dict:
    """Import time-domain NMR data recorded by Varian and Agilent instruments.

    Parameters
    ----------
    inpath : str
        Path to the experiment directory containing fid and procpar files.

    Returns
    -------
    vdata : dict
        Dictionary with the following keys:

        - 'fid': matrix of complex free induction decays, one per column, in
          the order they appear in the file: traces within a data block run
          first, data blocks run second
        - 'procpar': dictionary with every parameter found in the procpar
          file: numeric parameters as arrays, string parameters as strings
          or lists thereof
        - 'dirname': experiment directory name
        - 'nblocks': number of data blocks in the fid file
        - 'ntraces': number of traces in each data block
        - 'np': stored points per trace, real and imaginary parts counted
          separately
        - 'ebytes': bytes per stored data point
        - 'tbytes': bytes per trace
        - 'bbytes': bytes per data block
        - 'version_id': VnmrJ version identifier
        - 'status': fid file status bitfield
        - 'nbheaders': number of block headers per data block
        - 'block': list of block header dictionaries with keys scale, status,
          bitstatus, index, mode, ctcount, lpval, rpval, lvl, and tlt
        - 'npoints': complex points per trace
        - 'arraydim': number of elements in the parameter array
        - 'sfrq': spectrometer frequency, MHz
        - 'at': acquisition time, seconds
        - 'sw_ppm': spectral width, ppm
        - 'spec_start': lower edge of the spectrum, ppm
        - 'ni': increment count of the indirect dimension, present when
          procpar specifies it
        - 'grad_amps': diffusion gradient amplitudes, T/m, present when
          procpar holds a gradient array and a gradient calibration factor
        - 'big_delta': diffusion delay, seconds, present when procpar
          specifies it
        - 'small_delta': diffusion encoding gradient duration, seconds,
          present when procpar specifies it
        - 'gamma': magnetogyric ratio used by the diffusion sequence,
          rad/(s*T), present when procpar specifies it
        - 'dosy_const': Stejskal-Tanner time factor: gamma^2 multiplied by
          the effective delta^2*(DELTA-delta/3) term of the pulse sequence,
          present when procpar specifies it; the signal attenuation in a
          pulsed field gradient experiment is exp(-dosy_const*g^2*D) where g
          is the gradient amplitude in T/m and D is the diffusion
          coefficient in m^2/s
    """

    # Check consistency
    _grumble(inpath)

    # Store the directory name
    vdata: dict = {'dirname': inpath}

    # Open the fid file, big-endian
    with open(os.path.join(inpath, 'fid'), 'rb') as fid_file:
        # Read the fid file header
        vdata['nblocks'] = struct.unpack('>i', fid_file.read(4))[0]
        vdata['ntraces'] = struct.unpack('>i', fid_file.read(4))[0]
        vdata['np'] = struct.unpack('>i', fid_file.read(4))[0]
        vdata['ebytes'] = struct.unpack('>i', fid_file.read(4))[0]
        vdata['tbytes'] = struct.unpack('>i', fid_file.read(4))[0]
        vdata['bbytes'] = struct.unpack('>i', fid_file.read(4))[0]
        vdata['version_id'] = struct.unpack('>h', fid_file.read(2))[0]
        vdata['status'] = struct.unpack('>h', fid_file.read(2))[0]
        vdata['nbheaders'] = struct.unpack('>i', fid_file.read(4))[0]

        # Check the header for internal consistency
        if (vdata['tbytes'] != vdata['np'] * vdata['ebytes']) or (
            vdata['bbytes'] != 28 * vdata['nbheaders'] + vdata['ntraces'] * vdata['tbytes']
        ):
            raise ValueError('inconsistent trace and block sizes in the fid file header.')

        # Preallocate the fid array
        vdata['fid'] = np.zeros((vdata['np'] // 2, vdata['nblocks'] * vdata['ntraces']), dtype=complex)

        # Preallocate the block header list
        vdata['block'] = []

        # Loop over the data blocks
        for n in range(vdata['nblocks']):
            # Read the block header
            block: dict = {}
            block['scale'] = struct.unpack('>h', fid_file.read(2))[0]
            block['status'] = struct.unpack('>h', fid_file.read(2))[0]
            # The status saturates to the uint16 range rather than wrapping, so a
            # negative int16 status clamps to zero and every one of its bits reads false
            status_u16 = min(max(block['status'], 0), 0xFFFF)
            block['bitstatus'] = [status_u16 >> k & 1 for k in range(16)]
            block['index'] = struct.unpack('>h', fid_file.read(2))[0]
            block['mode'] = struct.unpack('>h', fid_file.read(2))[0]
            block['ctcount'] = struct.unpack('>i', fid_file.read(4))[0]
            block['lpval'] = struct.unpack('>f', fid_file.read(4))[0]
            block['rpval'] = struct.unpack('>f', fid_file.read(4))[0]
            block['lvl'] = struct.unpack('>f', fid_file.read(4))[0]
            block['tlt'] = struct.unpack('>f', fid_file.read(4))[0]
            vdata['block'].append(block)

            # Skip hypercomplex block headers
            fid_file.seek(28 * (vdata['nbheaders'] - 1), os.SEEK_CUR)

            # Get the data type from the block status bits
            if block['bitstatus'][3] == 1:
                data_type = '>f4'
            elif block['bitstatus'][2] == 1:
                data_type = '>i4'
            else:
                data_type = '>i2'

            # Read the data points of the current block
            point_count = vdata['np'] * vdata['ntraces']
            block_bytes = np.dtype(data_type).itemsize * point_count
            raw_points = fid_file.read(block_bytes)

            # Make sure the block was complete
            if len(raw_points) < block_bytes:
                raise ValueError('unexpected end of the fid file.')

            # Assemble complex fids, one trace per column
            points = np.frombuffer(raw_points, dtype=data_type).astype(np.float64)
            points = points.reshape((vdata['np'], vdata['ntraces']), order='F')
            block_columns = slice(n * vdata['ntraces'], (n + 1) * vdata['ntraces'])
            vdata['fid'][:, block_columns] = points[0::2, :] + 1j * points[1::2, :]

    # Read the procpar file
    vdata['procpar'] = _read_procpar(os.path.join(inpath, 'procpar'))
    procpar = vdata['procpar']

    # Complex points per trace
    vdata['npoints'] = vdata['np'] // 2

    # Array dimension
    vdata['arraydim'] = procpar['arraydim']

    # Spectrometer frequency, MHz
    vdata['sfrq'] = procpar['sfrq']

    # Acquisition time, seconds
    vdata['at'] = procpar['at']

    # Spectral width and lower edge, ppm
    vdata['sw_ppm'] = procpar['sw'] / procpar['sfrq']
    vdata['spec_start'] = (procpar['rfp'] - procpar['rfl']) / procpar['sfrq']

    # Indirect dimension increment count when present
    if 'ni' in procpar:
        vdata['ni'] = procpar['ni']

    # Gradient amplitudes in T/m when calibration data is present
    if ('gzlvl1' in procpar) and ('gcal_' in procpar):
        vdata['grad_amps'] = 0.01 * procpar['gcal_'] * procpar['gzlvl1']
    elif ('gzlvl1' in procpar) and ('DAC_to_G' in procpar):
        vdata['grad_amps'] = 0.01 * procpar['DAC_to_G'] * procpar['gzlvl1']

    # Diffusion delay and gradient duration when present
    if 'del' in procpar:
        vdata['big_delta'] = procpar['del']
    if 'gt1' in procpar:
        vdata['small_delta'] = procpar['gt1']

    # Magnetogyric ratio and Stejskal-Tanner factor when present
    if 'dosygamma' in procpar:
        vdata['gamma'] = procpar['dosygamma']
        if 'dosytimecubed' in procpar:
            vdata['dosy_const'] = (procpar['dosygamma'] ** 2) * procpar['dosytimecubed']

    return vdata
