"""
Imports time-domain NMR data recorded by Bruker instruments:
reads the binary fid or ser file together with the acquisition and proc-
essing parameter files from the numbered experiment directory. Syntax:

    bdata = b2spinach(inpath)

Parameters:

    inpath  -  character string with the path to the numbered
               Bruker experiment directory containing the ac-
               qus file and the fid or ser file

Outputs:

    bdata['fid']         - matrix of complex free induction de-
                           cays, one per column, in the order
                           they are stored in the file; for data
                           sets with three and more dimensions
                           the loop order over the indirect di-
                           mensions is determined by the AQSEQ
                           parameter of the acqus dictionary

    bdata['acqus']       - dictionary with every parameter found
                           in the acqus file: numeric parameters
                           as scalars or arrays, string parame-
                           ters as strings or lists thereof

    bdata['acqu2s']      - same for the acqu2s file of data sets
                           with two or more dimensions

    bdata['acqu3s']      - same for the acqu3s file of data sets
                           with three or more dimensions

    bdata['acqu4s']      - same for the acqu4s file of four-di-
                           mensional data sets

    bdata['procs']       - same for the procs file of the first
                           processed data directory when present

    bdata['dirname']     - experiment directory name

    bdata['ndims_data']  - number of dimensions in the data set

    bdata['arraydim']    - number of fids the status parameter
                           files declare as acquired

    bdata['fids_in_file'] - number of fid slots held by the bina-
                           ry file, and the column count of the
                           fid matrix; exceeds arraydim when the
                           acquisition was preallocated or inter-
                           rupted, and falls short of it for non-
                           uniformly sampled data sets, where the
                           fids follow the acquisition order of
                           the sampling schedule in nus_list

    bdata['npoints']     - complex points per fid

    bdata['pulprog']     - pulse programme name

    bdata['nucleus']     - observe nucleus, e.g. '1H'

    bdata['gamma']       - magnetogyric ratio of the observe
                           nucleus, rad/(s*T)

    bdata['sfrq']        - spectrometer frequency, MHz

    bdata['at']          - acquisition time, seconds

    bdata['sw_ppm']      - spectral width, ppm

    bdata['spec_start']  - lower edge of the spectrum, ppm

    bdata['digshift']    - group delay of the digital filter in
                           complex points; the first round(dig-
                           shift) points of each fid precede the
                           start of the true signal

    bdata['grad_amps']   - gradient amplitudes, T/m, present
                           when the difflist file exists

    bdata['vd_list']     - variable delay list, seconds, present
                           when the vdlist file exists

    bdata['vc_list']     - variable counter list, present when
                           the vclist file exists

    bdata['nus_list']    - non-uniform sampling schedule, one
                           row per sampled fid and one column
                           per indirect dimension, present
                           when the nuslist file exists

Adapted from the brukerimport() function of the GNAT package by:

    Dr. Mathias Nilsson
    School of Chemistry, University of Manchester,
    Oxford Road, Manchester M13 9PL, UK
    mathias.nilsson@manchester.ac.uk

Translated from b2spinach.m

MATLAB implementation author(s):

    mathias.nilsson@manchester.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=b2spinach.m

"""

from __future__ import annotations

import math
import os
import re

import numpy as np

from spintropy import spin

# Decimation factors of older Bruker DSP firmware, one per row of the
# group delay table below
# fmt: off
_DECIMS = np.array([2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192,
                    256, 384, 512, 768, 1024, 1536, 2048])

# Group delay table, one row per DECIM, columns DSPFVS 10 to 12
_DELAYS = np.array([[44.7500000000, 46.000, 46.311], [33.5000000000, 36.500, 36.530],
                    [66.6250000000, 48.000, 47.870], [59.0833333333, 50.167, 50.229],
                    [68.5625000000, 53.250, 53.289], [60.3750000000, 69.500, 69.551],
                    [69.5312500000, 72.250, 71.600], [61.0208333333, 70.167, 70.184],
                    [70.0156250000, 72.750, 72.138], [61.3437500000, 70.500, 70.528],
                    [70.2578125000, 73.000, 72.348], [61.5052083333, 70.667, 70.700],
                    [70.3789062500, 72.500, 72.524], [61.5859375000, 71.333, np.nan],
                    [70.4394531250, 72.250, np.nan], [61.6263020833, 71.667, np.nan],
                    [70.4697265625, 72.125, np.nan], [61.6464843750, 71.833, np.nan],
                    [70.4848632813, 72.063, np.nan], [61.6565755208, 71.917, np.nan],
                    [70.4924316406, 72.031, np.nan]])
# fmt: on

# The number forms MATLAB's %f conversion and str2double accept
# DIV: 2b6ced248dedd5c4b0bfe3
_MATLAB_FLOAT = re.compile(r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:inf|nan)', re.IGNORECASE)


def _grumble(inpath: str) -> None:
    """Consistency enforcement."""
    if not isinstance(inpath, str):
        raise ValueError('inpath must be a character string.')
    if not os.path.isdir(inpath):
        raise ValueError('directory ' + inpath + ' does not exist.')
    if not os.path.isfile(os.path.join(inpath, 'acqus')):
        raise ValueError('no acqus file in ' + inpath)


def _str2double(text: str) -> float:
    """MATLAB's str2double: the number, or NaN when the text is not one."""
    if _MATLAB_FLOAT.fullmatch(text.strip()) is None:
        return math.nan
    return float(text)


# DIV: 6681ceb1081c95a5ee4f13
def _whole(value: float, what: str) -> int:
    """Whole-number value of a parameter that Python must use as a count."""
    if float(value) != int(value):
        raise ValueError(what + ' must be a whole number.')
    return int(value)


def _read_jcamp(file_path: str) -> dict:
    """Reads a Bruker JCAMP-DX parameter file into a dictionary."""

    # Read the file as a list of lines
    with open(file_path, 'r', encoding='latin-1') as file_handle:
        all_lines = re.split(r'\r?\n', file_handle.read())

    # Loop over the lines
    params: dict = {}
    line_num = 0
    while line_num < len(all_lines):
        # Read the next line
        text_line = all_lines[line_num]
        line_num = line_num + 1

        # Only private parameter lines are of interest
        if not text_line.startswith('##$'):
            continue

        # Cut off inline comments
        dollar_pos = text_line.find('$$')
        if dollar_pos != -1:
            text_line = text_line[:dollar_pos]

        # Split the name from the value
        eq_pos = text_line.find('=')
        if eq_pos == -1:
            # DIV: cd8673d0167eea4f0b87e3
            raise ValueError('parameter line without a value in ' + file_path + ': ' + text_line)
        par_name = text_line[3:eq_pos]
        par_value = text_line[(eq_pos + 1) :].strip()

        # Assemble multi-line array values
        if re.fullmatch(r'\(\d+\.\.\d+\)', par_value) is not None:
            par_value = ''
            while line_num < len(all_lines):
                next_line = all_lines[line_num]
                if next_line.startswith('##') or next_line.startswith('$$'):
                    break
                par_value = par_value + ' ' + next_line
                line_num = line_num + 1
            par_value = par_value.strip()

        # Branch on the value type
        if '<' in par_value:
            # Strip the angle brackets from strings
            str_toks = re.findall(r'<([^<>]*)>', par_value)

            # Store single strings as characters, string lists as lists
            if len(str_toks) == 1:
                params[par_name] = str_toks[0]
            else:
                params[par_name] = str_toks

        else:
            # Convert to numbers with text fallback
            num_value = []
            all_numeric = True
            for token in par_value.split():
                if _MATLAB_FLOAT.fullmatch(token) is None:
                    all_numeric = False
                    break
                num_value.append(float(token))

            # Store numbers as scalars or arrays, anything else as text
            if (not all_numeric) or (len(num_value) == 0):
                params[par_name] = par_value
            elif len(num_value) == 1:
                params[par_name] = num_value[0]
            else:
                params[par_name] = np.array(num_value)

    return params


def _read_list(file_path: str) -> np.ndarray:
    """Reads a Bruker list file with optional time unit suffixes."""

    # Read the file as a list of lines
    with open(file_path, 'r', encoding='latin-1') as file_handle:
        all_lines = re.split(r'\r?\n', file_handle.read())

    # Drop empty lines
    all_lines = [text_line.strip() for text_line in all_lines]
    all_lines = [text_line for text_line in all_lines if text_line]

    # Refuse empty list files
    if len(all_lines) == 0:
        raise ValueError('list file is empty: ' + file_path)

    # Split the lines into whitespace-separated entries
    split_lines = [text_line.split() for text_line in all_lines]

    # Require a consistent entry count per line
    n_cols = len(split_lines[0])
    if any(len(entries) != n_cols for entries in split_lines):
        raise ValueError('inconsistent number of columns in ' + file_path)

    # Preallocate the values
    vals = np.zeros((len(split_lines), n_cols))

    # Loop over the entries
    for n in range(len(split_lines)):
        for k in range(n_cols):
            # Convert time unit suffixes into multipliers
            entry = split_lines[n][k]
            if entry[-1] == 'n':
                multiplier = 1e-9
                entry = entry[:-1]
            elif entry[-1] == 'u':
                multiplier = 1e-6
                entry = entry[:-1]
            elif entry[-1] == 'm':
                multiplier = 1e-3
                entry = entry[:-1]
            elif entry[-1] == 's':
                multiplier = 1.0
                entry = entry[:-1]
            else:
                multiplier = 1.0

            # Convert the value into a number
            vals[n, k] = multiplier * _str2double(entry)

            # Make sure the conversion succeeded
            if np.isnan(vals[n, k]):
                raise ValueError('cannot interpret list file entry: ' + split_lines[n][k])

    return vals


def b2spinach(inpath: str) -> dict:
    """Import time-domain NMR data recorded by Bruker instruments.

    Parameters
    ----------
    inpath : str
        Path to the numbered Bruker experiment directory containing the
        acqus file and the fid or ser file.

    Returns
    -------
    bdata : dict
        Dictionary with the keys listed in the module header: always
        'dirname', 'ndims_data', 'acqus', 'arraydim', 'npoints',
        'pulprog', 'nucleus', 'gamma', 'sfrq', 'sw_ppm', 'at',
        'spec_start', 'digshift', 'fids_in_file' and 'fid'; and
        'acqu2s', 'acqu3s', 'acqu4s', 'procs', 'grad_amps', 'vd_list',
        'vc_list' and 'nus_list' when the corresponding files exist.
    """

    # Check consistency
    _grumble(inpath)

    # Store the directory name
    bdata: dict = {'dirname': inpath}

    # Refuse data with more than four dimensions
    if os.path.isfile(os.path.join(inpath, 'acqu5s')):
        raise ValueError('data sets with more than four dimensions are not supported.')

    # Detect data dimension from the status parameter files
    if os.path.isfile(os.path.join(inpath, 'acqu4s')):
        bdata['ndims_data'] = 4
    elif os.path.isfile(os.path.join(inpath, 'acqu3s')):
        bdata['ndims_data'] = 3
    elif os.path.isfile(os.path.join(inpath, 'acqu2s')):
        bdata['ndims_data'] = 2
    else:
        bdata['ndims_data'] = 1

    # Read acquisition status parameters for every dimension
    bdata['acqus'] = _read_jcamp(os.path.join(inpath, 'acqus'))
    if bdata['ndims_data'] >= 2:
        bdata['acqu2s'] = _read_jcamp(os.path.join(inpath, 'acqu2s'))
    if bdata['ndims_data'] >= 3:
        bdata['acqu3s'] = _read_jcamp(os.path.join(inpath, 'acqu3s'))
    if bdata['ndims_data'] >= 4:
        bdata['acqu4s'] = _read_jcamp(os.path.join(inpath, 'acqu4s'))

    # Read processing parameters when present
    if os.path.isfile(os.path.join(inpath, 'pdata', '1', 'procs')):
        bdata['procs'] = _read_jcamp(os.path.join(inpath, 'pdata', '1', 'procs'))

    # Count the fids in the data set
    bdata['arraydim'] = 1
    if bdata['ndims_data'] >= 2:
        bdata['arraydim'] = bdata['arraydim'] * _whole(bdata['acqu2s']['TD'], 'TD in acqu2s')
    if bdata['ndims_data'] >= 3:
        bdata['arraydim'] = bdata['arraydim'] * _whole(bdata['acqu3s']['TD'], 'TD in acqu3s')
    if bdata['ndims_data'] >= 4:
        bdata['arraydim'] = bdata['arraydim'] * _whole(bdata['acqu4s']['TD'], 'TD in acqu4s')

    # Complex points per fid
    bdata['npoints'] = bdata['acqus']['TD'] / 2

    # Pulse programme name and observe nucleus
    bdata['pulprog'] = bdata['acqus']['PULPROG']
    bdata['nucleus'] = bdata['acqus']['NUC1']

    # Magnetogyric ratio of the observe nucleus
    # DIV: 0971e3fe8f9a63aad62095
    _, bdata['gamma'], _ = spin(bdata['nucleus'])

    # Spectrometer frequency, MHz
    bdata['sfrq'] = bdata['acqus']['SFO1']

    # Spectral width, ppm
    bdata['sw_ppm'] = bdata['acqus']['SW']

    # Acquisition time, seconds
    bdata['at'] = bdata['npoints'] / (bdata['sw_ppm'] * bdata['sfrq'])

    # Spectrum lower edge from processing or acquisition parameters
    if 'procs' in bdata:
        bdata['spec_start'] = bdata['procs']['OFFSET'] - bdata['sw_ppm']
    else:
        bdata['spec_start'] = (
            1e6 * (bdata['acqus']['SFO1'] / bdata['acqus']['BF1'] - 1)
            - 0.5 * bdata['sw_ppm'] * bdata['acqus']['SFO1'] / bdata['acqus']['BF1']
        )

    # Digital filter group delay in complex points
    if ('DIGMOD' in bdata['acqus']) and (bdata['acqus']['DIGMOD'] == 0):
        # Analogue filtering has no group delay
        bdata['digshift'] = 0

    elif ('GRPDLY' in bdata['acqus']) and (bdata['acqus']['GRPDLY'] != -1):
        # Modern hardware reports the group delay directly
        bdata['digshift'] = bdata['acqus']['GRPDLY']

    elif ('DECIM' in bdata['acqus']) and (bdata['acqus']['DECIM'] != 1):
        # Make sure the firmware version is present
        if 'DSPFVS' not in bdata['acqus']:
            raise ValueError('DECIM without DSPFVS in acqus: cannot get the group delay.')

        # Locate the decimation factor
        decim_row = np.flatnonzero(_DECIMS == bdata['acqus']['DECIM'])
        if decim_row.size == 0:
            raise ValueError('unknown DECIM value in acqus.')

        # Branch on the firmware version
        if (bdata['acqus']['DSPFVS'] >= 10) and (bdata['acqus']['DSPFVS'] <= 12):
            # Tabulated group delays of the DMX generation
            bdata['digshift'] = _DELAYS[decim_row[0], _whole(bdata['acqus']['DSPFVS'], 'DSPFVS in acqus') - 10]
            if np.isnan(bdata['digshift']):
                raise ValueError('unknown DECIM and DSPFVS combination in acqus.')

        elif bdata['acqus']['DSPFVS'] == 13:
            # Closed form group delay of the 13 firmware family
            bdata['digshift'] = 3 - 1 / (2 * bdata['acqus']['DECIM'])

        else:
            # Complain and bomb out
            raise ValueError('unknown DSPFVS value in acqus.')

    else:
        # Data without digital filtering
        bdata['digshift'] = 0

    # Binary data byte order
    if bdata['acqus']['BYTORDA'] == 0:
        byte_order = '<'
    elif bdata['acqus']['BYTORDA'] == 1:
        byte_order = '>'
    else:
        raise ValueError('unknown BYTORDA value in acqus.')

    # Binary data type and file block size in points
    if bdata['acqus']['DTYPA'] == 0:
        data_type = 'i4'
        block_pts = 256
    elif bdata['acqus']['DTYPA'] == 1:
        data_type = 'f4'
        block_pts = 256
    elif bdata['acqus']['DTYPA'] == 2:
        data_type = 'f8'
        block_pts = 128
    else:
        raise ValueError('unknown DTYPA value in acqus.')

    # Stored points per fid, padded to whole 1024-byte blocks
    n_real_pts = _whole(2 * bdata['npoints'], 'TD in acqus')
    padded_pts = block_pts * math.ceil(n_real_pts / block_pts)

    # Locate the binary data file
    if bdata['ndims_data'] == 1:
        bin_path = os.path.join(inpath, 'fid')
    else:
        bin_path = os.path.join(inpath, 'ser')
    if not os.path.isfile(bin_path):
        raise ValueError('file not found: ' + bin_path)

    # Read the binary data
    data_pts = np.fromfile(bin_path, dtype=np.dtype(byte_order + data_type)).astype(np.float64)

    # Get the per-fid stride, padded or unpadded
    if data_pts.size % padded_pts == 0:
        fid_stride = padded_pts
    elif data_pts.size % n_real_pts == 0:
        fid_stride = n_real_pts
    else:
        raise ValueError('the size of the data file does not match the acqus parameters.')

    # Count the fids held by the file, at least the declared number
    bdata['fids_in_file'] = data_pts.size // fid_stride
    if (bdata['fids_in_file'] < bdata['arraydim']) and (not os.path.isfile(os.path.join(inpath, 'nuslist'))):
        raise ValueError('the data file holds fewer fids than the status parameters declare.')

    # Reshape and drop the block padding
    # DIV: bb2bb00e949bb98718c7bc
    data_pts = data_pts.reshape((fid_stride, bdata['fids_in_file']), order='F')
    data_pts = data_pts[:n_real_pts, :]

    # Assemble complex fids using the Bruker sign convention
    bdata['fid'] = data_pts[0::2, :] - 1j * data_pts[1::2, :]

    # Apply the binary scaling exponent
    bdata['fid'] = (2 ** bdata['acqus']['NC']) * bdata['fid']

    # Gradient amplitudes in T/m when a difflist file is present
    if os.path.isfile(os.path.join(inpath, 'difflist')):
        bdata['grad_amps'] = 0.01 * _read_list(os.path.join(inpath, 'difflist'))
    elif os.path.isfile(os.path.join(inpath, 'difflist.txt')):
        bdata['grad_amps'] = 0.01 * _read_list(os.path.join(inpath, 'difflist.txt'))

    # Variable delay list in seconds when present
    if os.path.isfile(os.path.join(inpath, 'vdlist')):
        bdata['vd_list'] = _read_list(os.path.join(inpath, 'vdlist'))

    # Variable counter list when present
    if os.path.isfile(os.path.join(inpath, 'vclist')):
        bdata['vc_list'] = _read_list(os.path.join(inpath, 'vclist'))

    # Non-uniform sampling schedule when present
    if os.path.isfile(os.path.join(inpath, 'nuslist')):
        bdata['nus_list'] = _read_list(os.path.join(inpath, 'nuslist'))

    return bdata
