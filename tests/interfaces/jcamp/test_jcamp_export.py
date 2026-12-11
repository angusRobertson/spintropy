"""Byte-parity and contract tests for interfaces/jcamp/jcamp_export.py.

The file is read by other programs, so its text is the contract. Every expected
text here is what MATLAB R2025b's jcamp_export.m wrote for the same data, kept
either as the text itself or as the SHA-256 of the file's bytes. The inputs are
rebuilt here from closed forms and one exact integer generator, so that both
sides start from the same doubles.

What is easy to lose in a port of it:

- **%.17G**, with ``?`` for NaN and every digit of an integer;
- **records of at most 80 characters**, wrapped on a space that is past the
  label, with the label alone on its line when the value has no space;
- **XYDATA only for an axis equal to MATLAB's linspace to the last bit**, which
  most dwell times are not;
- **the first of two tied extremes**, which decides the sign of a zero;
- **the file is replaced only after it has been written**, with the mode a
  plainly opened file has.
"""

from __future__ import annotations

import copy
import hashlib
import os

from typing import Any

import numpy as np
import pytest

from spintropy.interfaces.jcamp import jcamp_export as module
from spintropy.interfaces.jcamp.jcamp_export import jcamp_export

BASE = {'title': 'KG parity', 'origin': 'Spinach parity', 'owner': 'Public domain'}
NMR = [['.OBSERVE FREQUENCY', 400], ['.OBSERVE NUCLEUS', '^1H']]
EMR = [
    ['.DETECTION MODE', 'CW'],
    ['.METHOD', 'SPECTRUM'],
    ['.SIMULATION SOURCE', 'Spinach'],
    ['.SIMULATION PARAMETERS', 'Synthetic test data'],
    ['.MICROWAVE FREQUENCY', 9.5e9],
]
MEASURED = [['.DETECTION MODE', 'PULSE'], ['.METHOD', 'ENDOR']]
SCALES = [1e-200, 1e-5, 1, 1e5, 1e200]
QUADRATURE = np.array([1 + 2j, -3 + 4j, 5 - 6j, -7 - 8j])


class Lcg:
    """The Park-Miller generator, exact in doubles: the same numbers on both sides."""

    def __init__(self, state):
        self.state = state

    def draw(self):
        self.state = (self.state * 16807) % 2147483647
        return self.state / 2147483647


def column(values):
    return np.array(values, dtype=float)


def export(blocks, **fields):
    data = dict(BASE)
    data['blocks'] = blocks
    data.update(fields)
    return jcamp_export(data)


def spectrum(**fields):
    block = {'title': 'Spectrum', 'type': 'NMR SPECTRUM', 'metadata': copy.deepcopy(NMR)}
    block.update({'x': column([1, 2, 4]), 'y': column([3, 4, 5]), 'xunits': 'HZ', 'yunits': 'ARBITRARY UNITS'})
    block.update(fields)
    return block


def simulation(**fields):
    block = {'title': 'EPR simulation', 'type': 'EMR SIMULATION', 'metadata': copy.deepcopy(EMR)}
    block.update({'x': column([0.3, 0.4]), 'y': column([-1, 1]), 'xunits': 'TESLA', 'yunits': 'ARBITRARY UNITS'})
    block.update(fields)
    return block


def general_pages():
    variables = [
        {'name': 'Frequency', 'symbol': 'X', 'type': 'INDEPENDENT', 'units': 'HZ'},
        {'name': 'Intensity', 'symbol': 'Y', 'type': 'DEPENDENT', 'units': 'ARBITRARY UNITS'},
        {'name': 'Time', 'symbol': 'T', 'type': 'INDEPENDENT', 'units': 'SECONDS'},
        {'name': 'Replicate', 'symbol': 'N', 'type': 'PAGE', 'units': ''},
    ]
    pages = [
        {'x': column([1, 2, 3]), 'y': column([4, 5, 6]), 'coordinates': [['T', 0.0], ['N', np.int32(1)]]},
        {'x': column([1, np.pi, 4, 5]), 'y': column([7, 8, 9, 10]), 'coordinates': [['T', 2.0], ['N', np.int32(2)]]},
        {'x': column([1, 2, 3]), 'y': column([np.nan, 1, 2]), 'coordinates': [['T', 2.0], ['N', np.int32(3)]]},
        {'x': column([1, 2, 3]), 'y': column([3, 2, 1]), 'coordinates': [['N', np.int32(3)], ['T', 0.25]]},
    ]
    for page in pages:
        page.update({'xvar': 'X', 'yvar': 'Y'})
    block = {'title': 'General pages', 'type': 'NMR SPECTRUM', 'metadata': copy.deepcopy(NMR)}
    block.update({'variables': variables, 'pages': pages})
    return block


def assigned_peaks():
    peaks = {
        'x': column([1, 2]),
        'y': column([3, 4]),
        'width': column([0.1, 0.2]),
        'multiplicity': ['S', 'D'],
        'assignment': [
            'H1(CH3), methyl',
            'H2 with a long assignment text that goes on and on to force the row beyond eighty',
        ],
        'method': 'FWHM; analytic line positions ' * 5,
    }
    block: dict[str, Any] = {'title': 'Assigned peaks', 'type': 'NMR PEAK ASSIGNMENTS', 'metadata': copy.deepcopy(NMR)}
    block.update({'peaks': peaks, 'xunits': 'PPM', 'yunits': 'ARBITRARY UNITS'})
    return block


def case_n01():
    metadata = NMR + [
        ['$COUNT', 18446744073709551615],
        ['$INT8', np.int8(-5)],
        ['$VEC', np.array([1.5, -2.25, 1e-7])],
        ['$COLUMN', np.array([[1.0], [2.0], [3.0]])],
        ['LONG DATE', '2026/11/26 12:00:00.0000 +0100'],
        ['$SINGLE', np.float32(0.1)],
        ['$EMPTY TEXT', ''],
    ]
    block = {'title': 'Test spectrum', 'type': 'NMR SPECTRUM', 'metadata': metadata}
    block.update({'x': column([5, 4, 3, 2, 1]), 'y': column([np.pi, -2, 1e-200, 1e200, 0])})
    block.update({'xunits': 'HZ', 'yunits': 'ARBITRARY UNITS', 'xname': 'Frequency', 'yname': 'Intensity'})
    return [block]


def case_n02():
    lcg = Lcg(20261126)
    x = np.zeros(40)
    y = np.zeros(40)
    for n in range(40):
        x[n] = (lcg.draw() - 0.5) * 1e3
        y[n] = (lcg.draw() - 0.5) * SCALES[n % 5]
    y[6] = np.nan
    block = {'title': 'Irregular', 'type': 'NMR SPECTRUM', 'metadata': NMR, 'x': x, 'y': y}
    block.update({'xunits': 'HZ', 'yunits': 'MAGNITUDE'})
    return [block]


def case_n03():
    block = {'title': 'Singleton', 'type': 'NMR SPECTRUM', 'metadata': NMR, 'x': np.pi, 'y': -2.0}
    block.update({'xunits': 'HZ', 'yunits': 'POWER'})
    return [block]


def case_n04():
    metadata = NMR + [['.DELAY', [1.5, 20]], ['.ACQUISITION MODE', 'SIMULTANEOUS']]
    block = {'title': 'Complex FID', 'type': 'NMR FID', 'metadata': metadata, 'x': np.arange(4) / 4, 'y': QUADRATURE}
    block.update({'xunits': 'SECONDS', 'yunits': 'ARBITRARY UNITS', 'xname': 'Time', 'yname': 'FID'})
    return [block]


def case_n05():
    metadata = NMR + [['.DELAY', '(0, 0)'], ['.ACQUISITION MODE', 'SEQUENTIAL']]
    block: dict[str, Any] = {'title': 'Irregular complex FID', 'type': 'NMR FID', 'metadata': metadata}
    block.update({'x': column([0, 0.1, 0.3, 1]), 'y': QUADRATURE, 'xunits': 'SECONDS', 'yunits': 'ARBITRARY UNITS'})
    return [block]


def case_n06():
    metadata = NMR + [['.DELAY', '(0, 0)'], ['.ACQUISITION MODE', 'SEQUENTIAL']]
    y = np.array([complex(np.nan, np.nan), -3 + 4j, complex(5, np.nan), -7 - 8j])
    block = {'title': 'Missing quadrature', 'type': 'NMR FID', 'metadata': metadata, 'x': np.arange(4) / 4, 'y': y}
    block.update({'xunits': 'SECONDS', 'yunits': 'ARBITRARY UNITS'})
    return [block]


def case_n07():
    return [general_pages()]


def case_n08():
    return [assigned_peaks()]


def case_n09():
    px = column([1.25, 2.5, 1 / 3])
    py = column([3, 4, 5])
    blocks: list[dict[str, Any]] = [
        {'title': 'Peak table', 'type': 'NMR PEAK TABLE', 'peaks': {'x': px, 'y': py}},
        {
            'title': 'Peak table with widths',
            'type': 'NMR PEAK TABLE',
            'peaks': {'x': px, 'y': py, 'width': column([0, 0.5, 1e-3]), 'method': 'FWHM'},
        },
        {
            'title': 'Peak table with multiplicity',
            'type': 'NMR PEAK TABLE',
            'peaks': {'x': px, 'y': py, 'multiplicity': ['S', 'M', 'U']},
            'xname': 'Shift',
            'yname': 'Height',
        },
        {
            'title': 'Position-only assignments',
            'type': 'NMR PEAK ASSIGNMENTS',
            'peaks': {'x': column([1.25, 2.5]), 'assignment': ['H1', 'H2']},
        },
    ]
    for block, xunits in zip(blocks, ['PPM', 'HZ', 'PPM', 'PPM']):
        block.update({'metadata': NMR, 'xunits': xunits, 'yunits': 'ARBITRARY UNITS'})
    return blocks


def case_n10():
    metadata = NMR + [
        ['COMMENT', 'sample description ' * 15],
        ['$SAMPLE.DESCRIPTION', 'Private note'],
        ['SPECTROMETER/DATA SYSTEM', 'a' * 70],
        ['.SOLVENT NAME', ['line one', 'line two is ' + 'long ' * 20, '']],
        ['$LONG VECTOR', np.arange(1, 13) / 7],
        ['CAS REGISTRY NO', 'b' * 62],
    ]
    block = {'title': 'A title long enough to wrap ' + 'word ' * 14, 'type': 'NMR SPECTRUM', 'metadata': metadata}
    block.update({'x': column([1, 2, 4]), 'y': column([0, -0.0, 1]), 'xunits': 'HZ', 'yunits': 'ARBITRARY UNITS'})
    return [block]


def case_n11():
    blocks = []
    for sweep in [800, 1234.5, 3]:
        for npoints in [5, 64, 257]:
            blocks.append(
                {
                    'title': 'Time axis %g %d' % (sweep, npoints),
                    'type': 'NMR FID',
                    'metadata': NMR + [['.DELAY', [0, 0]], ['.ACQUISITION MODE', 'SINGLE']],
                    'x': np.arange(npoints) / sweep,
                    'y': np.arange(1, npoints + 1, dtype=float),
                    'xunits': 'SECONDS',
                    'yunits': 'ARBITRARY UNITS',
                }
            )
    return blocks


def case_e01():
    return [simulation()]


def case_e02():
    metadata = copy.deepcopy(EMR)
    metadata[2][1] = ['Spinach', 'Numerical simulation']
    metadata[3][1] = ['Field: 0.3 T', 'Linewidth: 0.001 T']
    return [simulation(title='Missing observation', metadata=metadata, y=column([np.nan, 1]), yunits='INTENSITY')]


def case_e03():
    field = column([0.3, 0.4])
    height = column([1, 2])
    width = column([1e-4, 2.5e-4])
    names = ['radical1', 'radical2']
    blocks = [
        {'title': 'EMR peaks', 'type': 'EMR MEASUREMENT', 'metadata': MEASURED, 'peaks': {'x': field, 'y': height}},
        {
            'title': 'EMR peaks with widths',
            'type': 'EMR MEASUREMENT',
            'metadata': MEASURED,
            'peaks': {'x': field, 'y': height, 'width': width, 'method': 'peak to peak'},
        },
        {
            'title': 'EMR assignments',
            'type': 'EMR SIMULATION',
            'metadata': EMR,
            'peaks': {'x': field, 'y': height, 'assignment': names, 'method': 'analytic'},
        },
        {
            'title': 'EMR assignments with widths',
            'type': 'EMR SIMULATION',
            'metadata': EMR,
            'peaks': {'x': field, 'y': height, 'width': width, 'assignment': names, 'method': 'analytic'},
        },
        {
            'title': 'EMR position-only assignments',
            'type': 'EMR SIMULATION',
            'metadata': EMR,
            'peaks': {'x': field, 'assignment': names, 'method': 'analytic'},
        },
    ]
    units = [('TESLA', 'ARBITRARY UNITS'), ('TESLA', 'POWER'), ('TESLA', 'ARBITRARY UNITS')]
    units += [('TESLA', 'ARBITRARY UNITS'), ('HERTZ', 'ARBITRARY UNITS')]
    for block, (xunits, yunits) in zip(blocks, units):
        block.update({'xunits': xunits, 'yunits': yunits})
    return blocks


def case_e04():
    from spintropy import mlinspace

    lcg = Lcg(19930101)
    y = np.zeros(64)
    for n in range(64):
        y[n] = (lcg.draw() - 0.5) * SCALES[n % 5]
    return [
        {
            'title': 'Field axis',
            'type': 'EMR MEASUREMENT',
            'metadata': MEASURED + [['.MICROWAVE FREQUENCY', 9.5e9]],
            'x': mlinspace(0.3, 0.36, 64),
            'y': y,
            'xunits': 'TESLA',
            'yunits': 'INTENSITY',
            'xname': 'Magnetic field',
            'yname': 'Signal',
        },
        {
            'title': 'Symmetric axis',
            'type': 'EMR MEASUREMENT',
            'metadata': MEASURED,
            'x': mlinspace(-5e6, 5e6, 33),
            'y': y[:33],
            'xunits': 'HERTZ',
            'yunits': 'INTENSITY',
        },
    ]


def three_variables():
    return [
        {'name': 'Frequency', 'symbol': 'X', 'type': 'INDEPENDENT', 'units': 'HZ'},
        {'name': 'Intensity', 'symbol': 'Y', 'type': 'DEPENDENT', 'units': 'ARBITRARY UNITS'},
        {'name': 'Time', 'symbol': 'T', 'type': 'INDEPENDENT', 'units': 'SECONDS'},
    ]


def two_pages(title, first, second):
    pages = []
    for k, (x, y) in enumerate([first, second]):
        pages.append({'x': column(x), 'y': column(y), 'xvar': 'X', 'yvar': 'Y', 'coordinates': [['T', float(k)]]})
    block = {'title': title, 'type': 'NMR SPECTRUM', 'metadata': NMR, 'variables': three_variables(), 'pages': pages}
    return [block]


def case_x01():
    return two_pages('Missing first', ([1, 2, 3], [np.nan, 1, 2]), ([1, 2, 3], [4, 5, 6]))


def case_x02():
    return two_pages('Shorter page', ([1, 2, 3], [4, 5, 6]), ([1, 1.5, 2, 2.5, 3], [1, 2, 3, 4, 5]))


def case_x03():
    blocks = two_pages('All missing', ([1, 2, 3], [np.nan, np.nan, np.nan]), ([1, 2, 3], [4, 5, 6]))
    blocks[0]['pages'] = blocks[0]['pages'][:1]
    return blocks


def case_x04():
    return [
        spectrum(title='Alias delay', metadata=NMR + [['.de_lay', np.array([0, 2.5])]]),
        simulation(title='EMR delay', metadata=EMR[:4] + [['.DELAY', [1.5, 20]]]),
    ]


def case_x05():
    tied = [
        ('Zeros a', np.tile([0.0, -0.0], 32)),
        ('Zeros b', np.tile([-0.0, 0.0], 32)),
        ('Low tie', column([3, -0.0, 1, 0, -0.0, 2])),
        ('High tie', column([-3, np.nan, 0, -1, -0.0, 0])),
    ]
    return [spectrum(title=title, x=np.arange(1.0, y.size + 1), y=y) for title, y in tied]


def case_x06(frequency='1,000'):
    variables = three_variables() + [{'name': 'Counter', 'symbol': 'N', 'type': 'PAGE', 'units': ''}]
    page = {'x': column([1, 2, 3]), 'y': column([4, 5, 6]), 'xvar': 'X', 'yvar': 'Y'}
    page['coordinates'] = [['T', np.int64(9007199254740992)], ['N', np.uint8(7)]]
    metadata = [['.OBSERVE FREQUENCY', frequency], ['.OBSERVE NUCLEUS', '^13C']]
    block: dict[str, Any] = {'title': 'Text frequency', 'type': 'NMR SPECTRUM', 'metadata': metadata}
    block.update({'variables': variables, 'pages': [page]})
    return [block]


def case_x07():
    return case_x06('0x1F4')


# The SHA-256 of the bytes MATLAB R2025b's jcamp_export.m wrote for each case
MATLAB_SHA256 = {
    'n01': (case_n01, '8b6745544b4f18375fed92a086504397406b102d3510f4feb555e6667aaaa75d'),
    'n02': (case_n02, '00d4f089988b0e71c47cfcf816cfca1d6d3e7f801f265c374e1b594aabc0f779'),
    'n03': (case_n03, '9e75b1a27022e83372a0013f3b546581d3b45ed773c545faa10c316429bf7a98'),
    'n04': (case_n04, 'e001e6593b3b2cb802fa7abeac69091df90d9ddce8b3039640720d9cd6f4e204'),
    'n05': (case_n05, '511cbb509674c7f08a5921158ead505a3f2bd6aa77e6ee4f31b13bc0a7ddf5ba'),
    'n06': (case_n06, 'ef79c107d2bfcaa4e95720550f6e79d2bbbcc46dcba8146ef6f43375305d0a56'),
    'n07': (case_n07, 'cfeaa6f445886e2e0fb7430c1fa67e60704b63e9c07629e0614970cbf6c04a08'),
    'n08': (case_n08, '1147aad459594416b16fe58ab039b3a491303262d6217725476b2ccdf108783d'),
    'n09': (case_n09, 'bdf1cc91e66bcc1681bc9197b03c1ed13aa8cf68e18d8ad2b37b21e9e7abe2f7'),
    'n10': (case_n10, '0fc3a7f0cdfd797250a6fd872dceaa53e485fd7ee89e8d72a5bb4b58a9d63fd2'),
    'n11': (case_n11, 'cc5a1c3650c12d4094f064d810be14389bf021a1938f4c91d727d9316f5a0331'),
    'e01': (case_e01, 'ab8155a3dad6805f2df227f50f76a344118895c3711e550cbc19a617f86dc21c'),
    'e02': (case_e02, '1aa0065d1ad9ce8d7c1cb77962df8e0478a08e94e9cd26fb2827683d97067ccc'),
    'e03': (case_e03, '6242f36e9d1c8264593468bbc13e6fc1a782a6cb516034450c67cc2c69dfb1ed'),
    'e04': (case_e04, 'ef5a4986bb558964eb007cbcb7070c794aadef1985c05b21a632ccf8a7ed8067'),
    'x01': (case_x01, '5c26dbb93ac9d91a3d2f94622a8350316b8de03c5c052c4fc04bf7c7af4c6b02'),
    'x02': (case_x02, '4f3ac01a2f4e2467b1252bdb5702c4c58a79cdacdb004da9e0b6f668b64ce137'),
    'x03': (case_x03, '8858fd077d2ca4022ac638299428972402371da6d32e2288d948074271b2fb8b'),
    'x04': (case_x04, 'f94fa622b73c23227886032d51532615cd531550253a25273730e23b147f850a'),
    'x05': (case_x05, '7682860ecaefc4580a28529dbabad736e51566fe083bfd04857bc2f42f920a1b'),
    'x06': (case_x06, '9f891c3ddce49a8693bf1736bff72139324b879ce6139c4471fe1e3181895366'),
    'x07': (case_x07, 'd1551d6c386a0e056b8d1073f449d7f271f070894b6031aca2c42049ef8c1b81'),
}

N01_TEXT = [
    '##TITLE=Test spectrum',
    '##JCAMP-DX=5.01',
    '##DATA TYPE=NMR SPECTRUM',
    '##DATA CLASS=XYDATA',
    '##ORIGIN=Spinach parity',
    '##OWNER=Public domain',
    '##.OBSERVE FREQUENCY=400',
    '##.OBSERVE NUCLEUS=^1H',
    '##$COUNT=18446744073709551615',
    '##$INT8=-5',
    '##$VEC=1.5, -2.25, 9.9999999999999995E-08',
    '##$COLUMN=1, 2, 3',
    '##LONG DATE=2026/11/26 12:00:00.0000 +0100',
    '##$SINGLE=0.10000000149011612',
    '##$EMPTY TEXT=',
    '##XUNITS=HZ',
    '##YUNITS=ARBITRARY UNITS',
    '##XFACTOR=1',
    '##YFACTOR=1',
    '##NPOINTS=5',
    '##FIRSTX=5',
    '##LASTX=1',
    '##MINX=1',
    '##MAXX=5',
    '##XLABEL=Frequency',
    '##YLABEL=Intensity',
    '##FIRSTY=3.1415926535897931',
    '##MINY=-2',
    '##MAXY=9.9999999999999997E+199',
    '##XYDATA=(X++(Y..Y))',
    '5 3.1415926535897931',
    '4 -2',
    '3 9.9999999999999998E-201',
    '2 9.9999999999999997E+199',
    '1 0',
    '##END=',
]

N04_TEXT = [
    '##TITLE=Complex FID',
    '##JCAMP-DX=5.01',
    '##DATA TYPE=NMR FID',
    '##DATA CLASS=NTUPLES',
    '##ORIGIN=Spinach parity',
    '##OWNER=Public domain',
    '##.OBSERVE FREQUENCY=400',
    '##.OBSERVE NUCLEUS=^1H',
    '##.DELAY=(1.5, 20)',
    '##.ACQUISITION MODE=SIMULTANEOUS',
    '##NTUPLES=NMR FID',
    '##VAR_NAME=Time, FID/REAL, FID/IMAGINARY, PAGE NUMBER',
    '##SYMBOL=X, R, I, N',
    '##VAR_TYPE=INDEPENDENT, DEPENDENT, DEPENDENT, PAGE',
    '##VAR_FORM=AFFN, AFFN, AFFN, AFFN',
    '##VAR_DIM=4, 4, 4, 2',
    '##UNITS=SECONDS, ARBITRARY UNITS, ARBITRARY UNITS, ',
    '##FIRST=0, 1, 2, 1',
    '##LAST=0.75, -7, -8, 2',
    '##MIN=0, -7, -8, 1',
    '##MAX=0.75, 5, 4, 2',
    '##FACTOR=1, 1, 1, 1',
    '##PAGE=N=1',
    '##NPOINTS=4',
    '##DATA TABLE=(X++(R..R)), XYDATA',
    '0 1',
    '0.25 -3',
    '0.5 5',
    '0.75 -7',
    '##PAGE=N=2',
    '##NPOINTS=4',
    '##DATA TABLE=(X++(I..I)), XYDATA',
    '0 2',
    '0.25 4',
    '0.5 -6',
    '0.75 -8',
    '##END NTUPLES=NMR FID',
    '##END=',
]

N08_TAIL = [
    '##PEAK ASSIGNMENTS=(XYMWA)',
    '$$ FWHM; analytic line positions FWHM; analytic line positions FWHM; analytic',
    '$$ line positions FWHM; analytic line positions FWHM; analytic line positions ',
    '(1, 3, S, 0.10000000000000001, <H1(CH3), methyl>)',
    '(2, 4, D, 0.20000000000000001, <H2 with a long assignment text that goes on and',
    'on to force the row beyond eighty>)',
    '##END=',
]


class TestTheTextIsWhatMatlabWrote:
    @pytest.mark.parametrize('name', sorted(MATLAB_SHA256))
    def test_the_bytes_have_matlabs_sha256(self, name):
        build, expected = MATLAB_SHA256[name]
        text = export(build())
        assert hashlib.sha256(text.encode('ascii')).hexdigest() == expected

    def test_a_regular_spectrum_line_by_line(self):
        assert export(case_n01()).split('\r\n') == N01_TEXT + ['']

    def test_a_complex_fid_line_by_line(self):
        assert export(case_n04()).split('\r\n') == N04_TEXT + ['']

    def test_assigned_peaks_wrap_the_method_and_a_long_row(self):
        assert export(case_n08()).split('\r\n')[-8:] == N08_TAIL + ['']

    def test_every_record_ends_in_cr_lf_and_fits_in_80_characters(self):
        for name in sorted(MATLAB_SHA256):
            text = export(MATLAB_SHA256[name][0]())
            assert text.endswith('\r\n')
            assert '\n' not in text.replace('\r\n', '')
            assert max(len(line) for line in text.split('\r\n')) <= 80

    def test_the_caller_s_blocks_are_not_changed(self):
        blocks = case_n04()
        before = sorted(blocks[0])
        export(blocks)
        assert sorted(blocks[0]) == before


# sprintf('%.17G') in MATLAB R2025b, and the integer formats, for the values on the left
MATLAB_NUMBERS = [
    (0.0, '0'),
    (-0.0, '-0'),
    (1.0, '1'),
    (-1.0, '-1'),
    (0.1, '0.10000000000000001'),
    (1 / 3, '0.33333333333333331'),
    (2.0**53, '9007199254740992'),
    (2.0**53 + 2, '9007199254740994'),
    (1e15, '1000000000000000'),
    (1e16, '10000000000000000'),
    (1e17, '1E+17'),
    (123456789012345678.0, '1.2345678901234568E+17'),
    (5e-324, '4.9406564584124654E-324'),
    (2.2250738585072014e-308, '2.2250738585072014E-308'),
    (1.7976931348623157e308, '1.7976931348623157E+308'),
    (0.0001, '0.0001'),
    (0.00001, '1.0000000000000001E-05'),
    (100000.0, '100000'),
    (1e5 + 0.5, '100000.5'),
    (99999999999999984.0, '99999999999999984'),
    (0.5, '0.5'),
    (9.5e-5, '9.5000000000000005E-05'),
    (np.pi, '3.1415926535897931'),
    (2.718281828459045, '2.7182818284590451'),
    (np.float32(0.1), '0.10000000149011612'),
    (np.uint64(18446744073709551615), '18446744073709551615'),
    (np.int64(-9223372036854775808), '-9223372036854775808'),
    (np.int8(-5), '-5'),
]


class TestNumbers:
    @pytest.mark.parametrize('value, expected', MATLAB_NUMBERS)
    def test_a_number_is_written_as_matlab_writes_it(self, value, expected):
        assert module._number(value) == expected

    def test_four_thousand_doubles_over_sixteen_decades(self):
        scales = [1e-320, 1e-300, 1e-100, 1e-17, 1e-5, 1e-4, 1e-3, 1, 10, 1e5, 1e15, 1e16, 1e17, 1e18, 1e100, 1e300]
        lcg = Lcg(20261126)
        lines = [module._number((lcg.draw() - 0.5) * scales[n % len(scales)]) + '\n' for n in range(4000)]
        digest = hashlib.sha256(''.join(lines).encode('ascii')).hexdigest()
        assert digest == '9dec97a1520f48eb370061d297f39814ef5f9a9c55481a7067761f5f054a658d'

    def test_nan_is_a_question_mark(self):
        assert module._number(float('nan')) == '?'
        assert module._number(np.float64('nan')) == '?'

    def test_a_python_integer_keeps_every_digit(self):
        text = export([spectrum(metadata=NMR + [['$COUNT', 10**30]])])
        assert '##$COUNT=1000000000000000000000000000000\r\n' in text

    def test_a_missing_ordinate_is_a_question_mark_and_its_statistic_is_left_out(self):
        text = export([simulation(y=column([np.nan, 1]))])
        assert '##DATA CLASS=XYPOINTS\r\n' in text
        assert '0.29999999999999999, ?\r\n' in text
        assert 'NaN' not in text and 'NAN' not in text
        assert '##FIRSTY' not in text
        assert '##MINY=1\r\n##MAXY=1\r\n' in text

    def test_all_ordinates_missing_leaves_out_every_statistic(self):
        text = export([simulation(y=column([np.nan, np.nan]))])
        assert '##FIRSTY' not in text and '##MINY' not in text and '##MAXY' not in text

    # min([0;-0]) is 0 and min([-0;0]) is -0 in MATLAB R2025b, and max the same: the first of the tie
    @pytest.mark.parametrize(
        'y, low, high',
        [([0.0, -0.0], '0', '0'), ([-0.0, 0.0], '-0', '-0')],
    )
    def test_the_first_of_two_tied_extremes_is_written(self, y, low, high):
        text = export([simulation(y=column(y))])
        assert f'##MINY={low}\r\n##MAXY={high}\r\n' in text

    # What MATLAB R2025b wrote for sixty-four zeros of alternating sign, and for ties among other values
    def test_the_first_of_many_tied_extremes_is_written(self):
        statistics = [line for line in export(case_x05()).split('\r\n') if line[:6] in ('##MINY', '##MAXY')]
        assert statistics == [
            '##MINY=0',
            '##MAXY=0',
            '##MINY=-0',
            '##MAXY=-0',
            '##MINY=-0',
            '##MAXY=3',
            '##MINY=-3',
            '##MAXY=0',
        ]

    def test_a_variable_with_a_missing_first_ordinate_has_an_empty_attribute_and_no_incremental_page(self):
        text = export(case_x01())
        assert '##FIRST=1, , 0\r\n##LAST=3, 6, 1\r\n' in text
        assert text.count('##DATA TABLE=(XY..XY), PROFILE\r\n') == 2

    def test_a_page_shorter_than_the_longest_is_not_incremental(self):
        text = export(case_x02())
        assert '##PAGE=T=0\r\n##NPOINTS=3\r\n##DATA TABLE=(XY..XY), PROFILE\r\n' in text
        assert '##PAGE=T=1\r\n##NPOINTS=5\r\n##DATA TABLE=(X++(Y..Y)), XYDATA\r\n' in text


# str2double in MATLAB R2025b: the texts it reads as one finite real number, and those it does not
MATLAB_STR2DOUBLE = [
    ('400', 400.0),
    (' 400 ', 400.0),
    ('4e2', 400.0),
    ('4E2', 400.0),
    ('4.e2', 400.0),
    ('4e02', 400.0),
    ('4e+02', 400.0),
    ('4e-02', 0.04),
    ('1,000', 1000.0),
    ('1,0,0', 100.0),
    (',5', 5.0),
    ('5,', 5.0),
    ('1,,000', 1000.0),
    ('1e,3', 1000.0),
    ('1,000.5', 1000.5),
    ('1.000,5', 1.0005),
    ('-1,000', -1000.0),
    ('400.', 400.0),
    ('.5', 0.5),
    ('-.5', -0.5),
    ('+5', 5.0),
    ('-5', -5.0),
    ('00012', 12.0),
    ('+.5e-3', 0.0005),
    ('1e-400', 0.0),
    ('0x10', 16.0),
    ('-0x10', -16.0),
    ('+0x10', 16.0),
    ('0X10', 16.0),
    ('0xFF', 255.0),
    ('0xff', 255.0),
    ('0x1.8', 1.5),
    ('0x1p3', 8.0),
    ('0x10e2', 4322.0),
]
MATLAB_STR2DOUBLE_INFINITE = ['Inf', '-Inf', 'inf', '+inf', 'iNF', '-inf', '1e400']
MATLAB_STR2DOUBLE_NAN = [
    '4d2',
    '4D2',
    '1D-3',
    '--5',
    '+-5',
    '- 5',
    '1 000',
    '1 ,000',
    '1_000',
    'infinity',
    'Infinity',
    'NaN',
    'nan',
    '4e',
    'e5',
    '',
    ' ',
    ',',
    '4 e2',
    '4e 2',
    '1.5.2',
    '..5',
    '0b101',
    '0x',
    '0xG',
    '0x10s8',
    '0x10u8',
    '00x10',
    'x10',
    '1f',
    'pi',
    'true',
    '1/2',
    '(5)',
    '1e5.5',
    '1e1e1',
    '.',
    '+',
    '-',
    '4e+',
    '٤',
]
MATLAB_STR2DOUBLE_COMPLEX = ['1i', '1+2i', '400+0i', '400-0i', 'i', '3j', '1e3i']


class TestTextNumbers:
    @pytest.mark.parametrize('text, expected', MATLAB_STR2DOUBLE)
    def test_a_finite_real_number(self, text, expected):
        assert module._str2double(text) == expected

    @pytest.mark.parametrize('text', MATLAB_STR2DOUBLE_INFINITE)
    def test_an_infinity(self, text):
        assert np.isinf(module._str2double(text))

    @pytest.mark.parametrize('text', MATLAB_STR2DOUBLE_NAN + MATLAB_STR2DOUBLE_COMPLEX)
    def test_not_a_real_number(self, text):
        assert np.isnan(module._str2double(text))

    def test_a_text_frequency_is_written_as_given(self):
        text = export([spectrum(metadata=[['.OBSERVE FREQUENCY', '1,000'], ['.OBSERVE NUCLEUS', '^1H']])])
        assert '##.OBSERVE FREQUENCY=1,000\r\n' in text

    @pytest.mark.parametrize('frequency', ['abc', '-400', '0', 'Inf', '400+0i', '4d2', 0, -1.0, [400, 400]])
    def test_a_frequency_that_is_not_positive_is_refused(self, frequency):
        with pytest.raises(ValueError, match='OBSERVE FREQUENCY must be a positive frequency'):
            export([spectrum(metadata=[['.OBSERVE FREQUENCY', frequency], ['.OBSERVE NUCLEUS', '^1H']])])


class TestWrapping:
    def test_a_record_of_exactly_80_characters_is_not_wrapped(self):
        assert module._record('CAS REGISTRY NO', 'b' * 62) == ['##CAS REGISTRY NO=' + 'b' * 62]

    def test_a_value_with_no_space_leaves_the_label_alone_on_its_line(self):
        assert module._record('SPECTROMETER/DATA SYSTEM', 'a' * 70) == ['##SPECTROMETER/DATA SYSTEM=', 'a' * 70]

    def test_a_space_inside_the_label_is_never_the_break(self):
        lines = module._record('A B C', 'x' * 71 + ' tail')
        assert lines == ['##A B C=' + 'x' * 71, 'tail']
        lines = module._record('A B C', 'x' * 73 + ' tail')
        assert lines == ['##A B C=', 'x' * 73 + ' tail']
        lines = module._record('A B C', 'x' * 80)
        assert lines == ['##A B C=', 'x' * 80]

    def test_the_break_is_the_last_space_that_fits(self):
        assert module._wrap_record('aaaa bbbb cccc', 10, 0) == ['aaaa bbbb', 'cccc']
        assert module._wrap_record('aaaa bbbb cccc', 9, 0) == ['aaaa', 'bbbb cccc']

    def test_a_space_at_the_limit_is_a_break(self):
        assert module._wrap_record('a' * 9 + ' ' + 'b' * 5, 10, 0) == ['a' * 9, 'b' * 5]

    def test_a_token_wider_than_the_record_is_refused(self):
        with pytest.raises(ValueError, match='a JCAMP token exceeds the available record width'):
            export([spectrum(metadata=NMR + [['COMMENT', 'short ' + 'a' * 81]])])

    def test_a_numeric_vector_wraps_between_numbers(self):
        lines = module._record('$LONG VECTOR', np.arange(1, 13) / 7)
        assert lines[0] == '##$LONG VECTOR=0.14285714285714285, 0.2857142857142857, 0.42857142857142855,'
        assert all(len(line) <= 80 for line in lines)

    def test_lines_of_text_are_kept_as_lines(self):
        metadata = copy.deepcopy(EMR)
        metadata[2][1] = ['Spinach', 'Numerical simulation']
        text = export([simulation(metadata=metadata)])
        assert '##.SIMULATION SOURCE=Spinach\r\nNumerical simulation\r\n' in text


class TestRepresentations:
    def test_the_axis_labels_are_written_only_when_given(self):
        assert '##XLABEL' not in export([spectrum()]) and '##YLABEL' not in export([spectrum()])
        text = export([spectrum(xname='Shift', yname='Height')])
        assert '##MAXX=4\r\n##XLABEL=Shift\r\n##YLABEL=Height\r\n##FIRSTY=3\r\n' in text

    def test_the_axis_names_reach_the_variables_of_a_complex_trace(self):
        block = spectrum(type='NMR FID', xunits='SECONDS', y=np.array([1 + 1j, 2 + 2j, 3 + 3j]))
        block['metadata'] = NMR + [['.DELAY', [0, 0]], ['.ACQUISITION MODE', 'SINGLE']]
        assert '##VAR_NAME=X, REAL, IMAGINARY, PAGE NUMBER\r\n' in export([block])
        block.update({'xname': 'Time', 'yname': 'FID'})
        assert '##VAR_NAME=Time, FID/REAL, FID/IMAGINARY, PAGE NUMBER\r\n' in export([block])

    def test_one_block_has_no_link_and_two_have_one(self):
        single = export([spectrum()])
        assert 'LINK' not in single and 'BLOCK_ID' not in single and single.count('##END=') == 1
        linked = export([spectrum(), simulation()])
        assert linked.startswith('##TITLE=KG parity\r\n##JCAMP-DX=5.01\r\n##DATA TYPE=LINK\r\n')
        assert '##BLOCKS=2\r\n' in linked and '##BLOCK_ID=1\r\n' in linked and '##BLOCK_ID=2\r\n' in linked
        assert linked.count('##TITLE=') == 3 and linked.count('##END=') == 3

    def test_numeric_delays_take_parentheses_only_in_an_nmr_block(self):
        nmr = spectrum(metadata=NMR + [['.DELAY', [1.5, 20]]])
        assert '##.DELAY=(1.5, 20)\r\n' in export([nmr])
        emr = simulation(metadata=EMR + [['.DELAY', [1.5, 20]]])
        assert '##.DELAY=1.5, 20\r\n' in export([emr])

    def test_a_delay_label_is_recognised_through_its_aliases(self):
        nmr = spectrum(metadata=NMR + [['.de_lay', np.array([0.0, 2.5])]])
        assert '##.DE_LAY=(0, 2.5)\r\n' in export([nmr])

    @pytest.mark.parametrize(
        'fields, symbols',
        [
            ({'y': column([3, 4])}, '(XY..XY)'),
            ({'y': column([3, 4]), 'width': column([0.1, 0.2]), 'method': 'FWHM'}, '(XYW..XYW)'),
            ({'y': column([3, 4]), 'multiplicity': ['S', 'D']}, '(XYM..XYM)'),
        ],
    )
    def test_an_nmr_peak_table_repeats_its_symbols(self, fields, symbols):
        peaks = {'x': column([1, 2])}
        peaks.update(fields)
        block = {'title': 'Peaks', 'type': 'NMR PEAK TABLE', 'metadata': NMR, 'peaks': peaks}
        block.update({'xunits': 'PPM', 'yunits': 'ARBITRARY UNITS'})
        text = export([block])
        assert f'##PEAK TABLE={symbols}\r\n' in text
        assert '##DATA CLASS=PEAK TABLE\r\n' in text

    @pytest.mark.parametrize(
        'fields, symbols',
        [
            ({}, '(XA)'),
            ({'y': column([3, 4])}, '(XYA)'),
            ({'y': column([3, 4]), 'multiplicity': ['S', 'D']}, '(XYMA)'),
            ({'multiplicity': ['S', 'D'], 'width': column([0.1, 0.2]), 'method': 'FWHM'}, '(XMWA)'),
            ({'y': column([3, 4]), 'multiplicity': ['S', 'D'], 'width': column([0.1, 0.2]), 'method': 'm'}, '(XYMWA)'),
        ],
    )
    def test_nmr_assignments_list_the_columns_that_were_given(self, fields, symbols):
        peaks = {'x': column([1, 2]), 'assignment': ['H1', 'H2']}
        peaks.update(fields)
        block = {'title': 'Peaks', 'type': 'NMR PEAK ASSIGNMENTS', 'metadata': NMR, 'peaks': peaks}
        block.update({'xunits': 'PPM', 'yunits': 'ARBITRARY UNITS'})
        text = export([block])
        assert f'##PEAK ASSIGNMENTS={symbols}\r\n' in text
        assert '##DATA CLASS=ASSIGNMENTS\r\n' in text
        assert ('$$ ' in text) == ('method' in fields)
        assert ('##FIRSTY' in text) == ('y' in fields)

    def test_emr_peaks_have_one_group_and_their_own_assignment_class(self):
        peaks = {'x': column([0.3, 0.4]), 'y': column([1, 2])}
        block = simulation()
        del block['x'], block['y']
        block['peaks'] = peaks
        text = export([block])
        assert '##PEAK TABLE=(XY)\r\n' in text and '(XY..XY)' not in text
        peaks.update({'assignment': ['radical1', 'radical2'], 'method': 'analytic'})
        text = export([block])
        assert '##DATA CLASS=PEAK ASSIGNMENTS\r\n' in text and '##PEAK ASSIGNMENTS=(XYA)\r\n' in text

    def test_pages_keep_their_order_and_their_own_point_counts(self):
        text = export([general_pages()])
        assert text.index('##PAGE=T=0, N=1') < text.index('##PAGE=T=2, N=2') < text.index('##PAGE=N=3, T=0.25')
        assert '##VAR_DIM=4, 4, 3, 3\r\n' in text
        assert '##PAGE=T=2, N=2\r\n##NPOINTS=4\r\n##DATA TABLE=(XY..XY), PROFILE\r\n' in text

    def test_a_page_is_incremental_only_when_it_spans_the_shared_attributes(self):
        block = general_pages()
        block['pages'] = block['pages'][:1]
        block['variables'] = block['variables'][:3]
        block['pages'][0]['coordinates'] = [['T', 0.0]]
        assert '##DATA TABLE=(X++(Y..Y)), XYDATA\r\n' in export([block])
        second = copy.deepcopy(block['pages'][0])
        second.update({'x': column([10, 11, 12]), 'coordinates': [['T', 1.0]]})
        block['pages'].append(second)
        text = export([block])
        assert text.count('##DATA TABLE=(XY..XY), PROFILE\r\n') == 2 and 'XYDATA' not in text

    # isequal(x,linspace(x(1),x(end),numel(x))') in MATLAB R2025b for x=(0:n-1)'/sweep
    @pytest.mark.parametrize(
        'sweep, npoints, regular',
        [
            (800, 4, True),
            (800, 5, True),
            (800, 64, False),
            (800, 257, False),
            (1234.5, 4, False),
            (1234.5, 5, False),
            (1234.5, 64, False),
            (1234.5, 257, False),
            (3, 4, True),
            (3, 5, True),
            (3, 64, True),
            (3, 257, False),
            (4, 4, True),
            (4, 5, True),
            (4, 64, True),
            (4, 257, True),
        ],
    )
    def test_a_time_axis_is_incremental_only_where_it_equals_linspace(self, sweep, npoints, regular):
        block = spectrum(type='NMR FID', xunits='SECONDS', x=np.arange(npoints) / sweep, y=np.ones(npoints))
        block['metadata'] = NMR + [['.DELAY', [0, 0]], ['.ACQUISITION MODE', 'SINGLE']]
        text = export([block])
        assert ('##DATA CLASS=XYDATA\r\n' in text) == regular
        assert ('##DATA CLASS=XYPOINTS\r\n' in text) != regular

    def test_a_single_point_and_a_missing_first_ordinate_are_explicit_pairs(self):
        assert '##DATA CLASS=XYPOINTS\r\n' in export([spectrum(x=column([1.0]), y=column([2.0]))])
        assert '##DATA CLASS=XYPOINTS\r\n' in export([spectrum(x=column([1, 2, 3]), y=column([np.nan, 1, 2]))])
        assert '##DATA CLASS=XYDATA\r\n' in export([spectrum(x=column([1, 2, 3]), y=column([1, np.nan, 2]))])


class TestWhatPythonCallersWrite:
    def test_a_column_is_one_dimensional_or_n_by_one(self):
        flat = export([spectrum()])
        tall = export([spectrum(x=column([1, 2, 4]).reshape(-1, 1), y=column([3, 4, 5]).reshape(-1, 1))])
        assert flat == tall

    def test_a_row_of_several_points_is_refused(self):
        with pytest.raises(ValueError, match='x/y must be equally sized floating-point columns'):
            export([spectrum(x=column([1, 2, 4]).reshape(1, -1))])

    @pytest.mark.parametrize('samples', [np.array([3, 4, 5]), [3.0, 4.0, 5.0], (3.0, 4.0, 5.0), 3, None, 'abc'])
    def test_samples_are_floating_point_arrays(self, samples):
        with pytest.raises(ValueError, match='x/y must be equally sized floating-point columns'):
            export([spectrum(y=samples)])

    def test_single_precision_samples_are_written_exactly(self):
        text = export([spectrum(y=np.array([0.1, 0.2, 0.3], dtype=np.float32))])
        assert '1, 0.10000000149011612\r\n' in text

    # isequal(x,linspace(x(1),x(end),numel(x))') in MATLAB R2025b for single((0:4)'/4) and single((0:6)'/7)
    def test_single_precision_axes_measured_in_matlab(self):
        quarters = (np.arange(5) / 4).astype(np.float32)
        assert '##DATA CLASS=XYDATA\r\n' in export([spectrum(x=quarters, y=np.ones(5))])
        sevenths = (np.arange(7) / 7).astype(np.float32)
        assert '##DATA CLASS=XYPOINTS\r\n' in export([spectrum(x=sevenths, y=np.ones(7))])

    def test_an_array_of_complex_type_is_complex_data_whatever_its_imaginary_parts(self):
        block = spectrum(y=np.array([3, 4, 5], dtype=complex))
        text = export([block])
        assert '##DATA CLASS=NTUPLES\r\n' in text
        assert '##DATA TABLE=(XI..XI), PROFILE\r\n1, 0\r\n2, 0\r\n4, 0\r\n' in text

    @pytest.mark.parametrize(
        'value',
        [[1.5, -2.25, 1e-7], (1.5, -2.25, 1e-7), np.array([1.5, -2.25, 1e-7]), np.array([[1.5, -2.25, 1e-7]])],
    )
    def test_a_numeric_vector_is_an_array_a_list_or_a_tuple(self, value):
        text = export([spectrum(metadata=NMR + [['$VEC', value]])])
        assert '##$VEC=1.5, -2.25, 9.9999999999999995E-08\r\n' in text

    @pytest.mark.parametrize('value, expected', [(400, '400'), (400.0, '400'), (np.int16(400), '400'), (4e2, '400')])
    def test_integers_and_floats_of_one_value_read_the_same(self, value, expected):
        text = export([spectrum(metadata=[['.OBSERVE FREQUENCY', value], ['.OBSERVE NUCLEUS', '^1H']])])
        assert f'##.OBSERVE FREQUENCY={expected}\r\n' in text

    def test_an_integer_past_seventeen_digits_differs_from_its_float(self):
        text = export([spectrum(metadata=NMR + [['$A', 10**17], ['$B', 1e17]])])
        assert '##$A=100000000000000000\r\n##$B=1E+17\r\n' in text

    @pytest.mark.parametrize(
        'value',
        [True, np.True_, [], (), [[1, 2], [3, 4]], np.zeros((2, 2)), [1, 'a'], None, {'a': 1}, 1j, [np.inf], np.nan],
    )
    def test_a_value_that_is_neither_text_nor_a_finite_real_vector_is_refused(self, value):
        with pytest.raises(ValueError, match='metadata values must be ASCII text or finite real numeric vectors'):
            export([spectrum(metadata=NMR + [['$VALUE', value]])])

    @pytest.mark.parametrize(
        'coordinate, text',
        [(2, 'T=2'), (2.0, 'T=2'), (np.int32(2), 'T=2'), (0.25, 'T=0.25'), (2.0**60, 'T=1.152921504606847E+18')],
    )
    def test_a_page_coordinate_is_written_in_its_own_class(self, coordinate, text):
        block = general_pages()
        block['pages'] = block['pages'][:1]
        block['pages'][0]['coordinates'] = [['T', coordinate], ['N', 1]]
        assert f'##PAGE={text}, N=1\r\n' in export([block])

    @pytest.mark.parametrize('coordinate', [2**53 + 1, -(2**53) - 1, np.inf, np.nan, 1j, 'a', [1, 2], True, None])
    def test_a_page_coordinate_must_be_a_finite_scalar_a_double_holds(self, coordinate):
        block = general_pages()
        block['pages'][0]['coordinates'] = [['T', coordinate], ['N', 1]]
        with pytest.raises(ValueError, match='page coordinates must uniquely fix non-tabulated variables'):
            export([block])

    def test_the_largest_exact_integer_coordinate_is_accepted(self):
        block = general_pages()
        block['pages'][0]['coordinates'] = [['T', 2**53], ['N', 1]]
        assert '##PAGE=T=9007199254740992, N=1\r\n' in export([block])

    def test_metadata_rows_are_two_element_lists(self):
        with pytest.raises(ValueError, match='must be a list of'):
            export([spectrum(metadata=[('.OBSERVE FREQUENCY', 400), ('.OBSERVE NUCLEUS', '^1H')])])
        with pytest.raises(ValueError, match='must be a list of'):
            export([spectrum(metadata=NMR + [['$A', 1, 2]])])


def refuse(block, message):
    with pytest.raises(ValueError, match=message):
        export([block])


class TestRefusals:
    @pytest.mark.parametrize('data', [None, [], 'text'])
    def test_the_file_description_is_a_dict(self, data):
        with pytest.raises(ValueError, match='data must be a dict'):
            jcamp_export(data)

    @pytest.mark.parametrize('field', ['title', 'origin', 'owner'])
    @pytest.mark.parametrize('value', ['', '   ', 'café', 'a##b', 'a$$b', 'a\nb', 5, None])
    def test_the_three_file_strings(self, field, value):
        with pytest.raises(ValueError, match=f"data\\['{field}'\\] must be a non-empty ASCII string"):
            export([spectrum()], **{field: value})
        data = dict(BASE)
        del data[field]
        data['blocks'] = [spectrum()]
        with pytest.raises(ValueError, match=f"data\\['{field}'\\] must be a non-empty ASCII string"):
            jcamp_export(data)

    @pytest.mark.parametrize('blocks', [[], (), None, {'a': 1}])
    def test_the_blocks_are_a_non_empty_list(self, blocks):
        with pytest.raises(ValueError, match='must be a non-empty list'):
            export(blocks)

    @pytest.mark.parametrize('title', ['', '  ', None, 'a##b'])
    def test_a_block_title(self, title):
        refuse(spectrum(title=title), 'each block needs a non-empty ASCII title')

    @pytest.mark.parametrize('kind', ['EPR SPECTRUM', 'NMR', 'nmr fid', None, 5])
    def test_a_block_type(self, kind):
        refuse(spectrum(type=kind), 'must be a documented NMR or EMR data type')

    @pytest.mark.parametrize(
        'label', ['Y_FACTOR', 'title', 'Data Type', 'END', 'x-units', 'NPOINTS', 'PAGE', 'var/dim']
    )
    def test_a_label_the_exporter_generates(self, label):
        refuse(spectrum(metadata=NMR + [[label, 2]]), 'metadata must not override generated label')

    @pytest.mark.parametrize('label', ['', '1ABC', 'A=B', '##A', 'A\n', 'AB\nC', '$', '.', 'café', 5, 'A' * 78])
    def test_a_label_that_is_not_an_identifier(self, label):
        refuse(spectrum(metadata=NMR + [[label, 2]]), 'metadata labels must be ASCII JCAMP identifiers')

    def test_a_label_of_77_characters_fills_its_line(self):
        text = export([spectrum(metadata=NMR + [['A' * 77, 'b c']])])
        assert '\r\n##' + 'A' * 77 + '=\r\nb c\r\n' in text

    def test_a_period_inside_a_label_that_is_not_private(self):
        refuse(spectrum(metadata=NMR + [['SAMPLE.DESCRIPTION', 'x']]), 'periods may only prefix')
        assert '##$SAMPLE.DESCRIPTION=x\r\n' in export([spectrum(metadata=NMR + [['$SAMPLE.DESCRIPTION', 'x']])])

    @pytest.mark.parametrize(
        'alias', ['.observe frequency', '.OBSERVE_FREQUENCY', '.OBSERVE-FREQUENCY', '.Observe/Frequency']
    )
    def test_two_labels_that_are_one_after_canonicalisation(self, alias):
        refuse(spectrum(metadata=NMR + [[alias, 400]]), 'metadata labels must be unique')

    @pytest.mark.parametrize('value', ['ok\n##END=', 'a##b', 'a$$b', 'café', ['ok', 'a##b'], ['ok', 5]])
    def test_text_that_could_start_a_record(self, value):
        refuse(spectrum(metadata=NMR + [['COMMENT', value]]), 'metadata values must be ASCII text')

    def test_the_required_nmr_records(self):
        refuse(spectrum(metadata=[]), 'missing required technique metadata: .OBSERVEFREQUENCY, .OBSERVENUCLEUS')
        refuse(spectrum(metadata=NMR[:1]), 'missing required technique metadata')
        refuse(spectrum(type='NMR FID', xunits='SECONDS'), 'OBSERVENUCLEUS, .DELAY, .ACQUISITIONMODE')

    def test_the_required_emr_records(self):
        refuse(simulation(metadata=EMR[:2]), 'DETECTIONMODE, .METHOD, .SIMULATIONSOURCE, .SIMULATIONPARAMETERS')
        assert '##DATA TYPE=EMR MEASUREMENT' in export([simulation(type='EMR MEASUREMENT', metadata=EMR[:2])])
        refuse(simulation(type='EMR MEASUREMENT', metadata=EMR[:1]), 'missing required technique metadata')

    @pytest.mark.parametrize('value', ['', '  ', ['', ' ']])
    def test_a_required_record_that_is_empty(self, value):
        metadata = copy.deepcopy(EMR)
        metadata[3][1] = value
        refuse(simulation(metadata=metadata), 'required technique metadata must not be empty')

    @pytest.mark.parametrize('nucleus', ['^1Hgarbage', '1H', '^H', '^1h', '^1', 42, ['^1H']])
    def test_the_observed_nucleus(self, nucleus):
        refuse(
            spectrum(metadata=[NMR[0], ['.OBSERVE NUCLEUS', nucleus]]), 'OBSERVE NUCLEUS must use a JCAMP isotope label'
        )

    @pytest.mark.parametrize(
        'delay',
        [
            'not-a-delay',
            '(0, 0) trailing',
            '(1i, 0)',
            '(0,, 0)',
            '(1, 2, 3)',
            '(1, Inf)',
            '(1, x)',
            [1, 2, 3],
            5,
            ['a'],
        ],
    )
    def test_delays_that_are_not_two_finite_real_numbers(self, delay):
        metadata = NMR + [['.DELAY', delay], ['.ACQUISITION MODE', 'SINGLE']]
        refuse(spectrum(type='NMR FID', xunits='SECONDS', metadata=metadata), '.DELAY must contain two finite real')

    @pytest.mark.parametrize(
        'delay, text', [('( 1.5 ,  20 )', '( 1.5 ,  20 )'), ('(1,2)', '(1,2)'), ((1, 2), '(1, 2)')]
    )
    def test_delays_that_are(self, delay, text):
        metadata = NMR + [['.DELAY', delay], ['.ACQUISITION MODE', 'SINGLE']]
        assert f'##.DELAY={text}\r\n' in export([spectrum(type='NMR FID', xunits='SECONDS', metadata=metadata)])

    @pytest.mark.parametrize('method', ['NOT-A-METHOD', 'spectrum', 42, ['SPECTRUM', 'FID']])
    def test_the_emr_method(self, method):
        metadata = copy.deepcopy(EMR)
        metadata[1][1] = method
        refuse(simulation(metadata=metadata), '.METHOD must be a documented EMR method identifier')

    @pytest.mark.parametrize('row, value', [(2, 42), (3, [1, 2])])
    def test_numeric_simulation_descriptions(self, row, value):
        metadata = copy.deepcopy(EMR)
        metadata[row][1] = value
        refuse(simulation(metadata=metadata), 'EMR simulation source and parameters must contain ASCII text')

    def test_the_two_modes(self):
        metadata = copy.deepcopy(EMR)
        metadata[0][1] = 'BOTH'
        refuse(simulation(metadata=metadata), 'invalid .DETECTIONMODE metadata')
        metadata = NMR + [['.DELAY', [0, 0]], ['.ACQUISITION MODE', 'TOGETHER']]
        refuse(spectrum(type='NMR FID', xunits='SECONDS', metadata=metadata), 'invalid .ACQUISITIONMODE metadata')

    def test_exactly_one_representation(self):
        refuse(
            spectrum(peaks={'x': column([1.0]), 'y': column([1.0])}), 'exactly one of x/y, variables/pages, or peaks'
        )
        block = spectrum()
        del block['x'], block['y']
        refuse(block, 'exactly one of x/y, variables/pages, or peaks')
        block = spectrum()
        del block['y']
        refuse(block, 'x/y must be equally sized floating-point columns')

    @pytest.mark.parametrize(
        'fields, message',
        [
            ({'xunits': 'SECONDS'}, 'xunits must match'),
            ({'xunits': 'PPM'}, 'xunits must match'),
            (
                {'type': 'NMR FID', 'metadata': NMR + [['.DELAY', [0, 0]], ['.ACQUISITION MODE', 'SINGLE']]},
                'xunits must match',
            ),
            ({'yunits': 'TESLA'}, 'yunits must match'),
            ({'yunits': 'INTENSITY'}, 'yunits must match'),
            ({'xunits': ''}, 'needs non-empty ASCII xunits and yunits'),
            ({'yunits': 'A, B'}, 'needs non-empty ASCII xunits and yunits'),
            ({'xname': ''}, 'axis names must be non-empty ASCII strings without commas'),
            ({'yname': 'a, b'}, 'axis names must be non-empty ASCII strings without commas'),
            ({'y': column([np.inf, 1, 2])}, 'x/y must be equally sized'),
            ({'y': np.array([1, 2, complex(0, np.inf)])}, 'x/y must be equally sized'),
            ({'x': column([np.nan, 1, 2])}, 'x/y must be equally sized'),
            ({'x': np.array([1, 2, 3j])}, 'x/y must be equally sized'),
            ({'y': column([1, 2])}, 'x/y must be equally sized'),
            ({'x': np.zeros(0), 'y': np.zeros(0)}, 'x/y must be equally sized'),
            ({'y': np.array([1j, 2, 3]), 'yunits': 'MAGNITUDE'}, 'complex NMR traces require ARBITRARY UNITS'),
            ({'y': np.array([1j, 2, 3]), 'yunits': 'POWER'}, 'complex NMR traces require ARBITRARY UNITS'),
            ({'type': 'NMR PEAK TABLE', 'xunits': 'PPM'}, 'NMR peak data types require a peaks structure'),
        ],
    )
    def test_a_trace(self, fields, message):
        refuse(spectrum(**fields), message)

    def test_emr_ordinate_units(self):
        refuse(simulation(yunits='MAGNITUDE'), 'yunits must match')
        refuse(simulation(xunits='HZ'), 'xunits must match')
        assert '##YUNITS=INTENSITY\r\n' in export([simulation(yunits='INTENSITY')])

    def test_general_pages(self):
        def changed(change):
            block = general_pages()
            change(block)
            return block

        refuse(changed(lambda b: b.update(variables=[])), 'variables must be a non-empty list')
        refuse(changed(lambda b: b['variables'][0].pop('units')), 'variables must be a non-empty list')
        refuse(changed(lambda b: b.pop('variables')), 'variables must be a non-empty list')
        refuse(changed(lambda b: b['variables'][1].update(symbol='X')), 'variable symbols must be unique')
        refuse(changed(lambda b: b['variables'][0].update(symbol='x1')), 'invalid NTUPLES variable descriptor')
        refuse(changed(lambda b: b['variables'][0].update(name='a, b')), 'invalid NTUPLES variable descriptor')
        refuse(changed(lambda b: b['variables'][0].update(type='FIXED')), 'invalid NTUPLES variable descriptor')
        refuse(changed(lambda b: b['variables'][2].update(units=' ')), 'require explicit units')
        refuse(changed(lambda b: b['variables'][0].update(units='SECONDS')), 'tabulated abscissa units must match')
        refuse(changed(lambda b: b['variables'][1].update(units='TESLA')), 'tabulated ordinate units must match')
        refuse(changed(lambda b: b.update(pages=[])), 'pages must supply x, y, xvar, yvar, and coordinates')
        refuse(changed(lambda b: b['pages'][0].pop('xvar')), 'pages must supply x, y, xvar, yvar, and coordinates')
        refuse(changed(lambda b: b['pages'][1].update(coordinates=[])), 'must fix all remaining')
        refuse(changed(lambda b: b['pages'][1].update(coordinates=[['T', 2.0]])), 'must fix all remaining')
        refuse(changed(lambda b: b['pages'][1].update(coordinates='T')), 'must be a list of')
        refuse(changed(lambda b: b['pages'][0]['coordinates'].append(['T', 1.0])), 'must uniquely fix')
        refuse(changed(lambda b: b['pages'][0]['coordinates'].append(['X', 1.0])), 'must uniquely fix')
        refuse(changed(lambda b: b['pages'][0]['coordinates'].append(['Y', 1.0])), 'must uniquely fix')
        refuse(changed(lambda b: b['pages'][0]['coordinates'].append(['Q', 1.0])), 'must uniquely fix')
        refuse(changed(lambda b: b['pages'][0].update(xvar='T')), 'tabulated abscissa units must match')
        refuse(changed(lambda b: b['pages'][0].update(xvar='Y')), 'must name an independent/dependent variable pair')
        refuse(changed(lambda b: b['pages'][0].update(yvar='Q')), 'must name an independent/dependent variable pair')
        refuse(changed(lambda b: b['pages'][0].update(yvar=5)), 'must name an independent/dependent variable pair')
        refuse(changed(lambda b: b['pages'][0].update(y=np.array([1j, 2, 3]))), 'page x/y must be equally sized')
        refuse(changed(lambda b: b['pages'][0].update(y=column([1, 2]))), 'page x/y must be equally sized')
        refuse(changed(lambda b: b['pages'][0].update(y=column([4, 5, 6]).reshape(1, -1))), 'page x/y must be')
        refuse(changed(lambda b: b['pages'][0].update(x=column([1, np.inf, 3]))), 'page x/y must be equally sized')
        refuse(changed(lambda b: b.update(type='NMR PEAK TABLE')), 'NMR peak data types require a peaks structure')

        def unused_variable(block):
            block['variables'].append({'name': 'Extra', 'symbol': 'Z', 'type': 'DEPENDENT', 'units': 'POWER'})

        refuse(changed(unused_variable), 'every NTUPLES variable must occur in the pages')

    def test_peaks(self):
        def changed(change, build=assigned_peaks):
            block = build()
            change(block)
            return block

        refuse(changed(lambda b: b.update(peaks=[1, 2])), "peaks\\['x'\\] must be a finite real floating-point column")
        refuse(changed(lambda b: b['peaks'].pop('x')), "peaks\\['x'\\] must be a finite real floating-point column")
        refuse(changed(lambda b: b['peaks'].update(x=np.array([1, 2]))), "peaks\\['x'\\] must be a finite real")
        refuse(changed(lambda b: b['peaks'].update(y=column([3, 4, 5]))), 'peak numeric columns must be finite real')
        refuse(changed(lambda b: b['peaks'].update(width=column([0.1, np.nan]))), 'peak numeric columns must be')
        refuse(changed(lambda b: b['peaks'].update(width=column([0.1, -0.2]))), 'widths must be non-negative')
        refuse(changed(lambda b: b['peaks'].update(assignment=['<H1>', 'H2'])), 'must not contain angle brackets')
        refuse(changed(lambda b: b['peaks'].update(assignment=['H1'])), 'peak text columns must be lists')
        refuse(changed(lambda b: b['peaks'].update(assignment=('H1', 'H2'))), 'peak text columns must be lists')
        refuse(changed(lambda b: b['peaks'].update(multiplicity=['S', 'X'])), 'NMR multiplicity uses S,D,T,Q,M,U')
        refuse(changed(lambda b: b['peaks'].pop('method')), 'require a method description')
        refuse(changed(lambda b: b['peaks'].update(method='  ')), 'peak method must be a non-empty ASCII string')
        refuse(changed(lambda b: b['peaks'].pop('assignment')), 'either width or multiplicity, not both')
        refuse(changed(lambda b: b.update(type='NMR PEAK TABLE')), 'must agree with the presence of assignments')
        refuse(changed(lambda b: b.update(type='NMR SPECTRUM', xunits='HZ')), 'must agree with the presence')

        def unassigned(block):
            block['type'] = 'NMR PEAK TABLE'
            block['peaks'] = {'x': column([1, 2])}

        refuse(changed(unassigned), 'unassigned peak tables require y')

        def unassigned_multiplicity(block):
            unassigned(block)
            block['peaks']['multiplicity'] = ['S', 'D']

        refuse(changed(unassigned_multiplicity), 'unassigned multiplicity requires y')

        def unassigned_width(block):
            unassigned(block)
            block['peaks'].update({'width': column([0.1, 0.2]), 'method': 'FWHM'})

        refuse(changed(unassigned_width), 'unassigned and EMR peaks require y')

        def emr(block):
            block.update({'type': 'EMR SIMULATION', 'metadata': copy.deepcopy(EMR), 'xunits': 'TESLA'})

        refuse(changed(emr), 'multiplicity is defined only for NMR peaks')

        def emr_width_without_height(block):
            emr(block)
            del block['peaks']['multiplicity'], block['peaks']['y']

        refuse(changed(emr_width_without_height), 'unassigned and EMR peaks require y')

        def emr_assignment_without_method(block):
            emr(block)
            del block['peaks']['multiplicity'], block['peaks']['width'], block['peaks']['method']

        refuse(changed(emr_assignment_without_method), 'require a method description')


class TestTheFile:
    def test_no_file_is_written_without_a_file_name(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        export([spectrum()])
        assert list(tmp_path.iterdir()) == []

    def test_the_file_holds_the_returned_text_byte_for_byte(self, tmp_path):
        target = tmp_path / 'out.jdx'
        text = export([spectrum()], filename=str(target))
        assert target.read_bytes() == text.encode('ascii')
        assert b'\r\n' in target.read_bytes()
        assert [path.name for path in tmp_path.iterdir()] == ['out.jdx']

    def test_a_name_with_no_folder_is_written_in_the_working_directory(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        text = export([spectrum()], filename='relative.jdx')
        assert (tmp_path / 'relative.jdx').read_bytes() == text.encode('ascii')

    def test_the_file_has_the_mode_of_a_plainly_opened_one(self, tmp_path):
        target = tmp_path / 'out.jdx'
        previous = os.umask(0o022)
        try:
            export([spectrum()], filename=str(target))
        finally:
            os.umask(previous)
        assert target.stat().st_mode & 0o777 == 0o644

    def test_a_read_only_destination_is_replaced(self, tmp_path):
        target = tmp_path / 'out.jdx'
        target.write_text('old')
        target.chmod(0o444)
        text = export([spectrum()], filename=str(target))
        assert target.read_bytes() == text.encode('ascii')

    @pytest.mark.parametrize('name', ['', 5, None])
    def test_a_file_name_that_is_not_a_non_empty_string(self, name):
        with pytest.raises(ValueError, match='must be a non-empty string naming a file, not a directory'):
            export([spectrum()], filename=name)

    def test_a_directory_is_refused_and_nothing_is_left_in_it(self, tmp_path):
        with pytest.raises(ValueError, match='must be a non-empty string naming a file, not a directory'):
            export([spectrum()], filename=str(tmp_path))
        assert list(tmp_path.iterdir()) == []

    def test_a_folder_that_does_not_exist(self, tmp_path):
        with pytest.raises(RuntimeError, match='cannot open a temporary JCAMP file'):
            export([spectrum()], filename=str(tmp_path / 'missing' / 'out.jdx'))
        assert list(tmp_path.iterdir()) == []

    def test_invalid_data_leaves_an_existing_file_as_it_was(self, tmp_path):
        target = tmp_path / 'out.jdx'
        export([spectrum()], filename=str(target))
        before = target.read_bytes()
        with pytest.raises(ValueError):
            export([spectrum(y=column([np.inf, 1, 2]))], filename=str(target))
        with pytest.raises(ValueError):
            export([spectrum(metadata=NMR + [['COMMENT', 'short ' + 'a' * 81]])], filename=str(target))
        assert target.read_bytes() == before
        assert [path.name for path in tmp_path.iterdir()] == ['out.jdx']

    def test_a_failed_replacement_removes_the_temporary_file(self, tmp_path, monkeypatch):
        target = tmp_path / 'out.jdx'
        target.write_text('old')

        def refuse_to_replace(source, destination):
            raise OSError('no')

        monkeypatch.setattr(module.os, 'replace', refuse_to_replace)
        with pytest.raises(RuntimeError, match='could not replace the JCAMP file: no'):
            export([spectrum()], filename=str(target))
        assert target.read_text() == 'old'
        assert [path.name for path in tmp_path.iterdir()] == ['out.jdx']
