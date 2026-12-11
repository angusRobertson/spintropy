"""
Tests faithful NMR/EPR JCAMP export and refusal of ambiguous inputs.
Syntax:

    test_jcamp_export()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks sampling, complex channels, peak assignments, linked
blocks, and safe file replacement.

Translated from test_jcamp_export.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from spintropy import jcamp_export
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_jcamp_export(tmp_path_factory: pytest.TempPathFactory) -> None:
    """sample coordinates, amplitudes, channels, and metadata survive export."""

    # Check consistency
    _grumble()

    # Set up a spectrum containing values across the floating-point range
    # DIV: 5c6a59d8c1d6256c563ac7
    block: dict[str, Any] = {
        'title': 'Test spectrum',
        'type': 'NMR SPECTRUM',
        'metadata': [['.OBSERVE FREQUENCY', 400.0], ['.OBSERVE NUCLEUS', '^1H']],
        'x': local_column([5, 4, 3, 2, 1]),
        'y': local_column([np.pi, -2, 1e-200, 1e200, 0]),
        'xunits': 'HZ',
        'yunits': 'ARBITRARY UNITS',
    }
    data: dict[str, Any] = {
        'title': 'Test data',
        'origin': 'Spinach',
        'owner': 'Public domain',
        'blocks': [copy.deepcopy(block)],
    }
    text = jcamp_export(data)
    test_true(
        'regular descending axis',
        '##DATA CLASS=XYDATA' in text,
        'an exactly regular descending axis uses incremental data',
    )
    pairs = read_pairs(text)
    test_true(
        'double precision',
        np.array_equal(pairs, np.hstack([block['x'], block['y']])),
        'AFFN records recover the original IEEE double values without quantisation',
    )
    test_true(
        'line length',
        all(len(record) <= 80 for record in text.split('\r\n')),
        'data and headers satisfy the JCAMP record limit',
    )

    # Integer metadata must not be rounded through a floating-point conversion
    block['metadata'].append(['$COUNT', np.uint64(np.iinfo(np.uint64).max)])
    data['blocks'] = [copy.deepcopy(block)]
    text = jcamp_export(data)
    test_true(
        'integer metadata',
        '##$COUNT=18446744073709551615' in text,
        'integer metadata retains every decimal digit, including values outside the double exact-integer range',
    )
    block['metadata'] = block['metadata'][0:2]

    # JCAMP 5.01 permits magnitude and power labels without recomputing samples
    transformed = copy.deepcopy(block)
    transformed['y'] = local_column([1, 2, 3, 4, 5])
    valid = True
    for units in ['MAGNITUDE', 'POWER']:
        transformed['yunits'] = units
        data['blocks'] = [copy.deepcopy(transformed)]
        text = jcamp_export(data)
        valid = (
            valid
            and ('##YUNITS=' + units) in text
            and np.array_equal(read_pairs(text), np.hstack([transformed['x'], transformed['y']]))
        )
    test_true(
        'NMR transformed units',
        valid,
        'magnitude and power ordinate units retain the already transformed caller samples',
    )

    # Irregular, non-monotonic, and singleton axes must retain explicit coordinates
    block['x'] = local_column([7, 2, np.pi, -5, 0])
    data['blocks'] = [copy.deepcopy(block)]
    text = jcamp_export(data)
    test_true(
        'irregular coordinates',
        '##DATA CLASS=XYPOINTS' in text and np.array_equal(read_pairs(text), np.hstack([block['x'], block['y']])),
        'no interpolation, sorting, or axis fitting occurs',
    )
    block['x'] = np.pi
    block['y'] = -2.0
    data['blocks'] = [copy.deepcopy(block)]
    text = jcamp_export(data)
    test_true(
        'singleton',
        '##DATA CLASS=XYPOINTS' in text and np.array_equal(read_pairs(text), np.array([[np.pi, -2.0]])),
        'a single point has no undefined incremental spacing',
    )

    # Complex FIDs must contain two independent component pages
    block['xunits'] = 'SECONDS'
    block['x'] = local_column(np.arange(4) / 4)
    block['y'] = np.array([[1 + 2j], [-3 + 4j], [5 - 6j], [-7 - 8j]])
    block['type'] = 'NMR FID'
    block['metadata'] = block['metadata'] + [['.DELAY', '(0, 0)'], ['.ACQUISITION MODE', 'SIMULTANEOUS']]
    data['blocks'] = [copy.deepcopy(block)]
    text = jcamp_export(data)
    pairs = read_pairs(text)
    test_true(
        'complex channels',
        '##DATA TABLE=(X++(R..R)), XYDATA' in text
        and '##DATA TABLE=(X++(I..I)), XYDATA' in text
        and np.array_equal(
            pairs,
            np.vstack([np.hstack([block['x'], np.real(block['y'])]), np.hstack([block['x'], np.imag(block['y'])])]),
        ),
        'real and imaginary amplitudes retain their signs and order',
    )
    block['x'] = local_column([0, 0.1, 0.3, 1])
    data['blocks'] = [copy.deepcopy(block)]
    text = jcamp_export(data)
    test_true(
        'irregular complex FID',
        '##DATA TABLE=(XR..XR), PROFILE' in text
        and np.array_equal(
            read_pairs(text),
            np.vstack([np.hstack([block['x'], np.real(block['y'])]), np.hstack([block['x'], np.imag(block['y'])])]),
        ),
        'irregular quadrature samples use explicit pairs in NTUPLES',
    )

    # General pages represent indirect coordinates, unequal lengths, and extra channels
    variables = [
        {'name': 'Frequency', 'symbol': 'X', 'type': 'INDEPENDENT', 'units': 'HZ'},
        {'name': 'Intensity', 'symbol': 'Y', 'type': 'DEPENDENT', 'units': 'ARBITRARY UNITS'},
        {'name': 'Time', 'symbol': 'T', 'type': 'INDEPENDENT', 'units': 'SECONDS'},
    ]
    pages = [
        {
            'x': local_column([1, 2, 3]),
            'y': local_column([4, 5, 6]),
            'xvar': 'X',
            'yvar': 'Y',
            'coordinates': [['T', 0.0]],
        },
        {
            'x': local_column([1, np.pi, 4, 5]),
            'y': local_column([7, 8, 9, 10]),
            'xvar': 'X',
            'yvar': 'Y',
            'coordinates': [['T', 2.0]],
        },
    ]
    general: dict[str, Any] = {
        'title': 'General pages',
        'type': 'NMR SPECTRUM',
        'metadata': copy.deepcopy(block['metadata'][0:2]),
        'variables': variables,
        'pages': pages,
    }
    data['blocks'] = [copy.deepcopy(general)]
    text = jcamp_export(data)
    test_true(
        'ragged multidimensional pages',
        '##PAGE=T=2' in text
        and '##NPOINTS=4' in text
        and '##DATA TABLE=(XY..XY), PROFILE' in text
        and np.array_equal(read_pairs(text), np.array([[1, 4], [2, 5], [3, 6], [1, 7], [np.pi, 8], [4, 9], [5, 10]])),
        'physical page coordinates and each page point count are explicit',
    )

    # Repeated coordinate sets retain separately supplied traces in page order
    repeated = copy.deepcopy(general)
    repeated['pages'][1]['coordinates'] = [['T', 0.0]]
    data['blocks'] = [copy.deepcopy(repeated)]
    text = jcamp_export(data)
    test_true(
        'repeated page coordinates',
        text.count('##PAGE=T=0') == 2
        and np.array_equal(read_pairs(text), np.array([[1, 4], [2, 5], [3, 6], [1, 7], [np.pi, 8], [4, 9], [5, 10]])),
        'repeated coordinates do not merge, replace, or reorder independent page tables',
    )

    # Different regular grids cannot share an implicit NTUPLES abscissa
    shifted = copy.deepcopy(general)
    shifted['pages'][1]['x'] = local_column([10, 11, 12])
    shifted['pages'][1]['y'] = local_column([7, 8, 9])
    data['blocks'] = [copy.deepcopy(shifted)]
    text = jcamp_export(data)
    test_true(
        'different regular page axes',
        text.count('##DATA TABLE=(XY..XY), PROFILE') == 2,
        'page-specific endpoints are explicit when shared FIRST/LAST attributes would change them',
    )

    # Assigned peaks carry widths, multiplicity, and the peak-finding convention
    peaks: dict[str, Any] = {
        'x': local_column([1, 2]),
        'y': local_column([3, 4]),
        'width': local_column([0.1, 0.2]),
        'multiplicity': ['S', 'D'],
        'assignment': ['H1', 'H2'],
        'method': 'FWHM; analytic line positions',
    }
    peak_block: dict[str, Any] = {
        'title': 'Assigned peaks',
        'type': 'NMR PEAK ASSIGNMENTS',
        'metadata': copy.deepcopy(block['metadata'][0:2]),
        'peaks': copy.deepcopy(peaks),
        'xunits': 'PPM',
        'yunits': 'ARBITRARY UNITS',
    }
    data['blocks'] = [copy.deepcopy(peak_block)]
    text = jcamp_export(data)
    test_true(
        'assigned peaks',
        '##DATA CLASS=ASSIGNMENTS' in text
        and '##PEAK ASSIGNMENTS=(XYMWA)' in text
        and '(1, 3, S, 0.10000000000000001, <H1>)' in text
        and '$$ FWHM; analytic line positions' in text,
        'the variable list, width convention, and assignment delimiters are retained',
    )

    # Assignment strings can contain chemical group punctuation inside angle brackets
    peak_block['peaks']['assignment'][0] = 'H1(CH3), methyl'
    data['blocks'] = [copy.deepcopy(peak_block)]
    text = jcamp_export(data)
    test_true(
        'assignment punctuation',
        '<H1(CH3), methyl>' in text,
        'parentheses and commas inside an angle-bracketed string do not become group delimiters',
    )

    # NMR assignment heights, multiplicity, and widths are independently optional
    assigned = copy.deepcopy(peak_block)
    assigned['peaks'] = {'x': copy.deepcopy(peaks['x']), 'assignment': copy.deepcopy(peaks['assignment'])}
    data['blocks'] = [copy.deepcopy(assigned)]
    text = jcamp_export(data)
    test_true(
        'position-only NMR assignments',
        '##PEAK ASSIGNMENTS=(XA)' in text,
        'assigned NMR positions do not require heights or a method comment',
    )
    assigned['peaks']['y'] = copy.deepcopy(peaks['y'])
    data['blocks'] = [copy.deepcopy(assigned)]
    text = jcamp_export(data)
    test_true(
        'NMR assignments without method',
        '##PEAK ASSIGNMENTS=(XYA)' in text,
        'an NMR method comment is required for widths, not ordinary assignments',
    )
    assigned['peaks']['multiplicity'] = copy.deepcopy(peaks['multiplicity'])
    data['blocks'] = [copy.deepcopy(assigned)]
    text = jcamp_export(data)
    test_true(
        'NMR multiplicity without method',
        '##PEAK ASSIGNMENTS=(XYMA)' in text,
        'multiplicity does not introduce a width-convention requirement',
    )
    del assigned['peaks']['y']
    assigned['peaks']['width'] = copy.deepcopy(peaks['width'])
    assigned['peaks']['method'] = peaks['method']
    data['blocks'] = [copy.deepcopy(assigned)]
    text = jcamp_export(data)
    test_true(
        'NMR width without height',
        '##PEAK ASSIGNMENTS=(XMWA)' in text,
        'assigned widths and multiplicities remain optional independently of heights',
    )

    # A compound file keeps its own headers and balanced block terminators
    emr: dict[str, Any] = {
        'title': 'EPR simulation',
        'type': 'EMR SIMULATION',
        'metadata': [
            ['.DETECTION MODE', 'CW'],
            ['.METHOD', 'SPECTRUM'],
            ['.SIMULATION SOURCE', 'Spinach'],
            ['.SIMULATION PARAMETERS', 'Synthetic test data'],
        ],
        'x': local_column([0.3, 0.4]),
        'y': local_column([-1, 1]),
        'xunits': 'TESLA',
        'yunits': 'ARBITRARY UNITS',
    }
    data['blocks'] = [copy.deepcopy(emr), copy.deepcopy(peak_block)]
    text = jcamp_export(data)
    test_true(
        'linked NMR/EPR',
        '##DATA TYPE=LINK' in text
        and '##BLOCKS=2' in text
        and text.count('##TITLE=') == 3
        and text.count('##END=') == 3,
        'unrelated NMR and EPR datasets have separate complete data blocks',
    )

    # Missing observations are explicit rather than discarded or converted to zero
    emr['y'] = local_column([np.nan, 1])
    data['blocks'] = [copy.deepcopy(emr)]
    text = jcamp_export(data)
    test_true(
        'missing observation',
        '##DATA CLASS=XYPOINTS' in text and '0.29999999999999999, ?' in text and 'NaN' not in text,
        'missing ordinates are represented by the JCAMP question mark',
    )

    # EMR peak descriptors follow the technique's single-group grammar
    emr_peaks = copy.deepcopy(emr)
    del emr_peaks['x'], emr_peaks['y']
    emr_peaks['peaks'] = {'x': local_column([0.3, 0.4]), 'y': local_column([1, 2])}
    data['blocks'] = [copy.deepcopy(emr_peaks)]
    text = jcamp_export(data)
    test_true(
        'EMR peak table',
        '##PEAK TABLE=(XY)' in text and '##PEAK TABLE=(XY..XY)' not in text,
        'EMR peak tables use the variable list defined in the EMR protocol',
    )
    emr_peaks['peaks']['assignment'] = ['radical1', 'radical2']
    emr_peaks['peaks']['method'] = 'analytic'
    data['blocks'] = [copy.deepcopy(emr_peaks)]
    text = jcamp_export(data)
    test_true(
        'EMR assignment class',
        '##DATA CLASS=PEAK ASSIGNMENTS' in text and '##PEAK ASSIGNMENTS=(XYA)' in text,
        'EMR assignments follow the explicit core-header definition and assignment grammar',
    )

    # A missing first quadrature sample must not require a finite FIRST ordinate
    missing = copy.deepcopy(block)
    missing['x'] = local_column(np.arange(4) / 4)
    missing['y'][0, 0] = complex(np.nan, np.nan)
    data['blocks'] = [copy.deepcopy(missing)]
    text = jcamp_export(data)
    test_true(
        'missing initial quadrature',
        ')), XYDATA' not in text and ', PROFILE' in text,
        'leading missing samples use explicit pairs instead of incremental pages',
    )

    # Long metadata wraps into continuation records without introducing new labels
    emr['metadata'] = emr['metadata'] + [['COMMENT', 'sample description ' * 15]]
    data['blocks'] = [copy.deepcopy(emr)]
    text = jcamp_export(data)
    test_true(
        'multiline metadata',
        all(len(record) <= 80 for record in text.split('\r\n')),
        'long textual LDRs wrap on spaces within the record limit',
    )

    # Private metadata may use its own dotted identifier namespace
    emr['metadata'].append(['$SAMPLE.DESCRIPTION', 'Private note'])
    data['blocks'] = [copy.deepcopy(emr)]
    text = jcamp_export(data)
    test_true(
        'private dotted label',
        '##$SAMPLE.DESCRIPTION=Private note' in text,
        'private labels retain their user-defined namespace rather than impersonating reserved labels',
    )

    # Simulation descriptions may contain multiple lines of text
    simulation = copy.deepcopy(emr)
    simulation['metadata'][2][1] = ['Spinach', 'Numerical simulation']
    simulation['metadata'][3][1] = ['Field: 0.3 T', 'Linewidth: 0.001 T']
    data['blocks'] = [copy.deepcopy(simulation)]
    text = jcamp_export(data)
    test_true(
        'multiline simulation descriptions',
        '##.SIMULATION SOURCE=Spinach\r\nNumerical simulation' in text
        and '##.SIMULATION PARAMETERS=Field: 0.3 T\r\nLinewidth: 0.001 T' in text,
        'simulation descriptions preserve explicitly supplied lines of ASCII text',
    )

    # A long value must not split the spaces inside its label
    emr['metadata'].append(['SPECTROMETER/DATA SYSTEM', 'a' * 70])
    data['blocks'] = [copy.deepcopy(emr)]
    text = jcamp_export(data)
    test_true(
        'complete label prefix',
        ('##SPECTROMETER/DATA SYSTEM=\r\n' + 'a' * 70) in text,
        'an intact label precedes the long value on a continuation line',
    )

    # Disposable output locations, removed after success or failure
    # DIV: a2aaa59290b653ed36051b
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        scratch_root = tmp_path_factory.mktemp('jcamp_export')
    file_dir = tempfile.mkdtemp(dir=scratch_root)
    folder = tempfile.mkdtemp(dir=scratch_root)
    try:
        # A requested output file must match the returned text byte for byte
        file_name = os.path.join(file_dir, 'export.jdx')
        data['filename'] = file_name
        text = jcamp_export(data)
        test_true(
            'file output',
            local_fileread(file_name) == text,
            'file output and in-memory output contain exactly the same ASCII records',
        )
        sentinel = local_fileread(file_name)

        # A directory destination must be refused without leaving an unnamed output
        bad = copy.deepcopy(data)
        bad['filename'] = folder
        refused = False
        try:
            jcamp_export(bad)
        except Exception:
            refused = True
        listing = [entry for entry in os.scandir(folder) if not entry.is_dir()]
        test_true(
            'directory destination',
            refused and len(listing) == 0,
            'directory destinations are refused without creating an unexpected file',
        )

        # Invalid inputs must be refused before an existing destination can be modified
        invalid: list[dict[str, Any]] = []
        bad = copy.deepcopy(data)
        bad['blocks'][0]['y'] = local_column([np.inf, 1])
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'][0]['x'] = np.array([[0.3, 0.4]])
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'][0]['metadata'].append(['Y_FACTOR', 2.0])
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'][0]['metadata'].append(['COMMENT', 'ok\n##END='])
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(general)]
        bad['blocks'][0]['pages'][1]['coordinates'] = []
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(general)]
        bad['blocks'][0]['variables'][1]['symbol'] = 'X'
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(peak_block)]
        bad['blocks'][0]['peaks']['assignment'][0] = '<H1>'
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(block)]
        bad['blocks'][0]['metadata'] = []
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(block)]
        bad['blocks'][0]['metadata'][1][1] = '^1Hgarbage'
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(block)]
        bad['blocks'][0]['metadata'][2][1] = 'not-a-delay'
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(block)]
        bad['blocks'][0]['metadata'][2][1] = '(0, 0) trailing'
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(block)]
        bad['blocks'][0]['metadata'][2][1] = '(1i, 0)'
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(block)]
        bad['blocks'][0]['xunits'] = 'HZ'
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(general)]
        bad['blocks'][0]['variables'][0]['units'] = 'SECONDS'
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(emr_peaks)]
        bad['blocks'][0]['peaks']['multiplicity'] = ['S', 'D']
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'][0]['yunits'] = 'TESLA'
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(general)]
        bad['blocks'][0]['variables'][1]['units'] = 'TESLA'
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'][0]['metadata'][1][1] = 42.0
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'][0]['metadata'][1][1] = 'NOT-A-METHOD'
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'][0]['metadata'][1][1] = ['SPECTRUM', 'FID']
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'][0]['metadata'].append(['SAMPLE.DESCRIPTION', 'Invalid reserved label'])
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'][0]['metadata'][2][1] = 42.0
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'][0]['metadata'][3][1] = np.array([[1.0, 2.0]])
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(block)]
        bad['blocks'][0]['y'] = block['y'] + 1j
        bad['blocks'][0]['yunits'] = 'MAGNITUDE'
        invalid.append(bad)
        bad = copy.deepcopy(data)
        bad['blocks'] = [copy.deepcopy(block)]
        bad['blocks'][0]['y'] = block['y'] + 1j
        bad['blocks'][0]['yunits'] = 'POWER'
        invalid.append(bad)
        for n in range(len(invalid)):
            refused = False
            try:
                jcamp_export(invalid[n])
            except Exception:
                refused = True
            test_true(
                'invalid input ' + str(n + 1),
                refused and local_fileread(file_name) == sentinel,
                'invalid inputs do not produce a partial file or clobber an existing destination',
            )

    finally:
        # Remove the output file and the directory destination
        shutil.rmtree(file_dir)
        shutil.rmtree(folder)


def read_pairs(text: str) -> np.ndarray:
    """Read uncompressed pair tables independently of the exporter.

    Parameters
    ----------
    text : str
        A JCAMP file, records separated by CR LF.

    Returns
    -------
    pairs : np.ndarray
        One row per numerical record inside a data table, two columns.
    """

    # Only numerical rows inside a data table contribute samples
    # DIV: 5e6061517dea3c6d13ae29
    rows = text.split('\r\n')
    pairs = np.zeros((len(rows), 2))
    count = 0
    active = False
    for n in range(len(rows)):
        if rows[n].startswith('##'):
            active = (
                rows[n].startswith('##XYDATA=')
                or rows[n].startswith('##XYPOINTS=')
                or rows[n].startswith('##DATA TABLE=')
            )
        elif active and rows[n] != '' and not rows[n].startswith('$$'):
            values = local_sscanf_floats(rows[n].replace(',', ' '))
            if len(values) != 2:
                raise AssertionError('uncompressed pair row must have two values.')
            pairs[count, :] = values
            count = count + 1
    return pairs[0:count, :]


def local_column(values: Any) -> np.ndarray:
    """A MATLAB column of doubles: shape (N, 1), float64."""

    # MATLAB numeric literals are doubles, written down a column
    return np.array(values, dtype=float).reshape(-1, 1)


def local_sscanf_floats(text: str) -> list[float]:
    """MATLAB's sscanf(text,'%f'): the leading run of numbers, read until one does not parse."""

    # Numbers separated by white space, read until the first that is not one
    values: list[float] = []
    for token in text.split():
        try:
            values.append(float(token))
        except ValueError:
            break
    return values


def local_fileread(file_name: str) -> str:
    """MATLAB's fileread: the text of a file, its line ends as they are."""

    # The records end in CR LF, which a newline translation would rewrite
    with open(file_name, encoding='utf-8', newline='') as file_handle:
        return file_handle.read()


def _grumble() -> None:
    """Consistency enforcement: the test takes no arguments, so nothing is checked."""
