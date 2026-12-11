"""
Exports NMR and EPR data as JCAMP-DX 5.01 text. Syntax:

    text = jcamp_export(data)

Parameters:

    data['title'], data['origin'], data['owner'] - non-empty ASCII strings

    data['blocks'] - non-empty list of data block dicts; each has
                     'title', 'type', and 'metadata' (a list of
                     [label, value] pairs: JCAMP labels and their
                     values, without ## or =; [] if empty)

    data['filename'] - if present, also write the text to this file name

Each block contains exactly one of the following representations:

    'x', 'y', 'xunits', 'yunits' - equally sized columns and unit strings;
       x is finite and real, y is real or complex and may contain NaN
       (missing observations). Optional 'xname' and 'yname' label the
       axes. Exact linspace axes with a finite first ordinate use XYDATA;
       others use XYPOINTS. Complex y uses NTUPLES, with separate real
       (R) and imaginary (I) pages.

    'variables', 'pages' - general NTUPLES. variables is a list of dicts
       with 'name', 'symbol', 'type', and 'units'. type is INDEPENDENT,
       DEPENDENT, or PAGE. Symbols are unique uppercase identifiers.
       pages is a list of dicts with 'x', 'y' (real columns), 'xvar',
       'yvar' (variable symbols), and 'coordinates' (a list of
       [symbol, scalar] pairs). Every variable occurs in the pages.
       Each page specifies all remaining independent/page coordinates.
       Pages may have different lengths and different x axes. This
       represents arbitrary-dimensional, irregular, multichannel, and
       hypercomplex data without guessing an array dimension order.

    'peaks', 'xunits', 'yunits' - peaks is a dict with 'x' and optionally
       'y', 'width' (real columns), 'multiplicity' (list of S,D,T,Q,M,U
       for NMR), 'assignment' (list of ASCII strings), and 'method'
       (ASCII string). Unassigned widths/multiplicity require y; EMR
       widths also require y. Assignments permit x-only NMR/EMR data.
       method is required for widths or EMR assignments, and describes
       the peak finding/width convention. Width uses xunits. Assignment
       text is enclosed in angle brackets; delimiters must not occur in
       it.

A column is a numpy floating-point array of shape (N,) or (N, 1), or a
Python float for a single point. Integer arrays and Python integers are
refused as samples, so that large integer samples are never converted
silently. An array of complex dtype is complex data, whatever its
imaginary parts are.

Types: NMR FID, NMR SPECTRUM, NMR PEAK TABLE, NMR PEAK ASSIGNMENTS,
       EMR SIMULATION, EMR MEASUREMENT. EPR uses the EMR data types.
metadata holds experiment/sample information, including required
technique-specific records; values are ASCII strings, lists of ASCII
lines, or finite real numbers and numeric vectors (a number, a numpy
array, or a list or tuple of numbers). Examples:
[['.OBSERVE FREQUENCY', 400], ['.OBSERVE NUCLEUS', '^1H']] (MHz for NMR),
[['.DETECTION MODE', 'CW'], ['.METHOD', 'SPECTRUM']] for EMR. Nothing is
inferred about nuclei, frequency, pulse sequence, units, or ownership.

Outputs:

    text - ASCII string containing the complete JCAMP file;
           multiple blocks are enclosed in a LINK block

Notes: floating-point AFFN has 17 significant digits and unit factors;
no FFT, normalisation, quantisation, or unit conversion is performed.
Infinity is rejected. NaN ordinates are written as ?; unavailable
scalar statistics are omitted and NTUPLES attributes are left empty.
Records are at most 80 characters and end in CR LF. An integer (a
Python int or a numpy integer) is written with every decimal digit. A
requested file is replaced only after successful serialisation and
writing; a directory cannot be used as the file name.

Metadata requirements. Generic, technique-specific (.) and private ($)
labels are preserved. A period may only prefix a technique-specific
label; embedded periods are permitted in private labels. Duplicate
labels, including aliases differing only in spaces, dashes, slashes,
underscores, or case, are refused, and so is a label that the exporter
generates itself. The reserved marker sequences ## and $$ are refused
inside supplied text. A token that cannot fit in an 80-character line
is refused, not truncated. The required technique records are:

    NMR - .OBSERVE FREQUENCY (positive, MHz) and .OBSERVE NUCLEUS (a
          JCAMP isotope label such as ^1H); an NMR FID also needs
          .DELAY (two pre-acquisition delays in microseconds, numeric
          or '(RD, ID)' text) and .ACQUISITION MODE (SIMULTANEOUS,
          SEQUENTIAL, or SINGLE)

    EMR - .DETECTION MODE (CW or PULSE) and .METHOD (DYNAMIC, ELDOR,
          ENDOR, ESEEM, ODMR, GONIOMETER, HYSCORE, KINETIC, SATURATION,
          SPECTRUM, FID, TRIPLE, IMAGING, or SPECTRAL SPATIAL); an EMR
          SIMULATION also needs .SIMULATION SOURCE and .SIMULATION
          PARAMETERS, as ASCII text

This is not an experiment-completeness validator: supply the full
metadata that the applicable IUPAC method requires. EMR microwave
frequencies are in Hz, unlike NMR observation frequencies, in MHz.

Units. An NMR FID is tabulated in SECONDS, an NMR SPECTRUM in HZ, NMR
peaks in HZ or PPM; EMR abscissae use DEGREE, HERTZ, KELVIN, SECOND,
TESLA, or WATT. NMR ordinates are ARBITRARY UNITS, MAGNITUDE, or POWER;
EMR ordinates are ARBITRARY UNITS, INTENSITY, or POWER. Complex NMR
traces require ARBITRARY UNITS. The same checks apply to the tabulated
variables of every NTUPLES page; fixed coordinate variables keep their
explicit units, and a dimensionless page counter may use ''.

NTUPLES attributes (VAR_DIM, FIRST, LAST, MIN, MAX, FACTOR) are derived
from the supplied samples and coordinates. A tabulated variable's
VAR_DIM is its maximum page length; a coordinate variable's is the
number of distinct coordinates. Pages keep their input order, including
repeated coordinate sets. A page table is incremental only for an
exactly regular axis whose length and endpoints agree with the shared
variable attributes and whose first ordinate is finite; otherwise
explicit pairs with the PROFILE display method are used.

Peaks. Without assignments, a PEAK TABLE contains heights and
optionally either width or multiplicity: (XY) or (XYW) for EMR, and the
repeated (XY..XY), (XYW..XYW) or (XYM..XYM) for NMR. With assignments,
PEAK ASSIGNMENTS contains angle-bracketed strings inside parenthesised
groups, in XYMWA order; NMR uses DATA CLASS=ASSIGNMENTS and EMR uses
DATA CLASS=PEAK ASSIGNMENTS. The presence of 'assignment' must agree
with the NMR peak data type. The method is written as a $$ comment
immediately before the peak rows.

Multidimensional JCAMP support is reader-dependent: some readers do not
handle missing observations, irregular NTUPLES, or multidimensional
data. This is an exporter, not a JCAMP importer.

Example, a complex FID that has already been calculated:

    block = {'title': 'Proton pulse-acquire', 'type': 'NMR FID',
             'metadata': [['.OBSERVE FREQUENCY', observe_mhz],
                          ['.OBSERVE NUCLEUS', '^1H'],
                          ['.DELAY', [0, 0]],
                          ['.ACQUISITION MODE', 'SIMULTANEOUS'],
                          ['.PULSE SEQUENCE', 'Pulse Acquisition']],
             'x': np.arange(fid.size) / sweep_hz, 'y': fid,
             'xunits': 'SECONDS', 'yunits': 'ARBITRARY UNITS'}
    data = {'title': block['title'], 'origin': 'Your institution',
            'owner': 'Your name', 'blocks': [block],
            'filename': 'proton_fid.jdx'}
    text = jcamp_export(data)

References: Davies and Lampen, Appl. Spectrosc. 47, 1093 (1993);
Lampen et al., doi:10.1351/pac199971081549;
Cammack et al., doi:10.1351/pac200678030613.

Translated from jcamp_export.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import os
import re
import uuid
from typing import Any

import numpy as np

from spintropy import add_citation, isnumeric, mlinspace


@add_citation('Lampen1999', 'JCAMP-DX 5.01 file format')
@add_citation('Cammack2006', 'JCAMP-DX for electron magnetic resonance')
def jcamp_export(data: dict) -> str:
    """Serialise NMR and EPR data blocks as JCAMP-DX 5.01 text.

    Parameters
    ----------
    data : dict
        The file description: 'title', 'origin' and 'owner' (ASCII
        strings), 'blocks' (a non-empty list of block dicts) and,
        optionally, 'filename' (the file to write the text to).

    Returns
    -------
    text : str
        The complete JCAMP file, with CR LF record ends.
    """

    # Check the complete input before opening a file
    _grumble(data)

    # Create a LINK header for multiple independent datasets
    blocks = data['blocks']
    lines: list[str] = []
    if len(blocks) > 1:
        lines += _record('TITLE', data['title']) + _record('JCAMP-DX', '5.01')
        lines += _record('DATA TYPE', 'LINK') + _record('ORIGIN', data['origin'])
        lines += _record('OWNER', data['owner']) + _record('BLOCKS', len(blocks))

    # Serialise each independent dataset
    for n in range(len(blocks)):
        block = dict(blocks[n])
        lines += _record('TITLE', block['title']) + _record('JCAMP-DX', '5.01')
        lines += _record('DATA TYPE', block['type'])

        # Select the representation from the supplied data
        if 'peaks' in block:
            data_class = 'PEAK TABLE'
            if 'assignment' in block['peaks']:
                data_class = 'PEAK ASSIGNMENTS'
        elif 'variables' in block or _is_complex(block['y']):
            data_class = 'NTUPLES'
        elif _is_regular(_column(block['x']), _column(block['y'])):
            data_class = 'XYDATA'
        else:
            data_class = 'XYPOINTS'
        class_label = data_class
        if data_class == 'PEAK ASSIGNMENTS' and block['type'].startswith('NMR'):
            class_label = 'ASSIGNMENTS'
        lines += _record('DATA CLASS', class_label) + _record('ORIGIN', data['origin'])
        lines += _record('OWNER', data['owner'])
        if len(blocks) > 1:
            lines += _record('BLOCK_ID', n + 1)

        # Preserve caller-supplied experiment and sample records
        for label, value in block['metadata']:
            if (
                block['type'].startswith('NMR')
                and re.sub('[ _/-]', '', label).upper() == '.DELAY'
                and _numeric_values(value) is not None
            ):
                value = '(' + ', '.join(_number(item) for item in _numeric_values(value)) + ')'
            lines += _record(label, value)

        # Write general NTUPLES or split a complex trace into its two components
        if data_class == 'NTUPLES':
            if 'variables' not in block:
                block['variables'] = [
                    {'name': 'X', 'symbol': 'X', 'type': 'INDEPENDENT', 'units': block['xunits']},
                    {'name': 'REAL', 'symbol': 'R', 'type': 'DEPENDENT', 'units': block['yunits']},
                    {'name': 'IMAGINARY', 'symbol': 'I', 'type': 'DEPENDENT', 'units': block['yunits']},
                    {'name': 'PAGE NUMBER', 'symbol': 'N', 'type': 'PAGE', 'units': ''},
                ]
                block['pages'] = [
                    {'x': block['x'], 'y': np.real(block['y']), 'xvar': 'X', 'yvar': 'R', 'coordinates': [['N', 1]]},
                    {'x': block['x'], 'y': np.imag(block['y']), 'xvar': 'X', 'yvar': 'I', 'coordinates': [['N', 2]]},
                ]
                if 'xname' in block:
                    block['variables'][0]['name'] = block['xname']
                if 'yname' in block:
                    block['variables'][1]['name'] = block['yname'] + '/REAL'
                    block['variables'][2]['name'] = block['yname'] + '/IMAGINARY'
            lines += _tuple_records(block)
        else:
            # Write the common two-variable attributes
            if 'peaks' in block:
                x = _column(block['peaks']['x'])
            else:
                x = _column(block['x'])
            lines += _record('XUNITS', block['xunits']) + _record('YUNITS', block['yunits'])
            lines += _record('XFACTOR', 1) + _record('YFACTOR', 1) + _record('NPOINTS', int(x.size))
            lines += _record('FIRSTX', x[0]) + _record('LASTX', x[-1])
            lines += _record('MINX', _extreme(x, np.argmin)) + _record('MAXX', _extreme(x, np.argmax))
            if 'xname' in block:
                lines += _record('XLABEL', block['xname'])
            if 'yname' in block:
                lines += _record('YLABEL', block['yname'])
            y = None
            if 'peaks' in block:
                if 'y' in block['peaks']:
                    y = _column(block['peaks']['y'])
            else:
                y = _column(block['y'])
            if y is not None:
                lines += _record('FIRSTY', y[0]) + _record('MINY', _extreme(y, np.argmin))
                lines += _record('MAXY', _extreme(y, np.argmax))

            # Write samples or a peak table without changing their order
            if 'peaks' not in block:
                lines += _table_records(x, y, 'X', 'Y', data_class, data_class)
            else:
                peaks = block['peaks']
                symbols = 'X'
                if 'y' in peaks:
                    symbols += 'Y'
                if 'multiplicity' in peaks:
                    symbols += 'M'
                if 'width' in peaks:
                    symbols += 'W'
                if 'assignment' in peaks:
                    symbols += 'A'
                if data_class == 'PEAK TABLE' and block['type'].startswith('NMR'):
                    symbols = symbols + '..' + symbols
                lines += _record(data_class, '(' + symbols + ')')
                if 'method' in peaks:
                    lines += ['$$ ' + part for part in _wrap_record(peaks['method'], 77, 0)]
                if 'width' in peaks:
                    width = _column(peaks['width'])
                for k in range(x.size):
                    values = [_number(x[k])]
                    if 'y' in peaks:
                        values.append(_number(y[k]))
                    if 'multiplicity' in peaks:
                        values.append(peaks['multiplicity'][k])
                    if 'width' in peaks:
                        values.append(_number(width[k]))
                    if 'assignment' in peaks:
                        values.append('<' + peaks['assignment'][k] + '>')
                        row = '(' + ', '.join(values) + ')'
                    else:
                        row = ', '.join(values)
                    lines += _wrap_record(row, 80, 0)
        lines += _record('END', '')
    if len(blocks) > 1:
        lines += _record('END', '')
    text = '\r\n'.join(lines) + '\r\n'

    # Replace the destination only after the complete file has been written
    if 'filename' in data:
        folder = os.path.dirname(data['filename'])
        if folder == '':
            folder = os.getcwd()
        # DIV: 3789ad6df06392cfb5414a
        temporary = os.path.join(folder, 'tp' + uuid.uuid4().hex)
        payload = text.encode('ascii')
        try:
            file_id = open(temporary, 'wb')
        except OSError as exception:
            raise RuntimeError('cannot open a temporary JCAMP file.') from exception
        try:
            try:
                written = file_id.write(payload)
                file_id.close()
            except OSError as exception:
                raise RuntimeError('could not write the complete JCAMP file.') from exception
            if written != len(payload):
                raise RuntimeError('could not write the complete JCAMP file.')
            try:
                os.replace(temporary, data['filename'])
            except OSError as exception:
                raise RuntimeError(f'could not replace the JCAMP file: {exception}') from exception
        except Exception:
            if not file_id.closed:
                file_id.close()
            if os.path.isfile(temporary):
                os.remove(temporary)
            raise

    return text


def _tuple_records(block: dict) -> list[str]:
    """Serialise shared variable attributes and individually sampled NTUPLES pages."""

    # Derive attributes from each variable's actual occurrences
    variables = block['variables']
    pages = block['pages']
    count = len(variables)
    symbols = [variable['symbol'] for variable in variables]
    dimensions = [0] * count
    first = [0.0] * count
    last = [0.0] * count
    low = [0.0] * count
    high = [0.0] * count
    for n in range(count):
        values: list[np.ndarray] = []
        coords: list[float] = []
        dimension = 0
        for page in pages:
            if symbols[n] == page['xvar']:
                values.append(_column(page['x']).astype(float))
                dimension = max(dimension, int(values[-1].size))
            elif symbols[n] == page['yvar']:
                values.append(_column(page['y']).astype(float))
                dimension = max(dimension, int(values[-1].size))
            else:
                for symbol, coordinate in page['coordinates']:
                    if symbol == symbols[n]:
                        coords.append(float(_scalar(coordinate)))
                        values.append(np.array([coords[-1]]))
        sample = np.concatenate(values)
        if dimension == 0:
            dimensions[n] = len(set(coords))
        else:
            dimensions[n] = dimension
        first[n] = sample[0]
        last[n] = sample[-1]
        low[n] = _extreme(sample, np.argmin)
        high[n] = _extreme(sample, np.argmax)

    # Write the NTUPLES attribute table with lossless AFFN scale factors
    lines = _record('NTUPLES', block['type'])
    lines += _record('VAR_NAME', ', '.join(variable['name'] for variable in variables))
    lines += _record('SYMBOL', ', '.join(symbols))
    lines += _record('VAR_TYPE', ', '.join(variable['type'] for variable in variables))
    lines += _record('VAR_FORM', ', '.join(['AFFN'] * count))
    lines += _record('VAR_DIM', dimensions)
    lines += _record('UNITS', ', '.join(variable['units'] for variable in variables))
    lines += _record('FIRST', first) + _record('LAST', last) + _record('MIN', low)
    lines += _record('MAX', high) + _record('FACTOR', [1] * count)

    # Preserve page coordinates, point counts, and unequal sampling
    for page in pages:
        coordinates = [symbol + '=' + _number(_scalar(coordinate)) for symbol, coordinate in page['coordinates']]
        x = _column(page['x'])
        y = _column(page['y'])
        lines += _record('PAGE', ', '.join(coordinates)) + _record('NPOINTS', int(x.size))
        xidx = symbols.index(page['xvar'])
        yidx = symbols.index(page['yvar'])
        if (
            _is_regular(x, y)
            and bool(np.isfinite(first[yidx]))
            and x.size == dimensions[xidx]
            and x[0] == first[xidx]
            and x[-1] == last[xidx]
        ):
            data_class = 'XYDATA'
        else:
            data_class = 'XYPOINTS'
        lines += _table_records(x, y, page['xvar'], page['yvar'], data_class, 'DATA TABLE')
    lines += _record('END NTUPLES', block['type'])

    return lines


def _table_records(x: np.ndarray, y: np.ndarray, xvar: str, yvar: str, data_class: str, label: str) -> list[str]:
    """Serialise regular or explicitly tabulated pairs with no numerical rescaling."""

    # Select an incremental or an explicit-pair variable list
    if data_class == 'XYDATA':
        descriptor = '(' + xvar + '++(' + yvar + '..' + yvar + '))'
    else:
        descriptor = '(' + xvar + yvar + '..' + xvar + yvar + ')'
    if label == 'DATA TABLE':
        if data_class == 'XYDATA':
            descriptor += ', XYDATA'
        else:
            descriptor += ', PROFILE'
    lines = _record(label, descriptor)

    # One pair per line preserves every explicit abscissa and fits the record limit
    if data_class == 'XYDATA':
        separator = ' '
    else:
        separator = ', '
    for n in range(x.size):
        lines.append(_number(x[n]) + separator + _number(y[n]))

    return lines


def _number(value: Any) -> str:
    """Format a numeric scalar with sufficient digits to round-trip an IEEE double."""

    # An integer keeps every decimal digit
    if isinstance(value, (int, np.integer)):
        return str(int(value))

    # Use the JCAMP missing-value marker instead of a non-standard NaN token
    if np.isnan(value):
        return '?'

    return '%.17G' % float(value)


def _record(label: str, value: Any) -> list[str]:
    """Serialise an ASCII labelled data record and preserve multiline values."""

    # Convert numeric vectors into comma-separated AFFN values
    if not isinstance(value, str) and not _is_lines(value):
        values = _numeric_values(value)
        if len(values) == 1 and _is_missing(values[0]):
            return []
        value = ', '.join('' if _is_missing(item) else _number(item) for item in values)
    if isinstance(value, str):
        value = [value]
    prefix = '##' + label.upper() + '='
    lines = _wrap_record(prefix + value[0], 80, len(prefix))
    for n in range(1, len(value)):
        lines += _wrap_record(value[n], 80, 0)

    return lines


def _wrap_record(value: str, limit: int, protected: int) -> list[str]:
    """Wrap on existing spaces without splitting numbers, symbols, or assignment tags."""

    # Continuation records have no label prefix
    lines: list[str] = []
    while len(value) > limit:
        split = value.rfind(' ', protected, limit)
        if split < 0 and protected > 0:
            lines.append(value[:protected])
            value = value[protected:]
            protected = 0
            continue
        if split < 0:
            raise ValueError('a JCAMP token exceeds the available record width.')
        lines.append(value[:split])
        value = value[split + 1 :]
        protected = 0
    lines.append(value)

    return lines


def _ascii_text(value: Any) -> bool:
    """Recognise ASCII text that cannot introduce a labelled record or a comment."""

    # Empty unit strings are permitted for page counters
    return (
        isinstance(value, str)
        and all(32 <= ord(character) <= 126 for character in value)
        and '##' not in value
        and '$$' not in value
    )


def _numeric_column(value: Any) -> bool:
    """Recognise a non-empty floating-point column without converting its shape."""

    # Floating-point inputs avoid silent conversion of large integer samples
    # DIV: 56a0eca2d9cb3a70ca3f33
    if not isinstance(value, (float, complex, np.floating, np.complexfloating, np.ndarray)):
        return False
    array = np.asarray(value)
    if array.dtype.kind not in 'fc' or array.size == 0:
        return False

    return array.ndim < 2 or (array.ndim == 2 and array.shape[1] == 1)


def _column(value: Any) -> np.ndarray:
    """Return a column, whichever of its accepted shapes it has, as a one-dimensional array."""

    return np.asarray(value).reshape(-1)


def _is_complex(value: Any) -> bool:
    """Recognise data stored as complex numbers, whatever the imaginary parts are."""

    # DIV: 3684e2f35deb17e56ca944
    return bool(np.iscomplexobj(value))


def _is_regular(x: np.ndarray, y: np.ndarray) -> bool:
    """Recognise an exact linspace abscissa of several points with a finite first ordinate."""

    # DIV: 7decd86371530d08466a5c
    return (
        x.size > 1
        and bool(np.isfinite(y[0]))
        and bool(np.array_equal(x, mlinspace(float(x[0]), float(x[-1]), int(x.size))))
    )


def _extreme(values: np.ndarray, locate: Any) -> float:
    """Return the first smallest or largest element that is not NaN, or NaN when there is none."""

    present = values[~np.isnan(values)]
    if present.size == 0:
        return float('nan')

    return present[locate(present)]


def _is_lines(value: Any) -> bool:
    """Recognise a list of text lines: a non-empty list that holds nothing but strings."""

    # DIV: 3110e38ad77ffc2ef207ef
    return isinstance(value, list) and len(value) > 0 and all(isinstance(line, str) for line in value)


def _numeric_values(value: Any) -> list | None:
    """Return the elements of a numeric value in column-major order, or None when it is not numeric."""

    # A Python integer of any size is one exact number, and a logical value is not a number
    # DIV: 3110e38ad77ffc2ef207ef
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return [value]

    # Text, lists of text, and containers that make no numeric array are not numeric
    if isinstance(value, str) or not isnumeric(value):
        return None
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        return None

    return list(array.reshape(-1, order='F'))


def _is_numeric_vector(value: Any) -> bool:
    """Recognise a non-empty finite real numeric vector, a scalar included."""

    values = _numeric_values(value)
    if values is None or len(values) == 0:
        return False
    shape = np.shape(value)
    if len(shape) > 2 or (len(shape) == 2 and min(shape) != 1):
        return False

    return all(_is_finite_real(item) for item in values)


def _is_finite_real(value: Any) -> bool:
    """Recognise one finite real number; an integer of any size is finite."""

    if isinstance(value, (int, np.integer)):
        return True
    if isinstance(value, (complex, np.complexfloating)):
        return False

    return bool(np.isfinite(value))


def _is_missing(value: Any) -> bool:
    """Recognise a floating-point NaN."""

    return isinstance(value, (float, np.floating)) and bool(np.isnan(value))


def _scalar(value: Any) -> Any:
    """Return the single element of a numeric scalar, keeping its integer or floating-point class."""

    return _numeric_values(value)[0]


def _is_coordinate(value: Any) -> bool:
    """Recognise a finite real numeric scalar that a double represents exactly."""

    values = _numeric_values(value)
    if values is None or len(values) != 1 or isinstance(values[0], (complex, np.complexfloating)):
        return False
    if isinstance(values[0], (int, np.integer)):
        return abs(int(values[0])) <= 2**53

    return _is_finite_real(values[0])


def _is_pairs(value: Any) -> bool:
    """Recognise an N-by-2 table: a list of two-element lists, the empty list included."""

    # DIV: 8e3a2d2e8eddd1b93a59dd
    return isinstance(value, list) and all(isinstance(row, list) and len(row) == 2 for row in value)


def _str2double(text: str) -> float:
    """Read one real number from text: NaN for complex numbers and for anything else."""

    # Commas are dropped wherever they are, and surrounding spaces do not count
    # DIV: 65f8f27bc89d28ba6d21f9
    cleaned = text.strip().replace(',', '')

    # Decimal numbers, with or without an exponent
    if re.fullmatch(r'[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?', cleaned) is not None:
        return float(cleaned)

    # Hexadecimal numbers, with or without a fraction and a binary exponent
    if re.fullmatch(r'[+-]?0[xX]([0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)([pP][+-]?[0-9]+)?', cleaned) is not None:
        try:
            return float.fromhex(cleaned)
        except OverflowError:
            return float('-inf') if cleaned.startswith('-') else float('inf')

    # Infinity in its three-letter spelling
    if re.fullmatch(r'[+-]?inf', cleaned, flags=re.IGNORECASE) is not None:
        return float(cleaned)

    return float('nan')


def _grumble(data: dict) -> None:
    """Check caller-controlled representations, units, metadata, and page coordinates."""

    # DIV: 8e3a2d2e8eddd1b93a59dd
    if not isinstance(data, dict):
        raise ValueError('data must be a dict.')
    for field in ('title', 'origin', 'owner'):
        if field not in data or not _ascii_text(data[field]) or data[field].strip() == '':
            raise ValueError(f"data['{field}'] must be a non-empty ASCII string.")
    if 'filename' in data and (
        not isinstance(data['filename'], str) or data['filename'] == '' or os.path.isdir(data['filename'])
    ):
        raise ValueError("data['filename'] must be a non-empty string naming a file, not a directory.")
    if 'blocks' not in data or not isinstance(data['blocks'], list) or len(data['blocks']) == 0:
        raise ValueError("data['blocks'] must be a non-empty list.")
    # fmt: off
    reserved = ['TITLE', 'JCAMPDX', 'DATATYPE', 'DATACLASS', 'ORIGIN', 'OWNER', 'BLOCKS', 'BLOCKID',
                'END', 'XUNITS', 'YUNITS', 'XFACTOR', 'YFACTOR', 'FIRSTX', 'LASTX', 'FIRSTY',
                'MINX', 'MAXX', 'MINY', 'MAXY', 'NPOINTS', 'DELTAX', 'XLABEL', 'YLABEL', 'XYDATA',
                'XYPOINTS', 'PEAKTABLE', 'PEAKASSIGNMENTS', 'NTUPLES', 'ENDNTUPLES', 'VARNAME',
                'SYMBOL', 'VARTYPE', 'VARFORM', 'VARDIM', 'UNITS', 'FIRST', 'LAST', 'MIN', 'MAX',
                'FACTOR', 'PAGE', 'DATATABLE']
    # fmt: on
    for block in data['blocks']:
        if (
            not isinstance(block, dict)
            or 'title' not in block
            or not _ascii_text(block['title'])
            or block['title'].strip() == ''
        ):
            raise ValueError('each block needs a non-empty ASCII title.')
        # fmt: off
        types = ['NMR FID', 'NMR SPECTRUM', 'NMR PEAK TABLE', 'NMR PEAK ASSIGNMENTS',
                 'EMR SIMULATION', 'EMR MEASUREMENT']
        # fmt: on
        if 'type' not in block or not isinstance(block['type'], str) or block['type'] not in types:
            raise ValueError("block['type'] must be a documented NMR or EMR data type.")
        if 'metadata' not in block or not _is_pairs(block['metadata']):
            raise ValueError("block['metadata'] must be a list of [label, value] pairs.")
        labels: list[str] = []
        for label, value in block['metadata']:
            if (
                not isinstance(label, str)
                or re.fullmatch(r'[.$]?[A-Za-z][A-Za-z0-9 _/.-]*', label) is None
                or len(label) > 77
            ):
                raise ValueError('metadata labels must be ASCII JCAMP identifiers, without ## or =.')
            if not label.startswith('$') and '.' in label[1:]:
                raise ValueError('periods may only prefix technique-specific labels; use $ for private labels.')
            labels.append(re.sub('[ _/-]', '', label).upper())
            if labels[-1] in reserved:
                raise ValueError(f'metadata must not override generated label {label}.')
            if isinstance(value, str):
                valid = _ascii_text(value)
            elif _is_lines(value):
                valid = all(_ascii_text(line) for line in value)
            else:
                valid = _is_numeric_vector(value)
            if not valid:
                raise ValueError('metadata values must be ASCII text or finite real numeric vectors.')
        if len(set(labels)) != len(labels):
            raise ValueError('metadata labels must be unique after JCAMP canonicalisation.')
        if block['type'].startswith('NMR'):
            required = ['.OBSERVEFREQUENCY', '.OBSERVENUCLEUS']
            if block['type'] == 'NMR FID':
                required = required + ['.DELAY', '.ACQUISITIONMODE']
        else:
            required = ['.DETECTIONMODE', '.METHOD']
            if block['type'] == 'EMR SIMULATION':
                required = required + ['.SIMULATIONSOURCE', '.SIMULATIONPARAMETERS']
        if not all(name in labels for name in required):
            raise ValueError('missing required technique metadata: %s.' % ', '.join(required))
        for k in range(len(labels)):
            if labels[k] in required:
                value = block['metadata'][k][1]
                if (isinstance(value, str) and value.strip() == '') or (
                    _is_lines(value) and all(line.strip() == '' for line in value)
                ):
                    raise ValueError('required technique metadata must not be empty.')
        if block['type'].startswith('NMR'):
            value = block['metadata'][labels.index('.OBSERVEFREQUENCY')][1]
            if isinstance(value, str):
                value = _str2double(value)
            values = _numeric_values(value)
            if values is None or len(values) != 1 or not _is_finite_real(values[0]) or values[0] <= 0:
                raise ValueError('.OBSERVE FREQUENCY must be a positive frequency in MHz.')
            value = block['metadata'][labels.index('.OBSERVENUCLEUS')][1]
            if not isinstance(value, str) or re.fullmatch(r'\^[0-9]+[A-Z][a-z]?', value) is None:
                raise ValueError('.OBSERVE NUCLEUS must use a JCAMP isotope label such as ^1H.')
            if '.DELAY' in labels:
                value = block['metadata'][labels.index('.DELAY')][1]
                if isinstance(value, str):
                    tokens = re.fullmatch(r'\(\s*([^,]+),\s*([^,]+)\)', value)
                    values = []
                    if tokens is not None:
                        values = [_str2double(token) for token in tokens.groups()]
                    valid = len(values) == 2 and all(bool(np.isfinite(item)) for item in values)
                else:
                    values = _numeric_values(value)
                    valid = values is not None and len(values) == 2
                if not valid:
                    raise ValueError(
                        '.DELAY must contain two finite real pre-acquisition delays, numeric or (RD, ID) text.'
                    )
        if block['type'].startswith('EMR'):
            # fmt: off
            methods = ['DYNAMIC', 'ELDOR', 'ENDOR', 'ESEEM', 'ODMR', 'GONIOMETER', 'HYSCORE',
                       'KINETIC', 'SATURATION', 'SPECTRUM', 'FID', 'TRIPLE', 'IMAGING', 'SPECTRAL SPATIAL']
            # fmt: on
            value = block['metadata'][labels.index('.METHOD')][1]
            if not isinstance(value, str) or value not in methods:
                raise ValueError('.METHOD must be a documented EMR method identifier.')
            for k in range(len(labels)):
                if labels[k] in ('.SIMULATIONSOURCE', '.SIMULATIONPARAMETERS'):
                    value = block['metadata'][k][1]
                    if not isinstance(value, str) and not _is_lines(value):
                        raise ValueError('EMR simulation source and parameters must contain ASCII text.')
        modes = [
            ['.ACQUISITIONMODE', ['SIMULTANEOUS', 'SEQUENTIAL', 'SINGLE']],
            ['.DETECTIONMODE', ['CW', 'PULSE']],
        ]
        for name, permitted in modes:
            if name in labels:
                value = block['metadata'][labels.index(name)][1]
                if not isinstance(value, str) or value not in permitted:
                    raise ValueError(f'invalid {name} metadata.')
        choices = ['x' in block or 'y' in block, 'variables' in block or 'pages' in block, 'peaks' in block]
        if sum(choices) != 1:
            raise ValueError('each block must supply exactly one of x/y, variables/pages, or peaks.')
        if block['type'] == 'NMR FID':
            allowed_units = ['SECONDS']
        elif block['type'] == 'NMR SPECTRUM':
            allowed_units = ['HZ']
        elif block['type'].startswith('NMR'):
            allowed_units = ['HZ', 'PPM']
        else:
            allowed_units = ['DEGREE', 'HERTZ', 'KELVIN', 'SECOND', 'TESLA', 'WATT']
        if block['type'].startswith('NMR'):
            allowed_yunits = ['ARBITRARY UNITS', 'MAGNITUDE', 'POWER']
        else:
            allowed_yunits = ['ARBITRARY UNITS', 'INTENSITY', 'POWER']
        if not choices[1]:
            for field in ('xunits', 'yunits'):
                if (
                    field not in block
                    or not _ascii_text(block[field])
                    or block[field].strip() == ''
                    or ',' in block[field]
                ):
                    raise ValueError('each two-variable block needs non-empty ASCII xunits and yunits without commas.')
            if block['xunits'] not in allowed_units:
                raise ValueError('xunits must match the declared NMR or EMR data type.')
            if block['yunits'] not in allowed_yunits:
                raise ValueError('yunits must match the declared NMR or EMR data type.')
            for field in ('xname', 'yname'):
                if field in block and (not _ascii_text(block[field]) or block[field] == '' or ',' in block[field]):
                    raise ValueError('axis names must be non-empty ASCII strings without commas.')
        if choices[0]:
            if (
                'x' not in block
                or 'y' not in block
                or not _numeric_column(block['x'])
                or _is_complex(block['x'])
                or bool(np.any(~np.isfinite(block['x'])))
                or not _numeric_column(block['y'])
                or np.size(block['x']) != np.size(block['y'])
                or bool(np.any(np.isinf(block['y'])))
            ):
                raise ValueError(
                    'x/y must be equally sized floating-point columns; x finite real, y finite or missing.'
                )
            if block['type'].startswith('NMR') and _is_complex(block['y']) and block['yunits'] != 'ARBITRARY UNITS':
                raise ValueError(
                    'complex NMR traces require ARBITRARY UNITS; supply real transformed magnitude or power data.'
                )
            if 'PEAK' in block['type']:
                raise ValueError('NMR peak data types require a peaks structure.')
        elif choices[1]:
            if 'PEAK' in block['type']:
                raise ValueError('NMR peak data types require a peaks structure.')
            if (
                'variables' not in block
                or not isinstance(block['variables'], list)
                or len(block['variables']) == 0
                or not all(
                    isinstance(variable, dict) and all(key in variable for key in ('name', 'symbol', 'type', 'units'))
                    for variable in block['variables']
                )
            ):
                raise ValueError('variables must be a non-empty list of dicts with name, symbol, type, and units.')
            variables = block['variables']
            symbols = [variable['symbol'] for variable in variables]
            for k in range(len(variables)):
                if (
                    not _ascii_text(variables[k]['name'])
                    or variables[k]['name'] == ''
                    or ',' in variables[k]['name']
                    or not _ascii_text(variables[k]['units'])
                    or ',' in variables[k]['units']
                    or not isinstance(symbols[k], str)
                    or re.fullmatch('[A-Z][A-Z0-9]*', symbols[k]) is None
                    or not isinstance(variables[k]['type'], str)
                    or variables[k]['type'] not in ('INDEPENDENT', 'DEPENDENT', 'PAGE')
                ):
                    raise ValueError('invalid NTUPLES variable descriptor.')
            for k in range(len(variables)):
                if variables[k]['type'] != 'PAGE' and variables[k]['units'].strip() == '':
                    raise ValueError('independent and dependent variables require explicit units.')
            if len(set(symbols)) != len(symbols):
                raise ValueError('variable symbols must be unique.')
            if (
                'pages' not in block
                or not isinstance(block['pages'], list)
                or len(block['pages']) == 0
                or not all(
                    isinstance(page, dict) and all(key in page for key in ('x', 'y', 'xvar', 'yvar', 'coordinates'))
                    for page in block['pages']
                )
            ):
                raise ValueError('pages must supply x, y, xvar, yvar, and coordinates.')
            seen = [False] * len(symbols)
            for page in block['pages']:
                if (
                    not _numeric_column(page['x'])
                    or _is_complex(page['x'])
                    or bool(np.any(~np.isfinite(page['x'])))
                    or not _numeric_column(page['y'])
                    or _is_complex(page['y'])
                    or bool(np.any(np.isinf(page['y'])))
                    or np.size(page['x']) != np.size(page['y'])
                ):
                    raise ValueError(
                        'page x/y must be equally sized real floating-point columns; x finite, y finite or missing.'
                    )
                xidx = [k for k in range(len(symbols)) if isinstance(page['xvar'], str) and symbols[k] == page['xvar']]
                yidx = [k for k in range(len(symbols)) if isinstance(page['yvar'], str) and symbols[k] == page['yvar']]
                if (
                    len(xidx) != 1
                    or len(yidx) != 1
                    or variables[xidx[0]]['type'] != 'INDEPENDENT'
                    or variables[yidx[0]]['type'] != 'DEPENDENT'
                ):
                    raise ValueError('page xvar/yvar must name an independent/dependent variable pair.')
                if variables[xidx[0]]['units'] not in allowed_units:
                    raise ValueError('tabulated abscissa units must match the declared NMR or EMR data type.')
                if variables[yidx[0]]['units'] not in allowed_yunits:
                    raise ValueError('tabulated ordinate units must match the declared NMR or EMR data type.')
                if not _is_pairs(page['coordinates']):
                    raise ValueError("page['coordinates'] must be a list of [symbol, scalar] pairs.")
                fixed = [False] * len(symbols)
                for symbol, value in page['coordinates']:
                    idx = [k for k in range(len(symbols)) if isinstance(symbol, str) and symbols[k] == symbol]
                    if (
                        len(idx) != 1
                        or idx[0] == xidx[0]
                        or variables[idx[0]]['type'] == 'DEPENDENT'
                        or fixed[idx[0]]
                        or not _is_coordinate(value)
                    ):
                        raise ValueError(
                            'page coordinates must uniquely fix non-tabulated variables '
                            'with double-representable scalars.'
                        )
                    fixed[idx[0]] = True
                expected = [variable['type'] != 'DEPENDENT' for variable in variables]
                expected[xidx[0]] = False
                if fixed != expected:
                    raise ValueError('each page must fix all remaining independent/page variables.')
                seen = [seen[k] or fixed[k] for k in range(len(symbols))]
                seen[xidx[0]] = True
                seen[yidx[0]] = True
            if not all(seen):
                raise ValueError('every NTUPLES variable must occur in the pages.')
        else:
            peaks = block['peaks']
            if (
                not isinstance(peaks, dict)
                or 'x' not in peaks
                or not _numeric_column(peaks['x'])
                or _is_complex(peaks['x'])
                or bool(np.any(~np.isfinite(peaks['x'])))
            ):
                raise ValueError("peaks['x'] must be a finite real floating-point column.")
            for field in ('y', 'width'):
                if field in peaks and (
                    not _numeric_column(peaks[field])
                    or _is_complex(peaks[field])
                    or bool(np.any(~np.isfinite(peaks[field])))
                    or np.size(peaks[field]) != np.size(peaks['x'])
                ):
                    raise ValueError("peak numeric columns must be finite real and match peaks['x'].")
            if 'width' in peaks and (
                bool(np.any(np.asarray(peaks['width']) < 0))
                or ('y' not in peaks and ('assignment' not in peaks or block['type'].startswith('EMR')))
            ):
                raise ValueError('widths must be non-negative; unassigned and EMR peaks require y.')
            for field in ('multiplicity', 'assignment'):
                if field in peaks and (
                    not isinstance(peaks[field], list)
                    or len(peaks[field]) != np.size(peaks['x'])
                    or not all(_ascii_text(item) for item in peaks[field])
                ):
                    raise ValueError("peak text columns must be lists of ASCII strings matching peaks['x'].")
            if 'multiplicity' in peaks and (
                ('y' not in peaks and 'assignment' not in peaks)
                or not all(item in ('S', 'D', 'T', 'Q', 'M', 'U') for item in peaks['multiplicity'])
            ):
                raise ValueError('unassigned multiplicity requires y; NMR multiplicity uses S,D,T,Q,M,U.')
            if block['type'].startswith('EMR') and 'multiplicity' in peaks:
                raise ValueError('multiplicity is defined only for NMR peaks.')
            if 'assignment' not in peaks and 'width' in peaks and 'multiplicity' in peaks:
                raise ValueError('unassigned peak tables support either width or multiplicity, not both.')
            if 'assignment' in peaks and any(re.search('[<>\r\n]', item) is not None for item in peaks['assignment']):
                raise ValueError('assignment strings must not contain angle brackets or newlines.')
            if ('width' in peaks or ('assignment' in peaks and block['type'].startswith('EMR'))) and (
                'method' not in peaks
            ):
                raise ValueError('peak widths and EMR assignments require a method description.')
            if 'method' in peaks and (not _ascii_text(peaks['method']) or peaks['method'].strip() == ''):
                raise ValueError('peak method must be a non-empty ASCII string.')
            if 'assignment' not in peaks and 'y' not in peaks:
                raise ValueError('unassigned peak tables require y.')
            if block['type'].startswith('NMR') and (
                'PEAK' not in block['type'] or (('assignment' in peaks) != (block['type'] == 'NMR PEAK ASSIGNMENTS'))
            ):
                raise ValueError('NMR peak data type must agree with the presence of assignments.')
