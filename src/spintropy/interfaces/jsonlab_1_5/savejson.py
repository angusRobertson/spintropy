r"""
Convert a Python object (list, dict or array) into a JSON (JavaScript
Object Notation) string in jsonlab's dialect. Syntax:

    json = savejson(rootname, obj, filename)
      or
    json = savejson(rootname, obj, **opt)
    json = savejson(rootname, obj, param1=value1, param2=value2, ...)

Parameters:

    rootname - the name of the root-object, when set to '', the root name
               is ignored, however, when ForceRootName is set to 1 (see
               below), 'root' will be used as the root name of a dict, a
               list or a tuple.

    obj      - a Python object (array, list, tuple, dict, str, scipy
               sparse matrix, or None for the empty matrix).

    filename - a string for the file name to save the output JSON data.

    opt      - a dict for additional options, unpacked with **, ignore to
               use default values. opt can have the following keys (first
               in [.|.] is the default)

        FileName [''|string]: a file name to save the output JSON data
        FloatFormat ['%.10g'|string]: format to show each numeric element
                         of a 1D/2D array;
        ArrayIndent [1|0]: if 1, output explicit data array with
                         precedent indentation; if 0, no indentation
        ArrayToStruct [0|1]: when set to 0, savejson outputs 1D/2D
                         array in JSON array format; if sets to 1, an
                         array will be shown as a dict with fields
                         "_ArrayType_", "_ArraySize_" and "_ArrayData_"; for
                         sparse arrays, the non-zero elements will be
                         saved to _ArrayData_ field in triplet-format i.e.
                         (ix,iy,val) and "_ArrayIsSparse_" will be added
                         with a value of 1; for a complex array, the
                         _ArrayData_ array will include two columns
                         (4 for sparse) to record the real and imaginary
                         parts, and also "_ArrayIsComplex_":1 is added.
        ParseLogical [0|1]: if this is set to 1, bool array elem
                         will use true/false rather than 1/0.
        SingletArray [0|1]: if this is set to 1, arrays with a single
                         numerical element will be shown without a square
                         bracket, unless it is the root object; if 0, square
                         brackets are forced for any numerical arrays.
        SingletCell [1|0]: if 1, always enclose a list with "[]"
                         even it has only one element; if 0, brackets
                         are ignored when a list has only 1 element.
        ForceRootName [0|1]: when set to 1 and rootname is empty, a dict,
                         a list or a tuple takes 'root' as the root object
                         name; if this is set to 0 and rootname is empty,
                         the root level will be merged down to the lower
                         level.
        Inf ['"$1_Inf_"'|string]: a customized regular expression pattern
                         to represent +/-Inf. The matched pattern is '([-+]*)Inf'
                         and $1 represents the sign. For those who want to use
                         1e999 to represent Inf, they can set Inf to '$11e999'
        NaN ['"_NaN_"'|string]: a customized regular expression pattern
                         to represent NaN
        JSONP [''|string]: to generate a JSONP output (JSON with padding),
                         for example, if JSONP='foo', the JSON data is
                         wrapped inside a function call as 'foo(...);'
        UnpackHex [1|0]: conver the 0x[hex code] output by loadjson
                         back to the string form
        SaveBinary [0|1]: accepted and ignored; the file is always
                         written in text mode.
        Compact [0|1]: 1- out compact JSON format (remove all newlines and tabs)

        opt can be replaced by keyword arguments param=value. The param
        name is equivalent to a key in opt and is matched in any letter
        case.

Outputs:

    json     - a string in the JSON format (see http://json.org)

Examples:

    jsonmesh = {'MeshNode': np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                                      [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]),
                'MeshTetra': np.array([[1, 2, 4, 8], [1, 3, 4, 8], [1, 2, 6, 8],
                                       [1, 5, 6, 8], [1, 5, 7, 8], [1, 3, 7, 8]]),
                'MeshTri': np.array([[1, 2, 4], [1, 2, 6], [1, 3, 4], [1, 3, 7],
                                     [1, 5, 6], [1, 5, 7], [2, 8, 4], [2, 8, 6],
                                     [3, 8, 4], [3, 8, 7], [5, 8, 6], [5, 8, 7]]),
                'MeshCreator': 'FangQ', 'MeshTitle': 'T6 Cube',
                'SpecialData': np.array([np.nan, np.inf, -np.inf])}
    savejson('jmesh', jsonmesh)
    savejson('', jsonmesh, ArrayIndent=0, FloatFormat='\t%.5g')

License: BSD License, see LICENSE_BSD.txt files for details.

This function is part of the JSONLab toolbox
(http://iso2mesh.sf.net/cgi-bin/index.cgi?jsonlab)

Created on 2011/09/09.

Translated from savejson.m

MATLAB implementation author(s):

    Qianqian Fang (q.fang <at> neu.edu)

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import re
import warnings

import numpy as np
import scipy.sparse as sp

# The MATLAB class name of each dtype, which the _ArrayType_ field holds
_CLASS_NAMES = {
    'float64': 'double',
    'complex128': 'double',
    'float32': 'single',
    'complex64': 'single',
    'bool': 'logical',
    'int8': 'int8',
    'int16': 'int16',
    'int32': 'int32',
    'int64': 'int64',
    'uint8': 'uint8',
    'uint16': 'uint16',
    'uint32': 'uint32',
    'uint64': 'uint64',
}

_DEFAULTS = {
    'FloatFormat': '%.10g',
    'ArrayIndent': 1,
    'ArrayToStruct': 0,
    'ParseLogical': 0,
    'SingletArray': 0,
    'SingletCell': 1,
    'UnpackHex': 1,
    'ForceRootName': 0,
    'Inf': '"$1_Inf_"',
    'NaN': '"_NaN_"',
    'Compact': 0,
    'JSONP': '',
    'FileName': '',
}

# One conversion of a format as sprintf reads it: flags, width, precision, length modifier and letter
_CONVERSION_RE = re.compile(r'%%|%([-+ 0#]*)(\d*)(\.\d*)?([hl]?)([a-zA-Z])')

# The conversions, by what sprintf does with a number under each
_SIGNED_LETTERS = 'di'
_UNSIGNED_LETTERS = 'uxXo'
_INTEGER_LETTERS = _SIGNED_LETTERS + _UNSIGNED_LETTERS
_FLOATING_LETTERS = 'eEfgG'

# The named backslash escapes of a sprintf format
_FORMAT_ESCAPES = {
    'a': '\a',
    'b': '\b',
    'f': '\f',
    'n': '\n',
    'r': '\r',
    't': '\t',
    'v': '\v',
    '\\': '\\',
}


def _opt(key: str, opt: dict):
    """The option's value: the key, then its lower-case form, then the default."""
    for candidate in (key, key.lower()):
        if candidate in opt:
            return opt[candidate]
    return _DEFAULTS[key]


def _matlab_class(arr) -> str:
    """The MATLAB class name of an array's dtype, for the _ArrayType_ field."""
    name = np.asarray(arr.data if sp.issparse(arr) else arr).dtype.name
    if name not in _CLASS_NAMES:
        raise ValueError('no MATLAB class name for dtype ' + name + '.')
    return _CLASS_NAMES[name]


def _as_matlab_array(item) -> np.ndarray:
    """The array at least 2-D: a scalar is 1x1, a bare sequence is a row, and None is 0x0."""
    if item is None:
        return np.zeros((0, 0))
    arr = np.asarray(item)
    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


def _matlab_size(arr) -> str:
    """The array's size as a JSON list, such as [2,3]."""
    return '[' + ','.join(str(n) for n in arr.shape) + ']'


def _escapejsonstring(text: str) -> str:
    """The string with JSON's backslash escapes applied."""
    text = text.replace('\\', '\\\\')
    for char, escaped in (
        ('"', '\\"'),
        ('/', '\\/'),
        ('\a', '\\a'),
        ('\b', '\\b'),
        ('\f', '\\f'),
        ('\n', '\\n'),
        ('\r', '\\r'),
        ('\t', '\\t'),
        ('\v', '\\v'),
    ):
        text = text.replace(char, escaped)

    # Then undo the escaping of the backslash in any unicode escape sequence
    return re.sub(r'\\\\(u[0-9a-fA-F]{4}[^0-9a-fA-F]*)', r'\\\1', text)


def _checkname(name: str, opt: dict) -> str:
    """A field name with its hex-escaped characters unpacked, when UnpackHex is on."""
    if re.search(r'0x([0-9a-fA-F]+)_', name) is None:
        return name
    if not _opt('UnpackHex', opt):
        return name
    return re.sub(r'(^x|_)0x([0-9a-fA-F]+)_', lambda m: chr(int(m.group(2), 16)), name)


def _unescape_format(floatformat: str) -> str:
    """The backslash escapes sprintf reads in its format."""

    def character(escape: re.Match) -> str:
        code = escape.group(1)
        if code in _FORMAT_ESCAPES:
            return _FORMAT_ESCAPES[code]

        # A numeric escape is one UTF-16 code unit, however many digits it has
        code_unit = None
        if code.startswith('x') and len(code) > 1:
            code_unit = int(code[1:], 16)
        elif code and code[0] in '01234567':
            code_unit = int(code, 8)
        if code_unit is None or code_unit > 65535:
            raise ValueError('FloatFormat holds an escape sprintf does not read: \\' + code)
        return chr(code_unit)

    return re.sub(r'\\(x[0-9a-fA-F]+|[0-7]+|.|$)', character, floatformat, flags=re.DOTALL)


def _split_format(floatformat: str) -> tuple[str, re.Match, str]:
    """The literal text before the format's one conversion, the conversion, and the literal text after it.

    One format is one element here, so a format that does not take exactly one
    element per conversion is refused: one with no conversion or with several,
    one sprintf does not read as a number, %s, and %c with a precision.
    """
    # DIV: a5c3038faf05ecca7cbff5
    unescaped = _unescape_format(floatformat)
    conversions = [match for match in _CONVERSION_RE.finditer(unescaped) if match.group(0) != '%%']
    if len(conversions) != 1:
        raise ValueError('FloatFormat must hold exactly one conversion: ' + repr(floatformat))
    conversion = conversions[0]

    precision, modifier, letter = conversion.group(3), conversion.group(4), conversion.group(5)
    if (
        letter not in _INTEGER_LETTERS + 'c' + _FLOATING_LETTERS
        or (modifier and letter not in _INTEGER_LETTERS)
        or (letter == 'c' and precision is not None)
    ):
        raise ValueError('FloatFormat holds a conversion this port does not read: ' + conversion.group(0))

    head, tail = unescaped[: conversion.start()], unescaped[conversion.end() :]
    if '%' in head.replace('%%', '') or '%' in tail.replace('%%', ''):
        raise ValueError('FloatFormat holds a stray percent sign: ' + repr(floatformat))
    return head.replace('%%', '%'), conversion, tail.replace('%%', '%')


def _pad(text: str, flags: str, width: int) -> str:
    """Pad to the width: on the right under '-', otherwise with spaces on the left."""
    return text.ljust(width) if '-' in flags else text.rjust(width)


def _c_integer(integer: int, flags: str, width: int, precision: int | None, letter: str) -> str:
    """C's printf of one integer, which Python's % follows only in part."""

    # The digits, at least as many as the precision; a precision of 0 prints a zero as nothing
    magnitude = abs(integer)
    digits = format(magnitude, {'x': 'x', 'X': 'X', 'o': 'o'}.get(letter, 'd'))
    if precision is not None:
        digits = '' if (precision == 0 and magnitude == 0) else digits.zfill(precision)

    # A sign is for the signed conversions, and the alternate form for the others
    prefix = ''
    if letter in _SIGNED_LETTERS:
        prefix = '-' if integer < 0 else '+' if '+' in flags else ' ' if ' ' in flags else ''
    elif '#' in flags and letter in 'xX' and magnitude:
        prefix = '0' + letter
    elif '#' in flags and letter == 'o' and not digits.startswith('0'):
        digits = '0' + digits

    # The zero flag gives way to '-' and to a precision
    if '0' in flags and '-' not in flags and precision is None:
        digits = digits.zfill(width - len(prefix))
    return _pad(prefix + digits, flags, width)


def _sprintf_number(conversion: re.Match, number: float) -> str:
    """sprintf's text for one double under one conversion."""
    flags, width_text, precision_text, _, letter = conversion.groups()
    width = int(width_text or 0)
    precision = None if precision_text is None else int(precision_text[1:] or 0)

    # Every conversion spells the non-finite doubles NaN and Inf, the spelling _matdata2json substitutes
    # KEEP: 4b0e91d7c5a2f83e6b1d40
    if not np.isfinite(number):
        if np.isnan(number):
            return _pad('NaN', flags, width)
        sign = '-' if number < 0 else '+' if '+' in flags else ' ' if ' ' in flags else ''
        return _pad(sign + 'Inf', flags, width)

    # An integer conversion takes an integer in its C type's range, and %c a UTF-16 code unit
    if number.is_integer():
        if letter in _SIGNED_LETTERS and -(2**63) <= number < 2**63:
            return _c_integer(int(number), flags, width, precision, letter)
        if letter in _UNSIGNED_LETTERS and 0 <= number < 2**64:
            return _c_integer(int(number), flags, width, precision, letter)
        if letter == 'c' and 0 <= number <= 65535:
            fill = '0' if '0' in flags else ' '
            return chr(int(number)).ljust(width, fill) if '-' in flags else chr(int(number)).rjust(width, fill)

    # A floating conversion is C's, and any other that does not fit the value is overridden with %e
    floating = letter if letter in _FLOATING_LETTERS else 'e'
    return ('%' + flags + width_text + (precision_text or '') + floating) % number


def _matdata2json(mat: np.ndarray, level: int, opt: dict) -> str:
    """The numeric text of a 2-D array, one bracketed row per line, each number under FloatFormat."""
    whitespace = _opt('whitespaces_', opt)
    tab, newline = whitespace['tab'], whitespace['newline']

    mat = np.atleast_2d(mat)
    if mat.shape[0] == 1:
        pre = post = ''
        level = level - 1
    else:
        pre = '[' + newline
        post = newline + tab * (level - 1) + ']'

    if mat.size == 0:
        return 'null'

    head, conversion, tail = _split_format(_opt('FloatFormat', opt))
    rowfmt = tab * level if (mat.shape[0] > 1 and _opt('ArrayIndent', opt) == 1) else ''
    rows = [
        rowfmt + '[' + ','.join(head + _sprintf_number(conversion, float(value)) + tail for value in row) for row in mat
    ]
    txt = ('],' + newline).join(rows) + ']'

    if _opt('ParseLogical', opt) == 1 and mat.dtype == bool:
        txt = txt.replace('1', 'true').replace('0', 'false')

    txt = pre + txt + post
    finite_probe = np.asarray(mat, dtype=float)
    if np.any(np.isinf(finite_probe)):
        txt = re.sub(r'([-+]*)Inf', lambda m: _opt('Inf', opt).replace('$1', m.group(1)), txt)
    if np.any(np.isnan(finite_probe)):
        txt = txt.replace('NaN', _opt('NaN', opt))
    return txt


def _sparse_block(arr, iscomplex: bool):
    """The _ArrayData_ triplets for a sparse array, with 1-based indices, in column-major order.

    The triplets come out ordered by column and then by row; scipy's COO
    ordering is not specified, hence the explicit lexsort. Duplicates are
    summed and stored zeros dropped first, on a copy.
    """
    coo = arr.tocsc(copy=True)
    coo.sum_duplicates()
    coo.eliminate_zeros()
    coo = coo.tocoo()
    order = np.lexsort((coo.row, coo.col))
    ix = (coo.row[order] + 1).reshape(-1, 1)
    iy = (coo.col[order] + 1).reshape(-1, 1)
    values = coo.data[order]
    data = np.column_stack([values.real, values.imag]) if iscomplex else values.reshape(-1, 1)

    if arr.shape[0] == 1:
        return np.column_stack([iy, data])
    if arr.shape[1] == 1:
        return np.column_stack([ix, data])
    return np.column_stack([ix, iy, data])


def _mat2json(name: str, item, level: int, opt: dict) -> str:
    """An array, written as a JSON array or as a forced object with _ArrayType_ and _ArraySize_."""
    whitespace = _opt('whitespaces_', opt)
    tab, newline, sep = whitespace['tab'], whitespace['newline'], whitespace['sep']
    padding1, padding0 = tab * level, tab * (level + 1)

    issparse = sp.issparse(item)
    arr = item if issparse else _as_matlab_array(item)
    iscomplex = np.iscomplexobj(arr.data if issparse else arr)

    # The object form is forced for N-D, sparse, complex and empty-but-sized arrays, or by ArrayToStruct
    forced = (
        len(arr.shape) > 2 or issparse or iscomplex or (arr.size == 0 and any(arr.shape)) or _opt('ArrayToStruct', opt)
    )

    if not forced:
        numtxt = _matdata2json(arr, level + 1, opt)
        if arr.size == 1 and _opt('SingletArray', opt) == 0 and level > 0:
            numtxt = re.sub(r'^\[', '', numtxt).replace(']', '')
        if not name:
            return padding1 + numtxt
        return padding1 + '"' + _checkname(name, opt) + '": ' + numtxt

    header = (
        '"_ArrayType_": "'
        + _matlab_class(arr)
        + '",'
        + newline
        + padding0
        + '"_ArraySize_": '
        + _matlab_size(arr)
        + ','
        + newline
    )
    opener = '{' if not name else '"' + _checkname(name, opt) + '": {'
    txt = padding1 + opener + newline + padding0 + header

    if issparse:
        if iscomplex:
            txt += padding0 + '"_ArrayIsComplex_": ' + '1' + sep
        txt += padding0 + '"_ArrayIsSparse_": ' + '1' + sep
        block = _sparse_block(arr, iscomplex)
    elif iscomplex:
        flat = np.asarray(arr).reshape(-1, order='F')
        txt += padding0 + '"_ArrayIsComplex_": ' + '1' + sep
        block = np.column_stack([flat.real, flat.imag])
    else:
        block = np.asarray(arr).reshape(-1, order='F').reshape(1, -1)

    txt += padding0 + '"_ArrayData_": ' + _matdata2json(block, level + 2, opt) + newline
    return txt + padding1 + '}'


def _str2json(name: str, item: str, level: int, opt: dict) -> str:
    """A string, written as a JSON string."""
    padding1 = _opt('whitespaces_', opt)['tab'] * level
    val = _escapejsonstring(item)
    if not name:
        return padding1 + '"' + val + '"'
    return padding1 + '"' + _checkname(name, opt) + '": "' + val + '"'


def _struct2json(name: str, item: dict, level: int, opt: dict) -> str:
    """A dict, written as a JSON object."""
    whitespace = _opt('whitespaces_', opt)
    tab, newline = whitespace['tab'], whitespace['newline']
    padding0 = tab * level
    forcearray = 1 if (_opt('SingletArray', opt) == 1 and level > 0) else 0

    padding1 = tab * (level + forcearray)
    parts = []
    if forcearray:
        parts.append(padding0 + ('"' + _checkname(name, opt) + '": [' if name else '[') + newline)
    if name and not forcearray:
        parts.append(padding1 + '"' + _checkname(name, opt) + '": {' + newline)
    else:
        parts.append(padding1 + '{' + newline)

    keys = list(item)
    for index, key in enumerate(keys):
        parts.append(_obj2json(key, item[key], level + 1 + forcearray, opt))
        if index < len(keys) - 1:
            parts.append(',')
        parts.append(newline)
    parts.append(padding1 + '}')

    if forcearray:
        parts.append(newline + padding0 + ']')
    return ''.join(parts)


def _cell2json(name: str, item, level: int, opt: dict) -> str:
    """A list or tuple, written as a JSON array."""
    whitespace = _opt('whitespaces_', opt)
    tab, newline = whitespace['tab'], whitespace['newline']
    padding0 = tab * level
    bracketlevel = 0 if _opt('SingletCell', opt) else 1
    bracketed = len(item) > bracketlevel

    if len(item) == 0 and not bracketed:
        return padding0 + ('"' + _checkname(name, opt) + '": []' if name else '[]')

    parts, inner_name = [], name
    if bracketed:
        parts.append(padding0 + ('"' + _checkname(name, opt) + '": [' if name else '[') + newline)
        inner_name = ''

    for index, element in enumerate(item):
        parts.append(_obj2json(inner_name, element, level + bracketed, opt))
        if index < len(item) - 1:
            parts.append(',' + newline)

    if bracketed:
        parts.append(newline + padding0 + ']')
    return ''.join(parts)


def _obj2json(name: str, item, level: int, opt: dict) -> str:
    """Dispatch on the type: a list or tuple, a dict, a string, or an array."""
    if isinstance(item, (list, tuple)):
        return _cell2json(name, item, level, opt)
    if isinstance(item, dict):
        return _struct2json(name, item, level, opt)
    if isinstance(item, str):
        return _str2json(name, item, level, opt)
    return _mat2json(name, item, level, opt)


def savejson(rootname: str, obj: object, filename: str = '', **options: object) -> str:
    """Convert a Python object into a jsonlab-dialect JSON string.

    Parameters
    ----------
    rootname : str
        Name of the root object. When empty, the root level is merged down.
    obj : object
        dict (struct), list (cell), str, numpy array, scipy sparse matrix,
        or None (the empty matrix []).
    filename : str
        If non-empty, the JSON string is also written to this file.
    **options
        jsonlab options, matched in any letter case, e.g. FloatFormat,
        ArrayToStruct, Compact, ForceRootName, JSONP, FileName (a fallback
        for filename) and the deprecated NoRowBracket.

    Returns
    -------
    json_str : str
        The JSON string representation.
    """

    # Keep every option under its lower-case name
    opt = {key.lower(): value for key, value in options.items()}

    # The deprecated option sets SingletArray, unless that was given too
    if 'norowbracket' in opt:
        warnings.warn(
            "Option 'NoRowBracket' is depreciated, please use 'SingletArray' and set its value to not(NoRowBracket)",
            stacklevel=2,
        )
        opt.setdefault('singletarray', not opt['norowbracket'])

    # A root object with no name is emitted without the enclosing braces
    rootisarray = (not rootname) and _opt('ForceRootName', opt) == 0
    rootlevel = 0 if rootisarray else 1

    # A struct or a cell forced to have a root name has no variable name to take, so it takes 'root'
    if (not rootname) and _opt('ForceRootName', opt) and isinstance(obj, (dict, list, tuple)):
        rootname = 'root'

    if _opt('Compact', opt) == 1:
        whitespace = {'tab': '', 'newline': '', 'sep': ','}
    else:
        whitespace = {'tab': '\t', 'newline': '\n', 'sep': ',\n'}
    opt.setdefault('whitespaces_', whitespace)
    newline = opt['whitespaces_']['newline']

    json_str = _obj2json(rootname, obj, rootlevel, opt)
    if rootisarray:
        json_str = json_str + newline
    else:
        json_str = '{' + newline + json_str + newline + '}\n'

    # JSON with padding
    jsonp = _opt('JSONP', opt)
    if jsonp:
        json_str = jsonp + '(' + json_str + ');' + newline

    # The file name comes as an argument or as an option
    target = filename or _opt('FileName', opt)
    if target:
        with open(target, 'w') as f:
            f.write(json_str)

    return json_str
