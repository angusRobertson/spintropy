"""
Parse a JSON (JavaScript Object Notation) file or string into Python
objects. Syntax:

    data = loadjson(fname, **opt)
      or
    data = loadjson(fname, param1=value1, param2=value2, ...)

Parameters:

    fname - input file name, if fname contains "{}" or "[]", fname
            will be interpreted as a JSON string

    opt   - a dict to store parsing options, unpacked with **; opt can
            be replaced by keyword arguments param=value - the param
            name is equivalent to a key in opt, matched in any letter
            case. opt can have the following keys (first in [.|.] is
            the default)

            SimplifyCell [0|1]: if set to 1, loadjson collapses each
                          list of the JSON data whose elements are
                          numbers, or equal-length rows of numbers,
                          into an array
            FastArrayParser [1|0 or integer]: if set to 1, use a
                          speed-optimized array parser when loading an
                          array object. The fast array parser may
                          collapse block arrays into a single large
                          array similar to rules defined in cell2mat; 0
                          to use a legacy parser; if set to a larger-
                          than-1 value, this option will specify the
                          minimum dimension to enable the fast array
                          parser. For example, if the input is a 3D
                          array, setting FastArrayParser to 1 will
                          return a 3D array; setting to 2 will return a
                          list of 2D arrays; setting to 3 will return a
                          nested list of 1D vectors; setting to 4 will
                          return a 3D nested list.
            ShowProgress [0|1]: accepted and ignored; no progress bar
                          is displayed

Outputs:

    data  - the parsed data, where {...} blocks are converted into
            dicts (JData-annotated ones into arrays), and [...] are
            converted to arrays or to lists (see FastArrayParser and
            SimplifyCell above)

Examples:

    dat = loadjson('{"obj":{"string":"value","array":[1,2,3]}}')
    dat = loadjson(os.path.join('examples', 'example1.json'))
    dat = loadjson(os.path.join('examples', 'example1.json'), SimplifyCell=1)

License: BSD License, see LICENSE_BSD.txt files for details.

This function is part of the JSONLab toolbox
(http://iso2mesh.sf.net/cgi-bin/index.cgi?jsonlab)

Created on 2011/09/09, including previous works from

    Nedialko Krouchev: http://www.mathworks.com/matlabcentral/fileexchange/25713
       created on 2009/11/02
    Francois Glineur: http://www.mathworks.com/matlabcentral/fileexchange/23393
       created on 2009/03/22
    Joel Feenstra:
    http://www.mathworks.com/matlabcentral/fileexchange/20565
       created on 2008/07/03

Translated from loadjson.m

MATLAB implementation author(s):

    Qianqian Fang (q.fang <at> neu.edu)

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import json
import os
import re

import numpy as np

from spintropy.interfaces.jsonlab_1_5.struct2jdata import struct2jdata

# The test that fname is JSON text and not a file name: a '[...]' at the start or a '{...}' at the end
_JSON_TEXT_RE = re.compile(r'^\s*(?:\[.*\])|(?:\{.*\})\s*$', re.ASCII | re.DOTALL)


def _simplify_cell(item: object) -> object:
    """The SimplifyCell option: collapse a list whose elements are alike into an array.

    This only collapses a list of numbers, or a list of equal-length lists of
    numbers, and leaves anything else alone.
    """
    if not isinstance(item, list) or not item:
        return item

    def is_number(value) -> bool:
        return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)

    if all(is_number(element) for element in item):
        return np.array(item, dtype=float)

    # The children have already been walked, so an inner row arrives as an
    # array; a list that is still a list is left uncollapsed
    rows = [element for element in item if isinstance(element, np.ndarray)]
    if (
        len(rows) == len(item)
        and all(row.ndim == 1 and row.size and np.issubdtype(row.dtype, np.number) for row in rows)
        and len({row.size for row in rows}) == 1
    ):
        return np.vstack(rows)
    return item


class _JsonArray(list):
    """A parsed JSON array that keeps the text it was parsed from.

    The fast array parser reads an array's source text, whitespace and all,
    not its parsed elements. ``text[first : last + 1]`` is that text. It runs
    from the first character after the '[' and its whitespace to the matching
    ']'.
    """

    def __init__(self, elements: list, text: str, first: int, last: int):
        super().__init__(elements)
        self.text = text
        self.first = first
        self.last = last


def _skip_space(text: str, pos: int) -> int:
    """The index of the first character at or after ``pos`` that is not JSON whitespace."""
    while text.startswith((' ', '\t', '\n', '\r'), pos):
        pos = pos + 1
    return pos


def _parse_string(text: str, pos: int, decoder: json.JSONDecoder) -> tuple[str, int]:
    """The JSON string whose '"' is at ``text[pos]``, and the index just past it.

    Every escape but the unicode one is decoded, and that one is copied into
    the string as its six characters. ``json``'s scanner decodes that one too,
    so the string is scanned again with each such backslash itself escaped.
    """
    value, end = decoder.raw_decode(text, pos)
    literal = text[pos:end]
    if '\\u' not in literal:
        return value, end
    kept = re.sub(r'\\(.)', lambda escape: '\\\\u' if escape.group(1) == 'u' else escape.group(0), literal)
    return decoder.raw_decode(kept, 0)[0], end


def _parse_value(text: str, pos: int, decoder: json.JSONDecoder) -> tuple[object, int]:
    """The JSON value that starts at ``text[pos]``, and the index just past it.

    Arrays and objects are parsed here, so that every array keeps its source
    text, and strings, so that a unicode escape stays as it was written. A
    number or literal is read by ``json``'s own scanner.
    """
    if text.startswith('[', pos):
        return _parse_array(text, pos, decoder)
    if text.startswith('{', pos):
        return _parse_object(text, pos, decoder)
    if text.startswith('"', pos):
        return _parse_string(text, pos, decoder)
    return decoder.raw_decode(text, pos)


def _parse_array(text: str, pos: int, decoder: json.JSONDecoder) -> tuple[_JsonArray, int]:
    """The JSON array whose '[' is at ``text[pos]``, and the index just past its ']'."""
    elements: list = []
    pos = _skip_space(text, pos + 1)
    first = pos
    while not text.startswith(']', pos):
        if elements:
            if not text.startswith(',', pos):
                raise json.JSONDecodeError("Expecting ',' delimiter", text, pos)
            pos = _skip_space(text, pos + 1)
        value, pos = _parse_value(text, pos, decoder)
        elements.append(value)
        pos = _skip_space(text, pos)
    return _JsonArray(elements, text, first, pos), pos + 1


def _parse_object(text: str, pos: int, decoder: json.JSONDecoder) -> tuple[dict, int]:
    """The JSON object whose '{' is at ``text[pos]``, and the index just past its '}'.

    A repeated key keeps its first place and its last value, as in ``json.loads``.
    """
    members: dict = {}
    pos = _skip_space(text, pos + 1)
    while not text.startswith('}', pos):
        if members:
            if not text.startswith(',', pos):
                raise json.JSONDecodeError("Expecting ',' delimiter", text, pos)
            pos = _skip_space(text, pos + 1)
        if not text.startswith('"', pos):
            raise json.JSONDecodeError('Expecting property name enclosed in double quotes', text, pos)
        key, pos = _parse_string(text, pos, decoder)
        pos = _skip_space(text, pos)
        if not text.startswith(':', pos):
            raise json.JSONDecodeError("Expecting ':' delimiter", text, pos)
        members[key], pos = _parse_value(text, _skip_space(text, pos + 1), decoder)
        pos = _skip_space(text, pos)
    return members, pos + 1


def _json_int(text: str) -> int | float:
    """A JSON integer as json.loads reads it, except -0, which keeps the sign sscanf gives it."""
    return -0.0 if text == '-0' else int(text)


def _parse_json(text: str) -> object:
    """``json.loads``, except that every array is a ``_JsonArray`` that keeps its source text."""
    decoder = json.JSONDecoder(parse_int=_json_int)
    value, pos = _parse_value(text, _skip_space(text, 0), decoder)
    pos = _skip_space(text, pos)
    if pos != len(text):
        raise json.JSONDecodeError('Extra data', text, pos)
    return value


# savejson writes the non-finite doubles as quoted sentinels, because JSON has
# no literal for them; loadjson turns them back into numbers
_SENTINELS = {'_NaN_': np.nan, '_Inf_': np.inf, '-_Inf_': -np.inf, '+_Inf_': np.inf}


# One field of sscanf(...,'%f'): a signed decimal with an optional exponent,
# or NaN or Inf in any letter case.
_SSCANF_FLOAT_RE = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?|[-+]?(?:nan|inf)', re.IGNORECASE)


def _sscanf_row(text: str) -> tuple[list[float], int]:
    """MATLAB's ``[obj,count,errmsg,nextidx]=sscanf(text,'%f,')``.

    The format repeats: a number, then a literal comma. ``%f`` skips the tabs
    in front of a number, and what it skips counts as read even when no number
    follows. The literal comma skips nothing. Reading stops at the first field
    that is not a number or the first separator that is not a comma.
    ``nextidx`` is the 1-based index of the first character left unread. The
    caller has removed spaces, line feeds and carriage returns before it reads,
    so a tab is the only whitespace JSON can leave in front of a number.
    """
    values: list[float] = []
    pos = 0
    while True:
        while text.startswith('\t', pos):
            pos = pos + 1
        match = _SSCANF_FLOAT_RE.match(text, pos)
        if match is None:
            break
        values.append(float(match.group(0)))
        pos = match.end()
        if not text.startswith(',', pos):
            break
        pos = pos + 1
    return values, pos + 1


def _first_brackets(text: str) -> tuple[int | None, int]:
    """The first '[' and ']' after the opening one, outside strings."""
    first_open = None
    pos = 1
    while text[pos] != ']':
        if text[pos] == '"':
            pos = pos + 1
            while text[pos] != '"':
                pos = pos + (2 if text[pos] == '\\' else 1)
        elif text[pos] == '[' and first_open is None:
            first_open = pos
        pos = pos + 1
    return first_open, pos


def _scannable(text: str) -> str:
    """Array text prepared for scanning: the sentinels become numbers, and line feeds and carriage returns go."""
    text = re.sub(r'"_NaN_"', 'NaN', text)
    text = re.sub(r'"([-+]*)_Inf_"', r'\1Inf', text)
    return text.replace('\n', '').replace('\r', '')


def _fast_array(node: _JsonArray) -> tuple[np.ndarray | None, bool]:
    """The FastArrayParser branch, on the array's source text.

    Returns the float array, or None where the branch falls through, and
    whether the '],'-to-'];' rewrite runs before the text is evaluated.
    """

    # The array's text: a '[', then everything from the first value to the closing ']'
    source = '[' + node.text[node.first : node.last + 1]
    first_open, first_close = _first_brackets(source)
    arraystr = _scannable(source)

    # An array with no array inside it is read as one row
    if first_open is None:
        astr = arraystr[1:-1].replace(' ', '')
        values, nextidx = _sscanf_row(astr)
        if nextidx >= len(astr) - 1:
            return (np.array(values, dtype=float) if values else np.zeros((0, 0))), False
        return None, True

    # Otherwise the row length is the count of leading numbers in the first inner array
    astr = _scannable(source[first_open + 1 : first_close]).replace(' ', '')
    if '[' in astr:
        return None, True
    dim2 = len(_sscanf_row(astr)[0])

    # Every number in the array, all brackets and trailing whitespace dropped, is cut into rows of that length
    astr = arraystr.replace('[', '').replace(']', '').rstrip(' \f\n\r\t\v').replace(' ', '')
    values, nextidx = _sscanf_row(astr)
    if nextidx < len(astr) - 1:
        return None, True
    if dim2 > 0 and len(values) % dim2 == 0:
        return np.array(values, dtype=float).reshape(-1, dim2), False

    # A reshape that throws is caught before the rewrite is reached
    return None, False


# A sentinel as the evaluated text holds it: Inf behind any run of signs
_SIGNED_INF_RE = re.compile(r'([-+]*)_Inf_')


def _eval_number(node: object) -> float | None:
    """A leaf of the evaluated text as a float, or None when it is not a number."""
    if isinstance(node, bool):
        return None
    if isinstance(node, (int, float)):
        return float(str(node))
    if not isinstance(node, str):
        return None
    if node == '_NaN_':
        return np.nan
    match = _SIGNED_INF_RE.fullmatch(node)
    if match is None:
        return None
    return -np.inf if match.group(1).count('-') % 2 else np.inf


def _eval_rows(node: list, rewrite: bool) -> list[list]:
    """The rows of the evaluated literal: the rewrite ends a row after every inner array but the last."""
    rows: list[list] = [[]]
    for index, element in enumerate(node):
        rows[-1].append(element)
        if rewrite and isinstance(element, list) and index < len(node) - 1:
            rows.append([])
    return rows


def _concatenate(node: list, rewrite: bool) -> np.ndarray | None:
    """An inner array as a matrix literal: each row stacked horizontally, then the rows vertically, skipping empties.

    None where the blocks do not fit together, or where a leaf is not a number.
    """
    blocks = []
    for row in _eval_rows(node, rewrite):
        parts = []
        for element in row:
            number = _eval_number(element)
            if number is not None:
                part = np.array([[number]])
            elif isinstance(element, list):
                block = _concatenate(element, rewrite)
                if block is None:
                    return None
                part = block
            else:
                return None
            if part.shape != (0, 0):
                parts.append(part)

        # Every block in a row must have as many rows as the others
        if parts:
            if len({part.shape[0] for part in parts}) != 1:
                return None
            blocks.append(np.hstack(parts))

    # Every row must have as many columns as the others
    if not blocks:
        return np.zeros((0, 0))
    if len({block.shape[1] for block in blocks}) != 1:
        return None
    return np.vstack(blocks)


def _eval_cell(node: list, rewrite: bool) -> list | None:
    """The array text evaluated as a nested list, for an array whose every leaf is a number.

    None where the evaluation fails, or where a leaf is not a number. One row
    or one column gives a flat list, and a wider one a list of rows.
    """
    rows = []
    for row in _eval_rows(node, rewrite):
        cells: list = []
        for element in row:
            if isinstance(element, list):
                block = _concatenate(element, rewrite)
                if block is None:
                    return None
                nested = any(isinstance(child, list) for child in element)
                cells.append(block if nested or block.shape == (0, 0) else block.reshape(-1))
                continue
            number = _eval_number(element)
            if number is None:
                return None
            cells.append(element if isinstance(element, (int, float)) else number)
        rows.append(cells)

    # Every row must hold as many entries as the others
    if len({len(cells) for cells in rows}) != 1:
        return None
    if len(rows) == 1:
        return rows[0]
    if len(rows[0]) == 1:
        return [cells[0] for cells in rows]
    return rows


def _walk(node: object, simplify: bool, fast: int | float | np.integer | np.floating, depth: int) -> object:
    """Depth-first decode: numeric arrays become floats, JData dicts become arrays, then lists simplify."""
    if isinstance(node, dict):
        return struct2jdata({key: _walk(value, simplify, fast, depth) for key, value in node.items()})
    if isinstance(node, _JsonArray):
        if node and fast >= 1 and depth >= fast:
            array, rewrite = _fast_array(node)
            if array is not None:
                return array
            cell = _eval_cell(node, rewrite)
            if cell is not None:
                return _simplify_cell(cell) if simplify else cell
        walked = [_walk(element, simplify, fast, depth + 1) for element in node]
        return _simplify_cell(walked) if simplify else walked
    if isinstance(node, str):
        return _SENTINELS.get(node, node)
    if node is None:
        # A JSON null is an empty 0x0 array
        return np.zeros((0, 0))
    return node


def loadjson(fname: str, **kwargs: object) -> object:
    """Parse a JSON file or string.

    Parameters
    ----------
    fname : str
        Input file name, or a JSON string if it starts, after
        whitespace, with a '[...]' or ends, before whitespace,
        with a '{...}'.
    **kwargs
        jsonlab options, matched in any letter case.
        ``FastArrayParser`` (default 1) returns an all-numeric
        array as a float array once the array nesting depth
        reaches its value, and otherwise evaluates an all-numeric
        array as a matrix literal; 0 turns both off.
        ``SimplifyCell`` (default 0) collapses uniform lists into
        arrays.

    Returns
    -------
    data : object
        Parsed JSON data: numeric arrays as float arrays, other
        arrays as lists, and JData-annotated structures decoded
        back into numpy arrays by struct2jdata.
    """

    options = {key.lower(): value for key, value in kwargs.items()}
    simplify = bool(options.get('simplifycell', 0))
    fast = options.get('fastarrayparser', 1)
    if not isinstance(fast, (int, float, np.integer, np.floating)):
        raise ValueError('FastArrayParser must be a real number.')

    # If fname looks like a JSON string, parse it directly
    if _JSON_TEXT_RE.search(fname):
        text = fname
    elif os.path.exists(fname):
        with open(fname, 'r') as f:
            text = f.read()
    else:
        raise FileNotFoundError('input file does not exist')

    return _walk(_parse_json(text), simplify, fast, 1)
