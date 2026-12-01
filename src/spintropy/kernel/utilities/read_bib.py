"""
Reads a BibTeX file into a dictionary of its entries. With
no argument it reads references.bib, the list of the literature that
the package cites, which ships with the package.

Syntax:

    entries = read_bib()
    entries = read_bib(path)

Parameters:

    path     - optional, the path of a BibTeX file, a character
               string or a path object; None, the default, reads
               the references.bib file of the package

Outputs:

    entries  - dictionary from each entry's key to a dictionary
               with three items:

                 'type'   - the entry type in lower case, such
                            as 'article' or 'book'

                 'fields' - dictionary from each field's name,
                            in lower case, to its value as
                            written, without the braces or the
                            quotes around it

                 'text'   - the entry exactly as the file
                            spells it, from its @ sign to its
                            closing brace

Note: there is no read_bib.m in Spinach.

Note: the reader understands entries of the form @type{key, name =
      {value}, ...}, with a value in braces, in double quotes, or
      bare (a number). Text outside the entries is ignored, as
      BibTeX ignores it. @comment and @preamble blocks are skipped.
      @string abbreviations and values joined with # are not
      supported and raise an error.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import os
import re


def read_bib(path: str | os.PathLike[str] | None = None) -> dict[str, dict]:
    """The entries of a BibTeX file, by key; references.bib of the package by default."""

    # Check consistency
    _grumble(path)

    # __file__ is .../spintropy/kernel/utilities/read_bib.py, and the file sits at the package root
    if path is None:
        package_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = os.path.join(package_root, 'references.bib')

    # The file is UTF-8 whatever the locale says
    with open(path, encoding='utf-8') as handle:
        text = handle.read()

    entries: dict[str, dict] = {}
    position = 0
    while True:
        # An entry starts at an @ sign followed by its type and an opening brace
        match = re.compile(r'@\s*([A-Za-z]+)\s*\{').search(text, position)
        if match is None:
            break
        entry_type = match.group(1).lower()
        start, body_start = match.start(), match.end()

        # Its body runs to the brace that closes that opening brace
        body_end = _closing_brace(text, body_start - 1)
        if body_end < 0:
            line = text.count('\n', 0, start) + 1
            raise ValueError(f'{path}: the entry that starts on line {line} is never closed.')
        position = body_end + 1

        # Comments and preambles are skipped, and abbreviations refused
        if entry_type in ('comment', 'preamble'):
            continue
        if entry_type == 'string':
            line = text.count('\n', 0, start) + 1
            raise ValueError(f'{path}: line {line}: @string abbreviations are not supported.')

        # The key is everything up to the first comma
        body = text[body_start:body_end]
        key, comma, rest = body.partition(',')
        key = key.strip()
        if (not key) or (not comma) or (re.search(r'[\s={}"]', key) is not None):
            line = text.count('\n', 0, start) + 1
            raise ValueError(f'{path}: the entry that starts on line {line} has no key.')
        if key in entries:
            raise ValueError(f'{path}: the key {key} is defined twice.')

        entries[key] = {'type': entry_type, 'fields': _fields(rest, path, key), 'text': text[start : body_end + 1]}

    return entries


def _closing_brace(text: str, opening: int) -> int:
    """The index of the brace that closes the one at the given index, or -1."""

    depth = 0
    index = opening
    while index < len(text):
        # A backslash escapes the character after it, a brace included
        if text[index] == '\\':
            index += 2
            continue
        if text[index] == '{':
            depth += 1
        elif text[index] == '}':
            depth -= 1
            if depth == 0:
                return index
        index += 1

    return -1


def _fields(body: str, path: str | os.PathLike[str], key: str) -> dict[str, str]:
    """The name = value pairs of one entry's body."""

    fields: dict[str, str] = {}
    position = 0
    while True:
        # A field starts at its name and an equals sign
        match = re.compile(r'\s*,?\s*([A-Za-z][A-Za-z0-9_-]*)\s*=\s*').match(body, position)
        if match is None:
            break
        name = match.group(1).lower()
        position = match.end()
        if position >= len(body):
            raise ValueError(f'{path}: the field {name} of {key} has no value.')

        if body[position] == '{':
            # A value in braces runs to the matching brace
            end = _closing_brace(body, position)
            if end < 0:
                raise ValueError(f'{path}: the field {name} of {key} is never closed.')
            value, position = body[position + 1 : end], end + 1
        elif body[position] == '"':
            # A value in quotes runs to the next quote that is outside braces
            depth, end = 0, position + 1
            while end < len(body) and not (body[end] == '"' and depth == 0):
                # A backslash escapes the character after it, a brace included
                if body[end] == '\\':
                    end += 2
                    continue
                depth += {'{': 1, '}': -1}.get(body[end], 0)
                end += 1
            if end >= len(body):
                raise ValueError(f'{path}: the field {name} of {key} is never closed.')
            value, position = body[position + 1 : end], end + 1
        else:
            # A bare value, a number, runs to the next comma
            end = body.find(',', position)
            end = len(body) if end < 0 else end
            value, position = body[position:end].strip(), end
            if '#' in value:
                raise ValueError(f'{path}: the field {name} of {key} joins values with #, which is not supported.')

        # A value joined from pieces is BibTeX's string concatenation
        if re.compile(r'\s*#').match(body, position):
            raise ValueError(f'{path}: the field {name} of {key} joins values with #, which is not supported.')

        # A field is given once, and its value is stored with its white space collapsed
        if name in fields:
            raise ValueError(f'{path}: the field {name} of {key} is given twice.')
        fields[name] = ' '.join(value.split())

    # Anything left over but white space and a last comma is not BibTeX this reader knows
    if body[position:].strip(' \t\r\n,'):
        raise ValueError(f'{path}: the entry {key} could not be read past {body[position:].strip()[:40]!r}.')

    return fields


def _grumble(path: str | os.PathLike[str] | None) -> None:
    """Consistency enforcement for read_bib."""

    if (path is not None) and (not isinstance(path, (str, os.PathLike))):
        raise ValueError('path must be a character string, a path object or None.')

    if (path is not None) and (not os.path.isfile(path)):
        raise ValueError(f'path must name an existing file, and {os.fspath(path)} does not.')
