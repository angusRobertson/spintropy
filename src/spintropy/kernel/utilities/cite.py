"""
Prints the literature references behind a script: those of
the functions of the package that the script uses, and of the
functions that those use in turn. The script is read, not run, so
cite() can be called at any point of a file, or on another file,
whether or not the simulation in it has been or will be run.

Syntax:

    cite()
    cite(style)
    cite(style, source, level)

Parameters:

    style   - optional, the form of the output:

                'bib'  - BibTeX entries, the default

                'doi'  - one line per reference: its DOI, a
                         colon, and what it is cited for

                'acs'  - one line per reference, in the style
                         of the American Chemical Society

                'sn'   - one line per reference, in the numbered
                         style of the Nature Portfolio journals
                         of Springer Nature

    source  - optional, what to collect the references of: the
              path of a Python file, or a function or a class.
              None, the default, is the file that called cite()

    level   - optional, a positive integer: how far down the tree
              of calls to look. Level 1 is the functions that the
              file itself names; level 2, the default, adds the
              functions that those functions name; and so on.
              None follows the tree to its end, so that every
              building block behind the script is printed

Outputs:

    The function prints to the console and returns nothing.

Note: there is no cite.m in Spinach.

Note: two references are always printed first, because every
      function of the package implies them: the paper on Spinach,
      of which this package is a translation, and the reference
      for the package itself.

Note: the references come from the add_citation decorators on the
      functions of the package, and their details from the
      references.bib file that ships with it. citation_helper()
      does the collecting and describes how a file is read; the
      result is kept in Citations().

Note: a reference with no DOI is printed in the 'doi' style as its
      key, followed by '(no DOI)'.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import inspect
import os
import sys
import warnings

from spintropy import Citations, citation_helper, format_reference, read_bib


def cite(style: str = 'bib', source: object = None, level: int | None = 2) -> None:
    """Print the references behind the calling script, another file, a function or a class."""

    # Check consistency
    _grumble(style, source, level)

    # With no source given, the file that called this function is the one to read
    if source is None:
        source = sys._getframe(1).f_globals.get('__file__')
        if source is None:
            source = getattr(sys.modules.get('__main__'), '__file__', None)
        if source is None:
            raise ValueError("cite() cannot tell which file called it; pass the path of the script as source='...'.")
        if not os.path.isfile(source):
            raise ValueError(f"cite() cannot find the file that called it, {source}; pass its path as source='...'.")

    # Collect the references, then read them back with their descriptors
    name = citation_helper(source, level)
    record = Citations()
    described = record.descriptors(name, level)

    # Every key has to be an entry of the references file
    entries = read_bib()
    for key in described:
        if key not in entries:
            users = sorted({used_by for cited_key, _, used_by, _ in record.records(name) if cited_key == key})
            raise ValueError(f'the key {key}, cited by {", ".join(users)}, is not an entry of references.bib.')

    # One block per reference
    blocks = []
    for key, descriptors in described.items():
        entry = entries[key]
        if style == 'bib':
            blocks.append(entry['text'])
        elif style == 'doi':
            blocks.append(f'{entry["fields"].get("doi") or key + " (no DOI)"}: {"; ".join(descriptors)}')
        else:
            blocks.append(format_reference(entry, style))

    # BibTeX entries are separated by an empty line, the one-line styles are not
    text = ('\n\n' if style == 'bib' else '\n').join(blocks)
    try:
        print(text)
    except UnicodeEncodeError:
        # A console or a file that is not UTF-8 cannot take every name and dash: say so, and write what it can
        encoding = getattr(sys.stdout, 'encoding', None) or 'ascii'
        warnings.warn(
            f'the output is {encoding}, which cannot write some characters of the references: they are printed as '
            'backslash escapes. Set PYTHONIOENCODING=utf-8 to have them written properly.'
        )
        print(text.encode(encoding, errors='backslashreplace').decode(encoding))


def _grumble(style: str, source: object, level: int | None) -> None:
    """Consistency enforcement for cite."""

    if (not isinstance(style, str)) or (style not in ('bib', 'doi', 'acs', 'sn')):
        raise ValueError("style must be 'bib', 'doi', 'acs' or 'sn'.")

    if isinstance(source, (str, os.PathLike)):
        if not os.path.isfile(source):
            raise ValueError(f'source must name an existing file, and {os.fspath(source)} does not.')
    elif (source is not None) and not (inspect.isfunction(source) or inspect.isclass(source)):
        raise ValueError('source must be the path of a Python file, a function, a class or None.')

    if (level is not None) and (isinstance(level, bool) or (not isinstance(level, int)) or (level < 1)):
        raise ValueError('level must be a positive integer or None.')


# If I have seen further it is by standing on the shoulders of Giants.
#
# Isaac Newton, in a letter to Robert Hooke
