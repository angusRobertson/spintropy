"""
Decorator that attaches a literature reference to a
function or a class: the key of the reference, and a few words on
what the reference is cited for. cite() collects the references of
the functions that a script uses.

Syntax:

    @add_citation('Hogben2011', 'The original Spinach citation')
    @add_citation('Goodwin2015', 'Auxiliary matrix algebra')
    def my_function(spin_system, parameters):
        ...

Parameters:

    key         - character string, the key of an entry in the
                  references.bib file that ships with the package

    descriptor  - character string, a few words on what the
                  reference is cited for, on one line

Outputs:

    decorator   - a function that takes the object being decorated
                  and returns that same object, with the tuple
                  (key, descriptor) put at the front of the list
                  in its citation attribute

Note: there is no add_citation.m in Spinach.

Note: the citation attribute is a list of (key, descriptor) tuples
      that reads from top to bottom as the decorators are written.
      Python applies decorators from the bottom up, which is why
      each one puts its tuple at the front.

Note: the object itself is returned, not a wrapper around it, so a
      decorated function is called, pickled and type-checked exactly
      as it was before. A class does not inherit the list of its
      base class: only the object's own attribute is read.

Note: the key is not looked up in references.bib here, because that
      would read a file every time a decorated module is imported.
      cite() raises an error on a key the file does not define.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TypeVar

# Stands for whatever is decorated, which keeps its own type
_cited = TypeVar('_cited')


def add_citation(key: str, descriptor: str) -> Callable[[_cited], _cited]:
    """A decorator that puts (key, descriptor) at the front of the decorated object's citation list."""

    # Check consistency
    _grumble(key, descriptor)

    # DIV: f3a69d70e2afcb4e96e759

    def attach(cited: _cited) -> _cited:
        """Attach the reference to one function or class and hand it back."""

        # Read the object's own list, never one inherited from a base class
        try:
            existing = vars(cited).get('citation', [])
        except TypeError as err:
            raise TypeError(f'add_citation cannot decorate {cited!r}, which has no attributes of its own.') from err

        # An attribute of that name that is not a list of references is somebody else's
        if not isinstance(existing, list):
            raise TypeError(f'add_citation cannot decorate {cited!r}, whose citation attribute is not a list.')

        # Decorators run from the bottom up, so the upper one belongs at the front
        try:
            setattr(cited, 'citation', [(key, descriptor), *existing])
        except (AttributeError, TypeError) as err:
            raise TypeError(f'add_citation cannot decorate {cited!r}, which accepts no new attribute.') from err

        return cited

    return attach


def _grumble(key: str, descriptor: str) -> None:
    """Consistency enforcement for add_citation."""

    if not isinstance(key, str):
        raise ValueError('key must be a character string.')

    if re.fullmatch(r'[A-Za-z][A-Za-z0-9_:.+-]*', key) is None:
        raise ValueError('key must start with a letter and hold only letters, digits and the characters _ : . + -')

    if not isinstance(descriptor, str):
        raise ValueError('descriptor must be a character string.')

    if (not descriptor.strip()) or ('\n' in descriptor) or ('\r' in descriptor):
        raise ValueError('descriptor must be a non-empty character string on one line.')
