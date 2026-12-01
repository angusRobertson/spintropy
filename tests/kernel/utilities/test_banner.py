"""Contract tests for src/spintropy/kernel/utilities/banner.py.

`banner.m` is six blocks of literal 44-column text and nothing else, so the
only way it can be wrong is by drifting from the `.m`, in a string that
`create()` prints into every run log and so into every captured parity
transcript.

One divergence is deliberate: `banner()` flattens the three `<a href = "...">`
anchors of the version banner to their link text. MATLAB does not do that
outside the desktop -- a real `matlab -nodisplay -batch` transcript carries
the raw markup.
"""

from __future__ import annotations

import io

import pytest

from spintropy import banner

# Every banner line in the .m is exactly as wide as the rule that bounds it
BANNER_WIDTH = 44

# report() writes '[' + a 50-column caller field + ' ]  ' before the text
_PREFIX_SEPARATOR = ' ]  '

# The identifiers banner.m dispatches on, in the order its switch lists them
IDENTIFIERS = [
    'version_banner',
    'spin_system_banner',
    'basis_banner',
    'sequence_banner',
    'optimcon',
    'optimisation',
]


def _emitted(identifier):
    """The lines banner() prints for one identifier, prefix stripped."""
    sink = io.StringIO()
    banner({'sys': {'output': sink}}, identifier)
    return [line.split(_PREFIX_SEPARATOR, 1)[1] for line in sink.getvalue().splitlines()]


@pytest.mark.parametrize('identifier', IDENTIFIERS)
def test_every_line_is_the_banner_width(identifier):
    """The rule is 44 '=', and every line between two rules matches it."""

    # A column off is a visible diff in every run log, so width is the invariant
    lines = _emitted(identifier)
    assert lines[0] == ' ' and lines[-1] == ' '
    for line in lines[1:-1]:
        assert len(line) == BANNER_WIDTH


def test_an_unknown_identifier_is_refused():
    """The otherwise arm, with the .m's own message."""

    # Nothing is printed and the message is byte-identical to the .m
    with pytest.raises(ValueError, match=r'^unknown banner\.$'):
        banner({'sys': {'output': io.StringIO()}}, 'no_such_banner')


def test_a_non_string_identifier_is_refused():
    """grumble's only clause."""

    # ischar(identifier) has no counterpart for an int
    with pytest.raises(ValueError, match=r'^identifier must be a character string\.$'):
        banner({'sys': {'output': io.StringIO()}}, 7)


def test_a_hushed_system_prints_nothing():
    """report() returns early on 'hush', so the whole banner disappears."""

    # Not a banner behaviour, but the one that suppresses it in the corpus
    sink = io.StringIO()
    banner({'sys': {'output': 'hush'}}, 'version_banner')
    assert sink.getvalue() == ''


def test_the_author_list_line_is_padded_as_the_m_pads_it():
    """The .m has 16 spaces before its anchor and 15 after, and the flattened text keeps them."""
    assert '=                author list               =' in _emitted('version_banner')
