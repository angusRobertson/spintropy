"""
Writes one entry of a BibTeX file as a line of
plain text in the reference style of a publisher.

Syntax:

    line = format_reference(entry, style)

Parameters:

    entry  - one entry as read_bib() returns it: a dictionary with
             the items 'type' (the entry type in lower case) and
             'fields' (dictionary from field name to value)

    style  - 'acs' for the style of the American Chemical Society,
             as the examples of the ACS Style Quick Guide show it:

                 Hogben, H. J.; Krzystyniak, M.; Charnock, G. T. P.;
                 Hore, P. J.; Kuprov, I. Spinach - A software library
                 for simulation of spin dynamics in large spin
                 systems. J. Magn. Reson. 2011, 208 (2), 179-194.
                 DOI: 10.1016/j.jmr.2010.11.008

             'sn' for the numbered style of the Nature Portfolio
             journals of Springer Nature:

                 Hogben, H. J., Krzystyniak, M., Charnock, G. T. P.,
                 Hore, P. J. & Kuprov, I. Spinach - A software
                 library for simulation of spin dynamics in large
                 spin systems. J. Magn. Reson. 208, 179-194 (2011).

Outputs:

    line   - character string, the reference on one line

Note: there is no format_reference.m in Spinach.

Note: the line carries no markup: what the publishers set in italic
      or bold is told apart by its position alone. A page range is
      written with an en dash. A title is printed as the entry
      spells it, without BibTeX's protecting braces.

Note: the journal is printed in its abbreviated form when the entry
      has a shortjournal field, and in full otherwise.

Note: in the 'acs' style every author is listed. In the 'sn' style
      an entry with more than five authors is cut to the first one
      and 'et al.', the issue number is not printed, and neither is
      the DOI of an article that has pages: those are the rules of
      that style. An article with no pages has its DOI, as an
      address, in their place.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import re


def format_reference(entry: dict, style: str) -> str:
    """One BibTeX entry as a line of plain text in the 'acs' or the 'sn' reference style."""

    # Check consistency
    _grumble(entry, style)

    # Identifiers are printed as written; every other field is cleaned of BibTeX syntax
    raw = entry['fields']
    fields = {name: (value if name in ('doi', 'url', 'eprint') else _plain(value)) for name, value in raw.items()}

    # A range of pages is written with an en dash, and so is a range of issues or of volumes
    en_dash = chr(0x2013)
    if 'pages' in fields:
        fields['pages'] = re.sub(rf'\s*[-{en_dash}]+\s*', en_dash, fields['pages'])
    for name in ('number', 'volume'):
        if name in fields:
            fields[name] = re.sub(rf'(?<=\d)\s*[-{en_dash}]+\s*(?=\d)', en_dash, fields[name])

    # The names of the authors and of the editors
    authors = _people(raw.get('author', ''))
    editors = _people(raw.get('editor', ''))

    if style == 'acs':
        return _acs(entry['type'], fields, authors, editors)

    return _nature(entry['type'], fields, authors, editors)


def _plain(text: str) -> str:
    """A field's text without BibTeX's braces, escapes and dash ligatures."""

    # Escaped characters are set aside so that the brace removal cannot touch them
    escaped = {'\\{': '\x00', '\\}': '\x01', '\\&': '&', '\\%': '%', '\\#': '#', '\\_': '_', '\\$': '$'}
    for sequence, character in escaped.items():
        text = text.replace(sequence, character)
    text = text.replace('\\textbackslash ', '\x02').replace('{', '').replace('}', '')
    text = text.replace('\x00', '{').replace('\x01', '}').replace('\x02', '\\')

    # TeX writes an em dash as three hyphens and an en dash as two
    text = text.replace('---', chr(0x2014)).replace('--', chr(0x2013))

    return ' '.join(text.split())


def _people(field: str) -> list[dict[str, str]]:
    """The names of an author or editor field, each as its family, given and suffix parts, or as a literal."""

    # Names are separated by the word 'and' outside braces
    names, depth, start = [], 0, 0
    for match in re.finditer(r'[{}]|\s+and\s+', field):
        if match.group() == '{':
            depth += 1
        elif match.group() == '}':
            depth -= 1
        elif depth == 0:
            names.append(field[start : match.start()])
            start = match.end()
    names.append(field[start:])

    # Split each name into its parts
    people = []
    for name in (name.strip() for name in names):
        if not name:
            continue
        # A name wrapped whole in braces is an organisation: its first brace closes at its last character
        wrapped, depth = False, 0
        for index, character in enumerate(name if name.startswith('{') else ''):
            depth += {'{': 1, '}': -1}.get(character, 0)
            if depth == 0:
                wrapped = index == len(name) - 1
                break

        if wrapped:
            # An organisation is printed as written
            people.append({'literal': _plain(name)})
        elif name == 'others':
            people.append({'literal': 'et al.'})
        elif ',' in name:
            # Family, Given    or    Family, Suffix, Given
            parts = [part.strip() for part in name.split(',')]
            suffix = parts[1] if len(parts) > 2 else ''
            people.append({'family': _plain(parts[0]), 'given': _plain(parts[-1]), 'suffix': _plain(suffix)})
        else:
            # Given Family, where a lower-case particle such as 'van' starts the family name
            words = name.split()
            first = len(words) - 1
            while first > 1 and words[first - 1][:1].islower():
                first -= 1
            people.append(
                {
                    'family': _plain(' '.join(words[first:])),
                    'given': _plain(' '.join(words[:first])),
                    'suffix': '',
                }
            )

    return people


def _initials(given: str) -> str:
    """The initials of a given name, each with a full stop, a hyphenated name keeping its hyphen."""

    # The registries also write a hyphenated name with the typographic hyphens, U+2010 and U+2011
    for hyphen in (chr(0x2010), chr(0x2011)):
        given = given.replace(hyphen, '-')

    # Take the initials of each word of the given name
    initials: list[str] = []
    for part in given.split():
        # 'G.T.P.' holds three initials, and 'Jean-Marie' gives 'J.-M.'
        pieces = [piece for piece in re.split(r'\.', part) if piece]
        for piece in pieces:
            halves = [half for half in piece.split('-') if half]
            if not halves:
                continue
            joined = '-'.join(half[0].upper() + '.' for half in halves)
            if piece.startswith('-') and initials:
                initials[-1] = initials[-1] + '-' + joined
            else:
                initials.append(joined)

    return ' '.join(initials)


def _name(person: dict[str, str]) -> str:
    """One name as both styles print it: the family name, a comma, the initials, and a suffix."""

    if 'literal' in person:
        return person['literal']

    name = person['family']
    initials = _initials(person['given'])
    if initials:
        name = f'{name}, {initials}'
    if person['suffix']:
        name = f'{name}, {person["suffix"]}'

    return name


def _sentence(text: str) -> str:
    """The text with a full stop, unless it already ends a sentence."""

    return text if text.endswith(('.', '?', '!')) else text + '.'


def _where_to_find(fields: dict[str, str], prefix: str) -> str:
    """The DOI in the style's form, else the address of a preprint, else the URL; empty when there is none."""

    if fields.get('doi'):
        return prefix + fields['doi']
    if fields.get('eprint') and fields.get('archiveprefix', '').lower() == 'arxiv':
        return 'https://arxiv.org/abs/' + fields['eprint']

    return fields.get('url', '')


def _form(kind: str, fields: dict[str, str]) -> str:
    """Which of the styles' forms an entry takes: article, preprint, thesis, dataset, other, chapter or book."""

    # A preprint is whatever has an eprint number and no journal, whichever type it was entered as
    if fields.get('eprint') and not fields.get('journal'):
        return 'preprint'
    if kind == 'article':
        return 'article'
    if kind in ('phdthesis', 'mastersthesis', 'thesis'):
        return 'thesis'
    if kind == 'dataset':
        return 'dataset'
    if kind in ('misc', 'software', 'online', 'unpublished', 'manual'):
        return 'other'
    if kind in ('incollection', 'inbook', 'inproceedings'):
        return 'chapter'

    return 'book'


def _acs(kind: str, fields: dict[str, str], authors: list[dict[str, str]], editors: list[dict[str, str]]) -> str:
    """The entry in the style of the American Chemical Society."""

    # Authors are joined by semicolons, and every one is listed
    by = '; '.join(_name(person) for person in authors)

    # Editors are joined by commas and followed by Ed. or Eds.
    edited = ', '.join(_name(person) for person in editors)
    if edited:
        edited += ', Eds.' if len(editors) > 1 else ', Ed.'

    # The fields that every form reads
    title = fields.get('title', '')
    year = fields.get('year', '')
    doi = _where_to_find(fields, 'DOI: ')
    form = _form(kind, fields)

    # A preprint or a dataset is dated by its day of posting when the entry gives one
    posted = year
    if fields.get('month'):
        posted = f'{fields["month"]} {fields["day"]}, {year}' if fields.get('day') else f'{fields["month"]} {year}'

    if form == 'article':
        # Journal Year, Volume (Issue), Pages.
        journal = fields.get('shortjournal') or fields.get('journal', '')
        tail = [' '.join(part for part in (journal, year) if part)]
        if fields.get('volume'):
            tail.append(fields['volume'] + (f' ({fields["number"]})' if fields.get('number') else ''))
        elif fields.get('number'):
            tail.append(f'No. {fields["number"]}')
        if fields.get('pages'):
            tail.append(fields['pages'])
        body = [_sentence(by) if by else '', _sentence(title) if title else '', _sentence(', '.join(tail))]
    elif form == 'thesis':
        # Author. Title. Level, School, Year.
        level = fields.get('type') or ('M.S. Thesis' if kind == 'mastersthesis' else 'Ph.D. Thesis')
        tail = [part for part in (level, fields.get('school', ''), year) if part]
        body = [_sentence(by) if by else '', _sentence(title) if title else '', _sentence(', '.join(tail))]
    elif form in ('preprint', 'dataset'):
        # Authors. Title, Ver. N. Server or repository, Month Day, Year.
        named = title + (' (Dataset)' if form == 'dataset' else '')
        named += f', Ver. {fields["version"]}' if fields.get('version') else ''
        house = fields.get('archiveprefix') or fields.get('publisher') or fields.get('howpublished', '')
        issued = ', '.join(part for part in (house, posted) if part)
        body = [_sentence(by) if by else '', _sentence(named), _sentence(issued) if issued else '']
    elif form == 'other':
        # Authors. Title, Ver. N; Publisher, Year.
        named = title + (f', Ver. {fields["version"]}' if fields.get('version') else '')
        house = fields.get('publisher') or fields.get('howpublished', '')
        issued = ', '.join(part for part in (house, year) if part)
        body = [_sentence(by) if by else '', _sentence('; '.join(part for part in (named, issued) if part))]
        if fields.get('urldate') and doi:
            doi = f'{doi} (accessed {fields["urldate"]})'
    else:
        # A book, or a chapter of one: the parts after the title are joined by semicolons
        is_chapter = form == 'chapter'
        book = fields.get('booktitle', '') if is_chapter else title
        chunks = [book + (f', {fields["edition"]} ed.' if fields.get('edition') else '')]
        if edited:
            chunks.append(edited)
        if fields.get('series'):
            chunks.append(fields['series'] + (f', Vol. {fields["volume"]}' if fields.get('volume') else ''))
        house = fields.get('publisher') or fields.get('institution') or fields.get('organization', '')
        chunks.append(', '.join(part for part in (house, year) if part))
        if is_chapter and fields.get('pages'):
            chunks.append(f'pp {fields["pages"]}')
        body = [_sentence(by) if by else '']
        if is_chapter:
            body.append(_sentence(title) if title else '')
        body.append(_sentence('; '.join(chunk for chunk in chunks if chunk)))

    # A reference that ends in a DOI or an address has no full stop after it
    return ' '.join(part for part in [*body, doi] if part)


def _nature(kind: str, fields: dict[str, str], authors: list[dict[str, str]], editors: list[dict[str, str]]) -> str:
    """The entry in the numbered style of the Nature Portfolio journals."""

    def listed(people: list[dict[str, str]]) -> str:
        """Names joined by commas with an ampersand before the last; above five, the first and 'et al.'."""

        # A list that the entry itself ends with 'and others' ends in 'et al.', with nothing joining it
        others = bool(people) and people[-1].get('literal') == 'et al.'
        names = [_name(person) for person in (people[:-1] if others else people)]
        if len(names) > 5:
            return f'{names[0]} et al.'
        if others:
            return f'{", ".join(names)} et al.'
        if len(names) > 1:
            return f'{", ".join(names[:-1])} & {names[-1]}'
        return names[0] if names else ''

    # The authors, the editors, the title and the year
    by = listed(authors)
    edited = listed(editors)
    title = fields.get('title', '')
    year = f'({fields["year"]})' if fields.get('year') else ''

    # The publisher, its city and the year share one pair of parentheses
    house = fields.get('publisher') or fields.get('institution') or fields.get('organization', '')
    imprint = ', '.join(part for part in (house, fields.get('address', ''), fields.get('year', '')) if part)
    imprint = f'({imprint})' if imprint else ''

    form = _form(kind, fields)

    if form == 'article':
        # Journal Volume, Pages (Year). The issue is not printed. An article with no pages has its DOI in their place
        journal = fields.get('shortjournal') or fields.get('journal', '')
        found_at = fields.get('pages') or _where_to_find(fields, 'https://doi.org/')
        place = ', '.join(part for part in (fields.get('volume', ''), found_at) if part)
        body = [_sentence(by) if by else '', _sentence(title) if title else '']
        body.append(_sentence(' '.join(part for part in (journal, place, year) if part)))
    elif form == 'chapter':
        # Authors. Chapter title in Book Title (eds Editors) Pages (Publisher, City, Year).
        hands = f'({"eds" if len(editors) > 1 else "ed."} {edited})' if edited else ''
        chapter = ' '.join(part for part in (title, 'in', fields.get('booktitle', '')) if part)
        body = [_sentence(by) if by else '']
        body.append(_sentence(' '.join(part for part in (chapter, hands, fields.get('pages', ''), imprint) if part)))
    elif form == 'thesis':
        # Author. Title. Ph.D. thesis, School, City (Year).
        level = fields.get('type') or ('M.S. thesis' if kind == 'mastersthesis' else 'Ph.D. thesis')
        school = ', '.join(part for part in (level, fields.get('school', ''), fields.get('address', '')) if part)
        body = [_sentence(by) if by else '', _sentence(title) if title else '']
        body.append(_sentence(' '.join(part for part in (school, year) if part)))
    elif form == 'preprint':
        # Authors. Title. Preprint at <address> (Year).
        address = _where_to_find(dict(fields, doi=''), '') or _where_to_find(fields, 'https://doi.org/')
        body = [_sentence(by) if by else '', _sentence(title) if title else '']
        body.append(_sentence(' '.join(part for part in ('Preprint at', address, year) if part)))
    elif form in ('other', 'dataset'):
        # Authors. Title Version. Repository or publisher <address> (Year).
        named = ' '.join(part for part in (title, fields.get('version', '')) if part)
        source = fields.get('publisher') or fields.get('howpublished', '')
        address = _where_to_find(fields, 'https://doi.org/')
        body = [_sentence(by) if by else '', _sentence(named) if named else '']
        issued = ' '.join(part for part in (source, address, year) if part)
        body.append(_sentence(issued) if issued else '')
    else:
        # A book. Authors. Title Nth edn (Publisher, City, Year).   or   Editors (eds) Title (...).
        named = title + (f' {fields["edition"]} edn' if fields.get('edition') else '')
        if by:
            body = [_sentence(by), _sentence(' '.join(part for part in (named, imprint) if part))]
        else:
            hands = f'{edited} ({"eds" if len(editors) > 1 else "ed."})' if edited else ''
            body = [_sentence(' '.join(part for part in (hands, named, imprint) if part))]

    return ' '.join(part for part in body if part)


def _grumble(entry: dict, style: str) -> None:
    """Consistency enforcement for format_reference."""

    if (not isinstance(entry, dict)) or ('type' not in entry) or ('fields' not in entry):
        raise ValueError("entry must be a dictionary with the items 'type' and 'fields', as read_bib() returns it.")

    if (not isinstance(entry['type'], str)) or (not isinstance(entry['fields'], dict)):
        raise ValueError("entry['type'] must be a character string and entry['fields'] a dictionary.")

    if not all(isinstance(name, str) and isinstance(value, str) for name, value in entry['fields'].items()):
        raise ValueError("entry['fields'] must map character strings to character strings.")

    if (not isinstance(style, str)) or (style not in ('acs', 'sn')):
        raise ValueError("style must be 'acs' or 'sn'.")
