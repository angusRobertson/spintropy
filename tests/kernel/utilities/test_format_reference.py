"""Tests for src/spintropy/kernel/utilities/format_reference.py.

Every expected line here is written out from the publishers' own formats, not from the function: the
examples of the ACS Style Quick Guide for 'acs', and the reference rules of the Nature Portfolio journals
for 'sn'. In those formats a part in square brackets is printed only when its field is present:

    acs  article   <authors>. <title>. <journal> <year>, <volume> [(<issue>)], <pages>. [DOI: <doi>]
         book      <authors>. <title>[, <edition> ed.]; [<series>[, Vol. <volume>];] <publisher>, <year>.
         chapter   <authors>. <title>. <booktitle>; <editors>, Ed.|Eds.; <publisher>, <year>; pp <pages>.
         thesis    <author>. <title>. <level>, <school>, <year>. [DOI: <doi> or <url>]
         preprint  <authors>. <title>. <server>, <month> <day>, <year>. DOI: <doi>, or the address
         program   <authors>. <title>[, Ver. <version>][; <publisher>, <year>]. [DOI or address] [(accessed <date>)]
         dataset   <authors>. <title> (Dataset). <repository>, <year>. DOI: <doi>
    sn   article   <authors>. <title>. <journal> <volume>, <pages> (<year>).
         book      <authors>. <title>[ <edition> edn] (<publisher>, [<address>, ]<year>).
         chapter   <authors>. <title> in <booktitle> (ed.|eds <editors>) <pages> (<publisher>, <year>).
         thesis    <author>. <title>. Ph.D. thesis, <school>[, <address>] (<year>).
         preprint  <authors>. <title>. Preprint at <address> (<year>).
         program   <authors>. <title>[ <version>]. <publisher> [<address>] (<year>).
         dataset   <authors>. <title>. <repository> <the DOI as an address> (<year>).

There is no format_reference.m in Spinach to mirror.

Coverage: FULL for the entry types and the rules named above.
"""

from __future__ import annotations

import copy

import pytest

from spintropy import format_reference, read_bib

#: The two styles the function knows.
_STYLES = ('acs', 'sn')

#: What no line may hold: BibTeX's syntax, a doubled space, or brackets around nothing.
_NEVER_PRINTED = ('{', '}', '--', '  ', '()', '[]', '\n', '\t')

#: The fields of a journal article that has everything.
_ARTICLE = {
    'author': 'Smith, John A. and Jones, Mary',
    'title': 'A study of spin relaxation',
    'journal': 'Journal of Chemical Physics',
    'shortjournal': 'J. Chem. Phys.',
    'year': '2021',
    'volume': '154',
    'number': '23',
    'pages': '100--110',
    'doi': '10.1000/example',
}

#: The fields of a book by two authors, in its second edition.
_BOOK = {
    'author': 'Ernst, Richard R. and Bodenhausen, Geoffrey',
    'title': 'Principles of Magnetic Resonance',
    'edition': '2nd',
    'publisher': 'Clarendon Press',
    'address': 'Oxford',
    'year': '1990',
}

#: The fields of a chapter in a book that two people edited.
_CHAPTER = {
    'author': 'Smith, John A. and Jones, Mary',
    'title': 'Relaxation in liquids',
    'booktitle': 'Advances in Magnetic Resonance',
    'editor': 'Waugh, John S. and Levitt, Malcolm H.',
    'publisher': 'Academic Press',
    'address': 'London',
    'year': '1988',
    'pages': '10--20',
}

#: The fields of a doctoral thesis.
_THESIS = {
    'author': 'Cann, Bradley L.',
    'title': 'Magnetic Resonance Studies of Point Defects in Diamond',
    'school': 'University of Warwick',
    'year': '2009',
}

#: The fields of a preprint on arXiv that has no DOI.
_PREPRINT = {
    'author': 'Rasulov, Uluk and Kuprov, Ilya',
    'title': 'Instrumental distortions in quantum optimal control',
    'year': '2025',
    'eprint': '2502.02198',
    'archiveprefix': 'arXiv',
}

#: The fields of a program.
_SOFTWARE = {
    'author': 'Kuprov, Ilya',
    'title': 'Spinach',
    'version': '2.8',
    'publisher': 'University of Southampton',
    'year': '2023',
    'url': 'https://example.org/spinach',
}

#: The fields of a dataset in a repository.
_DATASET = {
    'author': 'Doe, Jane and Roe, Richard',
    'title': 'Spectra of a model spin system',
    'publisher': 'Zenodo',
    'year': '2020',
    'doi': '10.5281/zenodo.1234567',
}


def _entry(kind: str, fields: dict[str, str], without: tuple[str, ...] = (), **changed: str) -> dict:
    """An entry as read_bib() returns it: the given fields, less those named, with the changed ones."""

    chosen = {name: value for name, value in fields.items() if name not in without}
    chosen.update(changed)
    return {'type': kind, 'fields': chosen}


def _one_author_article(name: str) -> dict:
    """The article with one author, written as BibTeX writes the name."""

    return _entry('article', _ARTICLE, author=name)


def test_the_paper_on_spinach_in_the_acs_style():
    line = format_reference(read_bib()['Hogben2011'], 'acs')
    assert line == (
        'Hogben, H. J.; Krzystyniak, M.; Charnock, G. T. P.; Hore, P. J.; Kuprov, I. '
        'Spinach \N{EN DASH} A software library for simulation of spin dynamics in large spin systems. '
        'J. Magn. Reson. 2011, 208 (2), 179\N{EN DASH}194. DOI: 10.1016/j.jmr.2010.11.008'
    )


def test_the_paper_on_spinach_in_the_sn_style():
    line = format_reference(read_bib()['Hogben2011'], 'sn')
    assert line == (
        'Hogben, H. J., Krzystyniak, M., Charnock, G. T. P., Hore, P. J. & Kuprov, I. '
        'Spinach \N{EN DASH} A software library for simulation of spin dynamics in large spin systems. '
        'J. Magn. Reson. 208, 179\N{EN DASH}194 (2011).'
    )


def test_the_journal_is_printed_in_full_when_the_entry_has_no_abbreviation():
    shipped = read_bib()['Hogben2011']
    entry = _entry('article', shipped['fields'], without=('shortjournal',))
    assert format_reference(entry, 'acs') == (
        'Hogben, H. J.; Krzystyniak, M.; Charnock, G. T. P.; Hore, P. J.; Kuprov, I. '
        'Spinach \N{EN DASH} A software library for simulation of spin dynamics in large spin systems. '
        'Journal of Magnetic Resonance 2011, 208 (2), 179\N{EN DASH}194. DOI: 10.1016/j.jmr.2010.11.008'
    )
    assert format_reference(entry, 'sn') == (
        'Hogben, H. J., Krzystyniak, M., Charnock, G. T. P., Hore, P. J. & Kuprov, I. '
        'Spinach \N{EN DASH} A software library for simulation of spin dynamics in large spin systems. '
        'Journal of Magnetic Resonance 208, 179\N{EN DASH}194 (2011).'
    )


def test_an_article_with_everything():
    entry = _entry('article', _ARTICLE)
    assert format_reference(entry, 'acs') == (
        'Smith, J. A.; Jones, M. A study of spin relaxation. '
        'J. Chem. Phys. 2021, 154 (23), 100\N{EN DASH}110. DOI: 10.1000/example'
    )
    assert format_reference(entry, 'sn') == (
        'Smith, J. A. & Jones, M. A study of spin relaxation. J. Chem. Phys. 154, 100\N{EN DASH}110 (2021).'
    )


def test_an_article_with_no_issue():
    entry = _entry('article', _ARTICLE, without=('number',))
    assert format_reference(entry, 'acs') == (
        'Smith, J. A.; Jones, M. A study of spin relaxation. '
        'J. Chem. Phys. 2021, 154, 100\N{EN DASH}110. DOI: 10.1000/example'
    )
    assert format_reference(entry, 'sn') == (
        'Smith, J. A. & Jones, M. A study of spin relaxation. J. Chem. Phys. 154, 100\N{EN DASH}110 (2021).'
    )


def test_the_sn_style_never_prints_the_issue():
    with_issue = _entry('article', _ARTICLE)
    without_issue = _entry('article', _ARTICLE, without=('number',))
    assert format_reference(with_issue, 'sn') == format_reference(without_issue, 'sn')
    assert format_reference(with_issue, 'acs') != format_reference(without_issue, 'acs')


def test_an_article_with_an_article_number_in_place_of_pages():
    entry = _entry('article', _ARTICLE, pages='230903')
    assert format_reference(entry, 'acs') == (
        'Smith, J. A.; Jones, M. A study of spin relaxation. '
        'J. Chem. Phys. 2021, 154 (23), 230903. DOI: 10.1000/example'
    )
    assert format_reference(entry, 'sn') == (
        'Smith, J. A. & Jones, M. A study of spin relaxation. J. Chem. Phys. 154, 230903 (2021).'
    )


def test_an_article_with_no_volume():
    entry = _entry(
        'article',
        _ARTICLE,
        without=('volume', 'doi', 'shortjournal'),
        journal='Chem. Lett.',
        year='1995',
        number='4',
        pages='247--248',
    )
    assert format_reference(entry, 'acs') == (
        'Smith, J. A.; Jones, M. A study of spin relaxation. Chem. Lett. 1995, No. 4, 247\N{EN DASH}248.'
    )
    assert format_reference(entry, 'sn') == (
        'Smith, J. A. & Jones, M. A study of spin relaxation. Chem. Lett. 247\N{EN DASH}248 (1995).'
    )


def test_an_article_with_no_volume_issue_or_pages():
    """The acs style keeps journal and year; the sn style gives the DOI as an address, as for a web-only journal."""

    entry = _entry('article', _ARTICLE, without=('volume', 'number', 'pages'))
    assert format_reference(entry, 'acs') == (
        'Smith, J. A.; Jones, M. A study of spin relaxation. J. Chem. Phys. 2021. DOI: 10.1000/example'
    )
    assert format_reference(entry, 'sn') == (
        'Smith, J. A. & Jones, M. A study of spin relaxation. J. Chem. Phys. https://doi.org/10.1000/example (2021).'
    )


def test_an_article_with_a_volume_but_no_pages_gives_its_doi_in_the_sn_style():
    """With neither pages nor an article number the volume alone finds nothing, so the address is printed."""

    entry = _entry('article', _ARTICLE, without=('pages',))
    line = format_reference(entry, 'sn')
    assert 'https://doi.org/10.1000/example' in line
    assert line.endswith(' (2021).')


def test_the_sn_style_prints_no_doi_for_an_article_with_a_volume_and_pages():
    assert '10.1000/example' not in format_reference(_entry('article', _ARTICLE), 'sn')


@pytest.mark.parametrize(
    'pages',
    ['100-110', '100--110', '100\N{EN DASH}110', '100 -- 110', '100 - 110'],
    ids=['hyphen', 'two hyphens', 'en dash', 'spaced', 'spaced hyphen'],
)
def test_a_page_range_takes_an_en_dash_whatever_the_entry_holds(pages):
    entry = _entry('article', _ARTICLE, pages=pages)
    assert ', 100\N{EN DASH}110. DOI: ' in format_reference(entry, 'acs')
    assert ' 154, 100\N{EN DASH}110 (2021).' in format_reference(entry, 'sn')


@pytest.mark.parametrize(
    'pages, printed',
    [('eaaw8962', 'eaaw8962'), ('044101', '044101'), ('L12', 'L12'), ('R1--R10', 'R1\N{EN DASH}R10')],
    ids=['a lettered article number', 'leading zero', 'a letter page', 'a lettered range'],
)
def test_pages_that_are_not_plain_numbers_are_printed_unchanged(pages, printed):
    entry = _entry('article', _ARTICLE, pages=pages)
    assert f' 2021, 154 (23), {printed}. DOI: ' in format_reference(entry, 'acs')
    assert f' 154, {printed} (2021).' in format_reference(entry, 'sn')


def test_six_authors_are_all_listed_in_the_acs_style_and_cut_to_the_first_in_the_sn_style():
    six = 'Adams, Ann B. and Baker, Carl and Clark, Dana E. and Davis, Erin and Evans, Finn G. and Foster, Gail'
    entry = _entry('article', _ARTICLE, author=six)
    assert format_reference(entry, 'acs') == (
        'Adams, A. B.; Baker, C.; Clark, D. E.; Davis, E.; Evans, F. G.; Foster, G. A study of spin relaxation. '
        'J. Chem. Phys. 2021, 154 (23), 100\N{EN DASH}110. DOI: 10.1000/example'
    )
    assert format_reference(entry, 'sn') == (
        'Adams, A. B. et al. A study of spin relaxation. J. Chem. Phys. 154, 100\N{EN DASH}110 (2021).'
    )


@pytest.mark.parametrize(
    'authors, acs, sn',
    [
        ('Adams, Ann B.', 'Adams, A. B.', 'Adams, A. B.'),
        ('Adams, Ann B. and Baker, Carl', 'Adams, A. B.; Baker, C.', 'Adams, A. B. & Baker, C.'),
        (
            'Adams, Ann B. and Baker, Carl and Clark, Dana E.',
            'Adams, A. B.; Baker, C.; Clark, D. E.',
            'Adams, A. B., Baker, C. & Clark, D. E.',
        ),
        (
            'Adams, Ann B. and Baker, Carl and Clark, Dana E. and Davis, Erin and Evans, Finn G.',
            'Adams, A. B.; Baker, C.; Clark, D. E.; Davis, E.; Evans, F. G.',
            'Adams, A. B., Baker, C., Clark, D. E., Davis, E. & Evans, F. G.',
        ),
        (
            'Adams, Ann B. and Baker, Carl and Clark, Dana E. and Davis, Erin and Evans, Finn G. and Foster, Gail and '
            'Green, Hal',
            'Adams, A. B.; Baker, C.; Clark, D. E.; Davis, E.; Evans, F. G.; Foster, G.; Green, H.',
            'Adams, A. B. et al.',
        ),
        ('Anderson, Philip and Sandra, Bo', 'Anderson, P.; Sandra, B.', 'Anderson, P. & Sandra, B.'),
    ],
    ids=['one', 'two', 'three', 'five', 'seven', 'the word and inside names'],
)
def test_the_authors_are_joined_as_each_style_joins_them(authors, acs, sn):
    entry = _entry('article', _ARTICLE, author=authors)
    assert format_reference(entry, 'acs').startswith(acs + ' A study of spin relaxation. ')
    assert format_reference(entry, 'sn').startswith(sn + ' A study of spin relaxation. ')


@pytest.mark.parametrize(
    'written, printed',
    [
        ('Kuprov, Ilya', 'Kuprov, I.'),
        ('Ilya Kuprov', 'Kuprov, I.'),
        ('Smith, John Andrew', 'Smith, J. A.'),
        ('John Andrew Smith', 'Smith, J. A.'),
        ('Oh, Jin An Sam', 'Oh, J. A. S.'),
        ('Charnock, G.T.P.', 'Charnock, G. T. P.'),
        ('Hogben, H.J.', 'Hogben, H. J.'),
        ('Charnock, G. T. P.', 'Charnock, G. T. P.'),
        ('Kornprobst, Jean-Marie', 'Kornprobst, J.-M.'),
        ('Jean-Marie Kornprobst', 'Kornprobst, J.-M.'),
        ('Chen, Y.-T.', 'Chen, Y.-T.'),
        ('Lin, S. W.-H.', 'Lin, S. W.-H.'),
        ('de Gennes, Pierre-Gilles', 'de Gennes, P.-G.'),
        ('van den Berg, Albert', 'van den Berg, A.'),
        ('Albert van den Berg', 'van den Berg, A.'),
        ('af Ugglas, M.', 'af Ugglas, M.'),
        ('Van Damme, Leo', 'Van Damme, L.'),
        ('Schmidt-Rohr, Klaus', 'Schmidt-Rohr, K.'),
        ('Merz, Jr., Kenneth M.', 'Merz, K. M., Jr.'),
        (
            'T\N{LATIN SMALL LETTER O WITH DIAERESIS}rnqvist, \N{LATIN CAPITAL LETTER A WITH RING ABOVE}sa',
            'T\N{LATIN SMALL LETTER O WITH DIAERESIS}rnqvist, \N{LATIN CAPITAL LETTER A WITH RING ABOVE}.',
        ),
    ],
)
def test_a_name_is_printed_as_family_name_and_spaced_initials(written, printed):
    """The same in both styles: a hyphen kept, a particle in front in its own case, a suffix after the initials."""

    for style in _STYLES:
        line = format_reference(_one_author_article(written), style)
        assert line.startswith(printed + ' A study of spin relaxation. '), line


@pytest.mark.parametrize(
    'written, printed',
    [
        ('{ACS Committee on Analytical Reagents}', 'ACS Committee on Analytical Reagents'),
        ('{Digital Science}', 'Digital Science'),
        ('{Research and Development Committee}', 'Research and Development Committee'),
        ('{{World Health Organization}}', 'World Health Organization'),
        ('{The {NMR} Consortium}', 'The NMR Consortium'),
    ],
    ids=['plain', 'two words', 'the word and inside', 'doubled braces', 'braces inside'],
)
def test_an_organisation_in_braces_is_printed_as_written(written, printed):
    """A name wrapped whole in braces is never inverted, cut to initials or split at the word 'and'."""

    for style in _STYLES:
        line = format_reference(_one_author_article(written), style)
        assert line.startswith(printed + '. A study of spin relaxation. '), line


def test_an_organisation_among_people_keeps_its_place():
    entry = _entry(
        'article', _ARTICLE, author='Smith, John A. and {Research and Development Committee} and Jones, Mary'
    )
    assert format_reference(entry, 'acs').startswith(
        'Smith, J. A.; Research and Development Committee; Jones, M. A study of spin relaxation. '
    )
    assert format_reference(entry, 'sn').startswith(
        'Smith, J. A., Research and Development Committee & Jones, M. A study of spin relaxation. '
    )


def test_a_list_that_ends_in_others_ends_in_et_al():
    """BibTeX's 'and others'. The acs style writes '; et al.', the sn style ' et al.' with nothing before it."""

    entry = _entry('article', _ARTICLE, author='Smith, John A. and Jones, Mary and others')
    assert format_reference(entry, 'acs').startswith('Smith, J. A.; Jones, M.; et al. A study of spin relaxation. ')
    line = format_reference(entry, 'sn')
    assert ' et al. A study of spin relaxation. ' in line
    assert '& et al.' not in line
    assert ', et al.' not in line


def test_a_book_with_an_edition():
    entry = _entry('book', _BOOK, doi='10.1000/book')
    assert format_reference(entry, 'acs') == (
        'Ernst, R. R.; Bodenhausen, G. Principles of Magnetic Resonance, 2nd ed.; Clarendon Press, 1990. '
        'DOI: 10.1000/book'
    )
    assert format_reference(entry, 'sn') == (
        'Ernst, R. R. & Bodenhausen, G. Principles of Magnetic Resonance 2nd edn (Clarendon Press, Oxford, 1990).'
    )


def test_a_book_with_no_edition_and_no_city():
    entry = _entry('book', _BOOK, without=('edition', 'address'))
    assert format_reference(entry, 'acs') == (
        'Ernst, R. R.; Bodenhausen, G. Principles of Magnetic Resonance; Clarendon Press, 1990.'
    )
    assert format_reference(entry, 'sn') == (
        'Ernst, R. R. & Bodenhausen, G. Principles of Magnetic Resonance (Clarendon Press, 1990).'
    )


def test_the_acs_style_prints_no_city_and_the_sn_style_prints_it():
    with_city = _entry('book', _BOOK)
    without_city = _entry('book', _BOOK, without=('address',))
    assert format_reference(with_city, 'acs') == format_reference(without_city, 'acs')
    assert 'Oxford' not in format_reference(with_city, 'acs')
    assert '(Clarendon Press, Oxford, 1990).' in format_reference(with_city, 'sn')


def test_a_book_in_a_series_in_the_acs_style():
    in_a_series = _entry('book', _BOOK, without=('edition',), series='Monographs on Chemistry', volume='14')
    assert format_reference(in_a_series, 'acs') == (
        'Ernst, R. R.; Bodenhausen, G. Principles of Magnetic Resonance; Monographs on Chemistry, Vol. 14; '
        'Clarendon Press, 1990.'
    )
    unnumbered = _entry('book', _BOOK, without=('edition',), series='Monographs on Chemistry')
    assert format_reference(unnumbered, 'acs') == (
        'Ernst, R. R.; Bodenhausen, G. Principles of Magnetic Resonance; Monographs on Chemistry; '
        'Clarendon Press, 1990.'
    )


def test_an_edited_book_with_one_editor():
    entry = _entry('book', _BOOK, without=('author', 'edition'), editor='Akitsu, Takashiro')
    assert format_reference(entry, 'acs') == (
        'Principles of Magnetic Resonance; Akitsu, T., Ed.; Clarendon Press, 1990.'
    )
    assert format_reference(entry, 'sn') == (
        'Akitsu, T. (ed.) Principles of Magnetic Resonance (Clarendon Press, Oxford, 1990).'
    )


def test_an_edited_book_with_several_editors():
    entry = _entry('book', _BOOK, without=('author',), editor='Woznack, Kimberly and Webster, Grant')
    assert format_reference(entry, 'acs') == (
        'Principles of Magnetic Resonance, 2nd ed.; Woznack, K., Webster, G., Eds.; Clarendon Press, 1990.'
    )
    assert format_reference(entry, 'sn') == (
        'Woznack, K. & Webster, G. (eds) Principles of Magnetic Resonance 2nd edn (Clarendon Press, Oxford, 1990).'
    )


@pytest.mark.parametrize('kind', ['incollection', 'inbook'])
def test_a_chapter_with_several_editors_and_pages(kind):
    entry = _entry(kind, _CHAPTER, doi='10.1000/chapter')
    assert format_reference(entry, 'acs') == (
        'Smith, J. A.; Jones, M. Relaxation in liquids. Advances in Magnetic Resonance; '
        'Waugh, J. S., Levitt, M. H., Eds.; Academic Press, 1988; pp 10\N{EN DASH}20. DOI: 10.1000/chapter'
    )
    assert format_reference(entry, 'sn') == (
        'Smith, J. A. & Jones, M. Relaxation in liquids in Advances in Magnetic Resonance '
        '(eds Waugh, J. S. & Levitt, M. H.) 10\N{EN DASH}20 (Academic Press, London, 1988).'
    )


def test_a_chapter_with_one_editor():
    entry = _entry('incollection', _CHAPTER, without=('address',), editor='Waugh, John S.')
    assert format_reference(entry, 'acs') == (
        'Smith, J. A.; Jones, M. Relaxation in liquids. Advances in Magnetic Resonance; '
        'Waugh, J. S., Ed.; Academic Press, 1988; pp 10\N{EN DASH}20.'
    )
    assert format_reference(entry, 'sn') == (
        'Smith, J. A. & Jones, M. Relaxation in liquids in Advances in Magnetic Resonance '
        '(ed. Waugh, J. S.) 10\N{EN DASH}20 (Academic Press, 1988).'
    )


def test_a_chapter_of_a_book_with_an_edition_in_a_series_in_the_acs_style():
    entry = _entry('incollection', _CHAPTER, edition='3rd', series='Topics in Current Chemistry', volume='7')
    assert format_reference(entry, 'acs') == (
        'Smith, J. A.; Jones, M. Relaxation in liquids. Advances in Magnetic Resonance, 3rd ed.; '
        'Waugh, J. S., Levitt, M. H., Eds.; Topics in Current Chemistry, Vol. 7; Academic Press, 1988; '
        'pp 10\N{EN DASH}20.'
    )


def test_a_thesis():
    entry = _entry('phdthesis', _THESIS, url='https://example.org/theses/3125')
    assert format_reference(entry, 'acs') == (
        'Cann, B. L. Magnetic Resonance Studies of Point Defects in Diamond. '
        'Ph.D. Thesis, University of Warwick, 2009. https://example.org/theses/3125'
    )
    assert format_reference(entry, 'sn') == (
        'Cann, B. L. Magnetic Resonance Studies of Point Defects in Diamond. '
        'Ph.D. thesis, University of Warwick (2009).'
    )


def test_a_thesis_with_no_address_ends_in_a_full_stop_and_one_with_a_doi_ends_in_the_doi():
    assert format_reference(_entry('phdthesis', _THESIS), 'acs') == (
        'Cann, B. L. Magnetic Resonance Studies of Point Defects in Diamond. Ph.D. Thesis, University of Warwick, 2009.'
    )
    assert format_reference(_entry('phdthesis', _THESIS, doi='10.1000/thesis'), 'acs') == (
        'Cann, B. L. Magnetic Resonance Studies of Point Defects in Diamond. '
        'Ph.D. Thesis, University of Warwick, 2009. DOI: 10.1000/thesis'
    )


def test_a_thesis_gives_the_city_of_the_school_in_the_sn_style_only():
    entry = _entry('phdthesis', _THESIS, address='Coventry')
    assert format_reference(entry, 'sn') == (
        'Cann, B. L. Magnetic Resonance Studies of Point Defects in Diamond. '
        'Ph.D. thesis, University of Warwick, Coventry (2009).'
    )
    assert format_reference(entry, 'acs') == format_reference(_entry('phdthesis', _THESIS), 'acs')


def test_the_level_of_a_thesis_in_the_acs_style():
    """The entry's own word when it gives one, and otherwise the word for its type."""

    masters = format_reference(_entry('mastersthesis', _THESIS), 'acs')
    assert masters.endswith(' M.S. Thesis, University of Warwick, 2009.')
    own_word = format_reference(_entry('phdthesis', _THESIS, type='Ph.D. Dissertation'), 'acs')
    assert own_word.endswith(' Ph.D. Dissertation, University of Warwick, 2009.')


@pytest.mark.parametrize('kind', ['misc', 'article'])
def test_an_arxiv_preprint_with_no_doi(kind):
    """A preprint is a @misc or an @article that has an eprint; the server stands where a journal would."""

    entry = _entry(kind, _PREPRINT)
    assert format_reference(entry, 'acs') == (
        'Rasulov, U.; Kuprov, I. Instrumental distortions in quantum optimal control. '
        'arXiv, 2025. https://arxiv.org/abs/2502.02198'
    )
    assert format_reference(entry, 'sn') == (
        'Rasulov, U. & Kuprov, I. Instrumental distortions in quantum optimal control. '
        'Preprint at https://arxiv.org/abs/2502.02198 (2025).'
    )


def test_an_arxiv_preprint_with_a_doi():
    entry = _entry('misc', _PREPRINT, doi='10.48550/arXiv.2502.02198')
    assert format_reference(entry, 'acs') == (
        'Rasulov, U.; Kuprov, I. Instrumental distortions in quantum optimal control. '
        'arXiv, 2025. DOI: 10.48550/arXiv.2502.02198'
    )
    start = 'Rasulov, U. & Kuprov, I. Instrumental distortions in quantum optimal control. Preprint at '
    assert format_reference(entry, 'sn') in (
        start + 'https://arxiv.org/abs/2502.02198 (2025).',
        start + 'https://doi.org/10.48550/arXiv.2502.02198 (2025).',
    )


def test_an_arxiv_preprint_with_a_version_in_the_acs_style():
    entry = _entry('misc', _PREPRINT, version='2')
    assert format_reference(entry, 'acs') == (
        'Rasulov, U.; Kuprov, I. Instrumental distortions in quantum optimal control, Ver. 2. '
        'arXiv, 2025. https://arxiv.org/abs/2502.02198'
    )


def test_an_arxiv_preprint_with_its_day_of_posting_in_the_acs_style():
    """The acs format of a preprint is server, month day, year."""

    entry = _entry('misc', _PREPRINT, month='February', day='4')
    assert format_reference(entry, 'acs') == (
        'Rasulov, U.; Kuprov, I. Instrumental distortions in quantum optimal control. '
        'arXiv, February 4, 2025. https://arxiv.org/abs/2502.02198'
    )


@pytest.mark.parametrize('kind', ['misc', 'software'])
def test_a_program(kind):
    """A program is a @misc or a @software entry."""

    entry = _entry(kind, _SOFTWARE)
    assert format_reference(entry, 'acs') == (
        'Kuprov, I. Spinach, Ver. 2.8; University of Southampton, 2023. https://example.org/spinach'
    )
    assert format_reference(entry, 'sn') == (
        'Kuprov, I. Spinach 2.8. University of Southampton https://example.org/spinach (2023).'
    )


def test_a_dataset():
    """The acs style marks a dataset as one after its title; the sn style gives its DOI as an address."""

    entry = _entry('dataset', _DATASET)
    assert format_reference(entry, 'acs') == (
        'Doe, J.; Roe, R. Spectra of a model spin system (Dataset). Zenodo, 2020. DOI: 10.5281/zenodo.1234567'
    )
    assert format_reference(entry, 'sn') == (
        'Doe, J. & Roe, R. Spectra of a model spin system. Zenodo https://doi.org/10.5281/zenodo.1234567 (2020).'
    )


def test_a_program_with_no_version_and_with_the_day_it_was_looked_at():
    entry = _entry('misc', _SOFTWARE, without=('version',), urldate='2024-01-15')
    assert format_reference(entry, 'acs') == (
        'Kuprov, I. Spinach; University of Southampton, 2023. https://example.org/spinach (accessed 2024-01-15)'
    )
    assert format_reference(entry, 'sn') == (
        'Kuprov, I. Spinach. University of Southampton https://example.org/spinach (2023).'
    )


def test_no_date_of_access_is_invented():
    assert 'accessed' not in format_reference(_entry('misc', _SOFTWARE), 'acs')


def test_an_entry_with_a_title_and_nothing_else_is_the_title_and_one_full_stop():
    """A placeholder for a work whose details are not known yet: no author, no source, no year."""

    entry = _entry('misc', {'title': '{A work that is still to be identified}'})
    assert format_reference(entry, 'acs') == 'A work that is still to be identified.'
    assert format_reference(entry, 'sn') == 'A work that is still to be identified.'


def test_a_placeholder_says_what_it_stands_for_in_both_styles():
    entry = _entry('misc', {'title': '{A work}', 'howpublished': 'Placeholder for a reference still to be found'})
    assert format_reference(entry, 'acs') == 'A work; Placeholder for a reference still to be found.'
    assert format_reference(entry, 'sn') == 'A work. Placeholder for a reference still to be found.'


@pytest.mark.parametrize(
    'written, printed',
    [
        ('{pH}-dependent {NMR} of {DNA} in {D2O}: an iPhone study', 'pH-dependent NMR of DNA in D2O: an iPhone study'),
        ('{{Spinach}}: a {MATLAB} library', 'Spinach: a MATLAB library'),
        ('ALL CAPITALS and no capitals at all', 'ALL CAPITALS and no capitals at all'),
        ('{An Entirely Protected Title Of Many Capitals}', 'An Entirely Protected Title Of Many Capitals'),
    ],
    ids=['protected words', 'doubled braces', 'capitals', 'protected whole'],
)
def test_a_title_is_printed_as_the_entry_spells_it_without_its_braces(written, printed):
    """Neither style changes the case of a letter, in any type of entry."""

    entries = [
        _entry('article', _ARTICLE, title=written),
        _entry('book', _BOOK, title=written),
        _entry('incollection', _CHAPTER, title=written),
        _entry('incollection', _CHAPTER, booktitle=written),
        _entry('phdthesis', _THESIS, title=written),
        _entry('misc', _PREPRINT, title=written),
        _entry('misc', _SOFTWARE, title=written),
    ]
    for entry in entries:
        for style in _STYLES:
            assert printed in format_reference(entry, style), (entry['type'], style)


def test_escaped_characters_are_printed_as_the_characters():
    book = _entry('book', _BOOK, publisher='John Wiley \\& Sons, Ltd')
    assert 'John Wiley & Sons, Ltd, 1990.' in format_reference(book, 'acs')
    assert '(John Wiley & Sons, Ltd, Oxford, 1990).' in format_reference(book, 'sn')
    article = _entry('article', _ARTICLE, without=('shortjournal',), journal='Astronomy \\& Astrophysics')
    assert ' Astronomy & Astrophysics 2021, 154 (23), ' in format_reference(article, 'acs')
    assert ' Astronomy & Astrophysics 154, ' in format_reference(article, 'sn')


@pytest.mark.parametrize(
    'doi',
    [
        '10.1016/0022-2364(91)90034-Q',
        '10.1007/978-3-642-11792-5_3',
        '10.1002/(SICI)1097-458X(199706)35:6<410::AID>3.0.CO;2-N',
    ],
    ids=['parentheses', 'underscore', 'angle brackets'],
)
def test_a_doi_is_printed_as_written_and_nothing_follows_it_in_the_acs_style(doi):
    line = format_reference(_entry('article', _ARTICLE, doi=doi), 'acs')
    assert line.endswith('. DOI: ' + doi)


def test_an_acs_line_ends_in_a_full_stop_unless_it_ends_in_a_doi_or_an_address():
    with_a_doi = [
        _entry('article', _ARTICLE),
        _entry('book', _BOOK, doi='10.1000/example'),
        _entry('incollection', _CHAPTER, doi='10.1000/example'),
        _entry('phdthesis', _THESIS, doi='10.1000/example'),
        _entry('misc', _PREPRINT, doi='10.1000/example'),
        _entry('misc', _SOFTWARE, without=('url',), doi='10.1000/example'),
    ]
    for entry in with_a_doi:
        assert format_reference(entry, 'acs').endswith('. DOI: 10.1000/example'), entry['type']
    with_neither = [
        _entry('article', _ARTICLE, without=('doi',)),
        _entry('book', _BOOK),
        _entry('incollection', _CHAPTER),
        _entry('phdthesis', _THESIS),
        _entry('misc', _SOFTWARE, without=('url',)),
    ]
    for entry in with_neither:
        line = format_reference(entry, 'acs')
        assert line.endswith('.') and not line.endswith('..'), entry['type']


def test_every_sn_line_ends_in_one_full_stop():
    entries = [
        _entry('article', _ARTICLE),
        _entry('book', _BOOK),
        _entry('incollection', _CHAPTER),
        _entry('phdthesis', _THESIS),
        _entry('misc', _PREPRINT),
        _entry('misc', _SOFTWARE),
    ]
    for entry in entries:
        line = format_reference(entry, 'sn')
        assert line.endswith(').') and not line.endswith('..'), entry['type']


def _hand_built_entries() -> list[dict]:
    """Every type of entry tested here, whole and with parts missing."""

    return [
        _entry('article', _ARTICLE),
        _entry('article', _ARTICLE, without=('number',)),
        _entry('article', _ARTICLE, without=('volume',)),
        _entry('article', _ARTICLE, without=('pages',)),
        _entry('article', _ARTICLE, without=('volume', 'number', 'pages')),
        _entry('article', _ARTICLE, without=('doi',)),
        _entry('article', _ARTICLE, without=('year',)),
        _entry('article', _ARTICLE, without=('author',)),
        _entry('article', _ARTICLE, title='{Protected} title with a dash -- inside {{it}}'),
        _entry('book', _BOOK),
        _entry('book', _BOOK, without=('edition', 'address')),
        _entry('book', _BOOK, without=('year',)),
        _entry('book', _BOOK, without=('publisher', 'address')),
        _entry('book', _BOOK, without=('author',), editor='Akitsu, Takashiro'),
        _entry('incollection', _CHAPTER),
        _entry('incollection', _CHAPTER, without=('editor',)),
        _entry('incollection', _CHAPTER, without=('pages',)),
        _entry('incollection', _CHAPTER, without=('publisher', 'address', 'year')),
        _entry('phdthesis', _THESIS),
        _entry('phdthesis', _THESIS, without=('school',)),
        _entry('phdthesis', _THESIS, without=('year',)),
        _entry('mastersthesis', _THESIS),
        _entry('misc', _PREPRINT),
        _entry('misc', _PREPRINT, without=('year',)),
        _entry('misc', _PREPRINT, doi='10.48550/arXiv.2502.02198'),
        _entry('misc', _SOFTWARE),
        _entry('misc', _SOFTWARE, without=('publisher',)),
        _entry('misc', _SOFTWARE, without=('year',)),
        _entry('misc', _SOFTWARE, without=('url', 'year', 'publisher', 'version')),
    ]


@pytest.mark.parametrize('style', _STYLES)
def test_no_line_holds_bibtex_syntax_a_doubled_space_or_empty_brackets(style):
    for entry in _hand_built_entries():
        line = format_reference(entry, style)
        assert isinstance(line, str) and line == line.strip() and line, entry
        found = [text for text in _NEVER_PRINTED if text in line]
        assert found == [], (entry, line)


@pytest.mark.parametrize('style', _STYLES)
def test_no_line_of_the_shipped_references_holds_bibtex_syntax_a_doubled_space_or_empty_brackets(style):
    entries = read_bib()
    assert len(entries) > 2
    offenders = []
    for key, entry in entries.items():
        line = format_reference(entry, style)
        if line != line.strip() or not line or any(text in line for text in _NEVER_PRINTED):
            offenders.append((key, line))
    assert offenders == []


def test_every_shipped_reference_with_a_doi_ends_in_it_in_the_acs_style_and_in_a_full_stop_in_the_sn_style():
    without_its_doi_last, without_a_full_stop = [], []
    for key, entry in read_bib().items():
        doi = entry['fields'].get('doi')
        if doi and not format_reference(entry, 'acs').endswith(' DOI: ' + doi):
            without_its_doi_last.append(key)
        if not format_reference(entry, 'sn').endswith('.') or format_reference(entry, 'sn').endswith('..'):
            without_a_full_stop.append(key)
    assert without_its_doi_last == []
    assert without_a_full_stop == []


def test_no_shipped_title_is_re_cased():
    """A title with no TeX in it is found in both lines letter for letter, once its braces are gone."""

    entries = read_bib()
    checked = 0
    changed: list[object] = []
    for key, entry in entries.items():
        title = entry['fields'].get('title', '')
        if not title or '\\' in title or '--' in title:
            continue
        checked += 1
        printed = ' '.join(title.replace('{', '').replace('}', '').split())
        changed.extend((key, style) for style in _STYLES if printed not in format_reference(entry, style))
    assert checked > len(entries) // 2
    assert changed == []


def test_the_entry_is_not_changed_and_the_answer_does_not_change():
    for entry in _hand_built_entries():
        before = copy.deepcopy(entry)
        for style in _STYLES:
            assert format_reference(entry, style) == format_reference(entry, style)
        assert entry == before


def test_the_other_items_of_an_entry_do_not_change_the_line():
    """read_bib() adds the entry's text, which the line does not depend on."""

    shipped = read_bib()['Hogben2011']
    bare = {'type': shipped['type'], 'fields': dict(shipped['fields'])}
    for style in _STYLES:
        assert format_reference(shipped, style) == format_reference(bare, style)


@pytest.mark.parametrize(
    'entry',
    [
        None,
        'Hogben2011',
        ['article', {}],
        {'fields': {'title': 'A title'}},
        {'type': 'article'},
        {'type': None, 'fields': {'title': 'A title'}},
        {'type': 7, 'fields': {'title': 'A title'}},
        {'type': 'article', 'fields': [('title', 'A title')]},
        {'type': 'article', 'fields': None},
        {'type': 'article', 'fields': {'year': 2011}},
        {'type': 'article', 'fields': {'title': None}},
        {'type': 'article', 'fields': {1: 'A title'}},
    ],
    ids=[
        'nothing',
        'a key',
        'a list',
        'no type',
        'no fields',
        'a type of nothing',
        'a numeric type',
        'fields in a list',
        'fields of nothing',
        'a numeric value',
        'a value of nothing',
        'a numeric name',
    ],
)
def test_the_grumble_refuses_what_is_not_an_entry(entry):
    with pytest.raises(ValueError):
        format_reference(entry, 'acs')


@pytest.mark.parametrize('style', ['ACS', 'Sn', 'nature', 'bib', 'doi', '', None, 1, ['acs'], ('acs', 'sn')], ids=repr)
def test_the_grumble_refuses_a_style_it_does_not_know(style):
    with pytest.raises(ValueError):
        format_reference(_entry('article', _ARTICLE), style)


@pytest.mark.parametrize(
    'hyphen',
    ['\N{HYPHEN}', '\N{NON-BREAKING HYPHEN}'],
    ids=['the typographic hyphen', 'the non-breaking hyphen'],
)
def test_a_given_name_joined_by_a_typographic_hyphen_keeps_both_initials(hyphen):
    """A hyphenated given name is not always written with the hyphen of the keyboard, and is the same name."""

    assert hyphen != '-'
    for style in _STYLES:
        line = format_reference(_one_author_article(f'Dumez, Jean{hyphen}Nicolas'), style)
        assert line.startswith('Dumez, J.-N. A study of spin relaxation. '), line


def test_a_range_of_issues_and_a_range_of_volumes_take_an_en_dash():
    entry = _entry('article', _ARTICLE, volume='10-11', number='4-5')
    assert format_reference(entry, 'acs') == (
        'Smith, J. A.; Jones, M. A study of spin relaxation. '
        'J. Chem. Phys. 2021, 10\N{EN DASH}11 (4\N{EN DASH}5), 100\N{EN DASH}110. DOI: 10.1000/example'
    )
    assert format_reference(entry, 'sn') == (
        'Smith, J. A. & Jones, M. A study of spin relaxation. J. Chem. Phys. 10\N{EN DASH}11, 100\N{EN DASH}110 (2021).'
    )
