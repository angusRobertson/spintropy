"""
Citations - The one record, per Python process, of the literature
references that each scanned script or function cites. There is a
single instance: every call of Citations() returns the same object.
citation_helper() fills it and cite() prints from it.

Syntax:

    record = Citations()
    record.add(source, key, descriptor, used_by, level)
    keys = record.keys(source, level)
    descriptors = record.descriptors(source, level)
    records = record.records(source)
    sources = record.sources()
    record.clear(source)

Parameters:

    source      - character string naming what was scanned: the
                  path of a script, or the name of a function

    key         - character string, the key of an entry in the
                  references.bib file that ships with the package

    descriptor  - character string, a few words on what the
                  reference is cited for

    used_by     - character string, the name of the function or
                  class that carries the reference

    level       - positive integer, how far down the tree of calls
                  the reference was found: 1 for a function that
                  the source names itself, 2 for a function that
                  one of those names, and so on. In keys() and
                  descriptors() it is the deepest level to report,
                  and None reports every level

Outputs:

    keys        - list of the unique keys of the source, the two
                  implied ones first and the rest in the order in
                  which they were recorded

    descriptors - dictionary from each of those keys to the list of
                  its distinct descriptors, in the same order

    records     - list of the (key, descriptor, used_by, level)
                  tuples recorded for the source

    sources     - list of the sources that hold a record

Note: there is no Citations.m in Spinach.

Note: every function of the package implies two references, which
      no decorator needs to name: the paper on Spinach, of which
      this package is a translation, and the reference for the
      package itself. They are the class attribute implied, and
      keys() and descriptors() always begin with them.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations


class Citations:
    """The process-wide record of the references that each scanned source cites."""

    # The two references that every function of the package implies
    implied = (
        ('Hogben2011', 'The original Spinach citation'),
        ('Robertson2026', 'The Spintropy citation'),
    )

    # The single instance, made on the first call
    _instance: Citations | None = None

    # Source to its (key, descriptor, used_by, level) records, in the order recorded
    _records: dict[str, list[tuple[str, str, str, int]]]

    def __new__(cls) -> Citations:
        """Return the single instance, making it on the first call."""

        if cls._instance is None:
            instance = super().__new__(cls)
            instance._records = {}
            cls._instance = instance

        return cls._instance

    def add(self, source: str, key: str, descriptor: str, used_by: str, level: int = 1) -> None:
        """Record that used_by, found at the given level below source, carries the reference."""

        # Check consistency
        _grumble(source, level, False)
        if not all(isinstance(text, str) and text for text in (key, descriptor, used_by)):
            raise ValueError('key, descriptor and used_by must be non-empty character strings.')

        # The same reference from the same function is recorded once, at its shallowest level
        records = self._records.setdefault(source, [])
        for index, (old_key, old_descriptor, old_user, old_level) in enumerate(records):
            if (old_key, old_descriptor, old_user) == (key, descriptor, used_by):
                records[index] = (key, descriptor, used_by, min(old_level, level))
                return

        records.append((key, descriptor, used_by, level))

    def records(self, source: str) -> list[tuple[str, str, str, int]]:
        """The (key, descriptor, used_by, level) tuples recorded for the source."""

        # Check consistency
        _grumble(source, None, True)

        return list(self._records.get(source, []))

    def keys(self, source: str, level: int | None = None) -> list[str]:
        """The unique keys of the source down to the given level, the two implied ones first."""

        return list(self.descriptors(source, level))

    def descriptors(self, source: str, level: int | None = None) -> dict[str, list[str]]:
        """Each key of the source down to the given level, with its distinct descriptors."""

        # Check consistency
        _grumble(source, level, True)

        # The implied references come first
        found: dict[str, list[str]] = {key: [descriptor] for key, descriptor in self.implied}

        # Then the recorded ones, in the order recorded
        for key, descriptor, _, depth in self._records.get(source, []):
            if (level is not None) and (depth > level):
                continue
            if descriptor not in found.setdefault(key, []):
                found[key].append(descriptor)

        return found

    def sources(self) -> list[str]:
        """The sources that hold a record."""

        return list(self._records)

    def clear(self, source: str | None = None) -> None:
        """Forget the records of one source, or of every source."""

        # Check consistency
        _grumble('all' if source is None else source, None, True)

        if source is None:
            self._records.clear()
        else:
            self._records.pop(source, None)


def _grumble(source: str, level: int | None, level_optional: bool) -> None:
    """Consistency enforcement for the methods of Citations."""

    if (not isinstance(source, str)) or (not source):
        raise ValueError('source must be a non-empty character string.')

    if (level is None) and level_optional:
        return

    if isinstance(level, bool) or (not isinstance(level, int)) or (level < 1):
        raise ValueError('level must be a positive integer.')
