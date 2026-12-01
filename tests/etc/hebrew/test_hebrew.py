"""Tests for etc/hebrew/hebrew.py: what the flashcard loop shows, and in which order.

The module implements the earlier, one-spreadsheet generation of Spinach's function. These tests hold it to that
generation's loop: a random row's Hebrew word is printed, the loop waits for the user, the English and the
transliteration follow, and a row drawn a second time is not shown again. The spreadsheet is replaced by a table in
memory, and the loop, which has no exit of its own, is left the way a user leaves it, by CTRL+C.

Coverage: PARTIAL -- the card loop. Spinach's current multi-spreadsheet generation is a known gap of the module, and
nothing here expects it.
"""

from __future__ import annotations

import importlib

import pandas as pd
import pytest

hebrew_module = importlib.import_module('spintropy.etc.hebrew.hebrew')

VOCABULARY = pd.DataFrame(
    [
        ['water', 'mayim-hebrew', 'mayim'],
        ['bread', 'lechem-hebrew', 'lechem'],
    ]
)


def _run_cards(monkeypatch, capsys, drawn_rows, enter_presses):
    """Run the loop on the table above, with the draws given, until the user interrupts it."""
    remaining_draws = iter(drawn_rows)
    remaining_presses = iter(range(enter_presses))

    def press_enter():
        # The press after the last one given is CTRL+C
        if next(remaining_presses, None) is None:
            raise KeyboardInterrupt
        return ''

    monkeypatch.setattr(hebrew_module.pd, 'read_excel', lambda *args, **kwargs: VOCABULARY)
    monkeypatch.setattr(hebrew_module.random, 'randint', lambda low, high: next(remaining_draws))
    monkeypatch.setattr('builtins.input', press_enter)
    with pytest.raises(KeyboardInterrupt):
        hebrew_module.hebrew('dictionary.xlsx')
    return capsys.readouterr().out.split()


def test_the_translation_follows_the_word_after_the_key_press(monkeypatch, capsys):
    shown = _run_cards(monkeypatch, capsys, [1, 0], enter_presses=1)
    assert shown == ['lechem-hebrew', 'bread', '(lechem)', 'mayim-hebrew']


def test_the_translation_is_withheld_until_the_key_press(monkeypatch, capsys):
    shown = _run_cards(monkeypatch, capsys, [0], enter_presses=0)
    assert shown == ['mayim-hebrew']


def test_a_row_drawn_twice_is_not_shown_again(monkeypatch, capsys):
    shown = _run_cards(monkeypatch, capsys, [0, 0, 0, 1], enter_presses=1)
    assert shown == ['mayim-hebrew', 'water', '(mayim)', 'lechem-hebrew']


def test_the_spreadsheet_is_read_with_no_header_row_and_as_text(monkeypatch, capsys):
    read_calls = []

    def recording_read(*args, **kwargs):
        read_calls.append((args, kwargs))
        return VOCABULARY

    monkeypatch.setattr(hebrew_module.random, 'randint', lambda low, high: 0)
    monkeypatch.setattr(hebrew_module.pd, 'read_excel', recording_read)

    def interrupt():
        raise KeyboardInterrupt

    monkeypatch.setattr('builtins.input', interrupt)
    with pytest.raises(KeyboardInterrupt):
        hebrew_module.hebrew('dictionary.xlsx')
    assert read_calls == [(('dictionary.xlsx',), {'header': None, 'dtype': str})]
