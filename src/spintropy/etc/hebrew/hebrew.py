"""
IK's Hebrew flashcards function. The Excel file should contain
three text columns:

    A) English words
    B) Hebrew translations
    C) Latin transliterations

Syntax:

    hebrew(xls_file)

It repeatedly shows a random Hebrew word, waits for <Enter>,
then reveals the English word and its transliteration. Exit
with CTRL+C.

Translated from hebrew.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import random

import pandas as pd


# BUG: a58c35d602bbc8667acabd
def hebrew(xls_file: str) -> None:
    """Hebrew flashcards from an Excel file."""

    # Read the spreadsheet
    T = pd.read_excel(xls_file, header=None, dtype=str)

    # Extract columns
    eng = T.iloc[:, 0].tolist()
    heb = T.iloc[:, 1].tolist()
    trans = T.iloc[:, 2].tolist()
    n = len(eng)

    # Trajectory
    past_idx: list[int] = []

    # Main flash card loop
    while True:
        # Random row
        idx = random.randint(0, n - 1)

        # Do not show twice
        if idx not in past_idx:
            # Show Hebrew
            print()
            print(heb[idx])

            # Wait for user input, then reveal translation
            input()
            print(f'{eng[idx]} ({trans[idx]})')

        # Record as done
        past_idx.append(idx)


# "Oh don't worry, Ilya, we do have Wi-Fi
#  in the bomb shelter!"
#
# Michal Leskes to IK, in November 2023,
# as walls were shaking from missiles
# being intercepted over Rehovot
