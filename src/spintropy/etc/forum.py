"""
Opens Spinach support forum page.

Translated from forum.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import webbrowser


def forum() -> None:
    """Opens the Spinach support forum page.

    References
    ----------
    ilya.kuprov@weizmann.ac.il
    """
    # Call the default browser
    webbrowser.open('https://spindynamics.org/spin_forum/index.php')
