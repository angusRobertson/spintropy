"""
Opens Spinach documentation Wiki page.

Translated from wiki.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import webbrowser


def wiki() -> None:
    """Opens the Spinach documentation Wiki page.

    References
    ----------
    ilya.kuprov@weizmann.ac.il
    """
    # Call the default browser
    webbrowser.open('https://spindynamics.org/wiki/index.php?title=Main_Page')
