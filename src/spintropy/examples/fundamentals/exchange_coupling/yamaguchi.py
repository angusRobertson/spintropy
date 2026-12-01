"""
Yamaguchi equation estimate of exchange coupling from
a broken-symmetry DFT calculation on a bistrityl bira-
dical with an alkynyl linker from Olav Schiemann.

Translated from yamaguchi.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from spintropy.demodata import demodata_path
from spintropy import brokensymm, gparse, num2str, spinach_capture


def yamaguchi():
    """Yamaguchi equation exchange coupling estimate from broken-symmetry DFT."""

    # Read Gaussian logs
    props_sing = gparse(demodata_path('gaussian', 'biradical_singlet.log'))
    props_trip = gparse(demodata_path('gaussian', 'biradical_triplet.log'))

    # Call Yamaguchi equation
    J = brokensymm(props_sing, props_trip)
    print('Exchange coupling: ' + num2str(J / 1e9) + ' GHz')

    spinach_capture(J=J)


if __name__ == '__main__':
    yamaguchi()
