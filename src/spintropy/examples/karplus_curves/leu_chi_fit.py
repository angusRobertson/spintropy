"""
Karplus coefficients extraction from a DFT dihedral angle scan
over one of the chi angles in leucine using Gaussian09.

Translated from leu_chi_fit.m

MATLAB implementation author(s):

    z.t.welderufael@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy.demodata import demodata_path
from spintropy import karplus_fit, num2str, spinach_capture


def leu_chi_fit():
    """Karplus coefficients extraction from a DFT dihedral angle scan
    over one of the chi angles in leucine using Gaussian09."""

    # Data directory path
    data_dir = demodata_path('gaussian', 'karplus_leu')

    # Run the Karplus fitter
    A, B, C, sA, sB, sC = karplus_fit(data_dir, [np.array([30, 28, 22, 23])])

    # Display the answer
    print(f'Karplus A: {num2str(A)}, stdev {num2str(sA)}')
    print(f'Karplus B: {num2str(B)}, stdev {num2str(sB)}')
    print(f'Karplus C: {num2str(C)}, stdev {num2str(sC)}')

    spinach_capture(A=A, sA=sA, B=B, sB=sB, C=C, sC=sC)


if __name__ == '__main__':
    leu_chi_fit()
