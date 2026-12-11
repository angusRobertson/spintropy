"""
Mims ENDOR on a phenyl radical in liquid state. The g-factor and the
isotropic proton hyperfine couplings are specified explicitly from the
experimental data of Kasai, Hedaya, and Whipple (J. Am. Chem. Soc.
1969, 91, 4364): a(ortho)=17.4 G, a(meta)=5.9 G, a(para)=1.9 G, and an
isotropic g-factor of 2.0024. The two ortho and the two meta protons
are magnetically equivalent, so the full symmetry treatment uses an
S2 x S2 group direct product.

Translated from endor_phenyl.m

Calculation time: seconds

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    apodisation,
    basis,
    create,
    endor_mims,
    kfigure,
    kxlabel,
    liquid,
    mt2hz,
    plot_1d,
    spinach_capture,
)


@add_citation('Kasai1969', 'Phenyl radical g-factor and proton hyperfine couplings')
def endor_phenyl():
    """Mims ENDOR spectrum of phenyl radical with S2xS2 symmetry."""

    # Magnet field
    sys = {'magnet': 0.33}

    # Electron and the five ring protons (two ortho, two meta, one para)
    sys['isotopes'] = ['E', '1H', '1H', '1H', '1H', '1H']

    # Phenyl radical isotropic g-factor
    g_phenyl = 2.0024
    inter = {'zeeman': {'scalar': [g_phenyl, 0, 0, 0, 0, 0]}}

    # Isotropic proton hyperfine couplings, converted from milliTesla
    # using the phenyl radical g-factor
    inter['coupling'] = {'scalar': [[None] * 6 for _ in range(6)]}
    inter['coupling']['scalar'][1][0] = mt2hz(1.74, g_phenyl)
    inter['coupling']['scalar'][2][0] = mt2hz(1.74, g_phenyl)
    inter['coupling']['scalar'][3][0] = mt2hz(0.59, g_phenyl)
    inter['coupling']['scalar'][4][0] = mt2hz(0.59, g_phenyl)
    inter['coupling']['scalar'][5][0] = mt2hz(0.19, g_phenyl)

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Symmetry: equivalent ortho pair and equivalent meta pair
    bas['sym_group'] = ['S2', 'S2']
    # DIV: 6d2fbf0db65b21a3a36a56
    bas['sym_spins'] = [[1, 2], [3, 4]]

    # Sequence parameters
    parameters = {
        'offset': 0,
        'npoints': 512,
        'sweep': 3e8,
        'tau': 100e-9,
        'zerofill': 4096,
        'spins': ['E'],
        'axis_units': 'MHz',
    }

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, endor_mims, parameters, 'esr')

    # Crude apodisation
    fid = apodisation(spin_system, fid - np.mean(fid), [['kaiser', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.abs(spectrum), parameters)
    kxlabel('Nuclear frequency, MHz')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    endor_phenyl()
