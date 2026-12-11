"""
CW ENDOR on 2-methoxy-1,4-benzoquinone radical in liquid state. Set to
reproduce Figure 2 in http://dx.doi.org/10.1002/mrc.1260280313

Translated from endor_benzoquinone.m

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
    endor_cw,
    kfigure,
    liquid,
    mt2hz,
    plot_1d,
    spinach_capture,
)


@add_citation('Joela1990', 'Benzoquinone radical ESR and ENDOR parameters')
def endor_benzoquinone():
    """CW ENDOR spectrum of 2-methoxy-1,4-benzoquinone radical."""

    # Magnet field
    sys = {'magnet': 0.33}

    # Isotopes and interactions
    sys['isotopes'] = ['E', '1H', '1H', '1H', '1H', '1H', '1H']
    inter = {'zeeman': {'scalar': [2.004577, 0, 0, 0, 0, 0, 0]}}
    inter['coupling'] = {'scalar': [[None] * 7 for _ in range(7)]}
    inter['coupling']['scalar'][1][0] = mt2hz(0.08)
    inter['coupling']['scalar'][2][0] = mt2hz(0.08)
    inter['coupling']['scalar'][3][0] = mt2hz(0.08)
    inter['coupling']['scalar'][4][0] = mt2hz(-0.059)
    inter['coupling']['scalar'][5][0] = mt2hz(-0.364)
    inter['coupling']['scalar'][6][0] = mt2hz(-0.204)

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'sym_group': ['S3'], 'sym_spins': [[1, 2, 3]]}

    # Sequence parameters
    parameters = {
        'offset': 0,
        'sweep': 50e6,
        'npoints': 1024,
        'zerofill': 4096,
        'spins': ['1H'],
        'axis_units': 'MHz',
        'derivative': 1,
    }

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, endor_cw, parameters, 'esr')

    # Crude apodisation
    fid = apodisation(spin_system, fid - np.mean(fid), [['kaiser', 20]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, -np.abs(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    endor_benzoquinone()
