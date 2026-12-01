"""
Static quadrupolar 14N powder pattern of L-valyl-L-alanine using
very large numerical orientation grid, set to reproduce Figure 5
from the paper by O'Dell and Ratcliffe:

    http://dx.doi.org/10.1016/j.cplett.2011.08.030

Translated from static_powder_nqi_a.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    acquire,
    add_citation,
    apodisation,
    basis,
    create,
    eeqq2nqi,
    kfigure,
    plot_1d,
    powder,
    spinach_capture,
    state,
)
import matplotlib.pyplot as plt


@add_citation('ODell2011', '14N overtone MAS NMR experiments')
def static_powder_nqi_a():
    """Static quadrupolar 14N powder pattern of L-valyl-L-alanine."""

    # System specification
    sys = {'magnet': 21.1, 'isotopes': ['14N', '14N']}
    inter = {'coupling': {'matrix': [[None, None], [None, None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(1.24e6, 0.22, 1, [0, 0, 0])
    inter['coupling']['matrix'][1][1] = eeqq2nqi(3.06e6, 0.40, 1, [0, 0, 0])

    # Basis set
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {
        'spins': ['14N'],
        'decouple': [],
        'offset': 0,
        'sweep': 6e6,
        'npoints': 512,
        'zerofill': 2048,
        'axis_units': 'MHz',
        'invert_axis': 1,
        'grid': 'icos_2ang_163842pts',
        'rho0': state(spin_system, 'L+', '14N'),
        'coil': state(spin_system, 'L+', '14N'),
        'verbose': 0,
    }

    # Simulation
    fid = powder(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    static_powder_nqi_a()
