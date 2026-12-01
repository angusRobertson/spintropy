"""
13C MAS spectrum of sucrose powder (assuming decoupling of 1H),
computed using the grid-free Fokker-Planck MAS formalism. Che-
mical shielding tensors, J-couplings and coordinates are esti-
mated with DFT. A polyadic representation of the evolution ge-
nerator is used, further particulars here:

    https://doi.org/10.1126/sciadv.aaw8962

Translated from mas_powder_suc_gridfree.m

Calculation time: hours on a Tesla V100 GPU,
                  much longer on CPU

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import add_citation, apodisation, basis, create, gridfree, plot_1d, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import gparse, g2spinach, acquire, kfigure
import matplotlib.pyplot as plt


@add_citation('Allami2019', 'Grid-free MAS powder simulation')
def mas_powder_suc_gridfree():
    """13C MAS spectrum of sucrose using grid-free Fokker-Planck."""

    # Spin system properties (PCM DFT calculation)
    std_sys = demodata_path('gaussian', 'standard_systems', 'sucrose.log')
    sys, inter = g2spinach(gparse(std_sys), [['C', '13C']], np.array([182.1]), [])

    # Magnet field
    sys['magnet'] = 14.1

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'projections': [+1], 'inter_level': 3}

    # Algorithmic options ('gpu' may be added to the enable list)
    sys['tols'] = {'inter_cutoff': 5.0, 'prox_cutoff': 4.0}
    sys['enable'] = ['greedy', 'polyadic']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'axis': [1, 1, 1],
        'max_rank': 23,
        'rate': 6000,
        'sweep': 5e4,
        'npoints': 256,
        'zerofill': 1024,
        'offset': 15000,
        'spins': ['13C'],
        'decouple': [],
        'axis_units': 'ppm',
        'invert_axis': 1,
        'rho0': state(spin_system, 'L+', '13C'),
        'coil': state(spin_system, 'L+', '13C'),
        'verbose': 1,
    }

    # Run the simulation
    fid = gridfree(spin_system, acquire, parameters, 'nmr')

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
    mas_powder_suc_gridfree()
