"""
13C MAS spectrum of tryptophan powder (assuming decoupling of 1H),
computed using the grid-free Fokker-Planck MAS formalism. Isotro-
pic chemical shifts come from the experimental data. Coordinates
and CSAs are estimated with DFT. A polyadic representation of the
evolution generator is used, further particulars here:

    https://doi.org/10.1126/sciadv.aaw8962

Translated from mas_powder_trp_gridfree.m

Calculation time: hours on a Tesla V100 GPU,
                  much longer on CPU

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    giuseppe.pileio@soton.ac.uk
    maria.concistre@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import add_citation, apodisation, basis, create, gridfree, plot_1d, shift_iso, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import gparse, g2spinach, acquire, kfigure
import matplotlib.pyplot as plt


@add_citation('Allami2019', 'Grid-free MAS powder simulation')
def mas_powder_trp_gridfree():
    """13C MAS spectrum of tryptophan using grid-free Fokker-Planck."""

    # Path to DFT calculation
    std_sys = demodata_path('gaussian', 'standard_systems', 'trp_xray.out')

    ## First molecule in the unit cell

    # Spin system properties (DFT calculation)
    sys, inter = g2spinach(gparse(std_sys), [['C', '13C'], ['N', '15N']], np.array([174.0, 0]), [])

    # Magnet field
    sys['magnet'] = 9.4

    # First conformation
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 1, 124.2)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 2, 110.1)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 5, 114.7)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 3, 118.0)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 4, 119.3)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 6, 107.5)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 7, 134.9)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 8, 125.0)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 9, 26.8)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 10, 54.6)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 11, 174.4)

    # Basis set
    bas = {
        'formalism': 'sphten-liouv',
        'approximation': 'IK-0',
        'longitudinal': [['15N']],
        'projections': [+1],
        'inter_level': 3,
    }

    # Algorithmic options ('gpu' may be added to the enable list)
    sys['tols'] = {'inter_cutoff': 5.0, 'prox_cutoff': 4.0}
    sys['enable'] = ['greedy', 'polyadic']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'rate': 14000,
        'axis': [1, 1, 1],
        'assumptions': 'nmr',
        'max_rank': 11,
        'sweep': 1e5,
        'npoints': 2048,
        'zerofill': 8192,
        'offset': 0,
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

    ## Second molecule in the unit cell

    # Spin system properties (DFT calculation)
    sys, inter = g2spinach(gparse(std_sys), [['C', '13C'], ['N', '15N']], np.array([174.0, 0]), [])

    # Magnet field
    sys['magnet'] = 9.4

    # Algorithmic options
    sys['tols'] = {'inter_cutoff': 5.0, 'prox_cutoff': 4.0}
    sys['enable'] = ['greedy', 'polyadic', 'gpu']

    # Second conformation
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 1, 124.2)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 2, 110.1)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 5, 114.7)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 3, 118.0)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 4, 119.3)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 6, 107.5)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 7, 134.9)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 8, 125.0)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 9, 28.0)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 10, 52.1)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 11, 173.3)

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Run the simulation
    fid = fid + gridfree(spin_system, acquire, parameters, 'nmr')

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
    mas_powder_trp_gridfree()
