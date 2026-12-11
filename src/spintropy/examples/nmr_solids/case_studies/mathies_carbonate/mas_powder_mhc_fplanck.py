"""
All protons in the unit cell of monohydrocalcite, magic
angle spinning NMR simulation. Further details in:

     https://doi.org/10.1038/s41467-023-44381-x

Translated from mas_powder_mhc_fplanck.m

Calculation time: hours, minutes on a GPU.

MATLAB implementation author(s):

    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import add_citation, apodisation, basis, create, plot_1d, singlerot, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import c2spinach, acquire, kfigure
import matplotlib.pyplot as plt


@add_citation('Gindele2024', 'Monohydrocalcite MAS NMR simulation')
@add_citation('Huang2021', 'Shielding to chemical shift conversion')
def mas_powder_mhc_fplanck():
    """1H MAS NMR of monohydrocalcite unit cell."""

    # 400 MHz NMR
    sys = {'magnet': 9.4}

    # Read CASTEP file
    props = c2spinach(demodata_path('magres', 'mhc.magres'))

    # Drop C, O, and Ca atoms
    drop_mask = [s in ('C', 'O', 'Ca') for s in props['symbols']]
    keep_indices = [i for i, d in enumerate(drop_mask) if not d]

    # Get isotopes
    sys['isotopes'] = []
    for idx in keep_indices:
        if props['symbols'][idx] == 'H':
            sys['isotopes'].append('1H')
        else:
            raise ValueError('unexpected atom.')

    # Convert shielding tensors into shift using the
    # parametrisation of Huang et al. ACIE 2021
    inter = {'zeeman': {'matrix': []}}
    for idx in keep_indices:
        inter['zeeman']['matrix'].append(29.25 * np.eye(3) - props['cst'][idx])

    # Get coordinates
    inter['coordinates'] = [props['std_geom'][idx] for idx in keep_indices]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': 3, 'projections': [+1]}

    # Interaction cut-off, Hz
    sys['tols'] = {'inter_cutoff': 500}

    # Enable zero track elimination, with optional GPU arithmetic
    sys['enable'] = ['zte']

    # sys['enable'] = ['zte', 'gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Pulse-acquire setup
    parameters = {
        'rate': 10000,
        'axis': [1, 1, 1],
        'max_rank': 13,
        'grid': 'rep_2ang_100pts_sph',
        'sweep': 1 / (5e-6),
        'npoints': 512,
        'zerofill': 1024,
        'spins': ['1H'],
        'rho0': state(spin_system, 'L+', '1H'),
        'coil': state(spin_system, 'L+', '1H'),
        'verbose': 1,
    }

    # Simulation
    fid = singlerot(spin_system, acquire, parameters, 'nmr')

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
    mas_powder_mhc_fplanck()
