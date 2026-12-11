"""
Static 14N powder spectrum of glycine (assuming decoupling of
1H and 13C), computed on a spherical grid from CASTEP tensors
and compared to a simulation using the quadrupolar parameters
measured by O'Dell and Schurko (PCCP 2009, DOI 10.1039/b906114b).
Numerical rotating frame transformation is used because 14N
quadrupolar interaction is large.

Translated from powder_gly_14n.m

Calculation time: seconds.

MATLAB implementation author(s):

    sanjay.vinod-kumar@uni-konstanz.de
    guinevere.mathies@uni-konstanz.de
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
    castep2nqi,
    create,
    eeqq2nqi,
    plot_1d,
    powder,
    remtrace,
    shift_iso,
    spinach_capture,
    state,
)
from spintropy.demodata import demodata_path
from spintropy import c2spinach, acquire, kfigure, klegend


@add_citation('ODell2009', 'Amino acid 14N EFG tensor parameters')
def powder_gly_14n():
    """Static 14N powder spectrum of glycine, CASTEP vs measured NQI."""

    # Read CASTEP file
    props = c2spinach(demodata_path('magres', 'glycine.magres'))

    # Drop H, O, and C atoms (keep only N)
    drop_mask = [s in ('H', 'O', 'C') for s in props['symbols']]
    keep_indices = [i for i, d in enumerate(drop_mask) if not d]

    # Keep only 1 14N
    sys = {'isotopes': ['14N']}

    # Convert shielding tensor into shift
    inter = {'zeeman': {'matrix': [-props['cst'][keep_indices[0]]]}}

    # Set isotropic chemical shift to experimental value
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], [0], [110.0])

    # Quadrupolar interaction from CASTEP
    nqi = castep2nqi(props['efg'][keep_indices[0]], 20.44e-3, 1)
    inter['coupling'] = {'matrix': [[None]]}
    inter['coupling']['matrix'][0][0] = remtrace(nqi)

    # Magnet field
    sys['magnet'] = 9.4

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'sweep': 3e6,
        'npoints': 256,
        'zerofill': 1024,
        'offset': 0,
        'spins': ['14N'],
        'grid': 'rep_2ang_12800pts_sph',
        'rho0': state(spin_system, 'L+', '14N'),
        'coil': state(spin_system, 'L+', '14N'),
        'axis_units': 'MHz',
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

    # Quadrupolar interaction measured by O'Dell PCCP 2009
    dell_nqi = 2 * np.pi * eeqq2nqi(1.18e6, 0.53, 1, np.array([0, 0, 0]))
    spin_system['inter']['coupling']['matrix'][0][0] = dell_nqi

    # Simulation
    fid = powder(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting and legend
    plot_1d(spin_system, np.real(spectrum), parameters)
    klegend(['CASTEP', "O'Dell PCCP 2009"])
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    powder_gly_14n()
