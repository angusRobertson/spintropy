"""
13C MAS spectrum of glycine powder (assuming decoupling of 1H),
computed using the Fokker-Planck MAS formalism and a spherical
grid. The field dependence of the line shape of 13CA due to the
presence of the quadrupolar 14N nucleus is shown. The calcula-
tion is performed in the rotating frame with respect to 13C and
the laboratory frame with respect to 14N.

Translated from mas_powder_gly_13c.m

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
    apodisation,
    basis,
    castep2nqi,
    create,
    plot_1d,
    remtrace,
    shift_iso,
    singlerot,
    spin,
    spinach_capture,
    state,
)
from spintropy.demodata import demodata_path
from spintropy import c2spinach, acquire, kfigure, klegend


def mas_powder_gly_13c():
    """13C MAS spectrum of glycine with 14N effects, field dependence."""

    # Read CASTEP file
    props = c2spinach(demodata_path('magres', 'glycine.magres'))

    # Drop H and O atoms (keep C and N)
    drop_mask = [s in ('H', 'O') for s in props['symbols']]
    keep_mask = [not d for d in drop_mask]
    keep_indices = [i for i, k in enumerate(keep_mask) if k]

    # Keep 13CA and 14N, the second and fifth of the kept atoms
    sys = {'isotopes': ['13C', '14N']}

    # Convert shielding tensors into shift
    inter = {'zeeman': {'matrix': [-props['cst'][keep_indices[1]], -props['cst'][keep_indices[4]]]}}

    # Set isotropic chemical shifts to experimental values
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], [0, 1], [43.6, 110.0])

    # Cartesian coordinates
    inter['coordinates'] = [props['std_geom'][keep_indices[1]], props['std_geom'][keep_indices[4]]]

    # Quadrupolar interaction
    inter['coupling'] = {'matrix': [[None, None], [None, None]]}
    nqi = castep2nqi(props['efg'][keep_indices[4]], 20.44e-3, 1)
    inter['coupling']['matrix'][1][1] = remtrace(nqi)

    # Experiment setup
    parameters = {
        'rate': 10000,
        'axis': [1, 1, 1],
        'max_rank': 5,
        'npoints': 128,
        'zerofill': 1024,
        'spins': ['13C'],
        'grid': 'rep_2ang_200pts_sph',
        'verbose': 0,
        'rframes': [['13C', 1], ['14N', 2]],
    }

    # Vary the field
    fields = [4.7, 9.4, 14.1]

    # Get a figure going
    kfigure()

    for m in range(len(fields)):
        # Magnet field
        sys['magnet'] = fields[m]

        # Basis set
        bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

        # Enable zero track elimination
        sys['enable'] = ['zte']

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Experiment setup, the sweep unchanged in ppm
        parameters['sweep'] = 200 * sys['magnet']
        parameters['offset'] = 43.6 * sys['magnet'] * spin('13C')[1] / (2 * np.pi * 1e6)
        parameters['rho0'] = state(spin_system, 'L+', '13C')
        parameters['coil'] = state(spin_system, 'L+', '13C')

        # Lab frame Hamiltonian, then numerical rotating frames
        fid = singlerot(spin_system, acquire, parameters, 'labframe')

        # Apodisation
        fid = apodisation(spin_system, fid, [['exp', 6]])

        # Fourier transform
        spectrum = fftshift(fft(fid, parameters['zerofill']))

        # Plotting
        plot_1d(spin_system, np.real(spectrum), parameters)

    # Legend
    klegend(['4.7 Tesla', '9.4 Tesla', '14.1 Tesla'], loc='best')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    mas_powder_gly_13c()
