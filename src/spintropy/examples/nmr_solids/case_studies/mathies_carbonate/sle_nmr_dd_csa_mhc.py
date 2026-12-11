"""
Water protons in the unit cell of monohydrocalcite, inc-
luding slow isotropic rotational diffusion and MAS. Fur-
ther details in:

      https://doi.org/10.1038/s41467-023-44381-x

Translated from sle_nmr_dd_csa_mhc.m

Calculation time: minutes, seconds with a GPU.

MATLAB implementation author(s):

    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt

from spintropy import add_citation, apodisation, basis, create, gridfree, plot_1d, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import c2spinach, acquire, kfigure, klegend, kylabel


@add_citation('Gindele2024', 'Monohydrocalcite MAS NMR simulation')
@add_citation('Huang2021', 'Shielding to chemical shift conversion')
def sle_nmr_dd_csa_mhc():
    """1H MAS NMR of monohydrocalcite with rotational diffusion."""

    # 400 MHz NMR
    sys = {'magnet': 9.4}

    # Read CASTEP file
    props = c2spinach(demodata_path('magres', 'mhc.magres'))

    # Drop C, O, and Ca atoms
    drop_mask = [s in ('C', 'O', 'Ca') for s in props['symbols']]
    keep_indices = [i for i, d in enumerate(drop_mask) if not d]

    # Keep two protons
    sys['isotopes'] = ['1H', '1H']

    # Convert shielding tensors into shift using the
    # parametrisation of Huang et al. ACIE 2021
    inter = {
        'zeeman': {
            'matrix': [
                29.25 * np.eye(3) - props['cst'][keep_indices[0]],
                29.25 * np.eye(3) - props['cst'][keep_indices[3]],
            ]
        }
    }

    # Get coordinates
    inter['coordinates'] = [props['std_geom'][keep_indices[0]], props['std_geom'][keep_indices[3]]]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination, with optional GPU arithmetic
    sys['enable'] = ['zte']

    # sys['enable'] = ['zte', 'gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {
        'rate': 10000,
        'axis': [1, 1, 1],
        'rho0': state(spin_system, 'L+', '1H'),
        'coil': state(spin_system, 'L+', '1H'),
        'spins': ['1H'],
        'decouple': [],
        'sweep': 120000,
        'npoints': 1024,
        'zerofill': 4096,
        'offset': 0,
    }

    # Isotropic rotational diffusion correlation times
    tau_c = 1e-6 * np.array([0.10, 1.00, 10.0, 100.0, 1000.0])

    # Wigner function ranks
    max_rank = [2, 3, 5, 7, 13]

    # Get figure going
    kfigure()

    # Loop over tau_c
    for m in range(len(tau_c)):
        # Correlation time and rank
        parameters['tau_c'] = tau_c[m]
        parameters['max_rank'] = max_rank[m]

        # Time-domain acquisition
        fid = gridfree(spin_system, acquire, parameters, 'nmr')

        # Apodisation
        fid = apodisation(spin_system, fid, [['exp', 6]])

        # Fourier transform
        spectrum = fftshift(fft(fid, parameters['zerofill']))

        # Plotting
        plot_1d(spin_system, np.real(spectrum), parameters)
        plt.ylim([-1.0, 10.0])

    # Legend and labels
    klegend(
        [
            r'$\tau_c = 10^{-7}$ s',
            r'$\tau_c = 10^{-6}$ s',
            r'$\tau_c = 10^{-5}$ s',
            r'$\tau_c = 10^{-4}$ s',
            r'$\tau_c = 10^{-3}$ s',
        ],
        loc='best',
    )
    kylabel('amplitude, a.u.')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    sle_nmr_dd_csa_mhc()
