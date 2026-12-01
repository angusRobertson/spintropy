"""
A hole burning simulation for a gadolinium ion. The soft pulse is
simulated using Fokker-Planck formalism. Zero-field splitting dis-
ribution is sampled using the statistical parameters reported in
Figure 5 of Raitsimring et al, App. Mag. Res. 28, 281-295 (2005).
A numerical powder grid and numerical second-order rotating frame
transformation are used.

Note: non-central transition Gd(III) holes are very shallow.

Translated from holeburn_gd_dota_powder.m

Calculation time: minutes

MATLAB implementation author(s):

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
    holeburn,
    kfigure,
    plot_1d,
    powder,
    spinach_capture,
    state,
    zfs2mat,
    zfs_sampling,
)


@add_citation('Raitsimring2005', 'Gd3+ complex zero-field splitting parameters')
def holeburn_gd_dota_powder():
    """Hole burning simulation for a gadolinium ion with ZFS distribution."""

    # Initialize the spectra
    spectrum_a = np.zeros(2048, dtype=complex)
    spectrum_b = np.zeros(2048, dtype=complex)

    # Get the sampling
    D, E, W = zfs_sampling(30, 5, 1e-2)

    # Get the figure going
    kfigure()

    # Loop over ZFS distribution
    for n in range(len(W)):
        # Spin system parameters
        sys = {}
        sys['magnet'] = 3.5
        sys['isotopes'] = ['E8']
        inter = {}
        inter['zeeman'] = {'scalar': [2.002319]}
        inter['coupling'] = {'matrix': [[None]]}
        inter['coupling']['matrix'][0][0] = 0.56e9 * zfs2mat(D[n], E[n], 0, 0, 0)

        # Basis set
        bas = {}
        bas['formalism'] = 'sphten-liouv'
        bas['approximation'] = 'none'
        bas['projections'] = [list(range(-3, 4))]

        # Disable trajectory-level SSR algorithms
        sys['disable'] = ['trajlevel']

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Sequence parameters
        parameters = {}
        parameters['spins'] = ['E8']
        parameters['rho0'] = state(spin_system, 'Lz', 'E8')
        parameters['coil'] = state(spin_system, 'L+', 'E8')
        parameters['decouple'] = []
        parameters['offset'] = 0
        parameters['sweep'] = 0.8e10
        parameters['npoints'] = 512
        parameters['zerofill'] = 2048
        parameters['axis_units'] = 'GHz'
        parameters['grid'] = 'rep_2ang_400pts_sph'
        parameters['derivative'] = 0
        parameters['invert_axis'] = 0
        parameters['rframes'] = [['E8', 2]]
        parameters['verbose'] = 0

        # Soft pulse parameters
        parameters['pulse_rnk'] = 2
        parameters['pulse_phi'] = -np.pi / 2
        parameters['pulse_frq'] = -0.5e9
        parameters['pulse_dur'] = 50.0e-9
        parameters['method'] = 'expm'

        # Simulation A
        parameters['pulse_pwr'] = 0
        fid_a = powder(spin_system, holeburn, parameters, 'labframe')

        # Simulation B
        parameters['pulse_pwr'] = 2 * np.pi * 1e7
        fid_b = powder(spin_system, holeburn, parameters, 'labframe')

        # Apodisation
        fid_a = apodisation(spin_system, fid_a, [['exp', 10]])
        fid_b = apodisation(spin_system, fid_b, [['exp', 10]])

        # Fourier transform and addition
        spectrum_a = spectrum_a + W[n] * fftshift(fft(fid_a, parameters['zerofill']))
        spectrum_b = spectrum_b + W[n] * fftshift(fft(fid_b, parameters['zerofill']))

        # Plotting
        plt.cla()
        plot_1d(spin_system, np.real(spectrum_a), parameters, 'r-')
        plot_1d(spin_system, np.real(spectrum_b), parameters, 'b-')
        plt.draw()
        plt.pause(0.01)

    plt.show()

    spinach_capture(spectrum_a=spectrum_a, spectrum_b=spectrum_b)


if __name__ == '__main__':
    holeburn_gd_dota_powder()
