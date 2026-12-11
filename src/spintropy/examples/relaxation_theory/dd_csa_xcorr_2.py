"""
DD-CSA cross-correlation - a reproduction of Fig 5a from the paper
by Grace and Kumar (http://dx.doi.org/10.1006/jmra.1995.1151).

Translated from dd_csa_xcorr_2.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import (
    add_citation,
    apodisation,
    assume,
    basis,
    create,
    equilibrium,
    evolution,
    frqoffset,
    g2spinach,
    gparse,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    operator,
    relaxation,
    spinach_capture,
    state,
    step,
    sweep2ticks,
)


@add_citation('Grace1995', '19F-1H dipole-CSA cross-correlation')
def dd_csa_xcorr_2():
    """DD-CSA cross-correlation reproduction of Grace and Kumar Fig 5a."""

    # Read the spin system parameters (vacuum DFT calculation)
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'fdnb.log')),
        [['H', '1H'], ['F', '19F']],
        [32.0, 270.0],
        [],
    )

    # Set up the calculation: magnet induction, proximity cutoff increased to 5 Angstrom
    sys['magnet'] = 9.4
    sys['tols'] = {'prox_cutoff': 5}

    # Rotating-frame Redfield theory, relaxing to thermal equilibrium at room temperature
    inter['relaxation'] = ['redfield']
    inter['rlx_keep'] = 'secular'
    inter['equilibrium'] = 'dibari'
    inter['temperature'] = 298
    inter['tau_c'] = [9.6e-12]

    # Complete basis set in the Liouville space formalism
    bas = {
        'formalism': 'sphten-liouv',
        'approximation': 'none',
    }

    # Proximity cut-off
    sys['tols']['prox_cutoff'] = 4.0

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set simulation parameters
    parameters = {}
    parameters['offset'] = -521
    parameters['sweep'] = 50
    parameters['npoints'] = 128
    parameters['zerofill'] = 512
    parameters['spins'] = ['19F']

    # Set the assumptions to high-field NMR
    spin_system = assume(spin_system, 'nmr')

    # Get the Hamiltonian superoperator
    L, _ = hamiltonian(spin_system)

    # Add Redfield superoperator
    L = L + 1j * relaxation(spin_system)

    # Apply the offset
    L = frqoffset(spin_system, L, parameters)

    # Get pulse operators on fluorine
    Lx = operator(spin_system, 'Lx', '19F')
    Ly = operator(spin_system, 'Ly', '19F')

    # Set detection state to L+
    coil = state(spin_system, 'L+', '19F')

    # Calculate the time step of the simulation
    timestep = 1 / parameters['sweep']

    # Compute the axis
    axis_hz = sweep2ticks(parameters['offset'], parameters['sweep'], parameters['zerofill'])

    # Set the initial state to thermal equilibrium
    H_lab, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
    rho_eq = equilibrium(spin_system, H_lab)

    # Get the figure going
    kfigure()

    # Loop over mixing times
    labels = []
    for t_mix in [0.1, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 10]:
        # Apply the inversion pulse
        rho = step(spin_system, Lx, rho_eq, np.pi)

        # Run the mixing time
        rho = evolution(spin_system, L, coil, rho, t_mix, 1, 'final')

        # Apply the detection pulse
        rho = step(spin_system, Ly, rho, np.pi / 2)

        # Run the detection period
        fid = evolution(spin_system, L, coil, rho, timestep, parameters['npoints'] - 1, 'observable')

        # Perform the Fourier transform
        spectrum = fftshift(fft(apodisation(spin_system, fid, [['exp', 6]]), parameters['zerofill']))

        # Plot the spectrum
        plt.plot(axis_hz, np.real(spectrum))
        labels.append(f'$\\tau_m = {t_mix}$ s')

    # Invert the X axis
    plt.xlim([axis_hz[-1], axis_hz[0]])
    plt.gca().xaxis.set_inverted(True)

    # Pad the vertical limits by 7% of the data range on each side
    # DIV: e2a8170a17df7576f4fde1
    plt.gca().set_ymargin(0.07)
    kgrid()
    kxlabel('19F linear frequency, Hz')
    klegend(labels)
    plt.show()

    spinach_capture(axis_hz=axis_hz, spectrum=spectrum)


if __name__ == '__main__':
    dd_csa_xcorr_2()
