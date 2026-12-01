"""
Two-pulse echo-detected frequency-swept EPR spectra of the P1 sub-
stitutional nitrogen defect in diamond, static and under magic ang-
le spinning, after Figure 1a of Khamrui et al., J. Phys. Chem. Lett.
2026, <https://doi.org/10.1021/acs.jpclett.6c02108>: 400 ns long
pulses with 416 kHz nutation frequency, 300 ns interpulse delay, at
6.9 T, static and at 10, 25, and 37 kHz MAS. The carrier is stepped
across the spectrum and the integrated echo is recorded at each fre-
quency, with the spectra normalised to the static one.

The 14N hyperfine coupling (dipolar part 10.9 MHz) makes the two outer
lines dephase under spinning as their resonance frequencies move during
the sequence, whereas the central line survives. Compared to the paper's
own simulation, the static outer edges here are weaker (0.2 of the cent-
ral peak against 0.4) and the central line dephases less (0.8 at 37 kHz).

The Hamiltonian rotor stack built by singlerot in Hilbert space is
stepped through by echo_sweep, which averages over the rotor phase
at the start of the sequence and keeps the electron coherence path-
way (-1 after the first pulse, +1 after the second) in place of the
phase cycle. All P1 centre tensors are axial and coaxial, a two-
angle powder grid is therefore sufficient. Relaxation is not inclu-
ded: with T2 long against the echo window, it scales the four spec-
tra by nearly the same factor, which the normalisation removes. The
rotor rank is set so that the rotor phase resolution of the stack
matches the 5 ns time step at 37 kHz.

Translated from mas_diamond_p1.m

Calculation time: hours on a 256-core node.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    diamond_p1,
    echo_sweep,
    kfigure,
    klegend,
    kylabel,
    plot_1d,
    singlerot,
    spinach_capture,
    state,
)


@add_citation('Khamrui2026', 'MAS EPR spin dynamics in diamond')
def mas_diamond_p1():
    """Echo-detected frequency-swept EPR of the P1 centre in diamond, static and under MAS."""

    # P1 centre parameters
    p1_params = {}
    p1_params['orientation'] = '111'
    p1_params['nitrogen'] = '14N'

    # Build the spin system
    sys, inter = diamond_p1(p1_params)

    # Magnet field, central line at 193.797 GHz
    sys['magnet'] = 6.9156

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Rotor parameters
    parameters = {}
    parameters['axis'] = [1, 1, 1]
    parameters['max_rank'] = 2700

    # Sequence parameters
    parameters['spins'] = ['E']
    parameters['rho0'] = state(spin_system, 'Lz', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['pulse_dur'] = 400e-9
    parameters['pulse_frq'] = 416e3
    parameters['tau'] = 300e-9
    parameters['echo_win'] = 1.0e-6
    parameters['timestep'] = 5e-9
    parameters['nphases'] = 100
    parameters['offset'] = 0
    parameters['sweep'] = 3e8
    parameters['npoints'] = 601
    parameters['zerofill'] = 601
    parameters['grid'] = 'rep_2ang_400pts_sph'
    parameters['axis_units'] = 'GHz-labframe'
    parameters['verbose'] = 0

    # Spinning rates
    rates = np.array([0, 10e3, 25e3, 37e3])

    # Simulation
    spectra = np.zeros((parameters['npoints'], rates.size))
    for n in range(rates.size):
        parameters['rate'] = rates[n]
        spectra[:, n] = np.abs(singlerot(spin_system, echo_sweep, parameters, 'esr'))

    # Normalisation to the static spectrum
    spectra = spectra / np.max(spectra[:, 0])

    # Plotting
    kfigure()
    for n in range(rates.size):
        plot_1d(spin_system, spectra[:, n], parameters)
    klegend(['static', '10 kHz MAS', '25 kHz MAS', '37 kHz MAS'], loc='upper right')
    kylabel('echo intensity, a.u.')
    plt.show()

    spinach_capture(spectra=spectra)


if __name__ == '__main__':
    mas_diamond_p1()
