"""
Cross-polarization experiment between protons and 14N overtone
transition in glycine under MAS. Glycine quadrupolar tensor da-
ta comes from the paper by O'Dell and Ratcliffe:

        http://dx.doi.org/10.1016/j.cplett.2011.08.030

Hartmann-Hahn condition profile with a rough powder grid, as
a function of spinning rate and 1H RF power.

Translated from cpmas_glycine_match_2.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    m.carravetta@soton.ac.uk
    m.concistre@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    eeqq2nqi,
    kfigure,
    kxlabel,
    kylabel,
    operator,
    overtone_cp,
    parfor,
    spinach_capture,
    state,
)
from spintropy.examples.nmr_overtone.overtone_cp_intensity import overtone_cp_intensity


@add_citation('ODell2011', '14N overtone MAS NMR experiments')
def cpmas_glycine_match_2():
    """CP-MAS 14N overtone glycine HH matching vs power and spinning rate."""

    # System specification
    sys = {'magnet': 14.10220742, 'isotopes': ['14N', '1H']}
    inter = {'coupling': {'matrix': [[None, None], [None, None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(1.18e6, 0.53, 1, np.array([0, 0, 0]))
    inter['zeeman'] = {'scalar': [32.4, 0.0]}
    inter['coordinates'] = [np.array([0.00, 0.00, 0.00]), np.array([0.00, 0.00, 1.00])]

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 1000

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Magic angle
    theta = np.arctan(np.sqrt(2))

    # Spectrum setup
    parameters = {
        'max_rank': 5,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'grid': 'rep_2ang_200pts_oct',
        'npoints': 256,
        'zerofill': 256,
        'rho0': (np.cos(theta) * state(spin_system, 'Lz', '1H') + np.sin(theta) * state(spin_system, 'Lx', '1H')),
        'coil': (np.cos(theta) * state(spin_system, 'Lz', '14N') + np.sin(theta) * state(spin_system, 'Lx', '14N')),
        'Nx': (np.cos(theta) * operator(spin_system, 'Lz', '14N') + np.sin(theta) * operator(spin_system, 'Lx', '14N')),
        'Hx': (np.cos(theta) * operator(spin_system, 'Lz', '1H') + np.sin(theta) * operator(spin_system, 'Lx', '1H')),
        'spins': ['14N'],
        'method': 'average',
        'axis_units': 'kHz',
        'rf_dur': 1e-4,
    }

    # Proton RF power array
    rf_powers = np.linspace(10e3, 200e3, 50)

    # Spinning rate array
    spin_rates = np.linspace(20e3, 90e3, 50)

    # Matrix preallocation
    intensities = np.zeros((len(rf_powers), len(spin_rates)))

    # Loop over powers and spinning rates
    # DIV: 0883f73397479995fc6b60
    results = parfor(
        overtone_cp_intensity,
        range(len(rf_powers) * len(spin_rates)),
        (rf_powers, spin_rates, parameters, theta, 8e3, 4e3, spin_system, overtone_cp),
    )
    # KEEP: 6209722485e8d7bdd1302a
    intensities[:] = np.array(results).reshape(intensities.shape)

    # Plot as image
    kfigure()
    plt.imshow(
        intensities.T,
        aspect='auto',
        origin='lower',
        extent=[
            np.min(rf_powers) / 1000,
            np.max(rf_powers) / 1000,
            np.min(spin_rates) / 1000,
            np.max(spin_rates) / 1000,
        ],
    )
    kxlabel('1H nutation frequency, kHz')
    kylabel('Sample spinning rate, kHz')
    plt.colorbar()
    plt.show()

    spinach_capture(intensities=intensities)


if __name__ == '__main__':
    cpmas_glycine_match_2()
