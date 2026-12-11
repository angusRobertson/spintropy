"""
Cross-polarization experiment between protons and 14N overtone
transition in N-acetylvaline under MAS, computed using Fokker-
Planck formalism. Valine quadrupolar tensor data comes from:

           http://dx.doi.org/10.1039/c4cp03994g

Hartmann-Hahn condition profile with a rough powder grid, as a
function of 1H RF power and spinning rate.

Translated from cpmas_valine_match_2.m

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


@add_citation('Haies2015a', '14N overtone NMR quadrupolar parameters')
def cpmas_valine_match_2():
    """CP-MAS 14N overtone valine HH matching vs power and spinning rate."""

    # System specification
    sys = {'magnet': 14.10220742, 'isotopes': ['14N', '1H']}
    inter = {'coupling': {'matrix': [[None, None], [None, None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(3.21e6, 0.27, 1, np.array([0, 0, 0]))
    inter['zeeman'] = {
        'eigs': [[57.5, 81.0, 227.0], [0, 0, 0]],
        'euler': [(np.array([-90, -90, -17]) * (np.pi / 180)).tolist(), [0, 0, 0]],
    }
    inter['coordinates'] = [np.array([0.00, 0.00, 0.00]), np.array([1.00, 0.00, 0.00])]

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 10000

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
    # DIV: 4945d2119d2fe03373044c
    results = parfor(
        overtone_cp_intensity,
        range(len(rf_powers) * len(spin_rates)),
        (rf_powers, spin_rates, parameters, theta, 46.30e3, 15e3, spin_system, overtone_cp),
    )
    # KEEP: 1f8b4c900b5ce6392214f2
    intensities[:] = np.array(results).reshape(intensities.shape)

    # Plot as image
    kfigure()
    plt.imshow(
        intensities.T,
        aspect='auto',
        origin='lower',
        extent=[np.min(rf_powers), np.max(rf_powers), np.min(spin_rates), np.max(spin_rates)],
    )
    kxlabel('1H RF power, Hz')
    kylabel('Sample spinning rate, Hz')
    plt.colorbar()
    plt.show()

    spinach_capture(intensities=intensities)


if __name__ == '__main__':
    cpmas_valine_match_2()
