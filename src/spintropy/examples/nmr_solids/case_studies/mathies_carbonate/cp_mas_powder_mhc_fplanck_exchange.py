"""
Cross-polarisation contact curve under magic angle spinning
in the presence of chemical exchange for H1, H4 and C19 in
the unit cell of monohydrocalcite. Further details in:

        https://doi.org/10.1038/s41467-023-44381-x

Translated from cp_mas_powder_mhc_fplanck_exchange.m

Calculation time: hours, much faster on a GPU.

MATLAB implementation author(s):

    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import add_citation, basis, create, singlerot, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import c2spinach, cp_contact_soft, kfigure, kxlabel, kylabel


@add_citation('Gindele2024', 'Monohydrocalcite MAS NMR simulation')
@add_citation('Huang2021', 'Shielding to chemical shift conversion')
def cp_mas_powder_mhc_fplanck_exchange():
    """CP-MAS contact curve of monohydrocalcite with exchange."""

    # 400 MHz NMR
    sys = {'magnet': 9.4}

    # Read CASTEP file
    props = c2spinach(demodata_path('magres', 'mhc.magres'))

    # Drop O and Ca atoms
    drop_mask = [s in ('O', 'Ca') for s in props['symbols']]
    keep_indices = [i for i, d in enumerate(drop_mask) if not d]

    # Two chemical endpoints: H1, H4, and C19,
    # with H1 and H4 under chemical exchange
    sys['isotopes'] = ['1H', '1H', '13C', '1H', '1H', '13C']

    # Convert shielding tensors into shift using the
    # parametrisation of Huang et al. ACIE 2021
    inter = {
        'zeeman': {
            'matrix': [
                29.25 * np.eye(3) - props['cst'][keep_indices[0]],
                29.25 * np.eye(3) - props['cst'][keep_indices[3]],
                169.86 * np.eye(3) - props['cst'][keep_indices[18]],
                29.25 * np.eye(3) - props['cst'][keep_indices[3]],
                29.25 * np.eye(3) - props['cst'][keep_indices[0]],
                169.86 * np.eye(3) - props['cst'][keep_indices[18]],
            ]
        }
    }

    # Cartesian coordinates
    inter['coordinates'] = [
        props['std_geom'][keep_indices[0]],
        props['std_geom'][keep_indices[3]],
        props['std_geom'][keep_indices[18]],
        props['std_geom'][keep_indices[3]],
        props['std_geom'][keep_indices[0]],
        props['std_geom'][keep_indices[18]],
    ]

    # Chemical kinetics endpoints and initial concentrations (arb. units)
    inter['chem'] = {'parts': [[0, 1, 2], [3, 4, 5]], 'concs': [1, 1]}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Disable start-up checks
    sys['disable'] = ['hygiene']

    # Enable zero track elimination, with optional GPU arithmetic
    sys['enable'] = ['zte']

    # sys['enable'] = ['zte', 'gpu']

    # Exchange rate constant array, Hz
    exch_rates = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]

    # Experiment setup, RF powers in Hz and the time step in seconds
    parameters = {
        'spins': ['1H', '13C'],
        'rate': 10000,
        'axis': [1, 1, 1],
        'max_rank': 7,
        'grid': 'rep_2ang_800pts_sph',
        # 5 ppm 1H, 100 ppm 13C
        'offset': [2e3, 1e4],
        'hi_pwr': 83e3,
        'cp_pwr': [60e3, 50e3],
        'nsteps': 1000,
        'timestep': 1e-5,
        'needs': ['iso_eq'],
        'verbose': 1,
    }

    # Preallocate contact curve array
    contact_curves = np.zeros((len(exch_rates), parameters['nsteps'] + 1))

    # Loop over exchange rates
    for n in range(len(exch_rates)):
        # Set the exchange rates
        inter['chem']['rates'] = exch_rates[n] * np.array([[-1, 1], [1, -1]])

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Detection state
        parameters['coil'] = state(spin_system, 'L+', '13C')

        # Simulation
        contact_curve = singlerot(spin_system, cp_contact_soft, parameters, 'nmr')

        # Store the curve, the array turning complex on a non-zero imaginary part
        # DIV: c2b97de9df44f71dcab889
        if np.any(np.imag(contact_curve)):
            contact_curves = contact_curves.astype(complex, copy=False)
        else:
            contact_curve = np.real(contact_curve)
        contact_curves[n, :] = contact_curve

    # Generate the time axis
    time_axis = np.linspace(0, parameters['timestep'] * parameters['nsteps'], parameters['nsteps'] + 1)

    # Do the plotting
    kfigure()
    for n in range(len(exch_rates)):
        plt.plot(1e3 * time_axis, np.real(contact_curves[n, :]))
    kxlabel('contact time, ms')
    kylabel(r'$^{13}$C NMR signal, a.u.')
    plt.grid(True)
    plt.legend(['10 Hz', '100 Hz', '1 kHz', '10 kHz', '100 kHz', '1 MHz'], loc='best')
    plt.show()

    spinach_capture(time_axis=time_axis, contact_curves=contact_curves)


if __name__ == '__main__':
    cp_mas_powder_mhc_fplanck_exchange()
