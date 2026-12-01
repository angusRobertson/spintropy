"""
Field dependence of the coupling factor between 13C of CHCl3 and the
electron spin of a nitroxide radical. Further particulars here:

            https://doi.org/10.1016/j.jmro.2022.100040

Experimental data from:

              https://doi.org/10.1002/anie.201811892

Translated from scalar_dnp.m

Calculation time: seconds

MATLAB implementation author(s):

    tomas.orlando@mpinat.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import add_citation, kfigure, kgrid, kxlabel, kylabel, parfor, spinach_capture
from spintropy.examples.dnp_liq.sdnp.field_rlx_rates import field_rlx_rates


@add_citation('Orlando2022', 'Scalar relaxation in 13C liquid DNP')
@add_citation('Orlando2019', 'Liquid-state scalar 13C DNP')
def scalar_dnp():
    """Field dependence of the scalar DNP coupling factor."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['E', '13C']

    # Coordinates for dipolar Redfield
    inter = {}
    inter['coordinates'] = [
        np.array([0.0, 0.0, 0.0]),  # Angstrom
        np.array([0.0, 0.0, 3.1]),  # Angstrom
    ]

    # Zeeman interactions for CSA/g-aniso Redfield
    inter['zeeman'] = {
        'eigs': [
            [2.0029, 2.0065, 2.0098],  # Bohr magneton units
            [100, 120, 120],  # ppm
        ],
        'euler': [
            [0, 0, 0],  # radians
            [0, 0, 0],  # radians
        ],
    }

    # Static hyperfine coupling
    inter['coupling'] = {
        'scalar': [
            [None, 2e6],  # Hz
            [None, None],
        ]
    }

    # Formalism and approximation
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theories
    inter['relaxation'] = ['SRFK', 'redfield', 't1_t2']

    # Electron R1 and R2 for empirical T1/T2, Hz: T1 of 500 ns, T2 of 200 ns
    inter['r1_rates'] = [2e6, None]
    inter['r2_rates'] = [5e6, None]

    # Nuclear R1 and R2 for empirical T1/T2, Hz: T1 of 4 s, T2 of 1/3 s
    inter['r1_rates'][1] = 0.25
    inter['r2_rates'][1] = 3.00

    # Correlation time for rotational Redfield, seconds
    inter['tau_c'] = [30e-12]

    # Parameters of scalar collisional Redfield
    inter['srfk_tau_c'] = [
        [0.62, 30.0e-12],  # [weight, tau_c]
        [0.38, 0.80e-12],  # [weight, tau_c]
    ]
    inter['srfk_mdepth'] = [
        [None, 3.6e6],  # Hz
        [None, None],
    ]

    # Temperature and thermalisation
    inter['temperature'] = 298
    inter['equilibrium'] = 'dibari'

    # Secular approximation
    inter['rlx_keep'] = 'secular'

    # Magnetic field axis
    b_vector = np.concatenate([np.logspace(-2, 1, 30), np.array([15, 20, 25, 30])])

    # Prevent excessive output
    sys['disable'] = ['hygiene']
    sys['output'] = 'hush'

    # Preallocate arrays
    Rx = np.zeros(len(b_vector))
    R1n = np.zeros(len(b_vector))

    # Loop over magnet fields
    rates = parfor(field_rlx_rates, range(len(b_vector)), (sys, b_vector, inter, bas))

    # Split the sliced output variables
    # KEEP: 666b4aa496b05d08d52a6e
    R1n[:] = [rate[0] for rate in rates]
    Rx[:] = [rate[1] for rate in rates]

    # Compute DNP coupling factor
    sigma_over_R1 = Rx / R1n

    # Experimental data
    expt_data = np.array([[0.34, -0.84], [1.20, -0.48], [3.40, -0.37], [9.40, -0.16]])

    # Plotting
    kfigure()
    ax = plt.gca()
    ax.plot(b_vector, sigma_over_R1, 'b-', label='simulation')
    ax.plot(expt_data[:, 0], expt_data[:, 1], 'ro', label='experiment')
    ax.set_xscale('log')
    kxlabel('Magnetic field / Tesla', ax=ax)
    kylabel('NOE coupling factor Rx/R1n', ax=ax)
    kgrid(ax=ax)
    ax.set_xlim([1e-2, 30])
    ax.set_ylim([-1, 0])
    ax.legend(loc='best')
    plt.show()

    spinach_capture(b_vector=b_vector, sigma_over_R1=sigma_over_R1, expt_data=expt_data)


if __name__ == '__main__':
    scalar_dnp()
