"""
Mims ENDOR pulse sequence on BDPA with ideal electron pulses,
reproducing Figure 10 from

          https://doi.org/10.1007/s00723-020-01269-z

Translated from endor_mims_bdpa.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    annemarie.kehl@mpinat.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    endor_mims_ideal,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    powder,
    spin,
    spinach_capture,
)


@add_citation('Annino2020', 'Mims ENDOR with intra-cavity coil')
def endor_mims_bdpa():
    """Mims ENDOR pulse sequence on BDPA with ideal electron pulses."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['E', '1H', '1H']

    # Magnet field
    sys['magnet'] = 3.35

    # Interactions
    inter = {}
    inter['zeeman'] = {'matrix': [None, None, None]}
    inter['zeeman']['matrix'][0] = np.array(
        [[2.00263, 0.00000, 0.00000], [0.00000, 2.00260, 0.00000], [0.00000, 0.00000, 2.00257]]
    )
    inter['coupling'] = {'matrix': [[None, None, None], [None, None, None], [None, None, None]]}
    inter['coupling']['matrix'][0][1] = np.array([[7.70, 0.00, 0.00], [0.00, 5.30, 0.00], [0.00, 0.00, 2.00]]) * 1e6
    inter['coupling']['matrix'][0][2] = np.array([[1.00, 0.00, 0.00], [0.00, 1.00, 0.00], [0.00, 0.00, 1.26]]) * 1e6

    # Relaxation theory
    inter['relaxation'] = ['t1_t2']
    inter['r1_rates'] = [1e3, 1e4, 1e4]
    inter['r2_rates'] = [1e1, 1e2, 1e2]
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'diagonal'

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters, n_dur is the duration of the nuclear pi pulse
    parameters = {}
    parameters['spins'] = ['E']
    parameters['electrons'] = 0
    parameters['nuclei'] = [1, 2]
    parameters['tau'] = 200e-9
    parameters['n_dur'] = 50e-6
    parameters['rf_b1_field'] = -np.pi / (parameters['n_dur'] * spin('1H')[1])
    parameters['n_frq'] = np.linspace(138e6, 148e6, 100)
    parameters['n_rnk'] = 2
    parameters['grid'] = 'rep_2ang_400pts_sph'

    # Simulation
    answer = powder(spin_system, endor_mims_ideal, parameters, 'esr')

    # Plotting
    kfigure()
    plt.plot(1e-6 * parameters['n_frq'], np.abs(answer))
    kgrid()
    kylabel('abs. intensity, a.u.')
    plt.gca().set_xmargin(0.0)
    kxlabel('Lab frame nuclear frequency, MHz')
    plt.show()

    spinach_capture(answer=answer)


if __name__ == '__main__':
    endor_mims_bdpa()
