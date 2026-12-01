"""
Singlet yield anisotropy calculation for a model radical pair
reaction, Haberkorn recombination model.

Run time: minutes on NVidia Titan V card, hours on CPU.

Translated from singlet_yield_anisotropy_3.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    h.j.hogben@chem.ox.ac.uk
    peter.hore@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import basis, create, kfigure, kgrid, kxlabel, kylabel, mt2hz, powder, rydmr, spinach_capture


def singlet_yield_anisotropy_3():
    """Singlet yield anisotropy with Haberkorn recombination model."""

    # Earth field
    sys = {'magnet': 50e-6}

    # Isotopes
    sys['isotopes'] = ['E', 'E', '14N', '14N', '1H', '1H', '1H']

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': 5}

    # Hyperfine coupling tensors
    n = 7
    inter = {'coupling': {'matrix': [[None] * n for _ in range(n)]}}
    inter['coupling']['matrix'][0][2] = mt2hz(
        np.array([[-0.0989, 0.0039, 0.0000], [0.0039, -0.0989, 0.0000], [0.0000, 0.0000, 1.7569]])
    )
    inter['coupling']['matrix'][1][3] = mt2hz(
        np.array([[-0.0336, 0.0924, -0.1354], [0.0924, 0.3303, -0.5318], [-0.1354, -0.5318, 0.6680]])
    )
    inter['coupling']['matrix'][1][4] = mt2hz(
        np.array([[-0.9920, -0.2091, -0.2003], [-0.2091, -0.2631, 0.2803], [-0.2003, 0.2803, -0.5398]])
    )
    inter['coupling']['matrix'][1][5] = mt2hz(
        np.array([[-0.9920, -0.2091, -0.2003], [-0.2091, -0.2631, 0.2803], [-0.2003, 0.2803, -0.5398]])
    )
    inter['coupling']['matrix'][1][6] = mt2hz(
        np.array([[-0.9920, -0.2091, -0.2003], [-0.2091, -0.2631, 0.2803], [-0.2003, 0.2803, -0.5398]])
    )

    # Zeeman interactions
    inter['zeeman'] = {'scalar': [2.0023, 2.0025, 0, 0, 0, 0, 0]}

    # Kinetics parameters
    inter['chem'] = {'rp_theory': 'haberkorn', 'rp_electrons': [1, 2], 'rp_rates': [1e6, 1e6]}

    # Sequence parameters
    parameters = {}
    parameters['grid'] = 'leb_1ang_rank_63'
    parameters['spins'] = ['E']
    parameters['tol'] = 1e-2
    parameters['verbose'] = 0
    parameters['sum_up'] = 0

    # Enable GPU arithmetic (uncomment if GPU is available)
    # sys['enable'] = ['gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Run a simulation
    yields = powder(spin_system, rydmr, parameters, 'labframe')
    grid = parameters['sph_grid']

    # Do the plotting
    kfigure()
    plt.plot(grid['betas'], np.array(yields))
    kxlabel('beta spherical angle, radians')
    kylabel('singlet yield')
    kgrid()
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        grid_betas=grid['betas'],
        yields_1=yields[0],
        yields_2=yields[1],
        yields_3=yields[2],
        yields_4=yields[3],
        yields_5=yields[4],
        yields_6=yields[5],
        yields_7=yields[6],
        yields_8=yields[7],
        yields_9=yields[8],
        yields_10=yields[9],
        yields_11=yields[10],
        yields_12=yields[11],
        yields_13=yields[12],
        yields_14=yields[13],
        yields_15=yields[14],
        yields_16=yields[15],
        yields_17=yields[16],
        yields_18=yields[17],
        yields_19=yields[18],
        yields_20=yields[19],
        yields_21=yields[20],
        yields_22=yields[21],
        yields_23=yields[22],
        yields_24=yields[23],
        yields_25=yields[24],
        yields_26=yields[25],
        yields_27=yields[26],
        yields_28=yields[27],
        yields_29=yields[28],
        yields_30=yields[29],
        yields_31=yields[30],
        yields_32=yields[31],
    )


if __name__ == '__main__':
    singlet_yield_anisotropy_3()
