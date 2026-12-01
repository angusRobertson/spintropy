"""
Parameters of the 2e1n system used for the simulations reported
in https://doi.org/10.1039/d1cp04186j

Translated from system_specification.m

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation


@add_citation('Concilio2022', 'J-driven DNP in solution')
def system_specification():
    """Returns sys, inter, bas, and parameters dicts for the
    two-electron one-nucleus JDNP system."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['1H', 'E', 'E']

    # Nuclear chemical shift tensor and electron g-tensors - axial along Z
    inter = {}
    inter['zeeman'] = {
        'matrix': [
            np.diag([5, 10, 20]),  # ppm
            np.diag([2.0032, 2.0032, 2.0026]),  # g-tensor
            np.diag([2.0032, 2.0032, 2.0026]),  # g-tensor
        ]
    }

    # Set coordinates
    inter['coordinates'] = [np.array([-3.00, 0.50, 1.30]), np.array([0.00, 0.00, -9.37]), np.array([0.00, 0.00, +9.37])]

    # Empty scalar coupling array
    inter['coupling'] = {'scalar': [[None, None, None], [None, None, None], [None, None, None]]}

    # Relaxation theory
    inter['relaxation'] = ['redfield', 'SRFK']
    inter['equilibrium'] = 'dibari'
    inter['rlx_keep'] = 'labframe'
    inter['temperature'] = 298
    inter['tau_c'] = [500e-12]
    inter['srfk_tau_c'] = [[1.0, 1e-12]]
    inter['srfk_mdepth'] = [[None, None, None], [None, None, 3e9], [None, None, None]]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Tolerance settings
    sys['tols'] = {'rlx_integration': 1e-10}
    sys['disable'] = ['hygiene']
    sys['output'] = 'hush'

    # Reference g-factors
    parameters = {}
    parameters['g_ref'] = 2.00231930436256
    parameters['g_trityl'] = np.mean(np.diag(inter['zeeman']['matrix'][1]))

    return sys, inter, bas, parameters
