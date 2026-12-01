"""
Relaxation analysis for strychnine, dipolar processes only.

Translated from t1t2_strychnine.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from spintropy import basis, create, relaxan, spinach_capture, strychnine


def t1t2_strychnine():
    """Relaxation analysis for strychnine."""

    # Spin system properties
    sys, inter = strychnine(['1H'])

    # Magnet field
    sys['magnet'] = 5.9

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'connectivity': 'scalar_couplings', 'prox_level': 3}

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'kite'
    inter['tau_c'] = [200e-12]

    # Distance cut-off
    sys['tols'] = {'prox_cutoff': 4.0}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relaxation analysis
    # DIV: e5fed4570665c862a88b7b
    r1, r2, _, _, _ = relaxan(spin_system)

    spinach_capture(r1=r1, r2=r2)


if __name__ == '__main__':
    t1t2_strychnine()
