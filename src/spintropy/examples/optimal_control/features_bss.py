"""
Optimal control pulse optimisation with Bloch-Siegert shift corrections
switched on. A single proton with a Larmor frequency of 1 MHz is driven
at a significant fraction of its Larmor frequency -- a regime where the
counter-rotating component of the control field shifts the resonance ap-
preciably. A 90-degree pulse is optimised using LBFGS-GRAPE algorithm.
For comparison, the same pulse is also optimised with the corrections
switched off and then evaluated in the corrected model.

Note: the offset ensemble is deliberately applied through a transverse
Lx operator rather than the usual Lz. The resulting static transverse
fields of up to half the drive amplitude stress the Bloch-Siegert
corrections much harder than resonance offsets would: the fidelity gap
between the corrected and the uncorrected pulse is about six times
larger than with an Lz offset ensemble.

Translated from features_bss.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=features_bss.m

"""

import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import norm as spnorm

from spintropy import (
    basis,
    create,
    ensemble,
    fmaxnewton,
    grape_xy,
    operator,
    optimcon,
    report,
    spin,
    spinach_capture,
    state,
)


def features_bss():
    """LBFGS-GRAPE optimisation with and without Bloch-Siegert corrections."""

    # Larmor frequency of 1 MHz
    # DIV: ef261092270379da2bd953
    _, gamma_1H, _ = spin('1H')
    sys = {'magnet': 2 * np.pi * 1e6 / gamma_1H}

    # Spin system
    sys['isotopes'] = ['1H']

    # Chemical shifts, ppm
    inter = {'zeeman': {'scalar': [0.0]}}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up and normalise the initial state
    rho_init = state(spin_system, ['Lz'], [0])
    rho_init = rho_init / spnorm(rho_init)

    # Set up and normalise the target state
    rho_targ = state(spin_system, ['Lx'], [0])
    rho_targ = rho_targ / spnorm(rho_targ)

    # Drift Liouvillian is zero on resonance
    dim = spin_system['bas']['basis'].shape[0]

    # Control parameters
    control = {}
    # DIV: 870f4b15065de40336e86d
    control['drifts'] = [[sps.csc_matrix((dim, dim))]]
    control['operators'] = [operator(spin_system, 'Lx', '1H'), operator(spin_system, 'Ly', '1H')]

    # Deliberately transverse (Lx) offset ensemble, see the header note
    control['off_ops'] = [operator(spin_system, 'Lx', '1H')]
    control['offsets'] = [np.linspace(-1e5, 1e5, 11)]
    control['isotopes'] = ['1H']
    control['channels'] = [1, 1]
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]
    control['pwr_levels'] = 0.2 * abs(spin_system['inter']['basefrqs'][0])
    control['pulse_dt'] = (8.0 * np.pi / control['pwr_levels'] / 50) * np.ones(50)
    control['method'] = 'lbfgs'
    control['fidelity'] = 'real'
    control['max_iter'] = 100

    # Deterministic initial guess
    guess = np.vstack([np.linspace(0.1, 0.5, 50), 0.05 * np.ones(50)])

    # Optimisation
    control['bsiegert'] = True
    spin_system = optimcon(spin_system, control)
    pulse, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Corrected pulse in the corrected model
    _, fid_corr, _, _ = ensemble(pulse, spin_system)

    # Optimisation
    control['bsiegert'] = False
    spin_system = optimcon(spin_system, control)
    pulse_off, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Uncorrected pulse in the corrected model
    control['bsiegert'] = True
    spin_system = optimcon(spin_system, control)
    _, fid_off, _, _ = ensemble(pulse_off, spin_system)

    # Report the results
    # DIV: 88f4daacf9cfd0e26a1506
    report(spin_system, '---------------')
    report(spin_system, f'corrected pulse, corrected model:   {fid_corr:.6f}')
    report(spin_system, f'uncorrected pulse, corrected model: {fid_off:.6f}')

    spinach_capture(fid_corr=fid_corr, fid_off=fid_off)


if __name__ == '__main__':
    features_bss()
