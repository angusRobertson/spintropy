"""
Ramsey shifts of other spins under an off-resonant drive. A proton
channel drives a three-spin system in which 13C and 15N are far off
resonance: each of their Zeeman frequencies shifts by

            delta_n=w_n*w1n^2/(w_n^2-w_c^2)

where w_n is the signed Zeeman frequency of the nucleus, w_c is the
signed carrier frequency, and w1n is the drive amplitude scaled by
the ratio of the magnetogyric ratios. The negative magnetogyric
ratio of 15N makes its shift precess the opposite way to 13C. The
accumulated phases of the off-resonant nuclei are compared with the
analytic formula, and the quadratic scaling of the shift in the
drive amplitude and its inverse scaling in the magnet field are
demonstrated.

Translated from ramsey_shifts.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import basis, create, ensemble, operator, optimcon, spinach_capture, state


def ramsey_shifts():
    """Ramsey shifts of off-resonant nuclei under a proton drive."""

    # Off-resonant nucleus phases at the base amplitude and field
    ph_c, ph_n, ph_ca, ph_na = _shift_phases(14.1, 2 * np.pi * 25e3)
    # DIV: ca6a5faf5e08b92391716f
    print(f'13C phase: {ph_c:.9f} rad, analytic {ph_ca:.9f} rad')
    print(f'15N phase: {ph_n:.9f} rad, analytic {ph_na:.9f} rad')

    # Check the phases and the sign flip
    if abs(ph_c - ph_ca) / abs(ph_ca) > 1e-6:
        raise RuntimeError('13C phase disagrees with the Ramsey formula.')
    if abs(ph_n - ph_na) / abs(ph_na) > 1e-6:
        raise RuntimeError('15N phase disagrees with the Ramsey formula.')
    if np.sign(ph_c) == np.sign(ph_n):
        raise RuntimeError('15N shift must precess opposite to 13C.')
    print('phases match the Ramsey formula, sign flip confirmed')

    # Quadratic scaling in the drive amplitude
    ph_c2, _, _, _ = _shift_phases(14.1, 2 * np.pi * 50e3)
    print(f'amplitude doubling phase ratio: {ph_c2 / ph_c:.8f} (analytic: 4)')
    if abs(ph_c2 / ph_c - 4) > 1e-5:
        raise RuntimeError('Ramsey shift is not quadratic in the drive amplitude.')

    # Inverse scaling in the magnet field
    ph_ch, _, _, _ = _shift_phases(14.1 / 2, 2 * np.pi * 25e3)
    print(f'field halving phase ratio: {ph_ch / ph_c:.8f} (analytic: 2)')
    if abs(ph_ch / ph_c - 2) > 1e-5:
        raise RuntimeError('Ramsey shift is not inverse in the magnet field.')
    print('Ramsey shift physics confirmed')

    # DIV: 9a45cefb1288ab2ad5c0f0
    spinach_capture(ph_c=ph_c, ph_ca=ph_ca, ph_n=ph_n, ph_na=ph_na, ph_c2=ph_c2, ph_ch=ph_ch)


# Phases accumulated by the off-resonant nuclei under a proton drive
def _shift_phases(b_field, amp):
    """Phases accumulated by the off-resonant nuclei under a proton drive."""

    # Three-spin system with two off-resonant isotopes
    sys = {}
    sys['magnet'] = b_field
    sys['isotopes'] = ['1H', '13C', '15N']
    sys['output'] = 'hush'
    inter = {}
    inter['zeeman'] = {'scalar': [0.0, 0.0, 0.0]}
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)
    dim = spin_system['bas']['basis'].shape[0]

    # Transverse magnetisation of the off-resonant nuclei
    rho_c = state(spin_system, ['L+'], [1])
    rho_c = rho_c / np.linalg.norm(rho_c.toarray(), 2)
    rho_n = state(spin_system, ['L+'], [2])
    rho_n = rho_n / np.linalg.norm(rho_n.toarray(), 2)
    rho_init = (rho_c + rho_n) / np.linalg.norm((rho_c + rho_n).toarray(), 2)

    # Constant proton drive for twenty milliseconds
    t_tot = 0.02
    ctrl = {}
    ctrl['drifts'] = [[sps.csc_matrix((dim, dim))]]
    ctrl['operators'] = [operator(spin_system, 'Lx', '1H'), operator(spin_system, 'Ly', '1H')]
    ctrl['isotopes'] = ['1H']
    ctrl['channels'] = [1, 1]
    ctrl['rho_init'] = [rho_init]
    ctrl['rho_targ'] = [rho_init]
    ctrl['pwr_levels'] = amp
    ctrl['pulse_dt'] = (t_tot / 50) * np.ones(50)
    ctrl['method'] = 'lbfgs'
    ctrl['fidelity'] = 'real'
    ctrl['integrator'] = 'rectangle'
    ctrl['bsiegert'] = True
    spin_system = optimcon(spin_system, ctrl)
    spin_system['control']['return_traj'] = True
    traj, _, _, _ = ensemble(np.vstack([np.ones(50), np.zeros(50)]), spin_system)

    # Accumulated phases of the off-resonant nuclei
    # DIV: 9093a152dc48604eec810e
    ph_c = np.angle(np.vdot(rho_c.toarray().ravel(), traj[0]['forward'][:, -1]))
    ph_n = np.angle(np.vdot(rho_n.toarray().ravel(), traj[0]['forward'][:, -1]))

    # Analytic Ramsey phases
    gam = spin_system['inter']['gammas']
    bfrq = spin_system['inter']['basefrqs']
    wc = bfrq[0]
    delta_c = (gam[1] / gam[0]) ** 2 * amp**2 * bfrq[1] / (bfrq[1] ** 2 - wc**2)
    delta_n = (gam[2] / gam[0]) ** 2 * amp**2 * bfrq[2] / (bfrq[2] ** 2 - wc**2)
    ph_ca = np.angle(np.exp(-1j * delta_c * t_tot))
    ph_na = np.angle(np.exp(-1j * delta_n * t_tot))

    return ph_c, ph_n, ph_ca, ph_na


if __name__ == '__main__':
    ramsey_shifts()
