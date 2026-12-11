"""
Transverse relaxation rate as a function of the applied magnetic
field in a 3-fluorotyrosine labelled protein. The fluorine atom
and its directly bonded carbon are included. Analytical calcula-
tions broken down by mechanism.

Translated from trosy_fluorine_sym.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import (
    g2spinach,
    gparse,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    rlx_dd_csa,
    spin,
    spinach_capture,
)


def trosy_fluorine_sym():
    """Fluorine TROSY relaxation rate vs magnetic field (analytical)."""

    # Read 3-fluorotyrosine DFT calculation
    _, inter_dft = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', '3_fluoro_tyr.log')),
        [['C', '13C'], ['F', '19F']],
        [186.38, 192.97],
    )

    # Extract coordinates and CSAs
    ZF = inter_dft['zeeman']['matrix'][7]
    ZC = inter_dft['zeeman']['matrix'][6]
    RF = inter_dft['coordinates'][7]
    RC = inter_dft['coordinates'][6]

    # Magnetic field grid
    lin_freq = np.linspace(200, 800, 20)
    _, gamma_H, _ = spin('1H')
    B0 = 2 * np.pi * lin_freq * 1e6 / gamma_H

    # Preallocate arrays
    r2c = np.zeros(len(B0))
    r2f = np.zeros(len(B0))
    f_bro = np.zeros(len(B0))
    f_nar = np.zeros(len(B0))
    c_bro = np.zeros(len(B0))
    c_nar = np.zeros(len(B0))
    c_tro_dd = np.zeros(len(B0))
    c_tro_csa = np.zeros(len(B0))
    c_tro_xc = np.zeros(len(B0))

    # Loop over magnetic fields
    for n in range(len(B0)):
        # Call the analytical function
        F, C, _ = rlx_dd_csa(B0[n], 25e-9, ['19F', '13C'], [ZF, ZC], [RF, RC])

        # Relaxation rates
        r2c[n] = C['r2']['total']
        r2f[n] = F['r2']['total']
        f_bro[n] = F['trosy']['total_bro']
        f_nar[n] = F['trosy']['total_nar']
        c_bro[n] = C['trosy']['total_bro']
        c_nar[n] = C['trosy']['total_nar']

        # Mechanisms for 13C
        c_tro_dd[n] = C['trosy']['dd']
        c_tro_csa[n] = C['trosy']['csa']
        c_tro_xc[n] = C['trosy']['xc']

    # Plotting - Fluorine TROSY
    kfigure()
    plt.plot(lin_freq, f_bro)
    plt.plot(lin_freq, r2f)
    plt.plot(lin_freq, f_nar)
    plt.ylim([0, 1200])

    # Labels, grid, legend and title
    kxlabel('Proton Larmor frequency, MHz')
    kgrid()
    kylabel('Relaxation matrix element, Hz')
    klegend(['TROSY, broad', '$R_2$ relax. rate', 'TROSY, narrow'], loc='best', fontsize=12)
    ktitle('3-fluoro-Tyr, $^{19}$F TROSY line relaxation rates')

    # Plotting - Carbon TROSY
    kfigure()
    plt.plot(lin_freq, c_bro)
    plt.plot(lin_freq, r2c)
    plt.plot(lin_freq, c_nar)
    plt.ylim([0, 140])

    # Labels, grid, legend and title
    kxlabel('Proton Larmor frequency, MHz')
    kgrid()
    kylabel('Relaxation matrix element, Hz')
    # DIV: f61a72c30e3acfd9bacbed
    klegend(['TROSY, broad', '$R_2$ relax. rate', 'TROSY, narrow'], loc='best', fontsize=12)
    ktitle('3-fluoro-Tyr, $^{13}$C TROSY line relaxation rates')

    # TROSY rate by mechanism
    kfigure()

    # Bars 0.8 of the field step wide, stacked above and below zero
    bar_width = 0.8 * np.min(np.diff(lin_freq))
    plt.bar(lin_freq, c_tro_dd, width=bar_width)
    plt.bar(lin_freq, c_tro_csa, width=bar_width, bottom=c_tro_dd)
    plt.bar(lin_freq, -np.abs(c_tro_xc), width=bar_width)

    # Baseline of the bars, which the legend does not list
    plt.axhline(0, color='black', linewidth=0.5, label='_nolegend_')

    # Labels, grid, legend and title
    kxlabel('Proton Larmor frequency, MHz')
    kgrid()
    kylabel('Relaxation matrix element, Hz')
    klegend(['DD', 'CSA', 'DD-CSA'], loc='best', fontsize=12)
    ktitle('3-fluoro-Tyr, $^{13}$C TROSY rate by mechanism')

    plt.show()

    spinach_capture(
        lin_freq=lin_freq,
        r2c=r2c,
        r2f=r2f,
        f_bro=f_bro,
        f_nar=f_nar,
        c_bro=c_bro,
        c_nar=c_nar,
        c_tro_dd=c_tro_dd,
        c_tro_csa=c_tro_csa,
        c_tro_xc=c_tro_xc,
    )


if __name__ == '__main__':
    trosy_fluorine_sym()
