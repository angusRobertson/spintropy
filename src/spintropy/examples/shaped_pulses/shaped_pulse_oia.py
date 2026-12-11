"""
Offset-independent adiabaticity inversion pulses from Table 1 of
Tannus and Garwood (JMR A 120, 133 (1996)): amplitude and frequ-
ency modulation functions, and the inversion profiles of a single
proton, for a 50 kHz sweep in 2 ms. Reproduces Figure 1 of the
paper on a +/-30 kHz offset grid.

Translated from shaped_pulse_oia.m

Calculation time: 16 seconds on 11 workers, most of
                  it the parallel pool startup

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.linalg import norm as spnorm

from spintropy import (
    basis,
    create,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    mlinspace,
    oia_pulse,
    operator,
    parfor,
    scale_figure,
    spinach_capture,
    state,
)
from spintropy.examples.shaped_pulses.shaped_pulse_oia_point import shaped_pulse_oia_point


def shaped_pulse_oia():
    """Offset-independent adiabaticity inversion pulses of Tannus and Garwood, Table 1."""

    # Single proton
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {}
    inter['zeeman']['scalar'] = [0.0]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Operators and the initial state
    Lx = operator(spin_system, 'Lx', '1H')
    Ly = operator(spin_system, 'Ly', '1H')
    Lz = operator(spin_system, 'Lz', '1H')
    rho0 = state(spin_system, 'Lz', '1H')
    rho0 = rho0 / spnorm(rho0)

    # Amplitude functions from Table 1 of the paper
    am_funs = [
        lambda tau: 1 / (1 + 99 * tau**2),
        lambda tau: 1 / np.cosh(np.arccosh(1 / 0.01) * tau),
        lambda tau: np.exp(-np.log(100) * tau**2),
        lambda tau: (1 + np.cos(np.pi * tau)) / 2,
        lambda tau: 1 / np.cosh(np.arccosh(1 / 0.01) * tau**8),
        lambda tau: 1 - np.abs(np.sin(np.pi * tau / 2)) ** 40,
    ]
    am_names = ['Lorentz', 'HS', 'Gauss', 'Hanning', 'HS8', 'Sin40']

    # Pulse parameters from the paper
    npts = 1000
    dur = 2e-3
    bwidth = 50e3

    # Offset grid, Hz
    offsets = mlinspace(-1.2, 1.2, 121) * bwidth / 2

    # Loop over the amplitude functions
    kfigure()
    scale_figure(np.array([2.00, 0.75]))
    for n in range(len(am_funs)):
        # Make the pulse
        # DIV: 3a01811333eada640f1e7f
        Cx, Cy, durs, _, amps, _, frqs = oia_pulse(npts, dur, bwidth, am_funs[n], cartesian_only=False)
        time_axis = 1e3 * np.cumsum(durs)

        # Inversion profile
        mz = np.zeros(offsets.shape)
        # DIV: deeb849b1e68d4614c438b
        mz[:] = parfor(
            shaped_pulse_oia_point, range(offsets.size), (spin_system, offsets, Lz, Lx, Ly, Cx, Cy, durs, rho0)
        )

        # Plotting
        plt.subplot(1, 3, 1)
        plt.plot(time_axis, amps / (2 * np.pi * 1e3))
        plt.subplot(1, 3, 2)
        plt.plot(time_axis, frqs / 1e3)
        plt.subplot(1, 3, 3)
        plt.plot(offsets / 1e3, mz)

    # Axis labels and legends
    ax = plt.subplot(1, 3, 1)
    kxlabel('time, ms')
    kylabel('amplitude, kHz')
    ax.set_ymargin(0.07)
    ktitle('amplitude modulation')
    klegend(am_names, loc='upper right')
    kgrid()
    ax.set_xmargin(0.0)
    ax = plt.subplot(1, 3, 2)
    kxlabel('time, ms')
    kylabel('frequency, kHz')
    ax.set_ymargin(0.07)
    ktitle('frequency modulation')
    klegend(am_names, loc='upper left')
    kgrid()
    ax.set_xmargin(0.0)
    ax = plt.subplot(1, 3, 3)
    kxlabel('offset, kHz')
    kylabel('Mz/M0')
    ax.set_ymargin(0.07)
    ktitle('inversion profile')
    klegend(am_names, loc='upper center')
    kgrid()
    ax.set_xmargin(0.0)

    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(time_axis=time_axis, amps=amps, frqs=frqs, offsets=offsets, mz=mz)


if __name__ == '__main__':
    shaped_pulse_oia()
