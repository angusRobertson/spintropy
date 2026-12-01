"""
Pulsed-field magnetisation of the Ho(pzdo)4 metal-organic framework,
a J=8 giant spin with a crystal field to twelfth spherical rank, under
four magnetic field profiles: linear sweep, piecewise linear sweep,
monotone cubic spline through a measured 65 T short pulse, and a sinu-
soidal field at the clock transition frequency. Spin-phonon relaxation
is the generalised Lindblad dissipator of Saito and Miyashita with a
super-Ohmic phonon bath. Reproduces Fig 2 of

                 https://arxiv.org/abs/2609.16352

with the crystal field parameters, g-factor, temperatures, spectral
density, sweep profiles, stair widths, panel layout, and axis limits
of that paper. As in the paper, the first three profiles are propa-
gated for 1 ms (the first millisecond of the measured 10 ms pulse),
the sinusoid for ten periods of 46.8 ps.

Translated from ho_pzdo4_profiles.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

from spintropy import (
    add_citation,
    basis,
    create,
    crystal,
    icm2hz,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    marange,
    operator,
    pulsed_field,
    scale_figure,
    spinach_capture,
    stev2sph,
)
from spintropy.examples.giant_spin.case_studies.ho_twelfth_rank.ho_pzdo4_params import ho_pzdo4_params


@add_citation('Liu2026', 'Quantum master equation magnetization simulation')
def ho_pzdo4_profiles():
    """Pulsed-field magnetisation of Ho(pzdo)4 under four field profiles."""

    # Crystal field parameters, cm^-1, ranks 2 to 12 in Stevens operator convention
    ks, qs, bkq = ho_pzdo4_params()

    # Convert Stevens coefficients into spherical
    # tensor coefficients (Hz) rank by rank
    coeff = [None] * 12
    euler = [None] * 12
    for k in range(1, 13):
        stev = np.zeros(2 * k + 1)
        sel = ks == k
        stev[qs[sel] + k] = bkq[sel]
        coeff[k - 1] = stev2sph(k, icm2hz(stev))
        euler[k - 1] = [0, 0, 0]

    # Magnet must be 1 Tesla,
    # the field is set by the sweep
    sys = {}
    sys['magnet'] = 1.0

    # J=8 giant spin,
    # effective g-factor 1.24
    sys['isotopes'] = ['E17']
    inter = {}
    inter['zeeman'] = {'scalar': [1.24]}
    inter['giant'] = {}
    inter['giant']['coeff'] = [coeff]
    inter['giant']['euler'] = [euler]

    # Formalism and basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Super-Ohmic bath, lambda^2*I0 of the paper
    # (lambda=10 cm^-1, I0=1e-14 ps/rad) in rad/s units
    parameters = {}
    parameters['phonon_alpha'] = 2
    parameters['phonon_i0'] = 1e2 * 1e-14 * 1e12 * (1e-12) ** 2 * 0.1883651568463003**2

    # Single crystal, crystal field frame
    # aligned with the laboratory frame
    parameters['spins'] = ['E17']
    parameters['orientation'] = [0, 0, 0]
    parameters['needs'] = ['zeeman_op']

    # Measured 65 T pulse of the paper, ms and Tesla, 76 points, for the monotone spline profile
    # fmt: off
    pulse_t = np.array([0, 0.2, 0.3, 0.4, 0.5, 0.7, 0.8, 1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.2, 2.3,
                        2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3, 3.2, 3.3, 3.4, 3.5, 3.7, 3.8, 4, 4.1, 4.2, 4.3, 4.4, 4.7, 4.8,
                        5, 5.1, 5.2, 5.5, 5.6, 5.8, 5.9, 6, 6.1, 6.3, 6.5, 6.6, 6.7, 6.8, 6.9, 7, 7.4, 7.6, 7.7, 7.8,
                        7.9, 8, 8.3, 8.4, 8.5, 8.6, 8.8, 8.9, 9, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 10]) * 1e-3
    pulse_b = np.array([0.000000, 2.136074, 3.642848, 5.179167, 6.810767, 8.966783, 10.895307, 12.742582, 14.767864,
                        16.347022, 17.706074, 19.153758, 20.263158, 21.145803, 22.123729, 23.408180, 24.796775,
                        25.978559, 27.197273, 28.194403, 29.228464, 30.308319, 31.066138, 31.887477, 33.187439,
                        34.191955, 35.639640, 37.264593, 38.557907, 39.716794, 40.710969, 42.050817, 43.084877,
                        44.478643, 45.444013, 46.088824, 47.040160, 48.254442, 49.908201, 51.357363, 52.539147,
                        53.189128, 53.839109, 55.464061, 56.054953, 56.930950, 57.548432, 58.093530, 58.979867,
                        59.984384, 60.722998, 61.166167, 61.520702, 61.918077, 62.277044, 62.791120, 63.707002,
                        64.120626, 64.297894, 64.475161, 64.681974, 64.829697, 65.154687, 65.243321, 65.272865,
                        65.302410, 65.125142, 65.006964, 65.006964, 64.829697, 64.741063, 64.622884, 64.475161,
                        64.297894, 64.120626, 63.588824])
    # fmt: on

    # Four field profiles, Tesla as
    # a function of time in seconds
    profiles = [
        lambda t: 1e4 * t,
        # DIV: 6e74a2b849fa3c218c2171
        lambda t: np.interp(t, [0, 1e-6, 1e-5, 1e-4, 1e-3], [0, 0.1, 1, 5, 10], left=np.nan, right=np.nan),
        # DIV: 8350a01bc50469662f8bb6
        PchipInterpolator(pulse_t, pulse_b),
        lambda t: 0.1 * np.sin(0.134124264765e12 * t),
    ]
    temps = [2.0, 2.0, 2.0, 0.001]
    steps = [1e-8, 1e-8, 1e-8, 1e-13]
    nsteps = [int(1e5), int(1e5), int(1e5), 4680]
    nout = [100, 100, 100, 4]

    # Panel titles, axis limits (time in ps, magnetisation,
    # field), and the temperature and stair labels of the paper
    titles = ['(a)', '(b)', '(c)', '(d)']
    tlims = np.array([[0, 1e9], [0, 1e9], [0, 1e9], [0, 468]])
    tticks = [marange(0, 2.5e8, 1e9), marange(0, 2.5e8, 1e9), marange(0, 2.5e8, 1e9), marange(0, 93.6, 468)]
    mlims = np.array([[0, 6], [0, 6], [0, 6], [-6, 6]])
    blims = np.array([[0, 10], [0, 10], [0, 13], [-0.25, 0.25]])
    labels = [
        ['$T=2$ K', r'time step $=1\times10^{4}$ ps'],
        ['$T=2$ K', r'time step $=1\times10^{4}$ ps'],
        ['$T=2$ K', r'time step $=1\times10^{4}$ ps'],
        ['$T=0.001$ K', r'time step $=1\times10^{-1}$ ps'],
    ]

    # Loop over the profiles
    kfigure()
    scale_figure([2.0, 1.6])
    answers = [None] * 4
    for n in range(4):
        # Spinach housekeeping at
        # the temperature of the panel
        inter['temperature'] = temps[n]
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Spin-phonon coupling operator: unit elements
        # between adjacent m_J states, projections
        # rounded to exact integers
        Jz = operator(spin_system, 'Lz', 'E17')
        Jz = Jz.toarray() if sps.issparse(Jz) else np.asarray(Jz)
        mj = np.round(2 * np.diag(Jz)) / 2
        parameters['phonon_x'] = (np.abs(mj[:, np.newaxis] - mj[np.newaxis, :]) == 1).astype(float)

        # Observable: magnetic moment
        # along Z in Bohr magnetons
        parameters['coil'] = -1.24 * Jz

        # Sweep parameters of the panel
        parameters['field_prof'] = profiles[n]
        parameters['timestep'] = steps[n]
        parameters['nsteps'] = nsteps[n]
        parameters['nout'] = nout[n]

        # Run the simulation
        answers[n] = crystal(spin_system, pulsed_field, parameters, 'labframe')

        # Magnetisation in red on the left axis, field in
        # black on the right axis, time in picoseconds
        ax_left = plt.subplot(2, 2, n + 1)
        ax_left.plot(answers[n]['t'] * 1e12, answers[n]['obs'], 'r-')
        ax_left.set_ylim(mlims[n, :])
        kylabel(r'$M$ ($\mu_B$)', ax=ax_left)
        # DIV: 663dd356b585d62644b7a8
        ax_right = ax_left.twinx()
        ax_right.plot(answers[n]['t'] * 1e12, answers[n]['field'], 'k-')
        ax_right.set_ylim(blims[n, :])
        kylabel('$B$ (T)', ax=ax_right)
        ax_left.set_xlim(tlims[n, :])
        ax_left.set_xticks(tticks[n])
        kxlabel('$t$ (ps)', ax=ax_left)
        ktitle(titles[n], ax=ax_left)
        kgrid(ax=ax_left)
        ax_right.tick_params(axis='y', colors='k')
        ax_right.yaxis.label.set_color('k')
        ax_left.tick_params(axis='y', colors='k')
        ax_left.yaxis.label.set_color('k')
        ax_left.text(
            0.97,
            0.10,
            '\n'.join(labels[n]),
            transform=ax_left.transAxes,
            horizontalalignment='right',
            verticalalignment='center',
        )
        plt.draw()

    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        answers_1_t=answers[0]['t'],
        answers_1_field=answers[0]['field'],
        answers_1_obs=answers[0]['obs'],
        answers_2_t=answers[1]['t'],
        answers_2_field=answers[1]['field'],
        answers_2_obs=answers[1]['obs'],
        answers_3_t=answers[2]['t'],
        answers_3_field=answers[2]['field'],
        answers_3_obs=answers[2]['obs'],
        answers_4_t=answers[3]['t'],
        answers_4_field=answers[3]['field'],
        answers_4_obs=answers[3]['obs'],
    )


if __name__ == '__main__':
    ho_pzdo4_profiles()
