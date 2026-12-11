"""
Simulates the BEBOP and BIBOP pulses published by Kobzar et al.

Syntax:

    profiles, fig = bebop_bibop_profiles(offset_hz, rf_scales)

Parameters:

    offset_hz - resonance offsets in Hz; 200 points across
                20 kHz form the verification grid

    rf_scales - relative RF amplitudes; five evenly spaced
                values from 0.8 to 1.2 reproduce the source grid

Outputs:

    profiles  - excitation and inversion efficiencies on the
                offset by RF-scale grid

    fig       - waveform and robustness maps

Source: Kobzar et al., J. Magn. Reson. 170, 236-243 (2004).
DOI: 10.1016/j.jmr.2004.06.017. The numerical shapes are from
https://www.ioc.kit.edu/luy/186.php and /luy/227.php.
Both source files give Cartesian RF frequencies in Hz and slice
durations in seconds; pulse675 and pulse615 are selected.

Translated from bebop_bibop_profiles.m

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import os

import numpy as np
from scipy.sparse.linalg import norm as spnorm
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    operator,
    parfor,
    state,
)
from spintropy.demodata import demodata_path
from spintropy.examples.optimal_control.case_studies.Kobzar_JMR_2004.bebop_bibop_offset_row import (
    bebop_bibop_offset_row,
)


@add_citation('Kobzar2004', 'Broadband excitation and inversion pulses')
def bebop_bibop_profiles(offset_hz, rf_scales):
    """Offset and RF-scale response of the deposited BEBOP and BIBOP pulses."""

    # Magnetic field and isotope
    sys = {'magnet': 14.1}
    sys['isotopes'] = ['1H']

    # Chemical shift, ppm
    inter = {'zeeman': {'scalar': [0]}}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Normalised initial and target states
    rho_z = state(spin_system, 'Lz', 0)
    rho_z = rho_z / spnorm(rho_z)
    rho_x = state(spin_system, 'Lx', 0)
    rho_x = rho_x / spnorm(rho_x)

    # Control and offset operators
    lx = operator(spin_system, 'Lx', 0)
    ly = operator(spin_system, 'Ly', 0)
    lz = operator(spin_system, 'Lz', 0)

    # Drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Source waveform files
    # DIV: bec1b91b22378b4c0f8624
    source_dir = demodata_path('txt', 'Kobzar_JMR_2004')
    wave_files = ['bebop_20khz_20pct.dat', 'bibop_20khz_20pct.dat']

    # Target states and pulse labels
    targets = [rho_x, -rho_z]
    names = ['BEBOP excitation', 'BIBOP inversion']

    # Response grid
    profiles = {'offset_hz': offset_hz}
    profiles['rf_scales'] = rf_scales

    # Start the waveform and response figure
    # DIV: 1c58a26c280dfa07473adb
    fig = kfigure()

    # Simulate the published shapes over the offset and RF-scale grid
    for pulse_index in range(2):
        # Read the author-provided waveform
        # DIV: fe78157bfaa20e868e6a02
        waveform = np.loadtxt(os.path.join(source_dir, wave_files[pulse_index]), skiprows=5)
        assert waveform.shape[1] == 3

        # Slice durations and Cartesian controls in rad/s
        pulse_dt = waveform[:, 2]
        xy_rad = 2 * np.pi * waveform[:, 0:2].T

        # Preallocate the offset-by-RF response
        fidelity = np.zeros((np.size(offset_hz), np.size(rf_scales)))

        # Loop over resonance offsets
        # DIV: f4fdf72d1aae3884b4431e
        rows = parfor(
            bebop_bibop_offset_row,
            range(np.size(offset_hz)),
            (H, offset_hz, lz, rf_scales, xy_rad, spin_system, lx, ly, pulse_dt, rho_z, targets, pulse_index),
        )

        # Store the response rows
        for n_offset, row in enumerate(rows):
            fidelity[n_offset, :] = row

        # Store the pulse response
        if pulse_index == 0:
            profiles['bebop'] = fidelity
        else:
            profiles['bibop'] = fidelity

        # Plot the deposited waveform in physical units
        plt.subplot(2, 2, 2 * pulse_index + 1)
        time_us = 1e6 * np.cumsum(pulse_dt)
        plt.plot(time_us, xy_rad[0, :] / (2 * np.pi * 1e3), time_us, xy_rad[1, :] / (2 * np.pi * 1e3))
        kxlabel('time (microseconds)')
        kylabel('RF quadratures (kHz)')
        ktitle(names[pulse_index])
        klegend(['x', 'y'])
        kgrid()

        # Plot the independently propagated offset and B1 response
        # DIV: e3204f7a030216b07d1246
        plt.subplot(2, 2, 2 * pulse_index + 2)
        plt.pcolormesh(offset_hz / 1e3, rf_scales, fidelity.T, shading='nearest')
        kxlabel('offset (kHz)')
        kylabel('relative $B_1$')
        ktitle('transfer efficiency')
        plt.colorbar()
        plt.clim(np.min(fidelity), 1)

    return profiles, fig
