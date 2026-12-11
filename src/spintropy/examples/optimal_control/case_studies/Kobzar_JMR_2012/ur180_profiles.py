"""
Simulates an author-deposited robust universal 180 degree pulse

Syntax:

    profiles, fig = ur180_profiles(offset_hz, rf_scales)

Parameters:

    offset_hz - resonance offsets in Hz; 100 points over
                20 kHz reproduce the source grid

    rf_scales - relative RF amplitudes; five evenly spaced
                values from 0.6 to 1.4 reproduce the source grid

Outputs:

    profiles  - state mappings and propagator overlap scores

    fig       - source waveform and robustness plots

Source: Kobzar et al., J. Magn. Reson. 225, 142-160 (2012).
DOI: 10.1016/j.jmr.2012.09.013. Shape UR180_730u comes from
https://www.ioc.kit.edu/luy/311.php, archive
UR180_BW20_0-40pmB1.zip, pm40B1/UR180_730u.
Original numerical header states 730 us, 0.5 us slices,
20 kHz bandwidth, five B1 scales, and 10 kHz maximum RF.

Translated from ur180_profiles.m

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import os

import numpy as np
import scipy.sparse as sps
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
from spintropy.examples.optimal_control.case_studies.Kobzar_JMR_2012.ur180_offset_row import ur180_offset_row


@add_citation('Kobzar2012', 'Broadband universal rotation pulses')
def ur180_profiles(offset_hz, rf_scales):
    """Offset and RF-scale response of the deposited universal 180 degree pulse."""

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

    # Normalised Cartesian states
    rho_x = state(spin_system, 'Lx', 0)
    rho_x = rho_x / spnorm(rho_x)
    rho_y = state(spin_system, 'Ly', 0)
    rho_y = rho_y / spnorm(rho_y)
    rho_z = state(spin_system, 'Lz', 0)
    rho_z = rho_z / spnorm(rho_z)

    # Control and offset operators
    lx = operator(spin_system, 'Lx', 0)
    ly = operator(spin_system, 'Ly', 0)
    lz = operator(spin_system, 'Lz', 0)

    # Drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Initial and target mappings for a y-axis pi rotation
    initial = sps.hstack([rho_x, rho_y, rho_z], format='csc')
    target = sps.hstack([-rho_x, rho_y, -rho_z], format='csc')

    # Read the deposited x/y RF frequencies and slice durations
    # DIV: 095b29a9304186873ebb5a
    source_dir = demodata_path('txt', 'Kobzar_JMR_2012')
    waveform = np.loadtxt(os.path.join(source_dir, 'ur180_20khz_40pct.dat'))
    assert waveform.shape[1] == 3

    # Slice durations and Cartesian controls in rad/s
    pulse_dt = waveform[:, 2]
    xy_rad = 2 * np.pi * waveform[:, 0:2].T

    # Preallocate the offset-by-RF response
    fidelity = np.zeros((np.size(offset_hz), np.size(rf_scales)))

    # Loop over resonance offsets
    # DIV: 0db6fb65a80797e133f6f0
    rows = parfor(
        ur180_offset_row,
        range(np.size(offset_hz)),
        (H, offset_hz, lz, rf_scales, xy_rad, spin_system, lx, ly, pulse_dt, initial, target),
    )

    # Store the response rows
    for n_offset, row in enumerate(rows):
        fidelity[n_offset, :] = row

    # Convert the three-state SO(3) score to the source SU(2) overlap
    # KEEP: 9aea25170ad1d7ea1bcb5b
    quality = np.sqrt(np.fmax(0, (1 + 3 * fidelity) / 4))

    # Package the grid and rotation scores
    profiles = {'offset_hz': offset_hz}
    profiles['rf_scales'] = rf_scales
    profiles['fidelity'] = fidelity
    profiles['quality'] = quality

    # Start the waveform and response figure
    # DIV: 207cfc4b717498d13ccf4c
    fig = kfigure()

    # Plot the deposited Cartesian waveform
    time_us = 1e6 * np.cumsum(pulse_dt)
    plt.subplot(2, 2, 1)
    plt.plot(time_us, xy_rad[0, :] / (2 * np.pi * 1e3), time_us, xy_rad[1, :] / (2 * np.pi * 1e3))
    kxlabel('time (microseconds)')
    kylabel('RF quadratures (kHz)')
    ktitle('deposited UR180 pulse')
    klegend(['x', 'y'])
    kgrid()

    # Plot the nominal RF amplitude
    plt.subplot(2, 2, 2)
    plt.plot(time_us, np.hypot(xy_rad[0, :], xy_rad[1, :]) / (2 * np.pi * 1e3))
    kxlabel('time (microseconds)')
    kylabel('RF amplitude (kHz)')
    ktitle('RF at nominal power')
    kgrid()

    # Plot the offset-by-RF robustness map
    # DIV: 5547529bd5b3c258fd8f0c
    plt.subplot(2, 2, 3)
    plt.pcolormesh(offset_hz / 1e3, rf_scales, quality.T, shading='nearest')
    kxlabel('offset (kHz)')
    kylabel('relative $B_1$')
    ktitle('y-axis 180 degree overlap')
    plt.colorbar()
    plt.clim(np.min(quality), 1)

    # Plot the RF-scale response profiles
    plt.subplot(2, 2, 4)
    plt.plot(offset_hz / 1e3, quality)
    kxlabel('offset (kHz)')
    kylabel('propagator overlap')
    ktitle('profiles by RF scale')
    kgrid()

    return profiles, fig
