"""
Accuracy benchmark for the Hamiltonian period propagator
calculation using Lie group integrators. Because the mo-
dulation is purely sinusoidal, 2nd and 4th order integra-
tors show the same apparent accuracy.

Translated from aht_benchmark.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    u.rasulov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from spintropy import (
    basis,
    create,
    eeqq2nqi,
    impound,
    isergen,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    operator,
    parfor,
    propagator,
    scale_figure,
    singlerot,
    spin,
    spinach_capture,
)
from spintropy.examples.fundamentals.quadratures.aht_left_edge_propagator import aht_left_edge_propagator
from spintropy.examples.fundamentals.quadratures.aht_lie2_propagator import aht_lie2_propagator
from spintropy.examples.fundamentals.quadratures.aht_lie4_propagator import aht_lie4_propagator
from spintropy.examples.fundamentals.quadratures.aht_midpoint_propagator import aht_midpoint_propagator

import matplotlib.pyplot as plt


def aht_benchmark():
    """Accuracy benchmark for Lie group integrators on a periodic Hamiltonian."""

    # System specification
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['14N']

    inter = {}
    coupling_matrix = [[eeqq2nqi(1.18e6, 0.53, 1, [0, 0, 0])]]
    inter['coupling'] = {'matrix': coupling_matrix}
    inter['zeeman'] = {'scalar': [32.4]}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 300

    # Algorithmic options
    sys['disable'] = ['krylov', 'trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Magic angle
    theta = np.arctan(np.sqrt(2))

    # Spectrum setup
    parameters = {}
    parameters['max_rank'] = 6
    parameters['axis'] = [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)]
    parameters['rate'] = -19840
    parameters['grid'] = 'single_crystal'
    parameters['Lx'] = np.cos(theta) * operator(spin_system, 'Lz', '14N') + np.sin(theta) * operator(
        spin_system, 'Lx', '14N'
    )
    parameters['spins'] = ['14N']
    parameters['rf_pwr'] = 2 * np.pi * 55e3 / np.sin(theta)
    parameters['rf_frq'] = 48e3

    # Pull the Hamiltonian out of the wrapper
    stuff = singlerot(spin_system, impound, parameters, 'qnmr')
    H0 = stuff[2]
    parameters = stuff[1]

    # Get the overtone frequency
    ovt_frq = -2 * spin('14N')[1] * spin_system['inter']['magnet'] / (2 * np.pi)

    # Get the pulse frequency
    omega = 2 * np.pi * ovt_frq - 2 * np.pi * parameters['rf_frq']

    # Project pulse operators
    Lx = sparse.kron(sparse.eye(parameters['spc_dim']), parameters['Lx'])

    # Get the pulse Hamiltonian
    pulseop = parameters['rf_pwr'] * Lx
    Hp = pulseop / 2
    Hm = pulseop / 2

    # Reference calculation using 4th order Lie quadrature
    spin_system['tols']['prop_chop'] = np.finfo(float).eps
    nslices_ref = 64
    slice_dur = 2 * np.pi / (omega * nslices_ref)
    P_ref = sparse.eye(H0.shape[0]) if sparse.issparse(H0) else np.eye(H0.shape[0])
    for n_idx in range(1, nslices_ref + 1):
        HL = (
            H0
            + np.exp(+1j * omega * slice_dur * (n_idx - 1.0)) * Hp
            + np.exp(-1j * omega * slice_dur * (n_idx - 1.0)) * Hm
        )
        HM = (
            H0
            + np.exp(+1j * omega * slice_dur * (n_idx - 0.5)) * Hp
            + np.exp(-1j * omega * slice_dur * (n_idx - 0.5)) * Hm
        )
        HR = (
            H0
            + np.exp(+1j * omega * slice_dur * (n_idx - 0.0)) * Hp
            + np.exp(-1j * omega * slice_dur * (n_idx - 0.0)) * Hm
        )
        P_ref = propagator(spin_system, isergen(HL, HM, HR, slice_dur), slice_dur) @ P_ref

    # Pre-allocate error array
    nslices_arr = np.arange(2, 33)
    error = np.zeros((len(nslices_arr), 4))

    # Loop over point count
    for k, nslices in enumerate(nslices_arr):
        # Discretise the period of the rotating frame
        slice_dur = 2 * np.pi / (omega * nslices)

        # Left edge quadrature
        PL = sparse.eye(H0.shape[0]) if sparse.issparse(H0) else np.eye(H0.shape[0])
        # KEEP: c89a3734ea0b6079556255
        PL = parfor(
            aht_left_edge_propagator,
            range(1, nslices + 1),
            (H0, omega, slice_dur, Hp, Hm, spin_system),
            reduction=lambda acc, p: p @ acc,
            initial=PL,
        )
        error[k, 0] = (
            sparse.linalg.norm(P_ref - PL, 1) / sparse.linalg.norm(P_ref, 1)
            if sparse.issparse(P_ref)
            else np.linalg.norm(P_ref - PL, 1) / np.linalg.norm(P_ref, 1)
        )

        # Midpoint quadrature
        PM = sparse.eye(H0.shape[0]) if sparse.issparse(H0) else np.eye(H0.shape[0])
        # KEEP: a96be05b4069370d50037f
        PM = parfor(
            aht_midpoint_propagator,
            range(1, nslices + 1),
            (H0, omega, slice_dur, Hp, Hm, spin_system),
            reduction=lambda acc, p: p @ acc,
            initial=PM,
        )
        error[k, 1] = (
            sparse.linalg.norm(P_ref - PM, 1) / sparse.linalg.norm(P_ref, 1)
            if sparse.issparse(P_ref)
            else np.linalg.norm(P_ref - PM, 1) / np.linalg.norm(P_ref, 1)
        )

        # Second order Lie quadrature
        P2 = sparse.eye(H0.shape[0]) if sparse.issparse(H0) else np.eye(H0.shape[0])
        # KEEP: 1f42bb83d4203e10265969
        P2 = parfor(
            aht_lie2_propagator,
            range(1, nslices + 1),
            (H0, omega, slice_dur, Hp, Hm, spin_system),
            reduction=lambda acc, p: p @ acc,
            initial=P2,
        )
        error[k, 2] = (
            sparse.linalg.norm(P_ref - P2, 1) / sparse.linalg.norm(P_ref, 1)
            if sparse.issparse(P_ref)
            else np.linalg.norm(P_ref - P2, 1) / np.linalg.norm(P_ref, 1)
        )

        # Fourth order Lie quadrature
        P4 = sparse.eye(H0.shape[0]) if sparse.issparse(H0) else np.eye(H0.shape[0])
        # KEEP: f85f48e275a0686f171dbe
        P4 = parfor(
            aht_lie4_propagator,
            range(1, nslices + 1),
            (H0, omega, slice_dur, Hp, Hm, spin_system),
            reduction=lambda acc, p: p @ acc,
            initial=P4,
        )
        error[k, 3] = (
            sparse.linalg.norm(P_ref - P4, 1) / sparse.linalg.norm(P_ref, 1)
            if sparse.issparse(P_ref)
            else np.linalg.norm(P_ref - P4, 1) / np.linalg.norm(P_ref, 1)
        )

    # Plotting
    kfigure()
    plt.plot(nslices_arr, error)
    plt.gca().set_yscale('log')
    plt.gca().set_xscale('log')
    kxlabel('number of points in the RF period grid')
    kylabel(r'$\|$difference$\|$/$\|$exact$\|$')
    klegend(['LP', 'MP', 'LG-2', 'LG-4'], loc='best')
    kgrid()

    # Minor grid lines solid and light grey
    # DIV: 2554baf8084a199bb6fbbb
    plt.gca().grid(True, which='minor', linestyle='-', color=(0.9, 0.9, 0.9))
    plt.gca().set_xmargin(0.0)
    plt.ylim([1e-10, 1e-2])
    scale_figure(np.array([1.00, 0.65]))

    spinach_capture(error=error)


if __name__ == '__main__':
    aht_benchmark()
