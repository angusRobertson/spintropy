"""
Powder-averaged pulsed-field magnetisation of the Ho(pzdo)4 metal-
organic framework, a J=8 giant spin with a crystal field to twelfth
spherical rank, under a 10 T/ms linear sweep at 2 K with spin-phonon
relaxation in the generalised Lindblad form of Saito and Miyashita.
The magnetisation of every orientation of the two-angle Lebedev grid
is plotted in grey alongside the powder average in red and the ther-
mal equilibrium powder average in blue. Reproduces Fig 3 of

                  https://arxiv.org/abs/2609.16352

with the axis limits and curve placement of that paper; the paper
uses a 170-point Lebedev grid, the nearest grid shipped with Spinach
has 194 points.

Translated from ho_pzdo4_powder.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from functools import partial
from operator import mul

import numpy as np
import scipy.sparse as sps
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    equilibrium,
    hamiltonian,
    hdot,
    icm2hz,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    marange,
    operator,
    orientation,
    powder,
    pulsed_field,
    spinach_capture,
    stev2sph,
)
from spintropy.examples.giant_spin.case_studies.ho_twelfth_rank.ho_pzdo4_params import ho_pzdo4_params


@add_citation('Liu2026', 'Quantum master equation magnetization simulation')
def ho_pzdo4_powder():
    """Powder-averaged pulsed-field magnetisation of Ho(pzdo)4."""

    # Crystal field parameters, cm^-1,
    # ranks 2 to 12 in Stevens operator convention
    ks, qs, bkq = ho_pzdo4_params()

    # Convert Stevens coefficients into
    # spherical tensor coefficients, Hz, rank by rank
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

    # Parallel pool size
    sys['parallel'] = ['processes', 16]

    # J=8 giant spin, effective
    # g-factor 1.24, phonon bath at 2 K
    sys['isotopes'] = ['E17']
    inter = {}
    inter['zeeman'] = {'scalar': [1.24]}
    inter['giant'] = {}
    inter['giant']['coeff'] = [coeff]
    inter['giant']['euler'] = [euler]
    inter['temperature'] = 2.0

    # Formalism and basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Spin-phonon coupling operator: unit elements
    # between adjacent m_J states, projections
    # rounded to exact integers
    Jz = operator(spin_system, 'Lz', 'E17')
    Jz = Jz.toarray() if sps.issparse(Jz) else np.asarray(Jz)
    mj = np.round(2 * np.diag(Jz)) / 2
    parameters = {}
    parameters['phonon_x'] = (np.abs(mj[:, np.newaxis] - mj[np.newaxis, :]) == 1).astype(float)

    # Super-Ohmic bath, lambda^2*I0 of the paper
    # (lambda=10 cm^-1, I0=1e-14 ps/rad) in rad/s units
    parameters['phonon_alpha'] = 2
    parameters['phonon_i0'] = 1e2 * 1e-14 * 1e12 * (1e-12) ** 2 * 0.1883651568463003**2

    # Observable: magnetic moment along Z in Bohr magnetons
    parameters['coil'] = -1.24 * Jz

    # Sweep: 10 T/ms to 10 T in 10 ns
    # stairs, output every 1000 stairs
    # KEEP: dd8cfb5af89a839e7369f1
    parameters['field_prof'] = partial(mul, 1e4)
    parameters['timestep'] = 1e-8
    parameters['nsteps'] = int(1e5)
    parameters['nout'] = 1000

    # Two-angle Lebedev grid with 194 points, outputs
    # of every orientation returned separately
    parameters['spins'] = ['E17']
    parameters['grid'] = 'leb_2ang_rank_23'
    parameters['needs'] = ['zeeman_op']
    parameters['sum_up'] = False

    # Run the simulation
    answers = powder(spin_system, pulsed_field, parameters, 'labframe')
    # DIV: 6372ace21aea0911714fbd
    sph_grid = parameters['sph_grid']

    # Powder average of the magnetisation
    fields = answers[0]['field']
    m_avg = np.zeros(fields.shape)
    for n in range(len(answers)):
        # KEEP: 74c04452ec4b5526eecc12
        m_avg = m_avg + sph_grid['weights'].ravel()[n] * answers[n]['obs'][:, 0]

    # Thermal equilibrium magnetisation,
    # powder averaged, at the same fields
    I, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
    ZI, ZQ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'), compute_aniso=True)
    m_eq = np.zeros(fields.shape)
    for n in range(len(answers)):
        angles = [sph_grid['alphas'].ravel()[n], sph_grid['betas'].ravel()[n], sph_grid['gammas'].ravel()[n]]
        H0 = I + orientation(Q, angles)
        Z = ZI + orientation(ZQ, angles)
        H0 = H0 - Z
        for k in range(fields.size):
            H = H0 + fields[k] * Z
            H = H.toarray() if sps.issparse(H) else np.asarray(H)
            rho = equilibrium(spin_system, (H + H.conj().T) / 2)
            m_eq[k] = m_eq[k] + sph_grid['weights'].ravel()[n] * np.real(hdot(parameters['coil'], rho))

    # Single orientation curves in grey, the powder
    # average in red, and the equilibrium in blue
    kfigure()
    for n in range(len(answers)):
        h_one = plt.plot(fields, answers[n]['obs'], color=[0.8, 0.8, 0.8])
    h_avg = plt.plot(fields, m_avg, 'r-', linewidth=1.5)
    h_eq = plt.plot(fields, m_eq, 'b-', linewidth=1.5)
    kgrid()
    plt.xlim([0, 10])
    plt.xticks(marange(0, 2.5, 10))
    plt.ylim([0, 8])
    kxlabel('$B$ (T)')
    kylabel(r'Magnetisation ($\mu_B$)')
    klegend(
        [h_one[0], h_avg[0], h_eq[0]],
        ['QME per orientation', 'QME powder average', 'Equil powder average'],
        loc='lower right',
    )
    plt.show()

    spinach_capture(fields=fields, m_avg=m_avg, m_eq=m_eq)


if __name__ == '__main__':
    ho_pzdo4_powder()
