"""
Demonstrate the use of the auxiliary matrix algorithm in generating a
gradient sandwich multiple-quantum filter. For further details see:

           http://dx.doi.org/10.1016/j.jmr.2014.01.011

Translated from pfg_test_2.m

Calculation time: seconds

MATLAB implementation author(s):

    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import (
    add_citation,
    create,
    basis,
    assume,
    hamiltonian,
    operator,
    propagator,
    lin2lm,
    parfor,
    trajan,
    kfigure,
)
from spintropy.examples.fundamentals.grad_sandw_column import grad_sandw_column

import matplotlib.pyplot as plt


@add_citation('Edwards2014a', 'Auxiliary matrix pulsed field gradients')
def pfg_test_2():
    """Gradient sandwich multiple-quantum filter test."""

    # Magnet and isotopes
    sys = {}
    sys['magnet'] = 5.9
    sys['isotopes'] = ['1H', '1H', '1H']

    # Random chemical shifts and couplings
    inter = {}
    inter['zeeman'] = {'scalar': [10 * np.random.rand(), 10 * np.random.rand(), 10 * np.random.rand()]}
    inter['coupling'] = {'scalar': [[None] * 3 for _ in range(3)]}
    inter['coupling']['scalar'][0][1] = 20 * np.random.rand()
    inter['coupling']['scalar'][0][2] = 20 * np.random.rand()
    inter['coupling']['scalar'][1][2] = 20 * np.random.rand()

    # Set the basis
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)
    spin_system = assume(spin_system, 'nmr')

    # Build the Hamiltonian
    H, _ = hamiltonian(spin_system)

    # Propagator for a pi/2 pulse
    Hx = operator(spin_system, 'Lx', '1H')
    P = propagator(spin_system, Hx, np.pi / 2)

    # Build initial state vector
    rho = np.random.rand(H.shape[0], 1)
    rho[0] = 1
    rho = rho / np.linalg.norm(rho)

    # Determine projection quantum numbers of the basis
    _, M = lin2lm(spin_system['bas']['basis'])

    # Determine the coherence order of each state
    coherence_orders = np.sum(M, axis=1)

    # Find out which coherence orders are present
    unique_coherence_orders = np.unique(coherence_orders)

    # Choose initial state weightings
    weighting = [0, 0, 0, 0, 0, 1, 0]

    # Weight coherence orders by the number of states
    weight_idx = 0
    for coherence_order in unique_coherence_orders:
        subspace_mask = coherence_order == coherence_orders
        rho_sub = rho[subspace_mask]
        rho[subspace_mask] = rho_sub / np.linalg.norm(rho_sub) * weighting[weight_idx]
        weight_idx += 1

    # Build coherence diagram: gradients in G/cm, sample length
    # in cm, rectangular gradient shape functions
    gradient_strengths = 20 * np.array([1, 1])
    sample_length = 2.5
    gradient_shape_factors = np.array([1, 1])
    nsteps = 1000
    durs = np.array([1, 1]) * 1e-3
    time_axis = np.linspace(0, np.sum(durs), nsteps)

    # Preallocate the trajectory
    rho_stack = np.zeros((len(rho), nsteps), dtype=complex)

    # Compute the trajectory
    columns = parfor(
        grad_sandw_column,
        range(nsteps),
        (durs, time_axis, spin_system, H, rho, P, gradient_strengths, sample_length, gradient_shape_factors),
    )

    # Collect the sliced trajectory columns
    # KEEP: 1be697d9d84a61522afbc0
    for time_idx in range(nsteps):
        rho_stack[:, time_idx] = columns[time_idx]

    # Analyze the trajectory
    kfigure()
    trajan(spin_system, rho_stack, 'coherence_order')
    plt.gca().set_yscale('linear')
    plt.show()


if __name__ == '__main__':
    pfg_test_2()
