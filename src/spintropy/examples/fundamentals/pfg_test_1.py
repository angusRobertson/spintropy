"""
A test of the explicit gradient pulse function that uses the auxiliary
matrix formalism to compute sample volume integral. For details, see:

              http://dx.doi.org/10.1016/j.jmr.2014.01.011

Translated from pfg_test_1.m

MATLAB implementation author(s):

    luke.edwards@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import add_citation, create, basis, assume, hamiltonian, lin2lm, parfor, trajan, kfigure
from spintropy.examples.fundamentals.grad_pulse_column import grad_pulse_column

import matplotlib.pyplot as plt


@add_citation('Edwards2014a', 'Auxiliary matrix pulsed field gradients')
def pfg_test_1():
    """Test of explicit gradient pulse function."""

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

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)
    spin_system = assume(spin_system, 'nmr')

    # Spin Hamiltonian
    L, _ = hamiltonian(spin_system)

    # Build initial state vector
    rho = np.random.rand(L.shape[0], 1)
    rho[0] = 1
    rho = rho / np.linalg.norm(rho)

    # Determine projection quantum numbers of the basis
    _, M = lin2lm(spin_system['bas']['basis'])

    # Determine the coherence order of each state
    coherence_orders = np.sum(M, axis=1)

    # Find out which coherence orders are present
    unique_coherence_orders = np.unique(coherence_orders)

    # Weight coherence orders by the number of states
    weighting = np.linspace(0.1, 0.9, len(unique_coherence_orders))
    for weight_idx, coherence_order in enumerate(unique_coherence_orders):
        subspace_mask = coherence_order == coherence_orders
        rho_sub = rho[subspace_mask]
        rho[subspace_mask] = rho_sub / np.linalg.norm(rho_sub) * weighting[weight_idx]

    # Evolve under the homospoil pulse: step in s, gradient in G/cm,
    # sample length in cm, rectangular gradient shape function
    nsteps = 100
    delta_step = 2e-7
    gradient_strength = 20
    sample_length = 1.5
    gradient_shape_factor = 1
    time_axis = np.arange(nsteps) * delta_step

    # Preallocate the trajectory
    rho_stack = np.zeros((len(rho), nsteps), dtype=complex)

    # Compute the trajectory
    columns = parfor(
        grad_pulse_column,
        range(nsteps),
        (time_axis, spin_system, L, rho, gradient_strength, sample_length, gradient_shape_factor),
    )

    # Collect the sliced trajectory columns
    # KEEP: 181228c4c858173af7a2eb
    for t_idx in range(nsteps):
        rho_stack[:, t_idx] = columns[t_idx]

    # Analyze the trajectory
    kfigure()
    trajan(spin_system, rho_stack, 'coherence_order')
    plt.gca().set_yscale('linear')
    plt.show()


if __name__ == '__main__':
    pfg_test_1()
