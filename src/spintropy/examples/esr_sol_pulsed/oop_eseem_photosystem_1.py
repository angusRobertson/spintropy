"""
Powder-averaged two-pulse out-of-phase ESEEM on the [P700+,A1-]
spin-correlated electron pair in Photosystem I. Time-domain si-
mulation in Liouville space with averaging over a powder grid.
Set to reproduce Figure 3a in

   http://dx.doi.org/10.1021/bi048445d

The eigenvalues of P700+ g-tensor (without angles) come from

   http://dx.doi.org/10.1016/S0005-2728(01)00198-0

The eigenvales of A- g-tensor (without angles) come from

   http://dx.doi.org/10.1007/BF00019589

Translated from oop_eseem_photosystem_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    mt2hz,
    oopeseem,
    operator,
    powder,
    spinach_capture,
    state,
)


@add_citation('Santabarbara2005', 'Photosystem I radical pair distances')
@add_citation('Webber2001', 'Photosystem I P700 radical pair parameters')
@add_citation('Petersen1987', 'Photosystem I radical pair EPR parameters')
def oop_eseem_photosystem_1():
    """Out-of-phase ESEEM on spin-correlated electron pair in Photosystem I."""

    # Magnet field
    sys = {}
    sys['magnet'] = 0.3249

    # System specification
    sys['isotopes'] = ['E', 'E']
    inter = {}
    inter['zeeman'] = {'eigs': [None, None], 'euler': [None, None]}
    inter['zeeman']['eigs'][0] = [2.00304, 2.00262, 2.00232]
    inter['zeeman']['euler'][0] = [0, 0, 0]
    inter['zeeman']['eigs'][1] = [2.00670, 2.00560, 2.00240]
    inter['zeeman']['euler'][1] = [0, 0, 0]
    inter['coupling'] = {'scalar': [[None, None], [None, None]]}
    inter['coupling']['scalar'][0][1] = mt2hz(0.6e-3)
    inter['coordinates'] = [[0.00, 0.00, 0.00], [25.35, 0.00, 0.00]]

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 1.7e6

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Disable trajectory-level SSR algorithms
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set the sequence parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['rho0'] = state(spin_system, ['Lz', 'Lz'], [0, 1])
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['pulse_op'] = operator(spin_system, 'Ly', 'E')
    parameters['offset'] = 0
    parameters['npoints'] = 200
    parameters['timestep'] = 2e-8
    parameters['grid'] = 'rep_2ang_1600pts_sph'

    # Simulation
    fid = powder(spin_system, oopeseem, parameters, 'esr')

    # Build the axis
    time_axis = np.arange(parameters['npoints']) * parameters['timestep'] * 1e6 / 2

    # Plot the results
    kfigure()
    plt.plot(time_axis, -np.imag(fid))
    kxlabel(r'time, $\mu$s')
    plt.gca().set_xmargin(0.0)
    kylabel('echo intensity, a.u.')
    kgrid()
    plt.show()

    spinach_capture(time_axis=time_axis, fid=fid)


if __name__ == '__main__':
    oop_eseem_photosystem_1()
