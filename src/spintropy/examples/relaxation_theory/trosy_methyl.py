"""
Methyl trosy in a rapidly rotating 13CH3 group
of a slowly tumbling protein, simulated using
the Fokker-Planck formalism.

Translated from trosy_methyl.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    gridfree,
    kfigure,
    plot_1d,
    remtrace,
    scale_figure,
    slowpass,
    spinach_capture,
    state,
)


def trosy_methyl():
    """Methyl TROSY in a rapidly rotating 13CH3 group of a slowly tumbling protein."""

    # Magnet field
    sys = {'magnet': 14.1}

    # Cartesian coordinates
    # fmt: off
    me_xyz = np.array([[-1.290651, 1.279824, -0.248354],   # C
                       [-1.237804, 1.209518, -1.347802],   # H
                       [-2.348228, 1.329796,  0.051440],   # H
                       [-0.799560, 2.212894,  0.057684]])  # H
    # fmt: on

    # Absolute shielding tensors (DFT)
    shielding = [None] * 4
    # fmt: off
    shielding[0] = np.array([[166.0,  -3.0,   8.5],
                             [ -3.0, 178.6,  -5.6],
                             [  8.5,  -5.6, 165.0]])
    shielding[1] = np.array([[ 27.8,  -0.9,   1.3],
                             [ -0.9,  29.1,  -1.9],
                             [  1.3,  -1.9,  34.5]])
    shielding[2] = np.array([[ 34.6,  -2.6,  -1.1],
                             [ -2.6,  29.3,  -0.2],
                             [ -1.1,  -0.2,  26.7]])
    shielding[3] = np.array([[ 28.8,   1.3,   1.0],
                             [  1.3,  34.9,   1.4],
                             [  1.0,   1.4,  25.7]])
    # fmt: on

    # Convert shielding tensors into
    # chemical shift tensors and put
    # them on resonance
    shift_tensor = [None] * 4
    for n in range(4):
        shift_tensor[n] = -remtrace(shielding[n])

    # Methyl proton chemical shifts (guess)
    shift_tensor[1] = shift_tensor[1] + 0.8 * np.eye(3)
    shift_tensor[2] = shift_tensor[2] + 1.0 * np.eye(3)
    shift_tensor[3] = shift_tensor[3] + 1.2 * np.eye(3)

    # J-couplings
    j_coupling = [[None] * 4 for _ in range(4)]
    j_coupling[0][1] = 125
    j_coupling[0][2] = 125
    j_coupling[0][3] = 125
    j_coupling[1][2] = -12
    j_coupling[1][3] = -12
    j_coupling[2][3] = -12

    # Spin system instances for the three methyl rotamers
    sys['isotopes'] = ['13C', '1H', '1H', '1H'] * 3
    inter = {}
    inter['coordinates'] = [None] * 12
    inter['zeeman'] = {'matrix': [None] * 12}
    inter['coupling'] = {'scalar': [[None] * 12 for _ in range(12)]}

    # Assign spins to rotamers
    inter['chem'] = {'parts': [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]}

    # Equal rotamer populations
    inter['chem']['concs'] = [1, 1, 1]

    # Interactions within methyl rotamer A
    inter['coordinates'][0] = me_xyz[0, :]
    inter['coordinates'][1] = me_xyz[1, :]
    inter['coordinates'][2] = me_xyz[2, :]
    inter['coordinates'][3] = me_xyz[3, :]
    inter['zeeman']['matrix'][0] = shift_tensor[0]
    inter['zeeman']['matrix'][1] = shift_tensor[1]
    inter['zeeman']['matrix'][2] = shift_tensor[2]
    inter['zeeman']['matrix'][3] = shift_tensor[3]
    for n in range(4):
        for k in range(4):
            inter['coupling']['scalar'][n][k] = j_coupling[n][k]

    # Interactions within methyl rotamer B
    inter['coordinates'][4] = me_xyz[0, :]
    inter['coordinates'][5] = me_xyz[3, :]
    inter['coordinates'][6] = me_xyz[1, :]
    inter['coordinates'][7] = me_xyz[2, :]
    inter['zeeman']['matrix'][4] = shift_tensor[0]
    inter['zeeman']['matrix'][5] = shift_tensor[3]
    inter['zeeman']['matrix'][6] = shift_tensor[1]
    inter['zeeman']['matrix'][7] = shift_tensor[2]
    for n in range(4):
        for k in range(4):
            inter['coupling']['scalar'][4 + n][4 + k] = j_coupling[n][k]

    # Interactions within methyl rotamer C
    inter['coordinates'][8] = me_xyz[0, :]
    inter['coordinates'][9] = me_xyz[2, :]
    inter['coordinates'][10] = me_xyz[3, :]
    inter['coordinates'][11] = me_xyz[1, :]
    inter['zeeman']['matrix'][8] = shift_tensor[0]
    inter['zeeman']['matrix'][9] = shift_tensor[2]
    inter['zeeman']['matrix'][10] = shift_tensor[3]
    inter['zeeman']['matrix'][11] = shift_tensor[1]
    for n in range(4):
        for k in range(4):
            inter['coupling']['scalar'][8 + n][8 + k] = j_coupling[n][k]

    # Formalism and basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # High accuracy
    sys['disable'] = ['zte']

    # Methyl turning generator
    tau_m = 1e-11
    k_jump = 1 / (2 * tau_m)
    # fmt: off
    inter['chem']['rates'] = k_jump * np.array([[-2,  1,  1],
                                                [ 1, -2,  1],
                                                [ 1,  1, -2]])
    # fmt: on

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Get a figure going
    kfigure()
    scale_figure(np.array([1.5, 0.8]))

    # Parameters: 13C NMR
    parameters = {}
    parameters['tau_c'] = 50e-9
    parameters['max_rank'] = 3
    parameters['rho0'] = state(spin_system, 'L+', '13C')
    parameters['coil'] = state(spin_system, 'L+', '13C')
    parameters['decouple'] = []
    parameters['spins'] = ['13C']
    parameters['sweep'] = [-300, 300]
    parameters['npoints'] = 1024
    parameters['axis_units'] = 'Hz'

    # Call frequency domain detection
    spectrum = gridfree(spin_system, slowpass, parameters, 'nmr')

    # Do the plotting
    plt.subplot(1, 2, 1)
    plot_1d(spin_system, np.real(spectrum), parameters)

    # Parameters: 1H NMR
    parameters['tau_c'] = 50e-9
    parameters['max_rank'] = 3
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['spins'] = ['1H']
    parameters['sweep'] = [200, 1000]
    parameters['npoints'] = 2048
    parameters['axis_units'] = 'Hz'

    # Call frequency domain detection
    spectrum = gridfree(spin_system, slowpass, parameters, 'nmr')

    # Do the plotting
    plt.subplot(1, 2, 2)
    plot_1d(spin_system, np.real(spectrum), parameters)

    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    trosy_methyl()
