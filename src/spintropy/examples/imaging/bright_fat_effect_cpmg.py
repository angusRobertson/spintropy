"""
Bright fat effect under CPMG echo train - magnetisation losses
are greater in MRI experiments on J-coupled systems because co-
herences are lost in the depths of the Hilbert space.

Simulation time: minutes, faster with a GPU.

Translated from bright_fat_effect_cpmg.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations


import numpy as np
import scipy.io as sio

from spintropy.demodata import demodata_path
import matplotlib.pyplot as plt

from spintropy import basis, cpmg_dec, create, imaging, kfigure, kgrid, ktitle, kxlabel, kylabel, spinach_capture, state


def bright_fat_effect_cpmg():
    """Bright fat effect under CPMG echo train."""

    # Magnetic induction
    sys = {}
    sys['magnet'] = 3.0

    # Spin system
    sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H']

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]}

    # J-coupling
    n = 6
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 0
    inter['coupling']['scalar'][1][2] = 0
    inter['coupling']['scalar'][0][2] = 0
    inter['coupling']['scalar'][3][4] = 11
    inter['coupling']['scalar'][3][5] = 17
    inter['coupling']['scalar'][4][5] = 23

    # Spins 0,1,2 are molecule A and 3,4,5 are molecule B
    inter['chem'] = {}
    inter['chem']['parts'] = [[0, 1, 2], [3, 4, 5]]

    # Kinetic rate matrix (Hz)
    inter['chem']['rates'] = [[0, 0], [0, 0]]
    inter['chem']['concs'] = [1, 1]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Disable path tracing
    sys['disable'] = ['pt']

    # GPU acceleration (uncomment if available)
    # sys['enable'] = ['gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['decouple'] = []
    parameters['offset'] = 0.0
    parameters['npulses'] = 48
    parameters['dec_time'] = 80e-3

    # Sample geometry
    parameters['dims'] = [0.30, 0.25]
    parameters['npts'] = [100, 200]
    parameters['deriv'] = ['period', 3]

    # Relaxation phantoms and operators
    parameters['rlx_ph'] = []
    parameters['rlx_op'] = []

    # Load phantom data
    left = sio.loadmat(demodata_path('phantoms', 'bright_fat_left.mat'))['left']
    right = sio.loadmat(demodata_path('phantoms', 'bright_fat_right.mat'))['right']

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [1 - left, 1 - right]
    parameters['rho0_st'] = [state(spin_system, 'Lz', [0, 1, 2]), state(spin_system, 'Lz', [3, 4, 5])]
    parameters['coil_ph'] = [np.ones(parameters['npts'])]
    parameters['coil_st'] = [state(spin_system, 'Lx', '1H')]

    # No diffusion or flow
    parameters['u'] = np.zeros(parameters['npts'])
    parameters['v'] = np.zeros(parameters['npts'])
    parameters['diff'] = 0

    # Run the simulation
    mri = imaging(spin_system, cpmg_dec, parameters)

    # Plotting
    fig = kfigure()
    ax = fig.add_subplot(111, projection='3d')
    X, Y = np.meshgrid(np.arange(1, mri.shape[1] + 1), np.arange(1, mri.shape[0] + 1))
    ax.plot_surface(X, Y, np.abs(mri), cmap='viridis')
    ax.invert_xaxis()
    kxlabel('FOV1, px', ax=ax)
    kylabel('FOV2, px', ax=ax)
    kgrid(ax)
    ktitle('Bright fat effect under CPMG echo train', ax=ax)

    # The default three-dimensional view, seen orthographically
    ax.view_init(elev=30, azim=-127.5)
    ax.set_proj_type('ortho')
    plt.show()

    spinach_capture(mri=mri)


if __name__ == '__main__':
    bright_fat_effect_cpmg()
