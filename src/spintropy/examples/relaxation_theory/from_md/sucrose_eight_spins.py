"""
One of the calculations reported in the JMR paper with Jim Prestegard:
an eight-spin subsystem from the glucose ring of sucrose - an illustra-
tion of incorrect viscosity of TIP3P water.

The experimental value of tau_c for sucrose is around 90 ps (and this
is correctly reproduced by OPC and TIP5P water), but TIP3P only agrees
with Redfield theory when tau_c is set to 37 ps in the latter.

Here, numerical relaxation superoperator computed from a long MD tra-
jectory is compared with the analytical one computed using the isotro-
pic rotational diffusion approximation.

              https://doi.org/10.1016/j.jmr.2020.106891

Translated from sucrose_eight_spins.m

Calculation time: hours, with most of the time spent
                  computing MD frame Hamiltonians

MATLAB implementation author(s):

    jpresteg@uga.edu
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import copy

import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from matplotlib.axes import Axes

from spintropy.demodata import demodata_path
from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    dipolar,
    hamiltonian,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    ngce,
    orientation,
    relaxation,
    report,
    spinach_capture,
)


@add_citation('Kuprov2021', 'Relaxation from molecular dynamics trajectories')
def sucrose_eight_spins():
    """Eight-spin subsystem from sucrose glucose ring: MD vs Redfield."""

    # Eight-spin system
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H']}

    # Reduced basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': 3}

    # Analytical relaxation theory
    inter = {}
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'labframe'
    inter['tau_c'] = [37e-12]
    inter['temperature'] = 298

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set laboratory frame assumptions
    spin_system = assume(spin_system, 'labframe')

    # Get coherent Hamiltonian
    H0, _ = hamiltonian(spin_system)

    # Load MD trajectory, dims: (XYZ, spins, time)
    mat_data = scipy.io.loadmat(demodata_path('traj', 'suc_eight_spin_traj.mat'))
    traj = mat_data['traj']
    dt = mat_data['dt'].item()

    # 50k frames is enough here
    traj = traj[:, :, :50000]
    ref_frame = 0

    # Compute Hamiltonian for each trajectory frame
    report(spin_system, 'computing MD frame Hamiltonians...')
    n_frames = traj.shape[2]
    H1 = [None] * n_frames
    # DIV: 10f904cbb364e2b02ee7a2
    for n in range(n_frames):
        # Localise system object
        spinsys_loc = copy.deepcopy(spin_system)

        # Hush up Spinach output
        spinsys_loc['sys']['output'] = 'hush'

        # Pull a trajectory frame
        traj_slice = traj[:, :, n]

        # Set current coordinates
        spinsys_loc['inter']['coordinates'] = [traj_slice[:, k].astype(float) for k in range(8)]
        spinsys_loc['inter']['pbc'] = []
        spinsys_loc = dipolar(spinsys_loc)

        # Get the anisotropic part of the Hamiltonian
        _, Q = hamiltonian(spinsys_loc, compute_aniso=True)
        H1[n] = orientation(Q, [0, 0, 0])

    # Get relaxation superoperator from the MD trajectory
    R_gce, dR_gce = ngce(spin_system, H0, H1, dt, inter['tau_c'][0], 0, calc_err=True)

    # Load reference frame coordinates
    spin_system['inter']['coordinates'] = [traj[:, k, ref_frame].astype(float) for k in range(8)]
    spin_system['inter']['pbc'] = []
    spin_system = dipolar(spin_system)

    # Get analytical Redfield matrix
    R_red = relaxation(spin_system)

    # Get relaxation rates
    gce_rates_stdm = dR_gce.diagonal()
    gce_rates = R_gce.diagonal()
    # DIV: 213b69dabec9f7de82288e
    red_rates = np.real(R_red.diagonal())

    # Draw a diagonal straight line
    min_rate = min(np.min(gce_rates), np.min(red_rates))
    max_rate = max(np.max(gce_rates), np.max(red_rates))
    kfigure()
    plt.plot([min_rate, max_rate], [min_rate, max_rate], 'b-')

    # Plot with 95% confidence intervals
    plt.errorbar(gce_rates, red_rates, xerr=2 * gce_rates_stdm, linestyle='none', marker='o', color='r')
    kxlabel('relaxation rates, mol. dyn.')
    kylabel('relaxation rates, rot. diff.')
    _xlim_padded()
    _ylim_padded()
    kgrid()

    plt.show()

    spinach_capture(gce_rates=gce_rates, red_rates=red_rates, gce_rates_stdm=gce_rates_stdm)


def _xlim_padded(ax: Axes | None = None) -> None:
    """Pads the horizontal limits of one set of axes around the data range."""

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad the horizontal limits by 7% of the data range on each side
    # DIV: 2032f01945afd08854eb90
    ax.set_xmargin(0.07)
    ax.autoscale(enable=True, axis='x', tight=False)


def _ylim_padded(ax: Axes | None = None) -> None:
    """Pads the vertical limits of one set of axes around the data range."""

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad the vertical limits by 7% of the data range on each side
    # DIV: 2032f01945afd08854eb90
    ax.set_ymargin(0.07)
    ax.autoscale(enable=True, axis='y', tight=False)


if __name__ == '__main__':
    sucrose_eight_spins()
