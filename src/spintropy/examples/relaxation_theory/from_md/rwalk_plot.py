"""
A plot of a typical random walk on a sphere.

Translated from rwalk_plot.m

MATLAB implementation author(s):

    jpresteg@uga.edu
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import euler2dcm, kfigure, kgrid, rwalk


def rwalk_plot():
    """Plot of a random walk on a sphere."""

    # tau_c and number of steps per tau_c
    tau_c = 6e-9
    tc_steps = 500
    dt = tau_c / tc_steps

    # Total number of steps
    tot_nsteps = 5000

    # Euler angles of random walk
    # DIV: bdd60567be899f5d08ef2c
    np.random.seed(None)
    eulers = rwalk(tot_nsteps, tau_c, dt)

    # Trajectory preallocation
    traj = np.zeros((3, eulers.shape[0]))

    # Trajectory
    for n in range(eulers.shape[0]):
        traj[:, n] = euler2dcm(eulers[n, :]) @ np.array([0, 0, 1])

    # Plotting
    # DIV: d6625f2a4be012798ab197
    fig = kfigure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(traj[0, :], traj[1, :], traj[2, :])
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.set_box_aspect([1, 1, 1])
    kgrid(ax)

    # The default three-dimensional view, seen orthographically
    # DIV: b88795016791e5f602d450
    ax.view_init(elev=30, azim=-127.5)
    ax.set_proj_type('ortho')
    plt.show()


if __name__ == '__main__':
    rwalk_plot()
