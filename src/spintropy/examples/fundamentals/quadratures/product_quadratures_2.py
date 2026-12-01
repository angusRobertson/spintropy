"""
A test of Lie-group product quadratures on a chirped frequency
oscillator with radiation damping that has a state-dependent
and time-dependent evolution generator. The radiation damping
term follows Bloembergen and Pound:

         https://doi.org/10.1103/PhysRev.95.8

Translated from product_quadratures_2.m

MATLAB implementation author(s):

    a.acharya@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import (
    add_citation,
    bootstrap,
    euler2dcm,
    iserstep,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    scale_figure,
    spinach_capture,
)
from spintropy.kernel.backend import to_cpu, to_gpu

import matplotlib.pyplot as plt


@add_citation('Bloembergen1954', 'Radiation damping term')
def product_quadratures_2():
    """Lie-group product quadratures on a chirped oscillator with radiation damping."""

    # Set system parameters: 400 Hz/s chirp rate, 10 Hz
    # relaxation rates and 40 Hz radiation damping
    cr = 2 * np.pi * 400
    r1 = 10
    r2 = 10
    rrd = 40

    # Bootstrap the object
    spin_system = bootstrap()

    # Make Bloch-Maxwell generator
    def G(t, mu):
        return -1j * np.array([[r2, cr * t, 0], [-cr * t, r2, 0], [0, 0, r1]]) - 1j * rrd * np.array(
            [[mu[2], 0, 0], [0, mu[2], 0], [-mu[0], -mu[1], 0]]
        )

    # Set initial magnetisation
    mu0 = euler2dcm(0, np.pi * 178 / 180, 0) @ np.array([0, 0, 1])

    # Run reference RKMK-DP8 simulation and keep the trajectory
    np_ref = 2**12
    dt_ref = 0.5 / (np_ref - 1)
    mu_traj = np.zeros((3, np_ref))
    mu_traj[:, 0] = mu0
    for n in range(1, np_ref):
        t_curr = (n - 1) * dt_ref
        # DIV: ebfc15ef14c7d610ccbb4d
        mu_next = to_cpu(iserstep(spin_system, [G, t_curr, 'RKMK-DP8'], mu_traj[:, n - 1], dt_ref))

        # An all-zero imaginary part is dropped, and a nonzero one makes the trajectory complex
        # DIV: 26e73071c747f7586e835c
        if np.iscomplexobj(mu_next) and not np.any(mu_next.imag):
            mu_next = mu_next.real
        if np.iscomplexobj(mu_next) and not np.iscomplexobj(mu_traj):
            mu_traj = mu_traj.astype(complex)
        mu_traj[:, n] = mu_next
    mu_ref = mu_traj[:, -1]

    # The reference state goes where step() leaves the states
    # DIV: a69b53b2968b3f04df99fe
    if 'gpu' in spin_system['sys']['enable']:
        mu_ref = to_gpu(mu_ref)

    # Benchmark arrays
    np_arr = np.ceil(2.0 ** np.linspace(8, 11, 10)).astype(int)
    bench = np.zeros((np_arr.size, 7))

    # Benchmarking loop
    for k in range(np_arr.size):
        # Half a second
        dt = 0.5 / (np_arr[k] - 1)

        # Piecewise-constant, left edge
        mu = mu0
        for n in range(1, np_arr[k]):
            t_curr = (n - 1) * dt
            mu = iserstep(spin_system, [G, t_curr, 'PWCL'], mu, dt)
        bench[k, 0] = to_cpu(np.linalg.norm(mu - mu_ref) / np.linalg.norm(mu_ref))

        # Lie group, order 2
        mu = mu0
        for n in range(1, np_arr[k]):
            t_curr = (n - 1) * dt
            mu = iserstep(spin_system, [G, t_curr, 'LG2'], mu, dt)
        bench[k, 1] = to_cpu(np.linalg.norm(mu - mu_ref) / np.linalg.norm(mu_ref))

        # Lie group, order 4
        mu = mu0
        for n in range(1, np_arr[k]):
            t_curr = (n - 1) * dt
            mu = iserstep(spin_system, [G, t_curr, 'LG4'], mu, dt)
        bench[k, 2] = to_cpu(np.linalg.norm(mu - mu_ref) / np.linalg.norm(mu_ref))

        # Lie group, order 4 (from Casas-Iserles Appendix A1)
        mu = mu0
        for n in range(1, np_arr[k]):
            t_curr = (n - 1) * dt
            mu = iserstep(spin_system, [G, t_curr, 'LG4A'], mu, dt)
        bench[k, 3] = to_cpu(np.linalg.norm(mu - mu_ref) / np.linalg.norm(mu_ref))

        # Fourth-order RKMK
        mu = mu0
        for n in range(1, np_arr[k]):
            t_curr = (n - 1) * dt
            mu = iserstep(spin_system, [G, t_curr, 'RKMK4'], mu, dt)
        bench[k, 4] = to_cpu(np.linalg.norm(mu - mu_ref) / np.linalg.norm(mu_ref))

        # Fifth-order Dormand-Prince RKMK
        mu = mu0
        for n in range(1, np_arr[k]):
            t_curr = (n - 1) * dt
            mu = iserstep(spin_system, [G, t_curr, 'RKMK-DP5'], mu, dt)
        bench[k, 5] = to_cpu(np.linalg.norm(mu - mu_ref) / np.linalg.norm(mu_ref))

        # Eighth-order Dormand-Prince RKMK
        mu = mu0
        for n in range(1, np_arr[k]):
            t_curr = (n - 1) * dt
            mu = iserstep(spin_system, [G, t_curr, 'RKMK-DP8'], mu, dt)
        bench[k, 6] = to_cpu(np.linalg.norm(mu - mu_ref) / np.linalg.norm(mu_ref))

    # Plotting
    kfigure()
    scale_figure(np.array([1.8, 1.0]))
    time_axis = np.linspace(0, 0.5, np_ref)
    plt.subplot(1, 2, 1)
    plt.plot(time_axis, mu_traj.T)
    kgrid()
    plt.xlim([time_axis[0], time_axis[-1]])
    plt.gca().set_ymargin(0.07)
    kxlabel('time, seconds')
    kylabel('magnetisation, a.u.')
    klegend(['x-magnetisation', 'y-magnetisation', 'z-magnetisation'], loc='best')
    plt.subplot(1, 2, 2)
    plt.plot(np_arr, bench)
    kgrid()
    plt.xlim([np_arr[0], np_arr[-1]])
    plt.ylim([1e-7, 1e0])
    plt.gca().set_yscale('log')
    plt.gca().set_xscale('log')
    kxlabel('number of points in the time grid')
    kylabel(r'$\|$difference$\|$/$\|$exact$\|$')
    klegend(['LP', 'LG-2', 'LG-4', 'LG-4A', 'RKMK4', 'RKMK-DP5', 'RKMK-DP8'], loc='best')
    plt.gca().set_yticks(10.0 ** np.arange(-7, 1, 2))
    plt.gca().grid(True, which='minor', linestyle='-', color=(0.9, 0.9, 0.9))
    plt.gca().grid(True, which='major', color=(0.9, 0.9, 0.9))

    # Compute empirical convergence orders
    idx = np.arange(int(np.floor(2 * np_arr.size / 3)) - 1, np_arr.size)
    log_np = np.log(np_arr[idx])
    method_names = ['PWCL', 'LG2', 'LG4', 'LG4A', 'RKMK4', 'RKMK-DP5', 'RKMK-DP8']

    # Print empirical convergence orders
    print('\nEmpirical convergence orders (slope of log-log error curve):')
    print('------------------------------------------------------------')
    for n in range(bench.shape[1]):
        log_err = np.log(bench[idx, n])
        p = np.polyfit(log_np, log_err, 1)
        q_empirical = -p[0]
        print(f'{method_names[n]:<10} : {q_empirical:6.3f}')
    print('------------------------------------------------------------')

    # Display the figure
    plt.show()

    spinach_capture(time_axis=time_axis, mu_traj=mu_traj, bench=bench)


if __name__ == '__main__':
    product_quadratures_2()
