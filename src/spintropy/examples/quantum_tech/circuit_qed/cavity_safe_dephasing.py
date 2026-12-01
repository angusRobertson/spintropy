"""
Stark-assisted flux-noise evasion (SAFE) for a cavity dispersively
coupled to a flux-tunable transmon, Chapter 4 of Yunwei Lu's PhD
thesis (Northwestern University, 2026). The transmon frequency ri-
des on 1/f flux noise, which the dispersive coupling passes on to
the cavity frequency; a weak off-resonant drive on the transmon
Stark-shifts the cavity transition by an amount whose flux depen-
dence cancels the direct one at the dynamical sweet spot. Flux
noise trajectories are synthesised with pink_noise(), each one is
propagated under the Lindblad master equation in the frame rota-
ting with the drive, and the ensemble average of the cavity cohe-
rence between the dressed |g,0> and |g,1> states yields the pure
dephasing time with and without the drive. The sweet spot drive
amplitude is located numerically from the flux susceptibility of
the dressed cavity transition and compared with Eq. (4.22) of the
thesis; the noise spectrum and the coherence decay reproduce Figs.
E.1 and 4.3(d) of the thesis with representative parameters.

Translated from cavity_safe_dephasing.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.optimize import brentq

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    eig,
    hamiltonian,
    hilb2liouv,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    operator,
    pink_noise,
    propagator,
    relaxation,
    spinach_capture,
    state,
)


@add_citation('Lu2026', 'Superconducting qubit control and coherence engineering')
def cavity_safe_dephasing():
    """SAFE suppression of 1/f flux-noise dephasing of a dispersively coupled cavity."""

    # Transmon anharmonicity, transmon-cavity exchange coupling, and their detuning, Hz
    anharm = -200e6
    g_bc = 100e6
    delta_bc = 1.0e9

    # Dispersive shift and the sensitivities of the cavity terms to the transmon frequency
    chi = 2 * (g_bc / delta_bc) ** 2 * anharm
    sens_c = (g_bc / delta_bc) ** 2
    sens_x = -4 * anharm * g_bc**2 / delta_bc**3

    # Transmon frequency sensitivity to flux, rad/s per flux quantum
    dwb_dphi = 2 * np.pi * 6e9

    # Flux noise amplitude in flux quanta and the ultraviolet cutoff, Hz
    noise_amp = 1e-5
    f_uv = 5e7

    # Transmon-drive detuning, Hz
    delta_bd = -19e6

    # Transmon and cavity relaxation times, seconds
    t1_b = 50e-6
    t1_c = 2.1e-3

    # Time step, number of steps, coherence sampling stride, and trajectory count
    dt = 1e-8
    nsteps = 25000
    stride = 100
    ntraj = 200

    # Length of the noise synthesis grid and the infrared cutoff at its frequency resolution, Hz
    nlong = 2**19
    f_ir = 1 / (nlong * dt)

    # Four-level transmon in the drive frame and a three-level cavity in its own frame
    # DIV: 641e98817876a91706df3a
    sys = {'magnet': 0}
    sys['isotopes'] = ['T4', 'C3']
    inter = {'modes': {}}
    inter['modes']['frqs'] = [delta_bd, 0]
    inter['modes']['anharms'] = [anharm, None]
    inter['modes']['lifetimes'] = [t1_b, t1_c]
    inter['modes']['kerr'] = [[None, None], [None, None]]
    inter['modes']['kerr'][0][1] = chi
    inter['temperature'] = 0
    bas = {'approximation': 'none'}

    # Hilbert space twin for the dressed states
    bas['formalism'] = 'zeeman-hilb'
    ss_hilb = create(sys, inter)
    ss_hilb = basis(ss_hilb, bas)

    # Hilbert space Hamiltonian, drive operator, and flux noise operator, Eqs. (4.16) and (4.33)
    # DIV: 191fdcaede0eb6791d9ff3
    H_hilb, _ = hamiltonian(assume(ss_hilb, 'labframe'))
    drive_op = operator(ss_hilb, 'C', 0) + operator(ss_hilb, 'A', 0)
    noise_op = (
        operator(ss_hilb, 'N', 0) + sens_c * operator(ss_hilb, 'N', 1) + sens_x * operator(ss_hilb, ['N', 'N'], [0, 1])
    )

    # Positions of the bare |g,0> and |g,1> states
    # DIV: b5dd75969135ff645866d9
    idx0 = np.flatnonzero(np.real(state(ss_hilb, ['BL1', 'BL1'], [0, 1]).diagonal()) > 0.5)
    idx1 = np.flatnonzero(np.real(state(ss_hilb, ['BL1', 'BL2'], [0, 1]).diagonal()) > 0.5)

    # Analytical sweet spot drive amplitude, Eq. (4.22), rad/s
    omega0_an = 2 * np.pi * np.sqrt(delta_bd**3 / (4 * anharm))

    # Numerical sweet spot from the flux susceptibility of the dressed cavity transition
    # DIV: 9686a2117a23c083bafb00
    omega0 = brentq(
        lambda omega: _suscept(H_hilb, noise_op, drive_op, omega, idx0, idx1),
        0.5 * omega0_an,
        1.5 * omega0_an,
    )
    print(
        'sweet spot drive amplitude, MHz: analytical '
        + f'{omega0_an / (2 * np.pi * 1e6):.3f}'
        + ', numerical '
        + f'{omega0 / (2 * np.pi * 1e6):.3f}'
    )

    # Liouville space for the dissipative dynamics
    bas['formalism'] = 'zeeman-liouv'
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Drift, drive, and flux noise generators with the mode dissipators
    # DIV: 0b57995efe241642e7f824
    L_drift = hamiltonian(assume(spin_system, 'labframe'))[0] + 1j * relaxation(spin_system)
    L_drive = operator(spin_system, 'C', 0) + operator(spin_system, 'A', 0)
    L_noise = (
        operator(spin_system, 'N', 0)
        + sens_c * operator(spin_system, 'N', 1)
        + sens_x * operator(spin_system, ['N', 'N'], [0, 1])
    )

    # Flux noise trajectories windowed from the long grid, transmon frequency units, rad/s
    # DIV: 8da80486deca267d0a90b6
    np.random.seed(1)
    dwb = np.zeros((ntraj, nsteps))
    for m in range(ntraj):
        dphi = pink_noise(noise_amp, dt, nlong, 1, f_ir, f_uv)
        dwb[m, :] = dwb_dphi * dphi[0, :nsteps]

    # Frequency grid for the propagator table
    # DIV: 44e9b8f973e32fd509870c
    ngrid = 401
    dw_max = np.max(np.abs(dwb))
    dw_grid = np.linspace(-dw_max, dw_max, ngrid)
    grid_idx = np.floor((dwb + dw_max) * (ngrid - 1) / (2 * dw_max) + 0.5).astype(int)

    # Time axis of the recorded coherence
    # DIV: 55aa291e4123fed961fddf
    time_axis = dt * stride * np.arange(1, nsteps // stride + 1)

    # Preallocate the coherence decays and dephasing times
    signals = np.zeros((2, time_axis.size))
    t2_times = np.zeros(2)
    tphi_times = np.zeros(2)
    drives = np.array([0, omega0])

    # Loop over the undriven and the driven case
    for k in range(2):
        # Dressed states adiabatically connected to |g,0> and |g,1>
        # DIV: 4d3fed94fd5f64d289b881
        vals, vecs = eig((H_hilb + drives[k] * drive_op).toarray())
        k0 = np.argmax(np.abs(vecs[idx0, :]))
        k1 = np.argmax(np.abs(vecs[idx1, :]))
        phi0 = vecs[:, k0]
        phi1 = vecs[:, k1]
        print('dressed transition frequency, kHz: ' + f'{np.real(vals[k1] - vals[k0]) / (2 * np.pi * 1e3):.2f}')

        # Equal superposition initial state and the coherence detection state
        # DIV: 44079871aa77d9654cd034
        rho = hilb2liouv(np.outer(phi0 + phi1, (phi0 + phi1).conj()) / 2, 'statevec')
        coil = hilb2liouv(np.outer(phi0, phi1.conj()), 'statevec')

        # Table of propagators over the frequency grid
        # DIV: 320f439dec3bcaddf4765d
        P = [None] * ngrid
        for n in range(ngrid):
            P_n = propagator(spin_system, L_drift + drives[k] * L_drive + dw_grid[n] * L_noise, dt)
            P[n] = P_n.toarray() if sps.issparse(P_n) else P_n

        # Ensemble average of the coherence over the noise trajectories
        # DIV: 53554e366608430d1b4cf1
        coherence = np.zeros(time_axis.size, dtype=complex)
        for m in range(ntraj):
            rho_traj = rho
            for n in range(nsteps):
                rho_traj = P[grid_idx[m, n]] @ rho_traj
                if (n + 1) % stride == 0:
                    coherence[(n + 1) // stride - 1] = coherence[(n + 1) // stride - 1] + coil.conj() @ rho_traj
        signals[k, :] = 2 * np.abs(coherence) / ntraj

        # Coherence and pure dephasing times, Eq. (E.2), from the 1/e crossing
        # of the Gaussian decay or from an exponential fit
        # DIV: f09b0f252356db41aa8289
        if signals[k, -1] < np.exp(-1):
            t2_times[k] = time_axis[np.flatnonzero(signals[k, :] < np.exp(-1))[0]]
            tphi_times[k] = t2_times[k] / np.sqrt(1 - t2_times[k] / (2 * t1_c))
        else:
            decay_fit = np.polyfit(time_axis, np.log(signals[k, :]), 1)
            t2_times[k] = -1 / decay_fit[0]
            tphi_times[k] = 1 / (1 / t2_times[k] - 1 / (2 * t1_c))

    # Analytical undriven pure dephasing time, Eq. (4.89), and the sweet spot
    # residual, Eq. (4.87), with K/2pi in Hz as in the thesis
    tphi_undriven = 1 / (noise_amp * dwb_dphi * sens_c * np.sqrt(2 * np.abs(np.log(2 * np.pi * f_ir * t2_times[0]))))
    tphi_driven = 1 / ((dwb_dphi * noise_amp) ** 2 / (4 * np.abs(anharm)) + (delta_bd / (4 * anharm)) ** 2 / t1_b)
    print(
        'pure dephasing time without the drive, us: simulated '
        + f'{1e6 * tphi_times[0]:.1f}'
        + ', analytical '
        + f'{1e6 * tphi_undriven:.1f}'
    )
    print(
        'pure dephasing time with the drive, us: simulated '
        + f'{1e6 * tphi_times[1]:.1f}'
        + ', analytical '
        + f'{1e6 * tphi_driven:.1f}'
    )

    # Power spectral density of the windowed flux noise trajectories, Fig. E.1
    # DIV: ad27fee83e74ae7b09d7c0
    freqs = np.arange(1, nsteps // 2 + 1) / (nsteps * dt)
    psd = np.mean(np.abs(np.fft.fft(dwb / dwb_dphi, axis=1)) ** 2, axis=0) * dt / nsteps
    psd = psd[1 : nsteps // 2 + 1]
    band = (freqs > 2e4) & (freqs < 1e7)

    # Validate the noise spectrum, the sweet spot location, and the dephasing suppression
    if np.abs(np.mean(psd[band] * freqs[band]) / noise_amp**2 - 1) > 0.2:
        raise RuntimeError('flux noise spectrum deviates from 1/f.')
    if np.abs(omega0 / omega0_an - 1) > 0.5:
        raise RuntimeError('numerical sweet spot deviates from the analytical estimate.')
    if (tphi_times[0] > 2 * tphi_undriven) or (tphi_times[0] < tphi_undriven / 2):
        raise RuntimeError('undriven dephasing time deviates from the analytical estimate.')
    if tphi_times[1] < 5 * tphi_times[0]:
        raise RuntimeError('SAFE drive did not suppress the cavity dephasing.')

    # Plot the noise spectrum and the coherence decays
    # DIV: 41eb57e834eade4315b21f
    kfigure()
    plt.subplot(1, 2, 1)
    plt.loglog(freqs, psd, '.', freqs, noise_amp**2 / freqs, 'r-')
    kgrid()
    kxlabel('frequency, Hz')
    kylabel(r'$S(f)$, $\Phi_0^2$/Hz')
    ktitle('flux noise spectrum')
    plt.subplot(1, 2, 2)
    plt.plot(1e6 * time_axis, signals.T)
    kgrid()
    plt.ylim([0, 1.05])
    kxlabel(r'time, $\mu$s')
    kylabel('cavity coherence')
    ktitle('SAFE Ramsey decay')
    klegend(['no drive', 'sweet spot drive'], loc='lower left')

    plt.show()

    spinach_capture(freqs=freqs, time_axis=time_axis, omega0=omega0, omega0_an=omega0_an, tphi_driven=tphi_driven)


# Flux susceptibility of the dressed |g,0> to |g,1> cavity transition, Eq. (4.19)
def _suscept(H_hilb, noise_op, drive_op, omega0, idx0, idx1):
    """Flux susceptibility of the dressed |g,0> to |g,1> cavity transition."""

    # Flux noise operator shifts for the central difference
    dw = 2 * np.pi * 1e3
    shifts = np.array([-dw, dw])
    frqs = np.zeros(2)

    # Dressed transition frequency at each shift
    for k in range(2):
        # DIV: 908af5b3a4f69658f56558
        vals, vecs = eig((H_hilb + omega0 * drive_op + shifts[k] * noise_op).toarray())
        k0 = np.argmax(np.abs(vecs[idx0, :]))
        k1 = np.argmax(np.abs(vecs[idx1, :]))
        frqs[k] = np.real(vals[k1] - vals[k0])

    # Central difference of the transition frequency
    dnm = (frqs[1] - frqs[0]) / (2 * dw)
    return dnm


if __name__ == '__main__':
    cavity_safe_dephasing()
