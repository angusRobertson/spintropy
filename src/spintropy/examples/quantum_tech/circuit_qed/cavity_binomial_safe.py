"""
Binomial bosonic code |0L>=(|0>+|4>)/sqrt(2), |1L>=|2> in a cavity
dispersively coupled to a flux-tunable transmon ancilla, and the
protection of its coherences from 1/f flux noise by a Stark-assis-
ted flux-noise evasion (SAFE) drive on the transmon, Sec. 4.4.1 and
Fig. 4.4(a,b) of Yunwei Lu's PhD thesis (Northwestern University,
2026). The flux noise dephasing rates of the code and error space
coherences are computed from the flux sensitivities of the dressed
cavity transition frequencies as functions of the transmon-drive
detuning, Eq. (4.93); at the common minimum the logical state |+L>
is then propagated for 300 microseconds along 1/f flux noise tra-
jectories under the Lindblad master equation, with and without the
drive, and the decoherence-only infidelity of Eq. (4.94) and the
Wigner function of the cavity state are reported.

Translated from cavity_binomial_safe.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.linalg import block_diag

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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
    num2str,
    operator,
    pink_noise,
    propagator,
    relaxation,
    spinach_capture,
    state,
    wigner_fock,
)


@add_citation('Lu2026', 'Superconducting qubit control and coherence engineering')
def cavity_binomial_safe():
    """SAFE protection of a binomial bosonic code from 1/f flux noise."""

    # Transmon anharmonicity placing the sweet spot of Eq. (C.22) at -30 MHz for a 10 MHz drive, Hz
    anharm = -67e6

    # Transmon-cavity exchange coupling and detuning giving a 0.5 MHz dispersive shift, Hz
    g_bc = 86e6
    delta_bc = 1.414e9

    # Dispersive shift and the sensitivities of the cavity terms to the transmon frequency
    chi = 2 * (g_bc / delta_bc) ** 2 * anharm
    sens_c = (g_bc / delta_bc) ** 2
    sens_x = -4 * anharm * g_bc**2 / delta_bc**3

    # Transmon frequency sensitivity to flux, rad/s per flux quantum
    dwb_dphi = 2 * np.pi * 6e9

    # Flux noise amplitude in flux quanta and the ultraviolet cutoff, Hz
    noise_amp = 1e-5
    f_uv = 5e7

    # Drive amplitude, rad/s, and the transmon-drive detunings to scan, Hz
    omega0 = 2 * np.pi * 10e6
    # DIV: 8e7bae14273915e6931f7a
    detunings = -np.arange(20, 80 + 1, 1) * 1e6

    # Transmon and cavity relaxation times, seconds
    t1_b = 50e-6
    t1_c = 20e-3

    # Time step, number of steps, infidelity sampling stride, and trajectory count
    dt = 1e-8
    nsteps = 30000
    stride = 300
    ntraj = 100

    # Length of the noise synthesis grid and the infrared cutoff at its frequency resolution, Hz
    nlong = 2**19
    f_ir = 1 / (nlong * dt)

    # Fock state pairs whose coherences matter for the code, Sec. 4.4.1
    pairs = np.array([[2, 0], [4, 2], [4, 0], [3, 0], [4, 3], [2, 1], [3, 1]])

    # Three-level transmon and a five-level cavity, both in their own frames
    # DIV: 17960df93bfc0f6864cd00
    sys = {'magnet': 0}
    sys['isotopes'] = ['T3', 'C5']
    inter = {'modes': {}}
    inter['modes']['frqs'] = [0, 0]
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

    # Hamiltonian without the detuning term, detuning, drive, and flux noise operators
    # DIV: 0920420e47ff6d9bd93190
    H_hilb, _ = hamiltonian(assume(ss_hilb, 'labframe'))
    num_b = operator(ss_hilb, 'N', 0)
    drive_op = operator(ss_hilb, 'C', 0) + operator(ss_hilb, 'A', 0)
    noise_op = num_b + sens_c * operator(ss_hilb, 'N', 1) + sens_x * operator(ss_hilb, ['N', 'N'], [0, 1])

    # Positions of the bare |g,n> states
    # DIV: 5fbf63828ecebcc850d470
    idx = np.zeros(5, dtype=int)
    for n in range(5):
        idx[n] = np.flatnonzero(np.real(state(ss_hilb, ['BL1', 'BL' + str(n + 1)], [0, 1]).diagonal()) > 0.5).item()

    # Flux noise dephasing rates of the code coherences with and without the drive, Eq. (4.93) with |ln(omega_ir*t)|=4
    # DIV: 783684d3e70a572bb2349d
    rates = np.zeros((pairs.shape[0], detunings.size))
    dw = 2 * np.pi * 1e3
    for n in range(detunings.size):
        dressed = _dressed_ens(H_hilb + 2 * np.pi * detunings[n] * num_b, noise_op, drive_op, omega0, idx, dw)
        rates[:, n] = noise_amp * dwb_dphi * np.sqrt(2 * 4) * np.abs(dressed[pairs[:, 0]] - dressed[pairs[:, 1]])

    # Operating detuning at the median of the rate minima, and the undriven rates there
    # DIV: 1fd7a4ac5510f757ee5392
    min_idx = np.argmin(rates, axis=1)
    op_idx = int(np.floor(np.median(min_idx) + 0.5))
    delta_bd = detunings[op_idx]
    dressed = _dressed_ens(H_hilb + 2 * np.pi * delta_bd * num_b, noise_op, drive_op, 0, idx, dw)
    rates_off = noise_amp * dwb_dphi * np.sqrt(2 * 4) * np.abs(dressed[pairs[:, 0]] - dressed[pairs[:, 1]])

    # Report the suppression at the operating detuning
    # DIV: cb8e93e41d8e7f2c87f78e
    print(
        'rate minima at '
        + _num2str_format(-detunings[min_idx] / 1e6, '%.0f ')
        + 'MHz, operating detuning '
        + num2str(-delta_bd / 1e6)
        + ' MHz'
    )
    print('suppression factors at the operating detuning: ' + _num2str_format(rates_off / rates[:, op_idx], '%.1f '))

    # Validate the sweet spot window
    if np.any(min_idx == 0) or np.any(min_idx == detunings.size - 1):
        raise RuntimeError('dephasing rate minima are outside the detuning window.')
    if np.any(rates_off / rates[:, op_idx] < 5):
        raise RuntimeError('SAFE drive does not suppress all code coherence dephasing rates fivefold.')

    # Plot the dephasing rates, Fig. 4.4(a)
    # DIV: 899cda3882923ed7d6e9d6
    kfigure()
    plt.subplot(1, 3, 1)
    plt.semilogy(-detunings / 1e6, 1e-9 * rates.T)
    kgrid()
    kxlabel(r'$-\Delta_{bd}/2\pi$, MHz')
    kylabel('dephasing rate, 1/ns')
    ktitle('binomial code coherences')
    klegend([rf'$\gamma_{{{pair[0]},{pair[1]}}}$' for pair in pairs], loc='lower right')

    # Liouville space for the dissipative dynamics
    bas['formalism'] = 'zeeman-liouv'
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Drift, drive, and flux noise generators with the mode dissipators
    L_drift = (
        hamiltonian(assume(spin_system, 'labframe'))[0]
        + 2 * np.pi * delta_bd * operator(spin_system, 'N', 0)
        + 1j * relaxation(spin_system)
    )
    L_drive = operator(spin_system, 'C', 0) + operator(spin_system, 'A', 0)
    L_noise = (
        operator(spin_system, 'N', 0)
        + sens_c * operator(spin_system, 'N', 1)
        + sens_x * operator(spin_system, ['N', 'N'], [0, 1])
    )

    # Flux noise trajectories windowed from the long grid, transmon frequency units, rad/s
    # DIV: 69bf059cd9ff1f2fd87ed8
    np.random.seed(1)
    dwb = np.zeros((ntraj, nsteps))
    for m in range(ntraj):
        dphi = pink_noise(noise_amp, dt, nlong, 1, f_ir, f_uv)
        dwb[m, :] = dwb_dphi * dphi[0, :nsteps]

    # Frequency grid for the propagator table
    # DIV: f44eba9456e3a35f7fc4f9
    ngrid = 201
    dw_max = np.max(np.abs(dwb))
    dw_grid = np.linspace(-dw_max, dw_max, ngrid)
    grid_idx = np.floor((dwb + dw_max) * (ngrid - 1) / (2 * dw_max) + 0.5).astype(int)

    # Time axis of the recorded infidelity
    time_axis = dt * stride * np.arange(1, nsteps // stride + 1)

    # Preallocate infidelities and final cavity states, and set the drive amplitudes of the two cases
    infids = np.zeros((2, time_axis.size))
    rho_cav = np.zeros((5, 5, 3), dtype=complex)
    drives = np.array([0, omega0])

    # Initial cavity state |+L> of the bare binomial code
    psi_code = np.array([1, 0, np.sqrt(2), 0, 1]) / 2
    rho_cav[:, :, 0] = np.outer(psi_code, psi_code.conj())

    # Loop over the undriven and the driven case
    for k in range(2):
        # Dressed states adiabatically connected to |g,0>, |g,2>, and |g,4>,
        # the bare states of the diagonal undriven Hamiltonian
        # DIV: 78e4c1d24005689e524a51
        H_case = (H_hilb + 2 * np.pi * delta_bd * num_b + drives[k] * drive_op).toarray()
        if drives[k] == 0:
            vecs = np.eye(H_case.shape[0])
            vals = np.diag(H_case)
        else:
            vals, vecs = eig(H_case)
        c0 = np.argmax(np.abs(vecs[idx[0], :]))
        c2 = np.argmax(np.abs(vecs[idx[2], :]))
        c4 = np.argmax(np.abs(vecs[idx[4], :]))

        # Phases of the dressed states fixed by their bare state components
        cols = [c0, c2, c4]
        bare = [idx[0], idx[2], idx[4]]
        for j in range(3):
            vecs[:, cols[j]] = vecs[:, cols[j]] * np.abs(vecs[bare[j], cols[j]]) / vecs[bare[j], cols[j]]

        # Logical |+L> state and its closed-system evolution
        # DIV: 65b903e1005e8c8cae6f64
        psi = (vecs[:, c0] + vecs[:, c4]) / 2 + vecs[:, c2] / np.sqrt(2)
        rho = hilb2liouv(np.outer(psi, psi.conj()), 'statevec')
        psi_ideal = vecs @ (np.exp(-1j * np.outer(vals, time_axis)) * (vecs.conj().T @ psi)[:, np.newaxis])

        # Table of propagators over the frequency grid
        # DIV: b5c8e46f19c0a4945f1d62
        P = [None] * ngrid
        for n in range(ngrid):
            P_n = propagator(spin_system, L_drift + drives[k] * L_drive + dw_grid[n] * L_noise, dt)
            P[n] = P_n.toarray() if sps.issparse(P_n) else P_n

        # Ensemble average of the density matrix along the noise trajectories
        # DIV: 86a19a5c555cf9ec3817dd
        rho_avg = np.zeros((rho.size, time_axis.size), dtype=complex)
        for m in range(ntraj):
            rho_traj = rho
            for n in range(nsteps):
                rho_traj = P[grid_idx[m, n]] @ rho_traj
                if (n + 1) % stride == 0:
                    rho_avg[:, (n + 1) // stride - 1] = rho_avg[:, (n + 1) // stride - 1] + rho_traj
        rho_avg = rho_avg / ntraj

        # Decoherence-only infidelity, Eq. (4.94)
        # DIV: e85b40d9c15a35a494c2dc
        for n in range(time_axis.size):
            rho_mat = rho_avg[:, n].reshape(H_case.shape, order='F')
            infids[k, n] = 1 - np.sqrt(np.real(psi_ideal[:, n].conj() @ rho_mat @ psi_ideal[:, n]))

        # Final cavity density matrix with the transmon traced out and
        # the propagator truncation drift of the trace removed
        # DIV: eb48b8c7684a008cac4a62
        rho_end = rho_mat.reshape((5, 3, 5, 3), order='F')
        for t in range(3):
            rho_cav[:, :, k + 1] = rho_cav[:, :, k + 1] + rho_end[:, t, :, t]
        rho_cav[:, :, k + 1] = rho_cav[:, :, k + 1] / np.trace(rho_cav[:, :, k + 1])

    # Report and validate the infidelities
    print(
        'infidelity after '
        + num2str(1e6 * time_axis[-1])
        + ' us: without the drive '
        + f'{infids[0, -1]:.3f}'
        + ', with the drive '
        + f'{infids[1, -1]:.3f}'
    )
    if infids[1, -1] > infids[0, -1] / 3:
        raise RuntimeError('SAFE drive does not reduce the decoherence-induced infidelity threefold.')

    # Wigner functions of the cavity states, Fig. 4.4(b), on a Fock basis padded to fit the displaced states
    # DIV: 6f6954882a846f5184a217
    re_grid, im_grid = np.meshgrid(np.linspace(-3.5, 3.5, 71), np.linspace(-3.5, 3.5, 71))
    alpha = re_grid + 1j * im_grid
    wigners = np.zeros(alpha.shape + (3,))
    for k in range(3):
        wigners[:, :, k] = wigner_fock(block_diag(rho_cav[:, :, k], np.zeros((55, 55))), alpha)

    # Validate the Wigner function normalisation against the unit integral
    if np.abs(np.sum(wigners[:, :, 0]) * (re_grid[0, 1] - re_grid[0, 0]) ** 2 - 1) > 0.05:
        raise RuntimeError('Wigner function of the initial state does not integrate to unity.')

    # Plot the infidelities and the Wigner functions
    # DIV: d783ec67ffee1da191b2bd
    plt.subplot(1, 3, 2)
    plt.plot(1e6 * time_axis, infids.T)
    kgrid()
    kxlabel(r'time, $\mu$s')
    kylabel('infidelity')
    klegend(['no drive', 'sweet spot drive'], loc='upper left')
    ktitle(r'$|+_L\rangle$ decoherence')
    plt.subplot(1, 3, 3)
    plt.contour(re_grid, im_grid, wigners[:, :, 1], linewidths=1)
    plt.contour(re_grid, im_grid, wigners[:, :, 2], linestyles='--', linewidths=1)
    kgrid()
    plt.axis('square')
    kxlabel('$I$')
    kylabel('$Q$')
    ktitle(r'Wigner function after 300 $\mu$s')
    klegend(
        [Line2D([], [], color='k', linewidth=1), Line2D([], [], color='k', linestyle='--', linewidth=1)],
        ['no drive', 'sweet spot drive'],
        loc='upper right',
    )

    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        detunings=detunings,
        rates=rates,
        delta_bd=delta_bd,
        rates_off=rates_off,
        time_axis=time_axis,
        re_grid=re_grid,
        im_grid=im_grid,
    )


# Flux susceptibilities of the dressed |g,n> energies, Eq. (4.19)
def _dressed_ens(H_hilb, noise_op, drive_op, omega0, idx, dw):
    """Flux susceptibilities of the dressed |g,n> energies."""

    energies = np.zeros((2, idx.size), dtype=complex)
    shifts = np.array([-dw, dw])
    for m in range(2):
        # DIV: 8b710379dfb06d8cc7bc5e
        vals, vecs = eig((H_hilb + omega0 * drive_op + shifts[m] * noise_op).toarray())
        for j in range(idx.size):
            col = np.argmax(np.abs(vecs[idx[j], :]))
            energies[m, j] = vals[col]
    suscept = (energies[1, :] - energies[0, :]) / (2 * dw)
    return suscept


# num2str of a real scalar or row vector under an explicit format specification
def _num2str_format(values, format_spec):
    """num2str(values, format_spec) for a real scalar or row vector."""

    # One formatted field per element, each right-justified within its own width
    # DIV: b36594887debed42c76e49
    fields = [format_spec % value for value in np.atleast_1d(values)]
    fields = [field.rstrip(' ').rjust(len(field)) for field in fields]

    # Narrower fields padded on the left to the widest one, then the row trimmed
    width = max(len(field) for field in fields)
    return ''.join(field.rjust(width) for field in fields).strip()


if __name__ == '__main__':
    cavity_binomial_safe()
