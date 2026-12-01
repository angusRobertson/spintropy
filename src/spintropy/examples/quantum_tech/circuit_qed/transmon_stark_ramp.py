"""
Adiabatic preparation of the Stark-dressed states of a transmon
coupled dispersively to a cavity, following Appendix F of Yunwei
Lu's PhD thesis (Northwestern University, 2026). The transmon is
a Duffing oscillator in the frame rotating with the drive; the
cavity is in its own rotating frame and is coupled to the trans-
mon through the dispersive shift. The in-phase drive is ramped
with a Gaussian leading edge from zero to the dynamical sweet-
spot amplitude of Eq. (4.22), and the DRAG-type quadrature of
Eqs. (F.14)-(F.16) cancels the leading nonadiabatic coupling.
The state preparation infidelity of Eq. (F.18) is computed for
the bare |g,0> and |g,1> states as a function of the ramp time
for several drive detunings, reproducing the closed-system part
of Fig. F.1; the thesis figure also includes decoherence, which
makes its curves turn up at long ramp times.

Translated from transmon_stark_ramp.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    eig,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    operator,
    propagator,
    spinach_capture,
    state,
)


@add_citation('Lu2026', 'Superconducting qubit control and coherence engineering')
def transmon_stark_ramp():
    """Adiabatic preparation of the Stark-dressed states of a dispersively coupled transmon."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['T4', 'C3']

    # Transmon anharmonicity, coupling, and transmon-cavity detuning
    anharm = -200e6
    coupling = 100e6
    delta_bc = 1e9

    # Dispersive shift in the transmon-cavity system
    chi = 2 * (coupling / delta_bc) ** 2 * anharm

    # Transmon-drive detunings and DRAG quadrature switches
    delta_bd = np.array([-6e6, -12e6, -19e6, -19e6])
    drag = np.array([1, 1, 1, 0], dtype=float)

    # Ramp times and the propagation time step
    ramp_times = 1e-9 * np.arange(50, 201, 10)
    dt = 0.5e-9

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Preallocate the infidelities
    infid = np.zeros((delta_bd.size, ramp_times.size))

    # Loop over the detunings
    for n in range(delta_bd.size):
        # Transmon in the drive frame, cavity in its own frame, dispersive coupling
        # DIV: 41f8ab0391ce08fdd5ec94
        inter = {'modes': {}}
        inter['modes']['frqs'] = [delta_bd[n], 0]
        inter['modes']['anharms'] = [anharm, None]
        inter['modes']['kerr'] = [[None, None], [None, None]]
        inter['modes']['kerr'][0][1] = chi

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Rotating frame Hamiltonian
        # DIV: fdfd58ed0672aea2ddebd7
        H0, _ = hamiltonian(assume(spin_system, 'labframe'))

        # Transmon drive operators for the two quadratures
        cr_op = operator(spin_system, 'C', 0)
        an_op = operator(spin_system, 'A', 0)
        drive_i = cr_op + an_op
        drive_q = -1j * (an_op - cr_op)

        # Bare |g,0> and |g,1> states from the projector diagonals
        # DIV: ccc40dba1c25b4041b7d55
        idx_g0 = np.argmax(state(spin_system, ['BL1', 'BL1'], [0, 1]).diagonal())
        idx_g1 = np.argmax(state(spin_system, ['BL1', 'BL2'], [0, 1]).diagonal())
        psi0 = np.eye(H0.shape[0])
        psi0 = psi0[:, [idx_g0, idx_g1]]

        # Sweet-spot drive amplitude for the current detuning
        omega_0 = np.sqrt(delta_bd[n] ** 3 / (4 * anharm))

        # Dressed eigenstates connected to the bare states at full drive
        # DIV: 2dea0f2c227fc93824d958
        _, vecs = eig((H0 + 2 * np.pi * omega_0 * drive_i).toarray())
        idx = np.argmax(np.abs(vecs.conj().T @ psi0), axis=0)
        targets = vecs[:, idx]

        # Loop over the ramp times
        for k in range(ramp_times.size):
            # Gaussian edge parameters and the time grid midpoints
            # DIV: 7d35d3afd13d633632a3ff
            tau = ramp_times[k]
            sigma = tau / 4
            nsteps = round(tau / dt)
            tmid = (np.arange(nsteps) + 0.5) * (tau / nsteps)
            psi = psi0

            # In-phase envelope, its derivative, and the DRAG quadrature
            env_shape = np.exp(-((tmid - tau) ** 2) / (2 * sigma**2))
            baseline = np.exp(-(tau**2) / (2 * sigma**2))
            omega_i = omega_0 * (env_shape - baseline) / (1 - baseline)
            omega_dot = -omega_0 * (tmid - tau) * env_shape / (sigma**2 * (1 - baseline))
            omega_q = -drag[n] * omega_dot / (2 * np.pi * delta_bd[n])

            # Propagate both bare states through the ramp
            # DIV: cadd41df7c894d05d2f4f9
            for m in range(nsteps):
                H = H0 + 2 * np.pi * omega_i[m] * drive_i + 2 * np.pi * omega_q[m] * drive_q
                psi = propagator(spin_system, H, tau / nsteps) @ psi

            # Infidelity from the overlaps with the dressed target states
            infid[n, k] = 1 - np.mean(np.abs(np.diag(targets.conj().T @ psi)) ** 2)

    # Report the infidelities at selected ramp times
    # DIV: cff47af6590aa2e95a058b
    for k in [0, 5, 15]:
        print(
            'tau=%3.0f ns: I=%.3e (6 MHz, DRAG), %.3e (12 MHz, DRAG), %.3e (19 MHz, DRAG), %.3e (19 MHz, Gaussian)'
            % (1e9 * ramp_times[k], *infid[:, k])
        )

    # Validate the leakage suppression by the DRAG quadrature
    # KEEP: f717c9c98e2d0625881f0a
    if not (infid[2, 0] < infid[3, 0] / 10):
        raise RuntimeError('DRAG quadrature did not suppress the nonadiabatic leakage.')

    # Validate the monotonic improvement of adiabaticity with the ramp time
    if (not np.all(np.isfinite(infid))) or np.any(np.diff(infid, n=1, axis=1) >= 0):
        raise RuntimeError('infidelity does not decrease monotonically with the ramp time.')

    # Plot the infidelities against the ramp time
    # DIV: fc7fec162fd8c9bebcad31
    kfigure()
    plt.semilogy(1e9 * ramp_times, infid.T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('ramp time, ns')
    kylabel('infidelity')
    ktitle('Stark-dressed state preparation')
    klegend(
        [
            r'$-\Delta_{bd}/2\pi=6$ MHz (DRAG)',
            r'$-\Delta_{bd}/2\pi=12$ MHz (DRAG)',
            r'$-\Delta_{bd}/2\pi=19$ MHz (DRAG)',
            r'$-\Delta_{bd}/2\pi=19$ MHz (Gaussian)',
        ],
        loc='best',
    )

    plt.show()

    spinach_capture(ramp_times=ramp_times, infid=infid)


if __name__ == '__main__':
    transmon_stark_ramp()
