"""
Complete set of simulations related to four-pulse DEER. Runs pulse
diagnostics, which is followed by echo diagnostics, which is follo-
wed by DEER simulation. Syntax:

    deer_4p_soft_diag(spin_system, parameters)

Parameters:

    parameters['pulse_frq']   - frequencies for the four
                                pulses, Hz

    parameters['pulse_pwr']   - power levels for the four
                                pulses, Hz

    parameters['pulse_dur']   - durations for the four
                                pulses, seconds

    parameters['pulse_phi']   - initial phases for the four
                                pulses, radians

    parameters['pulse_rnk']   - Fokker-Planck ranks for the
                                four pulses

    parameters['p1_p2_gap']   - time between the end of the
                                first and the start of the
                                second pulse, seconds

    parameters['p2_p4_gap']   - time between the end of the
                                second the start of the third
                                pulse, seconds

    parameters['p3_nsteps']   - number of third pulse posi-
                                tions in the interval between
                                the first echo and the fourth
                                pulse, at least two

    parameters['echo_time']   - time to sample around the ex-
                                pected second echo position

    parameters['echo_npts']   - number of points in the second
                                echo discretization, at least two

    parameters['rho0']        - initial state

    parameters['coil']        - detection state

    parameters['offset']      - receiver offset for the time
                                domain detection, Hz

    parameters['sweep']       - sweep width for time domain
                                detection, Hz

    parameters['npoints']     - number of points in the free
                                induction decay

    parameters['zerofill']    - length of the zero-filled FFT

    parameters['method']      - soft puse propagation method,
                                'expv' for Krylov propagation,
                                'expm' for exponential propa-
                                gation, 'evolution' for Spin-
                                ach evolution function

    parameters['assumptions'] - Hamiltonian generation assump-
                                tions, use 'deer' to keep two-
                                electron flip-flop terms and
                                'deer-zz' to drop them

Outputs:

    Figure 1: pulse diagnostics
    Figure 2: DEER echo stack
    Figure 3: principal components of the stack, echo
    Figure 4: principal components of the stack, DEER

Note: for the method, start with 'expm', change to 'expv' if the
      calculation runs out of memory, and use 'evolution' as the
      last resort.

Note: simulated echoes tend to be sharp and hard to catch becau-
      se simulation does not have distributions in experimental
      parameters. Fourier transforming the echo prior to integ-
      ration is recommended.

Note: the time in the DEER trace refers to the second pulse inser-
      tion point, after end of first pulse.

Translated from deer_4p_soft_diag.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=deer_4p_soft_diag.m

"""

from __future__ import annotations

import numpy as np

from spintropy import (
    apodisation,
    deer_4p_soft_deer,
    deer_4p_soft_hole,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    plot_1d,
    powder,
)


def deer_4p_soft_diag(spin_system: dict, parameters: dict) -> None:
    """Complete set of simulations related to four-pulse DEER."""

    # Check consistency
    _grumble(parameters)

    # ESR hole burning simulations to locate the holes
    fids = powder(spin_system, deer_4p_soft_hole, parameters, parameters['assumptions'])

    # Apodisation and Fourier transform
    zerofill = parameters.get('zerofill', None)
    fid_a = apodisation(spin_system, fids[:, 0], [['crisp']])
    spectrum_a = np.fft.fftshift(np.fft.fft(fid_a, n=zerofill))
    fid_b = apodisation(spin_system, fids[:, 1], [['crisp']])
    spectrum_b = np.fft.fftshift(np.fft.fft(fid_b, n=zerofill))
    fid_c = apodisation(spin_system, fids[:, 2], [['crisp']])
    spectrum_c = np.fft.fftshift(np.fft.fft(fid_c, n=zerofill))
    fid_d = apodisation(spin_system, fids[:, 3], [['crisp']])
    spectrum_d = np.fft.fftshift(np.fft.fft(fid_d, n=zerofill))

    # Plotting
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    kfigure()
    plt.subplot(2, 2, 1)
    plot_1d(spin_system, np.real(spectrum_a), parameters, 'r-')
    ktitle('first pulse')
    plt.subplot(2, 2, 2)
    plot_1d(spin_system, np.real(spectrum_b), parameters, 'r-')
    ktitle('second pulse')
    plt.subplot(2, 2, 3)
    plot_1d(spin_system, np.real(spectrum_c), parameters, 'r-')
    ktitle('third pulse')
    plt.subplot(2, 2, 4)
    plot_1d(spin_system, np.real(spectrum_d), parameters, 'r-')
    ktitle('fourth pulse')
    plt.draw()

    # DEER simulation
    echo_stack = powder(spin_system, deer_4p_soft_deer, parameters, parameters['assumptions'])

    # Time axis for the echo window
    echo_axis = 1e9 * np.linspace(
        -parameters['echo_time'] / 2, parameters['echo_time'] / 2, parameters['echo_npts'] + 1
    )

    # Time axis for the DEER trace
    deer_axis = 1e6 * np.linspace(0, parameters['p2_p4_gap'] - parameters['p1_p2_gap'], parameters['p3_nsteps'] + 1)

    # Axis set for the echo stack
    deer_axis_2d, echo_axis_2d = np.meshgrid(deer_axis, echo_axis)

    # Each face takes the colour of the height at its first corner
    # DIV: 2e7eb076e366e080da35a4
    echo_heights = np.real(echo_stack)
    height_scale = Normalize(np.min(echo_heights), np.max(echo_heights))
    face_colours = matplotlib.colormaps['viridis'](height_scale(echo_heights))

    # Plot the echo stack
    fig2 = kfigure()
    ax2 = fig2.add_subplot(111, projection='3d')
    ax2.plot_surface(
        deer_axis_2d, echo_axis_2d, echo_heights, facecolors=face_colours, shade=False, rstride=1, cstride=1
    )
    ktitle('echo stack, unphased', ax=ax2)
    kylabel('echo window, ns', ax=ax2)
    kxlabel(r'2nd pulse position, $\mu$s', ax=ax2)

    # Fit the box to the data on all three axes
    ax2.set_xlim(np.min(deer_axis_2d), np.max(deer_axis_2d))
    ax2.set_ylim(np.min(echo_axis_2d), np.max(echo_axis_2d))
    ax2.set_zlim(np.min(echo_heights), np.max(echo_heights))
    kgrid(ax2)

    # The default three-dimensional view, seen orthographically
    ax2.view_init(elev=30, azim=-127.5)
    ax2.set_proj_type('ortho')
    plt.draw()

    # Extract and phase the echo modulation
    U, sigma_vals, Vh = np.linalg.svd(echo_stack, full_matrices=False)
    # KEEP: c3fed835458c20c0bc2a49
    V = Vh.conj().T
    sigma_3 = sigma_vals[:3]
    deer_echoes = U[:, :3] * sigma_3 / V[0, 0]
    deer_traces = V[:, :3] * sigma_3 / V[0, 0]

    # Plot echo components
    fig3 = kfigure()
    ax3 = fig3.add_subplot(111)
    ax3.plot(echo_axis, np.real(deer_echoes))
    kylabel('echo, real channel', ax=ax3)
    kgrid(ax3)
    kxlabel('echo window, ns', ax=ax3)
    ax3.set_xmargin(0.0)
    ax3.set_ymargin(0.0)
    klegend(
        [r'${\bf{u}}_1\cdot\sigma_1$', r'${\bf{u}}_2\cdot\sigma_2$', r'${\bf{u}}_3\cdot\sigma_3$'],
        ax=ax3,
    )
    ktitle('principal components of the echo stack', ax=ax3)
    plt.draw()

    # Plot DEER components
    fig4 = kfigure()
    ax4 = fig4.add_subplot(111)
    ax4.plot(deer_axis, np.real(deer_traces))
    kylabel('echo, real channel', ax=ax4)
    ax4.set_xmargin(0.0)
    ax4.set_ymargin(0.0)
    kxlabel(r'2nd pulse insertion point, $\mu$s', ax=ax4)
    klegend(
        [r'${\bf{v}}_1\cdot\sigma_1$', r'${\bf{v}}_2\cdot\sigma_2$', r'${\bf{v}}_3\cdot\sigma_3$'],
        ax=ax4,
    )
    kgrid(ax4)
    ktitle('principal components of the echo stack', ax=ax4)
    plt.draw()


def _grumble(parameters: dict) -> None:
    """Consistency enforcement."""
    if 'pulse_frq' not in parameters:
        raise ValueError("pulse frequencies must be specified in parameters['pulse_frq'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_frq']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_frq'])
        or np.size(parameters['pulse_frq']) != 4
    ):
        raise ValueError("parameters['pulse_frq'] must have four real elements.")
    if 'pulse_pwr' not in parameters:
        raise ValueError("pulse powers must be specified in parameters['pulse_pwr'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_pwr'])
        or np.size(parameters['pulse_pwr']) != 4
        or np.any(np.asarray(parameters['pulse_pwr']) <= 0)
    ):
        raise ValueError("parameters['pulse_pwr'] must have four positive real elements.")
    if 'pulse_dur' not in parameters:
        raise ValueError("pulse durations must be specified in parameters['pulse_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_dur']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_dur'])
        or np.size(parameters['pulse_dur']) != 4
        or np.any(np.asarray(parameters['pulse_dur']) <= 0)
    ):
        raise ValueError("parameters['pulse_dur'] must have four positive real elements.")
    if 'pulse_phi' not in parameters:
        raise ValueError("pulse phases must be specified in parameters['pulse_phi'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_phi']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_phi'])
        or np.size(parameters['pulse_phi']) != 4
    ):
        raise ValueError("parameters['pulse_phi'] must have four real elements.")
    if 'pulse_rnk' not in parameters:
        raise ValueError("pulse grid ranks must be specified in parameters['pulse_rnk'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_rnk']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_rnk'])
        or np.size(parameters['pulse_rnk']) != 4
        or np.any(np.mod(parameters['pulse_rnk'], 1) != 0)
    ):
        raise ValueError("parameters['pulse_rnk'] must have four integer real elements.")
    if 'offset' not in parameters:
        raise ValueError("receiver offset must be specified in parameters['offset'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['offset']).dtype, np.number)
        or not np.isrealobj(parameters['offset'])
        or not (np.size(parameters['offset']) == 1)
    ):
        raise ValueError("parameters['offset'] must be a real scalar.")
    if 'sweep' not in parameters:
        raise ValueError("width of the detection window must be specified in parameters['sweep'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not (np.size(parameters['sweep']) == 1)
        or np.asarray(parameters['sweep']) <= 0
    ):
        raise ValueError("parameters['sweep'] must be a positive real scalar.")
    if 'npoints' not in parameters:
        raise ValueError("number of points in the FID must be specified in parameters['npoints'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or not (np.size(parameters['npoints']) == 1)
        or np.asarray(parameters['npoints']) < 1
        or np.mod(parameters['npoints'], 1) != 0
    ):
        raise ValueError("parameters['npoints'] must be a positive real integer.")
    if 'zerofill' not in parameters:
        raise ValueError("FFT zero fill length must be specified in parameters['zerofill'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['zerofill']).dtype, np.number)
        or not np.isrealobj(parameters['zerofill'])
        or not (np.size(parameters['zerofill']) == 1)
        or np.asarray(parameters['zerofill']) < np.asarray(parameters['npoints'])
        or np.mod(parameters['zerofill'], 1) != 0
    ):
        raise ValueError("parameters['zerofill'] must be an integer not smaller than parameters['npoints'].")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'p1_p2_gap' not in parameters:
        raise ValueError("p1-p2 time gap must be specified in parameters['p1_p2_gap'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['p1_p2_gap']).dtype, np.number)
        or not np.isrealobj(parameters['p1_p2_gap'])
        or not (np.size(parameters['p1_p2_gap']) == 1)
        or np.asarray(parameters['p1_p2_gap']) <= 0
    ):
        raise ValueError("parameters['p1_p2_gap'] must be a positive real scalar.")
    if 'p2_p4_gap' not in parameters:
        raise ValueError("p2-p4 time gap must be specified in parameters['p2_p4_gap'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['p2_p4_gap']).dtype, np.number)
        or not np.isrealobj(parameters['p2_p4_gap'])
        or not (np.size(parameters['p2_p4_gap']) == 1)
        or np.asarray(parameters['p2_p4_gap']) <= 0
    ):
        raise ValueError("parameters['p2_p4_gap'] must be a positive real scalar.")
    if 'p3_nsteps' not in parameters:
        raise ValueError("number of points in the trace must be specified in parameters['p3_nsteps'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['p3_nsteps']).dtype, np.number)
        or not np.isrealobj(parameters['p3_nsteps'])
        or not (np.size(parameters['p3_nsteps']) == 1)
        or np.asarray(parameters['p3_nsteps']) < 2
        or np.mod(parameters['p3_nsteps'], 1) != 0
    ):
        raise ValueError("parameters['p3_nsteps'] must be a real integer greater than one.")
    if 'echo_time' not in parameters:
        raise ValueError("width of the echo window must be specified in parameters['echo_time'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['echo_time']).dtype, np.number)
        or not np.isrealobj(parameters['echo_time'])
        or not (np.size(parameters['echo_time']) == 1)
        or np.asarray(parameters['echo_time']) <= 0
    ):
        raise ValueError("parameters['echo_time'] must be a positive real scalar.")
    if 'echo_npts' not in parameters:
        raise ValueError("number of points in the echo must be specified in parameters['echo_npts'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['echo_npts']).dtype, np.number)
        or not np.isrealobj(parameters['echo_npts'])
        or not (np.size(parameters['echo_npts']) == 1)
        or np.asarray(parameters['echo_npts']) < 2
        or np.mod(parameters['echo_npts'], 1) != 0
    ):
        raise ValueError("parameters['echo_npts'] must be a real integer greater than one.")
    if 'method' not in parameters:
        raise ValueError("shaped pulse simulation method must be specified in parameters['method'] field.")
    if not isinstance(parameters['method'], str):
        raise ValueError("parameters['method'] must be a character string.")
    if 'assumptions' not in parameters:
        raise ValueError("assumptions must be specified in parameters['assumptions'] field.")
    if not isinstance(parameters['assumptions'], str):
        raise ValueError("parameters['assumptions'] must be a character string.")
