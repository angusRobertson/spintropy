"""
Complete set of simulations related to three-pulse DEER. Runs pulse
diagnostics, which is followed by echo diagnostics, which is followed
by DEER simulation.

Syntax:

    deer_3p_soft_diag(spin_system, parameters)

Parameters:

    parameters['pulse_frq']   - frequencies for the three pulses, Hz
    parameters['pulse_pwr']   - power levels for the three pulses, Hz
    parameters['pulse_dur']   - durations for the three pulses, seconds
    parameters['pulse_phi']   - initial phases for the three pulses, radians
    parameters['pulse_rnk']   - Fokker-Planck ranks for the three pulses
    parameters['offset']      - receiver offset for time domain detection, Hz
    parameters['sweep']       - sweep width for time domain detection, Hz
    parameters['npoints']     - number of points in the free induction decay
    parameters['zerofill']    - length of the zero-filled FFT
    parameters['rho0']        - initial state
    parameters['coil']        - detection state
    parameters['p1_p3_gap']   - time between the first and the third pulses, seconds
    parameters['p2_nsteps']   - number of second pulse positions
    parameters['echo_time']   - time to sample around the expected echo position
    parameters['echo_npts']   - number of points in the echo discretization
    parameters['method']      - soft pulse propagation method
    parameters['assumptions'] - Hamiltonian generation assumptions

Outputs:

    Figure 1: pulse diagnostics
    Figure 2: DEER echo stack
    Figure 3: principal components of the stack, echo
    Figure 4: principal components of the stack, DEER

Note: for the method, start with 'expm', change to 'expv' if the
      calculation runs out of memory, and use 'evolution' as the
      last resort.

Translated from deer_3p_soft_diag.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=deer_3p_soft_diag.m

"""

from __future__ import annotations

import numpy as np

from spintropy import (
    apodisation,
    deer_3p_soft_deer,
    deer_3p_soft_hole,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    plot_1d,
    powder,
    scale_figure,
)


def deer_3p_soft_diag(spin_system: dict, parameters: dict) -> None:
    """Complete set of simulations related to three-pulse DEER."""

    # Check consistency
    _grumble(parameters)

    # Run pulse diagnostics experiment
    fids = powder(spin_system, deer_3p_soft_hole, parameters, parameters['assumptions'])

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
    scale_figure(np.array([2.0, 1.5]))
    plt.subplot(2, 2, 1)
    plot_1d(spin_system, np.real(spectrum_a), parameters, 'r-')
    ktitle('frequency sweep epr')
    plt.subplot(2, 2, 2)
    plot_1d(spin_system, np.real(spectrum_b), parameters, 'r-')
    ktitle('first pulse')
    plt.subplot(2, 2, 3)
    plot_1d(spin_system, np.real(spectrum_c), parameters, 'r-')
    ktitle('second pulse')
    plt.subplot(2, 2, 4)
    plot_1d(spin_system, np.real(spectrum_d), parameters, 'r-')
    ktitle('third pulse')
    plt.draw()

    # Get DEER echo stack
    echo_stack = powder(spin_system, deer_3p_soft_deer, parameters, parameters['assumptions'])

    # Time axis for the echo window
    echo_axis = 1e9 * np.linspace(
        -parameters['echo_time'] / 2, parameters['echo_time'] / 2, parameters['echo_npts'] + 1
    )

    # Time axis for the DEER trace
    deer_axis = 1e6 * np.linspace(0, parameters['p1_p3_gap'], parameters['p2_nsteps'] + 1)

    # Axis set for the echo stack
    deer_axis_2d, echo_axis_2d = np.meshgrid(deer_axis, echo_axis)

    # Each face takes the colour of the height at its first corner
    # DIV: 9a0da1deb6aa604c2435e3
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
    # DIV: 79041efc1ba0a3a025919a
    U, sigma, Vt = np.linalg.svd(echo_stack)
    V = Vt.conj().T
    S = np.zeros(echo_stack.shape)
    S[: sigma.size, : sigma.size] = np.diag(sigma)
    deer_echoes = U @ S / V[0, 0]
    deer_traces = V @ S.T / V[0, 0]

    # Plot echo components
    fig3 = kfigure()
    ax3 = fig3.add_subplot(111)
    ax3.plot(echo_axis, np.real(deer_echoes[:, 0:3]))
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
    ax4.plot(deer_axis, np.real(deer_traces[:, 0:3]))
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
        or np.size(parameters['pulse_frq']) != 3
    ):
        raise ValueError("parameters['pulse_frq'] must have three real elements.")
    if 'pulse_pwr' not in parameters:
        raise ValueError("pulse powers must be specified in parameters['pulse_pwr'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_pwr'])
        or np.size(parameters['pulse_pwr']) != 3
        or np.any(np.asarray(parameters['pulse_pwr']) <= 0)
    ):
        raise ValueError("parameters['pulse_pwr'] must have three positive real elements.")
    if 'pulse_dur' not in parameters:
        raise ValueError("pulse durations must be specified in parameters['pulse_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_dur']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_dur'])
        or np.size(parameters['pulse_dur']) != 3
        or np.any(np.asarray(parameters['pulse_dur']) <= 0)
    ):
        raise ValueError("parameters['pulse_dur'] must have three positive real elements.")
    if 'pulse_phi' not in parameters:
        raise ValueError("pulse phases must be specified in parameters['pulse_phi'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_phi']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_phi'])
        or np.size(parameters['pulse_phi']) != 3
    ):
        raise ValueError("parameters['pulse_phi'] must have three real elements.")
    if 'pulse_rnk' not in parameters:
        raise ValueError("pulse grid ranks must be specified in parameters['pulse_rnk'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_rnk']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_rnk'])
        or np.size(parameters['pulse_rnk']) != 3
        or np.any(np.mod(np.asarray(parameters['pulse_rnk']), 1) != 0)
    ):
        raise ValueError("parameters['pulse_rnk'] must have three integer real elements.")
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
        or np.mod(np.asarray(parameters['npoints']), 1) != 0
    ):
        raise ValueError("parameters['npoints'] must be a positive real integer.")
    if 'zerofill' not in parameters:
        raise ValueError("FFT zero fill length must be specified in parameters['zerofill'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['zerofill']).dtype, np.number)
        or not np.isrealobj(parameters['zerofill'])
        or not (np.size(parameters['zerofill']) == 1)
        or np.asarray(parameters['zerofill']) < np.asarray(parameters['npoints'])
        or np.mod(np.asarray(parameters['zerofill']), 1) != 0
    ):
        raise ValueError("parameters['zerofill'] must be an integer not smaller than parameters['npoints'].")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'p1_p3_gap' not in parameters:
        raise ValueError("p1-p3 time gap must be specified in parameters['p1_p3_gap'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['p1_p3_gap']).dtype, np.number)
        or not np.isrealobj(parameters['p1_p3_gap'])
        or not (np.size(parameters['p1_p3_gap']) == 1)
        or np.asarray(parameters['p1_p3_gap']) <= 0
    ):
        raise ValueError("parameters['p1_p3_gap'] must be a positive real scalar.")
    if 'p2_nsteps' not in parameters:
        raise ValueError("number of points in the trace must be specified in parameters['p2_nsteps'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['p2_nsteps']).dtype, np.number)
        or not np.isrealobj(parameters['p2_nsteps'])
        or not (np.size(parameters['p2_nsteps']) == 1)
        or np.asarray(parameters['p2_nsteps']) < 1
        or np.mod(np.asarray(parameters['p2_nsteps']), 1) != 0
    ):
        raise ValueError("parameters['p2_nsteps'] must be a positive real integer.")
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
        or np.asarray(parameters['echo_npts']) < 1
        or np.mod(np.asarray(parameters['echo_npts']), 1) != 0
    ):
        raise ValueError("parameters['echo_npts'] must be a positive real integer.")
    if 'method' not in parameters:
        raise ValueError("shaped pulse simulation method must be specified in parameters['method'] field.")
    if not isinstance(parameters['method'], str):
        raise ValueError("parameters['method'] must be a character string.")
    if 'assumptions' not in parameters:
        raise ValueError("assumptions must be specified in parameters['assumptions'] field.")
    if not isinstance(parameters['assumptions'], str):
        raise ValueError("parameters['assumptions'] must be a character string.")
