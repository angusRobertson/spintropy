"""
Diagnostic plotting function for optimal control module. Plots
trajectory and control pulse analysis.

Syntax:

    ctrl_trajan(spin_system, waveform, traj_data, fidelities)

Parameters:

   waveform   - waveform, as supplied to a user-end
                function, such as grape_xy

   traj_data  - a list of trajectory data structures
                returned by GRAPE, one per ensemble member

   fidelities - fidelities array, as returned by
                user-end functions, such as grape_xy

Note: this function is called internally by the optimal control
      module, you should not be calling it directly. All settings
      should be specified in the call to optimcon when the optimal
      control problem is set up.

Translated from ctrl_trajan.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il
    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ctrl_trajan.m

"""

from __future__ import annotations

import numpy as np
from scipy.signal.windows import hamming

from spintropy import (
    cartesian2polar,
    fpl2rho,
    inst_freq,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kxtickfix,
    kylabel,
    kytickfix,
    num2str,
    scale_figure,
    trajan,
)


def ctrl_trajan(
    spin_system: dict,
    waveform: np.ndarray,
    traj_data: list,
    fidelities: np.ndarray,
) -> None:
    """Diagnostic plotting for optimal control trajectories and waveforms.

    Draws one panel per `control.plotting` key into figure 1, in the order
    and in the subplot cells of `ctrl_trajan.m`: a spectrogram per channel
    pair, the Cartesian controls, the control phases, the control moduli,
    the instantaneous frequencies, the five trajectory analyses
    (correlation orders, coherence orders, local and total spin
    populations, level populations) and the fidelity histogram.
    `time_by_slice` draws no panel: it switches the time axis to slice
    numbers.

    Parameters
    ----------
    spin_system : dict
        Spinach data object with control parameters.
    waveform : np.ndarray
        Control waveform array, shape (ncontrols, nsteps).
    traj_data : list
        List of trajectory data dicts from GRAPE.
    fidelities : np.ndarray
        Array of fidelity values.
    """
    # Check consistency
    _grumble(spin_system, waveform, traj_data, fidelities)

    # Trajectory is not plotted, that key exists to trigger a trajectory return
    plotting = sorted(set(spin_system['control'].get('plotting', [])) - {'trajectory'})

    # Exit if nothing to plot
    if not plotting:
        return

    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import hsv_to_rgb
    except ImportError:
        return

    # Count the plots
    n_plots = len(plotting)

    # Find out how many plot panels are needed
    if 'spectrogram' in plotting:
        n_plots += waveform.shape[0] // 2 - 1
    if 'time_by_slice' in plotting:
        n_plots -= 1
    if n_plots > 3:
        n_plots_y = int(np.ceil(n_plots / 2))
        n_plots_x = 2
    else:
        n_plots_y = n_plots
        n_plots_x = 1
    current_plot = 1

    # Get a figure: an open figure 1 is cleared, a new one is sized to the panel grid
    if plt.fignum_exists(1):
        fig = plt.figure(1)
        fig.clf()
    else:
        fig = kfigure(1)
        scale_figure(np.array([0.90 * n_plots_y, 0.70 * n_plots_x]))

    # Slice durations
    pulse_dt = np.asarray(spin_system['control']['pulse_dt'])

    # Plot spectrograms for as long as timing grid permits
    if 'spectrogram' in plotting:
        # Count uniform slices
        last_slice_to_plot = 1
        for n in range(len(pulse_dt)):
            if pulse_dt[n] == pulse_dt[0]:
                last_slice_to_plot = n + 1
            else:
                break

        # Refuse when too few
        if last_slice_to_plot < 5:
            raise ValueError('spectrograms need at least five equal duration slices.')

        # Truncate the timing grid for spectrogram plotting
        timing_grid = pulse_dt[:last_slice_to_plot]

        # Get the sampling rate
        sampl_rate = 1 / pulse_dt[0]

        # Loop over channel pairs
        for n in range(waveform.shape[0] // 2):
            # Set the current plot
            ax = fig.add_subplot(n_plots_x, n_plots_y, current_plot)
            plt.sca(ax)

            # Get the complex channel waveform
            cplx_ch_wf = waveform[2 * n, :last_slice_to_plot] - 1j * waveform[2 * n + 1, :last_slice_to_plot]

            # Mirror replication at the edges
            padded_wf = np.concatenate([cplx_ch_wf[::-1], cplx_ch_wf, cplx_ch_wf[::-1]])

            # Optimal spectrogram settings
            n_slices = timing_grid.size
            window_size = min(n_slices, int(np.ceil(np.sqrt(2 * n_slices))))
            window_step = max(1, int(np.ceil(window_size / 4)))
            window_overlap = window_size - window_step
            n_freq_bins = 2 * window_size

            # Cut the padded waveform into overlapping segments under a symmetric Hamming window
            # DIV: 39d508f8eaa3c6d1ef4d85
            n_segments = (padded_wf.size - window_overlap) // window_step
            seg_starts = window_step * np.arange(n_segments)
            segments = padded_wf[seg_starts[:, np.newaxis] + np.arange(window_size)[np.newaxis, :]]
            segments = segments * hamming(window_size, sym=True)[np.newaxis, :]

            # Two-sided transform of each segment, frequencies centred on zero
            st_fft = np.fft.fft(segments, n=n_freq_bins, axis=1).T
            st_fft = np.roll(st_fft, n_freq_bins // 2 - 1, axis=0)
            f_axis = (np.arange(n_freq_bins) - (n_freq_bins // 2 - 1)) * sampl_rate / n_freq_bins

            # Segment midpoints, accounting for the replicas
            t_axis = (seg_starts + window_size / 2) / sampl_rate
            t_axis = t_axis - np.sum(timing_grid)

            # Interpret amplitude as value in HSV
            amp = np.abs(st_fft)
            max_amp = np.max(amp)
            if max_amp > 0:
                amp = amp / max_amp

            # Ignore hue and saturation information for now,
            # IK could not figure out how to unwrap phases
            hsv = np.stack([np.ones(amp.shape), np.ones(amp.shape), amp], axis=2)

            # Plot the spectrogram, pixel centres on the time and frequency grids
            half_pixel_t = window_step / (2 * sampl_rate)
            half_pixel_f = sampl_rate / (2 * n_freq_bins)
            ax.imshow(
                hsv_to_rgb(hsv),
                extent=(
                    t_axis[0] - half_pixel_t,
                    t_axis[-1] + half_pixel_t,
                    f_axis[0] - half_pixel_f,
                    f_axis[-1] + half_pixel_f,
                ),
                origin='lower',
                aspect='auto',
                interpolation='nearest',
            )
            ktitle('channels ' + num2str(2 * n + 1) + ',' + num2str(2 * n + 2), ax=ax)
            ax.tick_params(direction='out', top=False, right=False)
            kylabel('frequency offset, Hz', ax=ax)
            kxtickfix()
            kytickfix(ax)

            # Warn the user when the time axis is truncated
            if last_slice_to_plot == len(pulse_dt):
                kxlabel('time, seconds', ax=ax)
            else:
                kxlabel('time, s (truncated)', ax=ax)

            # Physically relevant time interval
            ax.set_xlim(0, np.sum(timing_grid))

            # Increment plot number
            current_plot += 1

    # Decide the time axis
    if 'time_by_slice' in plotting:
        t_axis = np.arange(len(pulse_dt) + 1)
        t_axis_label = 'waveform slice number'
    else:
        t_axis = np.concatenate(([0], np.cumsum(pulse_dt)))
        t_axis_label = 'time, seconds'

    # Apply the average power for plotting
    average_power = np.mean(spin_system['control']['pwr_levels'])

    # Adapt to the integrator type
    integrator = spin_system['control']['integrator']
    if integrator == 'rectangle':
        # Maximum nutation angle in degrees
        max_nut = 180 * average_power * np.max(np.abs(pulse_dt * waveform)) / np.pi
        wf_plot = average_power * np.column_stack([waveform, waveform[:, -1:]])
    elif integrator == 'trapezium':
        # Maximum nutation angle in degrees
        medians = (waveform[:, 1:] + waveform[:, :-1]) / 2
        max_nut = 180 * average_power * np.max(np.abs(pulse_dt * medians)) / np.pi
        wf_plot = average_power * waveform
    else:
        raise ValueError('unknown integrator.')

    # Compute upper and lower power bounds
    lower_bound = np.asarray(spin_system['control']['l_bound']) * average_power
    upper_bound = np.asarray(spin_system['control']['u_bound']) * average_power

    # Rectangle integrator draws one extra step, so repeat the last column
    if integrator == 'rectangle' and lower_bound.size != 1:
        lower_bound = np.column_stack([lower_bound, lower_bound[:, -1:]])
    if integrator == 'rectangle' and upper_bound.size != 1:
        upper_bound = np.column_stack([upper_bound, upper_bound[:, -1:]])

    # Plot Cartesian controls
    if 'xy_controls' in plotting:
        # Set the current plot
        ax = fig.add_subplot(n_plots_x, n_plots_y, current_plot)
        plt.sca(ax)

        # Plot with predictable colours
        n_controls = wf_plot.shape[0]
        for n in range(n_controls):
            colour = hsv_to_rgb([(n + 1) / n_controls, 0.75, 0.75])
            if integrator == 'rectangle':
                ax.step(t_axis, wf_plot[n, :] / (2 * np.pi), where='post', label=str(n + 1), color=colour)
            else:
                ax.plot(t_axis, wf_plot[n, :] / (2 * np.pi), label=str(n + 1), color=colour)

        # Compute axis limits
        y_lower = np.min(np.concatenate([wf_plot.ravel(), np.ravel(lower_bound - 0.05 * np.abs(lower_bound))]))
        y_upper = np.max(np.concatenate([wf_plot.ravel(), np.ravel(upper_bound + 0.05 * np.abs(upper_bound))]))

        # Set axis limits
        ax.set_xlim(np.min(t_axis), np.max(t_axis))
        ax.set_ylim(y_lower / (2 * np.pi), y_upper / (2 * np.pi))

        # Draw power bounds
        _draw_bound(ax, t_axis, lower_bound, integrator)
        _draw_bound(ax, t_axis, upper_bound, integrator)

        # Legend, labels and the grid
        klegend(ax=ax, loc='best')
        kxlabel(t_axis_label, ax=ax)
        ktitle('controls', ax=ax)
        kylabel('ens. average value, Hz', ax=ax)
        kgrid(ax)
        kxtickfix()
        kytickfix(ax)

        # Report the maximum nutation angle
        ax.text(
            0.05,
            0.075,
            r'$\alpha_{\mathrm{max}}$ = ' + num2str(max_nut, 3) + ' deg.',
            transform=ax.transAxes,
        )

        # Increment plot counter
        current_plot += 1

    # Get phases and amplitudes
    if ('phi_controls' in plotting) or ('amp_controls' in plotting):
        # Preallocate phase and amplitude arrays
        n_channels = wf_plot.shape[0] // 2
        amp_profile = np.zeros((n_channels, wf_plot.shape[1]))
        phi_profile = np.zeros((n_channels, wf_plot.shape[1]))

        # Fill the arrays
        for n in range(n_channels):
            polar_profile = cartesian2polar(wf_plot[2 * n, :], wf_plot[2 * n + 1, :])
            amp_profile[n, :] = polar_profile[0]
            phi_profile[n, :] = polar_profile[1]

        # Channel pair labels
        channel_labels = ['Ch ' + str(2 * k + 1) + ',' + str(2 * k + 2) for k in range(n_channels)]

    # Control channel pair phases
    if 'phi_controls' in plotting:
        # Set the current plot
        ax = fig.add_subplot(n_plots_x, n_plots_y, current_plot)
        plt.sca(ax)

        # Wrap the phases into [0, 2*pi], a positive multiple of 2*pi going to 2*pi
        wrapped_phi = np.mod(phi_profile, 2 * np.pi)
        wrapped_phi[(wrapped_phi == 0) & (phi_profile > 0)] = 2 * np.pi

        # Plot with predictable colours
        for n in range(n_channels):
            colour = hsv_to_rgb([(n + 1) / n_channels, 0.75, 0.75])
            if integrator == 'rectangle':
                ax.step(t_axis, wrapped_phi[n, :], where='post', label=channel_labels[n], color=colour)
            else:
                ax.plot(t_axis, wrapped_phi[n, :], label=channel_labels[n], color=colour)

        # Legend, labels and the grid
        klegend(ax=ax, loc='best')
        kxlabel(t_axis_label, ax=ax)
        ktitle('control phases', ax=ax)
        kylabel('phase, radians', ax=ax)
        kgrid(ax)
        kytickfix(ax)

        # Custom axis limits and ticks
        ax.set_xlim(np.min(t_axis), np.max(t_axis))
        ax.set_ylim(0, 2 * np.pi)
        ax.set_yticks(np.arange(5) * np.pi / 2)
        ax.set_yticklabels([r'$0$', r'$0.5\pi$', r'$\pi$', r'$1.5\pi$', r'$2\pi$'])

        # Increment plot counter
        current_plot += 1

    # Plot control channel pair amplitudes
    if 'amp_controls' in plotting:
        # Set the current plot
        ax = fig.add_subplot(n_plots_x, n_plots_y, current_plot)
        plt.sca(ax)

        # Plot with predictable colours
        for n in range(n_channels):
            colour = hsv_to_rgb([(n + 1) / n_channels, 0.75, 0.75])
            if integrator == 'rectangle':
                ax.step(t_axis, amp_profile[n, :] / (2 * np.pi), where='post', label=channel_labels[n], color=colour)
            else:
                ax.plot(t_axis, amp_profile[n, :] / (2 * np.pi), label=channel_labels[n], color=colour)

        # Determine the amplitude bound
        if 'SNSA' in spin_system['control'].get('penalties', []):
            amp_bound = np.max(np.abs(upper_bound))
        else:
            amp_bound = np.max(
                np.concatenate([np.sqrt(2) * np.abs(upper_bound).ravel(), np.sqrt(2) * np.abs(lower_bound).ravel()])
            )

        # Axis limits with appropriate padding of the Y axis
        ax.set_xlim(np.min(t_axis), np.max(t_axis))
        ax.set_ylim(0, max(np.max(amp_profile), 1.05 * amp_bound) / (2 * np.pi))

        # Draw power bound
        ax.axhline(y=amp_bound / (2 * np.pi), color='k', linestyle='--')

        # Legend, labels and the grid
        klegend(ax=ax, loc='best')
        kxlabel(t_axis_label, ax=ax)
        ktitle('control moduli', ax=ax)
        kylabel('ens. average value, Hz', ax=ax)
        kgrid(ax)
        kytickfix(ax)

        # Increment plot counter
        current_plot += 1

    # Plot inst. freqs for as long as timing grid permits
    if 'frq_controls' in plotting:
        ax = fig.add_subplot(n_plots_x, n_plots_y, current_plot)
        plt.sca(ax)

        # Count uniform slices
        last_slice_to_plot = 1
        for n in range(len(pulse_dt)):
            if pulse_dt[n] == pulse_dt[0]:
                last_slice_to_plot = n + 1
            else:
                break

        # Refuse when too few
        if last_slice_to_plot < 5:
            raise ValueError('instantaneous frequencies need at least five equal duration slices.')

        # Get the time grid stepping
        dt = pulse_dt[0]

        # Set half-window to the geometric mean of one slice and pulse duration
        win_half = int(np.ceil(np.sqrt(last_slice_to_plot)))

        # Count the local least-squares averaging window
        npoints = min(last_slice_to_plot, 2 * win_half + 1)
        if npoints % 2 == 0:
            npoints = npoints - 1

        # Set the local polynomial order
        poly_order = min(3, npoints - 2)

        # Preallocate the instantaneous frequency array
        n_channels = waveform.shape[0] // 2
        frq_profile = np.zeros((n_channels, last_slice_to_plot))

        # Fill the array
        for n in range(n_channels):
            # Get the complex channel waveform
            cplx_ch_wf = waveform[2 * n, :last_slice_to_plot] - 1j * waveform[2 * n + 1, :last_slice_to_plot]

            # Compute the instantaneous frequency profile
            frq_profile[n, :] = inst_freq(cplx_ch_wf, dt, npoints, poly_order, 0)

        # Plot with predictable colours
        for n in range(n_channels):
            colour = hsv_to_rgb([(n + 1) / n_channels, 0.75, 0.75])
            ax.plot(
                t_axis[:last_slice_to_plot],
                frq_profile[n, :],
                color=colour,
                label='Ch ' + num2str(2 * n + 1) + ',' + num2str(2 * n + 2),
            )

        # Legend, frequency axis label and the grid
        klegend(ax=ax, loc='best')
        kxlabel(t_axis_label, ax=ax)
        ktitle('inst. frequencies', ax=ax)
        kylabel('frequency, Hz', ax=ax)
        kgrid(ax)

        # Engineering notation on the vertical tick labels
        kytickfix(ax)

        # Increment plot number
        current_plot += 1

    # Plot the trajectory analyses, in the order the .m draws them
    for traj_property in (
        'correlation_order',
        'coherence_order',
        'local_each_spin',
        'total_each_spin',
        'level_populations',
    ):
        if traj_property not in plotting:
            continue

        # Disallow Zeeman formalisms
        if spin_system['bas']['formalism'] in ('zeeman-hilb', 'zeeman-liouv', 'zeeman-wavef'):
            raise ValueError('trajectory analysis is not available in Zeeman formalisms, use sphten-liouv.')

        # Set the current plot
        ax = fig.add_subplot(n_plots_x, n_plots_y, current_plot)
        plt.sca(ax)

        # Loop over the ensemble
        for traj_member in traj_data:
            # Pull out a trajectory
            trajectory = traj_member['forward']

            # Trace over the spatial degrees of freedom
            spn_dim = spin_system['bas']['basis'].shape[0]
            spc_dim = trajectory.shape[0] // spn_dim
            trajectory = fpl2rho(trajectory, [spc_dim])

            # Call trajectory analysis
            trajan(spin_system, trajectory, traj_property, t_axis)

        # Update the axes, tight horizontal limits and padded vertical limits
        # DIV: a1a969124ce1f2f1c57c86
        kxlabel(t_axis_label, ax=ax)
        ax.set_xlim(np.min(t_axis), np.max(t_axis))
        ax.set_ymargin(0.07)
        ax.autoscale(enable=True, axis='y')

        # Increment plot counter
        current_plot += 1

    # Plot robustness
    if 'robustness' in plotting:
        ax = fig.add_subplot(n_plots_x, n_plots_y, current_plot)
        plt.sca(ax)

        # Plot fidelity histogram
        fidelity_values = np.ravel(fidelities)
        n_bins = max(int(np.ceil(np.sqrt(fidelity_values.size))), 1)
        ax.hist(fidelity_values, bins=n_bins, density=True, edgecolor='none')
        ktitle('ensemble', ax=ax)
        kxlabel('fidelity', ax=ax)
        kgrid(ax)
        kylabel('prob. density', ax=ax)

        # Engineering notation on the vertical tick labels
        kytickfix(ax)

        # Get histogram range + 10% margin
        edge_val = 1.1 * np.max(np.abs(fidelity_values))
        ax.set_xlim(-edge_val, +edge_val)

        # Report fidelity stats, the standard deviation normalised by N-1
        fidelity_std = np.std(fidelity_values, ddof=1) if fidelity_values.size > 1 else 0.0
        ax.text(
            0.050,
            0.875,
            r'$\mu = ' + num2str(np.mean(fidelity_values), 4) + '$\n' + r'$\sigma = ' + num2str(fidelity_std, 4) + '$',
            transform=ax.transAxes,
            verticalalignment='center',
        )

    # Flush the graphics
    plt.draw()
    plt.pause(0.01)


def _draw_bound(ax, t_axis: np.ndarray, bound: np.ndarray, integrator: str) -> None:
    """Draw an amplitude bound, scalar as a reference line, array as a curve."""

    # A scalar bound is one horizontal line across the whole axis
    if bound.size == 1:
        ax.axhline(y=float(bound) / (2 * np.pi), color='k', linestyle='--')
        return

    # An array bound follows the integrator the waveform is drawn with
    for row in np.atleast_2d(bound):
        if integrator == 'trapezium':
            ax.plot(t_axis, row / (2 * np.pi), color='k', linestyle='--')
        elif integrator == 'rectangle':
            ax.step(t_axis, row / (2 * np.pi), where='post', color='k', linestyle='--')
        else:
            raise ValueError('unknown integrator.')


def _grumble(
    spin_system: dict,
    waveform: np.ndarray,
    traj_data: list,
    fidelities: np.ndarray,
) -> None:
    """Consistency enforcement."""
    if not np.isrealobj(waveform):
        raise ValueError('waveform must be a real numerical array.')
    if not isinstance(traj_data, list):
        raise ValueError('traj_data must be a list of data structures.')
    if not np.isrealobj(fidelities):
        raise ValueError('fidelities must be a real numerical array.')
    if 'spectrogram' in spin_system['control'].get('plotting', []):
        if waveform.shape[0] % 2 != 0:
            raise ValueError('spectrograms require an even number of control channels.')
    if 'frq_controls' in spin_system['control'].get('plotting', []):
        if waveform.shape[0] % 2 != 0:
            raise ValueError('instantaneous frequency plots require an even number of control channels.')
    if 'phi_controls' in spin_system['control'].get('plotting', []):
        if waveform.shape[0] % 2 != 0:
            raise ValueError('phase plots require an even number of control channels.')
    if 'amp_controls' in spin_system['control'].get('plotting', []):
        if waveform.shape[0] % 2 != 0:
            raise ValueError('amplitude plots require an even number of control channels.')
