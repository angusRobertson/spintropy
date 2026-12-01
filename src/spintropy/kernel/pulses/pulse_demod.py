"""
Interactive demodulation of a complex pulse waveform by a user-
specified frequency. Syntax:

    demod_pulse = pulse_demod(time_grid, in_phase, out_phase)

Parameters:

    time_grid  - strictly increasing time grid, seconds

    in_phase   - in-phase pulse waveform component

    out_phase  - out-of-phase pulse waveform component

Outputs:

    demod_pulse - demodulated complex pulse waveform

Notes:

    The frequency entry field uses Hz. The GHz, MHz, kHz, and Hz buttons
    set the slider step size without changing the demodulation frequency.
    The phase and frequency buttons switch the plot between unwrapped
    phase in radians and instantaneous frequency in Hz. The sticky wrap
    button switches the phase plot into the [0,2*pi] interval.
    The slider range is a moving 100-step window in the selected units.
    The save button returns the current demodulated waveform and exits.
    The complex waveform in_phase+1i*out_phase is multiplied by
    exp(2*pi*1i*freq*time_grid).

Translated from pulse_demod.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=pulse_demod.m

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.legend import Legend
from matplotlib.widgets import Button, Slider, TextBox

from spintropy import kfigure, kgrid, klegend, ktitle, kxlabel, kylabel, scale_figure


def pulse_demod(time_grid: np.ndarray, in_phase: np.ndarray, out_phase: np.ndarray) -> np.ndarray:
    """Interactive demodulation of a complex pulse waveform.

    Opens a GUI figure with a frequency slider, a frequency entry field,
    unit buttons that set the slider step size, and phase/frequency plot
    mode buttons. The call blocks until the user presses save or closes
    the figure, and then returns the demodulated waveform on display.

    Parameters
    ----------
    time_grid : np.ndarray
        Strictly increasing time grid, seconds.
    in_phase : np.ndarray
        In-phase pulse waveform component.
    out_phase : np.ndarray
        Out-of-phase pulse waveform component.

    Returns
    -------
    demod_pulse : np.ndarray
        Demodulated complex pulse waveform, in the same orientation
        as the input vectors.
    """

    # Check consistency
    _grumble(time_grid, in_phase, out_phase)

    # Work on flat float copies, keeping the input orientation for the return
    # DIV: daed4b0c90b2853a914947
    input_shape = in_phase.shape
    time_grid = np.asarray(time_grid, dtype=float).ravel()
    in_phase = np.asarray(in_phase, dtype=float).ravel()
    out_phase = np.asarray(out_phase, dtype=float).ravel()

    # Build the complex pulse waveform
    complex_pulse = in_phase + 1j * out_phase

    # Initialise the returned waveform
    demod_pulse = complex_pulse

    # Start at zero-frequency demodulation
    freq = 0.0
    freq_step = 1.0
    step_name = 'Hz'
    plot_mode = 'phase'
    phase_wrapped = False
    shown_mode = 'phase'
    shown_wrapped = False

    # Set the initial slider range from the active step
    range_steps = 100
    freq_low = -range_steps * freq_step / 2
    freq_high = +range_steps * freq_step / 2

    # Declared here with the rest of the closure state, though the real legend
    # is not built until the axes exist further down
    legend_handle: Legend | None = None

    # Nested callbacks are defined before the controls they serve, because a
    # name is bound only when its definition runs
    def set_mult(_event: object, new_mult: int | float | np.integer | np.floating, new_name: str) -> None:
        """Change the active slider step size."""
        nonlocal freq_step, step_name

        # Store the new slider step size
        freq_step = new_mult
        step_name = new_name

        # Update the slider without changing the frequency
        set_slider(True)

        # Update the active button and plot
        select_button()
        update_plot()

    def set_plot(_event: object, new_mode: str) -> None:
        """Change the active plot mode."""
        nonlocal plot_mode

        # Store the new plot mode
        plot_mode = new_mode

        # Update the active button and plot
        select_plot()
        update_plot()

    def set_wrap(_event: object) -> None:
        """Change the active phase wrapping state."""
        nonlocal phase_wrapped

        # Store the wrapping button state
        # DIV: 11d518ee92830b974c91d6
        phase_wrapped = not phase_wrapped

        # Update the button text and plot
        select_wrap()
        update_plot()

    def slide_freq(_value: int | float | np.integer | np.floating) -> None:
        """Read frequency changes from the slider."""
        nonlocal freq

        # Update the demodulation frequency
        freq = float(slider_handle.val)

        # Update the frequency display
        edit_handle.eventson = False
        edit_handle.set_val(f'{freq:.12g}')
        edit_handle.eventson = True
        set_slider(False)
        update_plot()

    def edit_freq(_text: str) -> None:
        """Read frequency changes from the entry field."""
        nonlocal freq

        # Interpret the entry in Hz
        try:
            edit_value = float(edit_handle.text)
        except ValueError:
            edit_value = np.nan

        # Reject invalid frequencies
        if not np.isfinite(edit_value):
            edit_handle.eventson = False
            edit_handle.set_val(f'{freq:.12g}')
            edit_handle.eventson = True
            return

        # Update the demodulation frequency
        freq = edit_value

        # Update the slider and plot
        set_slider(True)
        update_plot()

    def set_slider(centre_range: bool) -> None:
        """Update the slider range and step size."""
        nonlocal freq_low, freq_high

        # Set the slider window size in active units
        target_span = range_steps * freq_step

        # Measure the current slider range
        freq_span = freq_high - freq_low

        # Recentre the window after typed or unit changes
        if centre_range or (freq_span > target_span):
            freq_low = freq - target_span / 2
            freq_high = freq + target_span / 2
            freq_span = target_span

        # Shift the lower end when the thumb approaches it
        if (freq - freq_low) < 10 * freq_step:
            freq_low = freq - 10 * freq_step
            freq_high = freq_low + freq_span

        # Shift the upper end when the thumb approaches it
        if (freq_high - freq) < 10 * freq_step:
            freq_high = freq + 10 * freq_step
            freq_low = freq_high - freq_span

        # Set one small slider step to one multiplier unit
        # DIV: 84ee8d5e20faa2d1a50eec
        slider_handle.valstep = freq_step

        # Update slider geometry in Hz, without firing the slider callback
        slider_handle.valmin = freq_low
        slider_handle.valmax = freq_high
        slider_handle.ax.set_xlim(freq_low, freq_high)
        slider_handle.poly.set_x(freq_low)
        slider_handle.eventson = False
        slider_handle.set_val(freq)
        slider_handle.eventson = True

    def select_button() -> None:
        """Show the active slider step size."""

        # Clear all button highlights
        for step_button in (button_ghz, button_mhz, button_khz, button_hz):
            step_button.label.set_fontweight('normal')

        # Highlight the active button
        if step_name == 'GHz':
            button_ghz.label.set_fontweight('bold')
        elif step_name == 'MHz':
            button_mhz.label.set_fontweight('bold')
        elif step_name == 'kHz':
            button_khz.label.set_fontweight('bold')
        elif step_name == 'Hz':
            button_hz.label.set_fontweight('bold')

    def select_plot() -> None:
        """Show the active plot mode."""

        # Clear all button highlights
        for mode_button in (button_phase, button_freq):
            mode_button.label.set_fontweight('normal')

        # Highlight the active button
        if plot_mode == 'phase':
            button_phase.label.set_fontweight('bold')
        elif plot_mode == 'frequency':
            button_freq.label.set_fontweight('bold')

    def select_wrap() -> None:
        """Show the active phase wrapping state."""

        # Label the button with the available action
        # DIV: 11d518ee92830b974c91d6
        if phase_wrapped:
            button_wrap.label.set_text('unwrap')
            button_wrap.label.set_fontweight('bold')
        else:
            button_wrap.label.set_text('wrap')
            button_wrap.label.set_fontweight('normal')

    def save_pulse(_event: object) -> None:
        """Save the current waveform and leave the GUI."""

        # Accept any pending frequency-field edit
        edit_freq(edit_handle.text)

        # Leave the modal wait state
        # DIV: 74fecfa8e569744f43525b
        fig_handle.canvas.stop_event_loop()

    def update_plot() -> None:
        """Redraw the demodulated waveform."""
        nonlocal demod_pulse, legend_handle, shown_mode, shown_wrapped

        # Apply the demodulation multiplier
        demod_pulse = complex_pulse * np.exp(2 * np.pi * 1j * freq * time_grid)

        # Compute the demodulated phase
        pulse_phase = np.unwrap(np.angle(demod_pulse))

        # Display the selected waveform representation
        if plot_mode == 'phase':
            # Apply phase wrapping if requested
            if phase_wrapped:
                plot_phase = np.mod(pulse_phase, 2 * np.pi)
                legend_text = 'wrapped phase'
            else:
                plot_phase = pulse_phase
                legend_text = 'unwrapped phase'
            plot_line.set_data(time_grid, plot_phase)
            if (shown_mode != 'phase') or (shown_wrapped != phase_wrapped):
                ylabel_handle.set_text('phase, rad')
                legend_handle.remove()
                legend_handle = klegend([plot_line], [legend_text], ax=axis_handle, loc='best')
                shown_mode = 'phase'
                shown_wrapped = phase_wrapped

        elif plot_mode == 'frequency':
            freq_grid = (time_grid[:-1] + time_grid[1:]) / 2
            inst_frq = np.diff(pulse_phase) / (2 * np.pi * np.diff(time_grid))
            plot_line.set_data(freq_grid, inst_frq)
            if shown_mode != 'frequency':
                ylabel_handle.set_text('instantaneous frequency, Hz')
                legend_handle.remove()
                legend_handle = klegend([plot_line], ['instantaneous frequency'], ax=axis_handle, loc='best')
                shown_mode = 'frequency'

        # Update the plot annotations
        title_handle.set_text(rf'\textbf{{demodulation frequency: {freq:.12g} Hz}}')
        axis_handle.relim()
        axis_handle.autoscale(enable=True, tight=True)
        fig_handle.canvas.draw_idle()

    # Create the figure window
    fig_handle = kfigure()
    fig_handle.canvas.manager.set_window_title('Pulse demodulation')
    scale_figure(np.array([1.4, 1.2]))

    # Create the waveform axis
    axis_handle = fig_handle.add_axes((0.10, 0.40, 0.70, 0.54))

    # Plot the initial waveform representation
    plot_line = axis_handle.plot(time_grid, np.zeros(time_grid.shape), 'b-')[0]
    axis_handle.autoscale(enable=True, tight=True)
    kgrid(axis_handle)
    ktitle('demodulation frequency: 0 Hz', ax=axis_handle)
    kxlabel('time, s', ax=axis_handle)
    kylabel('phase, rad', ax=axis_handle)
    legend_handle = klegend([plot_line], ['unwrapped phase'], ax=axis_handle, loc='best')
    title_handle = axis_handle.title
    ylabel_handle = axis_handle.yaxis.label

    # Create the right-side display buttons
    button_phase = Button(fig_handle.add_axes((0.84, 0.82, 0.12, 0.06)), 'phase')
    button_phase.on_clicked(lambda event: set_plot(event, 'phase'))
    button_freq = Button(fig_handle.add_axes((0.84, 0.74, 0.12, 0.06)), 'frequency')
    button_freq.on_clicked(lambda event: set_plot(event, 'frequency'))
    button_wrap = Button(fig_handle.add_axes((0.84, 0.66, 0.12, 0.06)), 'wrap')
    button_wrap.on_clicked(set_wrap)

    # Label the slider step controls
    fig_handle.text(0.28, 0.27, 'slider step', ha='left', va='bottom')

    # Create the order-of-magnitude buttons
    button_ghz = Button(fig_handle.add_axes((0.28, 0.20, 0.12, 0.06)), 'GHz')
    button_ghz.on_clicked(lambda event: set_mult(event, 1e9, 'GHz'))
    button_mhz = Button(fig_handle.add_axes((0.42, 0.20, 0.12, 0.06)), 'MHz')
    button_mhz.on_clicked(lambda event: set_mult(event, 1e6, 'MHz'))
    button_khz = Button(fig_handle.add_axes((0.56, 0.20, 0.12, 0.06)), 'kHz')
    button_khz.on_clicked(lambda event: set_mult(event, 1e3, 'kHz'))
    button_hz = Button(fig_handle.add_axes((0.70, 0.20, 0.12, 0.06)), 'Hz')
    button_hz.on_clicked(lambda event: set_mult(event, 1.0, 'Hz'))

    # Create the save button, keeping a reference so that it stays alive
    _button_save = Button(fig_handle.add_axes((0.84, 0.20, 0.12, 0.06)), 'save')
    _button_save.on_clicked(save_pulse)

    # Create the frequency entry field
    edit_handle = TextBox(fig_handle.add_axes((0.10, 0.10, 0.14, 0.06)), '', initial='0')
    edit_handle.on_submit(edit_freq)

    # Label the frequency entry field
    fig_handle.text(0.10, 0.16, 'frequency, Hz', ha='left', va='bottom')

    # Create the frequency slider, one small slider step being one multiplier unit
    # DIV: 84ee8d5e20faa2d1a50eec
    slider_handle = Slider(
        fig_handle.add_axes((0.28, 0.10, 0.68, 0.06)),
        '',
        freq_low,
        freq_high,
        valinit=0,
        valstep=freq_step,
        initcolor='none',
    )
    slider_handle.valtext.set_visible(False)
    slider_handle.on_changed(slide_freq)

    # Highlight the initial slider step and display mode
    select_button()
    select_plot()
    select_wrap()
    update_plot()

    # Wait until the user saves or closes the figure
    # DIV: 74fecfa8e569744f43525b
    fig_handle.canvas.mpl_connect('close_event', lambda event: fig_handle.canvas.stop_event_loop())
    fig_handle.show()
    fig_handle.canvas.start_event_loop(timeout=0)

    # Close the figure after a save request
    if plt.fignum_exists(fig_handle.number):
        plt.close(fig_handle)

    # Return the waveform in the orientation the inputs came in
    # DIV: daed4b0c90b2853a914947
    return demod_pulse.reshape(input_shape)


def _grumble(time_grid: np.ndarray, in_phase: np.ndarray, out_phase: np.ndarray) -> None:
    """Consistency enforcement for pulse_demod inputs."""

    # time_grid must be a finite real numeric vector with at least two elements
    if (
        not isinstance(time_grid, np.ndarray)
        or not np.issubdtype(time_grid.dtype, np.number)
        or not np.isrealobj(time_grid)
        or not _is_vector(time_grid)
        or time_grid.size < 2
        or not np.all(np.isfinite(time_grid))
    ):
        raise ValueError('time_grid must be a finite real vector with at least two elements.')

    # time_grid must be strictly increasing, whichever way the vector is laid out
    if np.any(np.diff(time_grid.ravel()) <= 0):
        raise ValueError('time_grid must be strictly increasing.')

    # in_phase must be a finite real numeric vector
    if (
        not isinstance(in_phase, np.ndarray)
        or not np.issubdtype(in_phase.dtype, np.number)
        or not np.isrealobj(in_phase)
        or not _is_vector(in_phase)
        or not np.all(np.isfinite(in_phase))
    ):
        raise ValueError('in_phase must be a finite real vector.')

    # out_phase must be a finite real numeric vector
    if (
        not isinstance(out_phase, np.ndarray)
        or not np.issubdtype(out_phase.dtype, np.number)
        or not np.isrealobj(out_phase)
        or not _is_vector(out_phase)
        or not np.all(np.isfinite(out_phase))
    ):
        raise ValueError('out_phase must be a finite real vector.')

    # The vectors must agree in shape, orientation included
    if time_grid.shape != in_phase.shape or in_phase.shape != out_phase.shape:
        raise ValueError('time_grid, in_phase, and out_phase must have the same dimension.')


def _is_vector(array: np.ndarray) -> bool:
    """True for a row or a column vector.

    A 1-D array counts as either, and a 0-D array or a 1x1 matrix counts
    as a vector of one element.
    """

    return array.ndim <= 1 or (array.ndim == 2 and 1 in array.shape)
