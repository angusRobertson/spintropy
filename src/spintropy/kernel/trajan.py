"""
Trajectory analysis function. Plots the time dependence of the densi-
ty matrix norm, partitioned into user-specified property classes. See

             http://dx.doi.org/10.1016/j.jmr.2013.02.012

for further information. Syntax:

    trajan(spin_system, traj, property, time_axis)

Parameters:

    traj       - a stack of state vectors of any length. The
                 number of rows in the trajectory array must
                 match the number of states in the basis.

    property   - if set to 'correlation_order', returns the
                 time dependence of the total populations of
                 one-spin, two-spin, three-spin, etc. corre-
                 lations in the system.

                 if set to 'coherence_order', returns the ti-
                 me dependence of different orders of coheren-
                 ce in the system, where a coherence order is
                 defined as the sum of projection quantum num-
                 bers in the spherical tensor representation
                 of each state.

                 if set to 'total_each_spin', returns the ti-
                 me dependence of total state space populati-
                 on that involves each individual spin in the
                 system in any way (all local populations and
                 coherences of the spin as well as all of its
                 correlations to all third party spins).

                 if set to 'local_each_spin', returns the ti-
                 me dependence of the population of the sub-
                 space of states that are local to each indi-
                 vidual spin and do not involve any correla-
                 tions to other spins in the system.

                 if set to 'level_populations', returns the
                 populations of the Zeeman energy levels.

     time_axis - (optional) user specified time axis, a row
                 vector of time positions of each state vec-
                 tor in the trajectory array.

The trajectory would usually come out of the evolution() run from a
given starting point under a given Liouvillian.

Outputs:

    this function writes into the current figure

Note: this function is only applicable to the trajectories recorded
      in sphten-liouv formalism.

Note: unit state population is ignored.

Translated from trajan.m

MATLAB implementation author(s):

    gareth.charnock@oerc.ox.ac.uk
    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=trajan.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from spintropy import add_citation, unit_state, lin2lm, sphten2zeeman, num2str, klegend, kxlabel, kylabel


@add_citation('Kuprov2013', 'Trajectory analysis under optimal control')
def trajan(
    spin_system: dict,
    traj: np.ndarray | sps.spmatrix,
    property: str,
    time_axis: np.ndarray | None = None,
) -> None:
    """Trajectory analysis function. Plots the time dependence of
    the density matrix norm, partitioned into property classes."""

    # Check the input
    _grumble(spin_system, traj, property, time_axis)

    # Densify a sparse trajectory
    # DIV: c5ca1dacc560c5deb1f914
    if sps.issparse(traj):
        traj = traj.toarray()

    # A one-dimensional trajectory is a single column
    if traj.ndim == 1:
        traj = traj.reshape(-1, 1)

    # Project out unit state
    if property != 'level_populations':
        unit = unit_state(spin_system)
        traj = traj - (unit @ unit.conj().T) @ traj

    # Determine how to proceed
    if property == 'correlation_order':
        # Determine the correlation order of each state
        correlation_orders = _flat(np.sum(spin_system['bas']['basis'].astype(bool), axis=1))

        # Find out which correlation orders are present
        unique_correlation_orders = np.unique(correlation_orders)

        # Eliminate zero-spin order
        unique_correlation_orders = np.setdiff1d(unique_correlation_orders, [0])

        # Preallocate the norm trajectory array
        result = np.zeros((len(unique_correlation_orders), traj.shape[1]))

        # Loop over the unique correlation orders that are present
        for n in range(len(unique_correlation_orders)):
            # Find the subspace of the given correlation order
            subspace_mask = correlation_orders == unique_correlation_orders[n]

            # Get the part of the trajectory belonging to the subspace
            subspace_trajectory = traj[subspace_mask, :]

            # Get the norm of the trajectory
            result[n, :] = np.sqrt(np.real(np.sum(subspace_trajectory * np.conj(subspace_trajectory), axis=0)))

        # Create a legend
        legend_text = [num2str(unique_correlation_orders[n]) + '-spin' for n in range(len(unique_correlation_orders))]

        # Create labels
        label_text = 'correlation order amplitude'
        title_text = 'correlation orders'

        # Compute Y axis extents
        max_val = np.max(result)
        y_axis_extents = [-0.05 * max_val, 1.05 * max_val]

    elif property == 'coherence_order':
        # Determine projection quantum numbers of the basis
        _, M = lin2lm(spin_system['bas']['basis'])

        # Determine the coherence order of each state
        coherence_orders = _flat(np.sum(M, axis=1))

        # Find out which coherence orders are present
        unique_coherence_orders = np.unique(coherence_orders)

        # Preallocate the norm trajectory array
        result = np.zeros((len(unique_coherence_orders), traj.shape[1]))

        # Loop over the unique coherence orders that are present
        for n in range(len(unique_coherence_orders)):
            # Find the subspace of the given coherence order
            subspace_mask = coherence_orders == unique_coherence_orders[n]

            # Get the part of the trajectory belonging to the subspace
            subspace_trajectory = traj[subspace_mask, :]

            # Get the norm of the trajectory
            result[n, :] = np.sqrt(np.real(np.sum(subspace_trajectory * np.conj(subspace_trajectory), axis=0)))

        # Create a legend
        legend_text = ['$' + num2str(unique_coherence_orders[n]) + '$' for n in range(len(unique_coherence_orders))]

        # Create labels
        label_text = 'coherence order amplitude'
        title_text = 'coherence orders'

        # Compute Y axis extents
        max_val = np.max(result)
        y_axis_extents = [-0.05 * max_val, 1.05 * max_val]

    elif property == 'total_each_spin':
        nspins = spin_system['comp']['nspins']

        # Preallocate the norm trajectory array
        result = np.zeros((nspins, traj.shape[1]))

        # Loop over spins in the system
        for n in range(nspins):
            # Find the subspace of states that involve the current spin
            subspace_mask = _flat(spin_system['bas']['basis'][:, n]) != 0

            # Get the part of the trajectory belonging to the subspace
            subspace_trajectory = traj[subspace_mask, :]

            # Get the norm of the trajectory
            result[n, :] = np.sqrt(np.real(np.sum(subspace_trajectory * np.conj(subspace_trajectory), axis=0)))

        # Create a legend
        legend_text = []
        for n in range(nspins):
            labels = spin_system['comp'].get('labels', [None] * nspins)
            if labels[n] is not None and labels[n] != '':
                # User-specified labels if available
                legend_text.append(labels[n])
            else:
                # Otherwise isotopes and numbers
                legend_text.append(spin_system['comp']['isotopes'][n] + ' (' + num2str(n + 1) + ')')

        # Create labels
        label_text = 'density touching each spin'
        title_text = 'spin populations'

        # Compute Y axis extents
        max_val = np.max(result)
        y_axis_extents = [-0.05 * max_val, 1.05 * max_val]

    elif property == 'local_each_spin':
        nspins = spin_system['comp']['nspins']

        # Preallocate the norm trajectory array
        result = np.zeros((nspins, traj.shape[1]))

        # Loop over spins in the system
        for n in range(nspins):
            # Find the subspace of states that are local to current spin
            subspace_mask = (_flat(spin_system['bas']['basis'][:, n]) != 0) & (
                _flat(np.sum(spin_system['bas']['basis'], axis=1)) == _flat(spin_system['bas']['basis'][:, n])
            )

            # Get the part of the trajectory belonging to the subspace
            subspace_trajectory = traj[subspace_mask, :]

            # Get the norm of the trajectory
            result[n, :] = np.sqrt(np.real(np.sum(subspace_trajectory * np.conj(subspace_trajectory), axis=0)))

        # Create a legend
        legend_text = []
        for n in range(nspins):
            labels = spin_system['comp'].get('labels', [None] * nspins)
            if labels[n] is not None and labels[n] != '':
                # User-specified labels if available
                legend_text.append(labels[n])
            else:
                # Otherwise isotopes and numbers
                legend_text.append(spin_system['comp']['isotopes'][n] + ' (' + num2str(n + 1) + ')')

        # Create labels
        label_text = 'density local to each spin'
        title_text = 'spin populations'

        # Compute Y axis extents
        max_val = np.max(result)
        y_axis_extents = [-0.05 * max_val, 1.05 * max_val]

    elif property == 'level_populations':
        # Move trajectory into the Zeeman basis set
        traj = sphten2zeeman(spin_system) @ traj
        traj = traj / np.prod(spin_system['comp']['mults'])

        # Find out the number of energy levels
        nlevels = int(np.sqrt(traj.shape[0]))

        # Preallocate population dynamics array
        result = np.zeros((nlevels, traj.shape[1]))

        # Extract the populations
        for n in range(traj.shape[1]):
            result[:, n] = np.real(np.diag(traj[:, n].reshape((nlevels, nlevels), order='F')))

        # Create labels
        legend_text = None
        label_text = 'energy level populations'
        title_text = 'level populations'

        # Compute Y axis extents
        max_val = np.max(result)
        min_val = np.min(result)
        if max_val == min_val:
            # Pad a flat trajectory so that the axis limits differ
            pad = max(0.05 * abs(max_val), 1e-6)
            y_axis_extents = [max_val - pad, max_val + pad]

        else:
            y_axis_extents = [min_val - 0.05 * (max_val - min_val), max_val + 0.05 * (max_val - min_val)]

    else:
        # Complain and bomb out
        raise ValueError('unknown property.')

    # Set plot option
    ax = plt.gca()
    if time_axis is not None and np.size(time_axis) > 0:
        # Plot with time axis supplied
        lines = ax.plot(time_axis, result.T)

    else:
        # Plot with point axis, counted from one; a single trajectory point is one line across the classes
        point_values = result.T.ravel() if result.shape[1] == 1 else result.T
        lines = ax.plot(np.arange(1, point_values.shape[0] + 1), point_values)
        kxlabel('trajectory point', ax=ax)

    # Plot with predictable colours
    for n, line in enumerate(lines):
        hue = (n + 1) / len(lines)
        line.set_color(mcolors.hsv_to_rgb([hue, 0.75, 0.75]))

    # Do not redraw the legend (expensive)
    if legend_text is not None and ax.get_legend() is None:
        klegend(legend_text, ax=ax, loc='best')

    # Set Y axis label and axis scaling, the X axis tight to the data
    kylabel(label_text, ax=ax)
    ax.set_ylim(y_axis_extents)
    ax.set_xmargin(0.0)

    # Set the title and the grid
    ax.set_title(title_text)
    ax.grid(True)


def _flat(column: object) -> np.ndarray:
    """Dense one-dimensional array from a column that may be sparse or a matrix.

    Parameters
    ----------
    column : numpy.ndarray, numpy.matrix or scipy.sparse array
        A single-column or single-row reduction result.

    Returns
    -------
    numpy.ndarray
        The same values as a contiguous one-dimensional array.
    """

    # DIV: 012668dad1533920e77bc2

    # Sparse reductions come back as matrices rather than arrays
    if sps.issparse(column):
        column = column.toarray()

    return np.asarray(column).ravel()


def _grumble(
    spin_system: dict,
    trajectory: np.ndarray | sps.spmatrix,
    property: str,
    time_axis: np.ndarray | None,
) -> None:
    """Consistency enforcement for trajan."""

    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('trajectory analysis is only available for sphten-liouv formalism.')

    if not (isinstance(trajectory, np.ndarray) or sps.issparse(trajectory)):
        raise ValueError('trajectory should be an array of doubles.')

    if trajectory.shape[0] != spin_system['bas']['basis'].shape[0]:
        raise ValueError('trajectory dimension should match basis dimension.')

    # Only a supplied and non-empty property is checked
    if property is not None and not (isinstance(property, str) and property == ''):
        if not isinstance(property, str) or property not in (
            'correlation_order',
            'coherence_order',
            'total_each_spin',
            'local_each_spin',
            'level_populations',
        ):
            raise ValueError('unknown property, see the header of trajan.m function.')

    # Only a supplied and non-empty time axis is checked
    if time_axis is not None and np.size(time_axis) > 0:
        axis = np.asarray(time_axis)
        ncols = trajectory.shape[1] if trajectory.ndim > 1 else 1
        if not np.issubdtype(axis.dtype, np.number) or not np.isrealobj(axis) or axis.ndim != 1 or axis.size != ncols:
            raise ValueError('time_axis must be a real row vector with one element for each trajectory column.')


# And this is the whole shabby secret: to some men, the sight of
# an achievement is a reproach, a reminder that their own lives
# are irrational, and that there is no loophole - no escape from
# reason and reality.
#
# Ayn Rand
