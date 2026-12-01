"""
Applies Bloch-Siegert corrections to Cartesian control pulses. Takes
control operators and their amplitude arrays and returns augmented
arrays with the Bloch-Siegert response operator of each control chan-
nel appended as a virtual channel whose coefficient vector is the
square of the corresponding control amplitude vector. The output
arguments are ready for the shaped_pulse_xy function, which then
propagates the system under the same slice generators that the GRAPE
engines use when Bloch-Siegert corrections are enabled. Syntax:

      ctrl_opers, ctrl_coefs = bloch_siegert(spin_system, ctrl_opers,
                                                          ctrl_coefs)

Parameters:

   spin_system - Spinach spin system object containing the
                 Bloch-Siegert settings added by optimcon()

    ctrl_opers - a list of control operators, one per
                 control channel

    ctrl_coefs - a list of control coefficient vectors
                 in rad/s, one vector per control channel

Outputs:

    ctrl_opers - an augmented list of control opera-
                 tors, with the response operator of each
                 channel appended

    ctrl_coefs - an augmented list of coefficient vec-
                 tors, with the squared amplitude vector of
                 each channel appended

Note: the augmented arrays are only valid for the piecewise-constant
      propagation methods of shaped_pulse_xy; piecewise-linear methods
      would interpolate the squared coefficients, which does not cor-
      respond to the square of the interpolated control amplitude.

Note: optimcon() keeps its response operators on the parallel pool
      workers, and they are therefore rebuilt here from the channel
      isotopes and the carrier frequencies that stay in the returned
      control structure, using bss_ops - the generator that optim-
      con() itself calls. Those settings must not be edited after
      optimcon() has run: the optimiser keeps the operators built
      from the settings it saw, and a replay from edited settings
      would use physics that the optimisation never had.

Translated from bloch_siegert.m

MATLAB implementation author(s):

    aditya.dev@weizmann.ac.il
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=bloch_siegert.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import bss_ops


def bloch_siegert(
    spin_system: dict,
    ctrl_opers: list[np.ndarray | sps.spmatrix],
    ctrl_coefs: list[np.ndarray],
) -> tuple[list[np.ndarray | sps.spmatrix], list[np.ndarray]]:
    """Append the Bloch-Siegert response channel of every control channel.

    Parameters
    ----------
    spin_system : dict
        Spinach data structure carrying the Bloch-Siegert settings
        added by optimcon().
    ctrl_opers : list
        Control operators, one per control channel.
    ctrl_coefs : list
        Control coefficient vectors in rad/s, one per control channel.

    Returns
    -------
    ctrl_opers : list
        Augmented control operators, with the response operator of
        each channel appended.
    ctrl_coefs : list
        Augmented coefficient vectors, with the squared amplitude
        vector of each channel appended.
    """

    # Check consistency
    _grumble(spin_system, ctrl_opers, ctrl_coefs)

    # Isotope of each control channel
    # DIV: 8a6d57e432a2fcf4f135d9
    channels = np.ravel(np.asarray(spin_system['control']['channels']), order='F')
    chan_isos = [spin_system['control']['isotopes'][int(n) - 1] for n in channels]

    # Rebuild the response operators from the control settings
    resp_ops = bss_ops(spin_system, chan_isos, spin_system['control']['carrier_frq'])

    # Count the physical channels
    n_ctrls = len(ctrl_opers)

    # Take private copies of the argument arrays
    # DIV: f44d95b5a3541b97f0eb53
    ctrl_opers = list(ctrl_opers)
    ctrl_coefs = list(ctrl_coefs)

    # Append the response operator channels
    for n in range(n_ctrls):
        ctrl_opers.append(resp_ops[n])
        ctrl_coefs.append(np.asarray(ctrl_coefs[n]) ** 2)

    return ctrl_opers, ctrl_coefs


def _grumble(
    spin_system: dict,
    ctrl_opers: list[np.ndarray | sps.spmatrix],
    ctrl_coefs: list[np.ndarray],
) -> None:
    """Consistency enforcement."""

    # The spin system must be a structure
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')

    # The control structure must be present
    if 'control' not in spin_system:
        raise ValueError('control data missing from spin_system, run optimcon() first.')

    # Bloch-Siegert corrections must have been switched on
    # DIV: abd0a96e3aa1354323b3c7
    bsiegert = spin_system['control'].get('bsiegert')
    if (not isinstance(bsiegert, (bool, np.bool_))) or (not bool(bsiegert)):
        raise ValueError('Bloch-Siegert corrections must be enabled in optimcon().')

    # The channel metadata must be present
    if not {'isotopes', 'channels', 'carrier_frq'} <= set(spin_system['control'].keys()):
        raise ValueError('channel settings missing, run optimcon() first.')

    # The channel map must be one-based indices into the isotope list
    # DIV: 121bfd73e57f585762265a
    isotopes = spin_system['control']['isotopes']
    channels = np.asarray(spin_system['control']['channels'])
    if (
        (not isinstance(isotopes, (list, tuple)))
        or (not np.issubdtype(channels.dtype, np.number))
        or np.issubdtype(channels.dtype, np.complexfloating)
        or np.any(np.mod(channels, 1) != 0)
        or np.any(channels < 1)
        or np.any(channels > len(isotopes))
    ):
        raise ValueError('control.channels must be indices into control.isotopes.')

    # One control operator per control channel
    if (not isinstance(ctrl_opers, list)) or (len(ctrl_opers) == 0) or (len(ctrl_opers) != channels.size):
        raise ValueError('ctrl_opers must be a cell array with one element per control channel.')

    # One coefficient vector per control operator
    if (not isinstance(ctrl_coefs, list)) or (len(ctrl_coefs) != len(ctrl_opers)):
        raise ValueError('ctrl_coefs must be a cell array with one element per control channel.')

    # Loop over the control channels
    for n in range(len(ctrl_opers)):
        # The control operators must be square matrices
        oper = ctrl_opers[n]
        if (
            (not hasattr(oper, 'shape'))
            or (not hasattr(oper, 'dtype'))
            or (not np.issubdtype(oper.dtype, np.number))
            or (len(oper.shape) != 2)
            or (oper.shape[0] != oper.shape[1])
        ):
            raise ValueError('all elements of ctrl_opers must be square matrices.')

        # The coefficients must be real vectors
        # DIV: e2e8bc96cc0167cfb715bc
        coef = np.asarray(ctrl_coefs[n])
        if (not np.issubdtype(coef.dtype, np.number)) or (not np.isrealobj(coef)) or (coef.ndim != 1):
            raise ValueError('all elements of ctrl_coefs must be real vectors.')

        # The coefficient vectors must all have the same length
        if coef.size != np.asarray(ctrl_coefs[0]).size:
            raise ValueError('all elements of ctrl_coefs must have the same length.')


# During a state visit to India, the Shah of Iran and
# the King of Nepal were overheard talking over dinner
# about Iran's mounting tensions. The King of Nepal
# asked the Shah: "I hear the mullahs and maulawis in
# Iran speak a great deal against your regime. Is it
# true?" - "Yes. Things are... tense. But not all of
# them speak against us. Some are very quiet." - "Who
# are the quiet ones?" The Shah lifts his glass: "The
# ones in their graves."
#
# Story courtesy of AD's grandfather
