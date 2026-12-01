"""
Switches Z axis tick labels to engineering notation by setting
the numeric-ruler exponent to a multiple of three and installs
a pan/zoom auto-updater. Syntax:

    kztickfix(ax=None)

Parameters:

    ax - optional matplotlib 3D axes object; defaults to
         the current axes (plt.gca())

Outputs:

    updates the current axis system and installs an auto-updater

Translated from kztickfix.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kztickfix.m

"""

from __future__ import annotations

import __main__
import math
from typing import cast

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.ticker import ScalarFormatter

# Attribute holding the application data store of an axes
_APPDATA_ATTR = '_spinach_appdata'

# Attribute holding the limit-change callback slot of a Z ruler
_LIMITS_FCN_ATTR = '_spinach_z_limits_changed_fcn'


def kztickfix(ax: Axes | None = None) -> None:
    """Engineering-notation Z tick labels, plus a pan/zoom auto-updater.

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        Axes system to act on; the current axes when it is not supplied.
    """

    # Use current axes if none provided
    # DIV: 6a37a7bace92792a99bff1
    axes: Axes = plt.gca() if ax is None else ax

    # Current Z axis ruler
    ruler = _z_ruler(axes)

    # Check consistency
    _grumble(ruler)

    # The consistency check has established that the ruler is a numeric axis
    ruler = cast(Axis, ruler)

    # Preserve any existing limit-change callback
    app_key = 'SpinachKZTickFix'
    if _isappdata(axes, app_key):
        state = _getappdata(axes, app_key)
        if ('callback' in state) and (_limits_changed_fcn(ruler) == state['callback']):
            old_fcn = state['old_fcn']
        else:
            old_fcn = _limits_changed_fcn(ruler)
    else:
        state = {}
        old_fcn = _limits_changed_fcn(ruler)

    # Install the automatic exponent updater
    callback = lambda source, event: _local_callback(source, event, axes, app_key)
    state['callback'] = callback
    state['old_fcn'] = old_fcn
    _setappdata(axes, app_key, state)
    _set_limits_changed_fcn(ruler, callback)

    # Set the current exponent
    _local_update(ruler)


def _local_callback(ruler: Axis, event: object, axes: Axes, app_key: str) -> None:
    """Local update callback for kztickfix.

    Parameters
    ----------
    ruler : matplotlib.axis.Axis
        Z axis whose limits have just changed.
    event : object
        Event data of the limit change; matplotlib supplies none.
    axes : matplotlib.axes.Axes
        Axes system carrying the ruler and the application data.
    app_key : str
        Application data key under which the state is stored.
    """

    # Ignore deleted graphics objects
    if (not _ishandle(ruler)) or (not _ishandle(axes)) or (not _isappdata(axes, app_key)):
        return

    # Update the engineering exponent
    _local_update(ruler)

    # Run the pre-existing callback if there was one
    state = _getappdata(axes, app_key)
    if not _isempty(state['old_fcn']):
        old_fcn = state['old_fcn']
        if callable(old_fcn):
            old_fcn(ruler, event)
        elif isinstance(old_fcn, list):
            old_fcn[0](ruler, event, *old_fcn[1:])
        elif isinstance(old_fcn, str):
            # DIV: 8fac8d95aeceba2c84a7f9
            _evalin_base(old_fcn)


def _local_update(ruler: Axis) -> None:
    """Local exponent updater for kztickfix.

    Parameters
    ----------
    ruler : matplotlib.axis.Axis
        Z axis whose tick labels are to carry the engineering exponent.
    """

    # Ignore non-linear axis state after installation
    if ruler.get_scale() != 'linear':
        return

    # Extract finite non-zero tick values
    ticks = np.asarray(ruler.get_ticklocs(), dtype=float)
    ticks = ticks[np.isfinite(ticks) & (ticks != 0)]

    # Use finite non-zero limits when tick values are unavailable
    if ticks.size == 0:
        ticks = np.asarray(ruler.get_view_interval(), dtype=float)
        ticks = ticks[np.isfinite(ticks) & (ticks != 0)]

    # Use unscaled labels for zero axes
    if ticks.size == 0:
        _set_exponent(ruler, 0)
    else:
        _set_exponent(ruler, 3 * math.floor(math.log10(float(np.max(np.abs(ticks)))) / 3))


def _set_exponent(ruler: Axis, exponent: int) -> None:
    """Forces a common exponent onto the tick labels of a ruler.

    Parameters
    ----------
    ruler : matplotlib.axis.Axis
        Axis whose major tick labels are to carry the exponent.
    exponent : int
        Power of ten to be factored out of the tick labels.
    """

    # Reuse the ruler's own scalar formatter when it already has one
    # DIV: 108ef32c12dae261f947cc
    formatter = ruler.get_major_formatter()
    if not isinstance(formatter, ScalarFormatter):
        formatter = ScalarFormatter()
        ruler.set_major_formatter(formatter)

    # Factor out a power of ten, and never an additive constant
    formatter.set_useOffset(False)

    # Write the power of ten as a times sign and a raised exponent
    formatter.set_useMathText(True)

    # A zero exponent is plain labels; a non-zero one is pinned by collapsing
    # the scientific-notation power limits onto it
    if exponent == 0:
        formatter.set_scientific(False)
    else:
        formatter.set_scientific(True)
        formatter.set_powerlimits((exponent, exponent))


def _z_ruler(axes: Axes) -> Axis | None:
    """Z axis ruler of an axes system, absent on a two-dimensional one.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes system to interrogate.

    Returns
    -------
    ruler : matplotlib.axis.Axis or None
        Z axis of the axes system, None when it has no third dimension.
    """

    # Only a three-dimensional axes system carries a Z ruler in matplotlib
    # DIV: 6f69a5f3d7318becfc44eb
    return getattr(axes, 'zaxis', None)


def _isappdata(axes: Axes, app_key: str) -> bool:
    """True when the axes carries application data under app_key.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes system to interrogate.
    app_key : str
        Application data key.

    Returns
    -------
    present : bool
        True when the key is present in the axes application data.
    """

    # DIV: 4dfe9daa21f00e51c355a4
    return app_key in getattr(axes, _APPDATA_ATTR, {})


def _getappdata(axes: Axes, app_key: str) -> dict:
    """Returns a copy of the application data held under app_key.

    A copy is returned, so that changing it leaves the stored state alone.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes system to interrogate.
    app_key : str
        Application data key.

    Returns
    -------
    state : dict
        Copy of the stored state.
    """

    # DIV: 4dfe9daa21f00e51c355a4
    return dict(getattr(axes, _APPDATA_ATTR, {})[app_key])


def _setappdata(axes: Axes, app_key: str, state: dict) -> None:
    """Stores a copy of state on the axes under app_key.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes system to write to.
    app_key : str
        Application data key.
    state : dict
        State to be stored.
    """

    # Create the application data store on first use
    # DIV: 4dfe9daa21f00e51c355a4
    app_data = getattr(axes, _APPDATA_ATTR, None)
    if app_data is None:
        app_data = {}
        setattr(axes, _APPDATA_ATTR, app_data)

    # Store a copy, so that later changes to state do not reach the store
    app_data[app_key] = dict(state)


def _limits_changed_fcn(ruler: Axis) -> object:
    """Reads the limit-change callback slot of a Z ruler.

    Parameters
    ----------
    ruler : matplotlib.axis.Axis
        Axis to interrogate.

    Returns
    -------
    fcn : object
        Installed callback, None when the slot is empty.
    """

    # DIV: a3e8bb821f6cc4d68a4c3c
    return getattr(ruler, _LIMITS_FCN_ATTR, None)


def _set_limits_changed_fcn(ruler: Axis, fcn: object) -> None:
    """Writes the limit-change callback slot of a Z ruler.

    Parameters
    ----------
    ruler : matplotlib.axis.Axis
        Axis whose limit-change callback slot is being written.
    fcn : object
        Callback taking a ruler and an event, None to empty the slot.
    """

    # The slot holds one callback, so it is simply overwritten
    # DIV: a3e8bb821f6cc4d68a4c3c
    setattr(ruler, _LIMITS_FCN_ATTR, fcn)

    # Subscribe the bridge that drives the slot; the callback registry
    # deduplicates on the function object, so re-subscribing is a no-op
    ruler.axes.callbacks.connect('zlim_changed', _limits_changed_bridge)


def _limits_changed_bridge(axes: Axes) -> None:
    """Turns a zlim_changed signal into a call of the slot's callback with the ruler.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes system whose Z limits have just changed.
    """

    # matplotlib supplies the axes and no event data
    # DIV: a3e8bb821f6cc4d68a4c3c
    ruler = _z_ruler(axes)
    if ruler is None:
        return

    # An empty slot is a ruler with no limit-change callback
    fcn = _limits_changed_fcn(ruler)
    if callable(fcn):
        fcn(ruler, None)


def _ishandle(obj: Axes | Axis) -> bool:
    """True while the graphics object is still attached to a figure.

    Parameters
    ----------
    obj : matplotlib.axes.Axes or matplotlib.axis.Axis
        Graphics object to test.

    Returns
    -------
    alive : bool
        True while the object still belongs to a figure.
    """

    # DIV: b4524d432b32aad18b6308
    return obj.get_figure(root=False) is not None


def _isempty(value: object) -> bool:
    """True for an empty callback slot value: None, an empty list or an empty string.

    Parameters
    ----------
    value : object
        Callback slot content.

    Returns
    -------
    empty : bool
        True for an absent, zero-length string or zero-length list callback.
    """

    # An absent callback is empty and a function handle never is
    if value is None:
        return True
    if callable(value):
        return False

    # The remaining callback forms are a list and a string
    if isinstance(value, (list, str)):
        return len(value) == 0
    return False


def _evalin_base(source: str) -> None:
    """Runs a source string in the top-level workspace.

    Parameters
    ----------
    source : str
        Source text to execute.
    """

    # DIV: 8fac8d95aeceba2c84a7f9
    exec(source, vars(__main__))


def _grumble(ruler: Axis | None) -> None:
    """Consistency enforcement.

    Parameters
    ----------
    ruler : matplotlib.axis.Axis or None
        Must be a linear numeric Z axis; None when the axes system is
        two-dimensional and therefore carries no Z ruler at all.
    """

    # An absent ruler is not numeric, and a ruler carrying a unit converter
    # is a date or category ruler
    # DIV: 77922cfe91009db0c44db6
    if (not isinstance(ruler, Axis)) or ruler.have_units():
        raise ValueError('Z axis must be numeric.')

    # The exponent is only meaningful on a linear ruler
    if ruler.get_scale() != 'linear':
        raise ValueError('Z axis scale must be linear.')
