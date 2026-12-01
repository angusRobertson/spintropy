"""
Switches X axis tick labels to engineering notation by setting
the numeric-ruler exponent to a multiple of three and installs
a pan/zoom auto-updater. Syntax:

    kxtickfix()

Parameters:

    none

Outputs:

    updates the current axis system and installs an auto-updater

Translated from kxtickfix.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kxtickfix.m

"""

from __future__ import annotations

import __main__
import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.ticker import ScalarFormatter

# Attribute holding the application data store of an axes
_APPDATA_ATTR = '_spinach_appdata'

# Attribute holding the limit-change callback slot of an X ruler
_LIMITS_FCN_ATTR = '_spinach_x_limits_changed_fcn'


def kxtickfix() -> None:
    """Engineering-notation X tick labels, plus a pan/zoom auto-updater."""

    # Current X axis ruler
    ax = plt.gca()
    ruler = ax.xaxis

    # Check consistency
    _grumble(ruler)

    # Preserve any existing limit-change callback
    app_key = 'SpinachKXTickFix'
    if _isappdata(ax, app_key):
        state = _getappdata(ax, app_key)
        if ('callback' in state) and (_limits_changed_fcn(ruler) == state['callback']):
            old_fcn = state['old_fcn']
        else:
            old_fcn = _limits_changed_fcn(ruler)
    else:
        state = {}
        old_fcn = _limits_changed_fcn(ruler)

    # Install the automatic exponent updater
    callback = lambda source, event: _local_callback(source, event, ax, app_key)
    state['callback'] = callback
    state['old_fcn'] = old_fcn
    _setappdata(ax, app_key, state)
    _set_limits_changed_fcn(ruler, callback)

    # Set the current exponent
    _local_update(ruler)


def _local_callback(ruler: Axis, event: object, ax: Axes, app_key: str) -> None:
    """Local update callback for kxtickfix."""

    # Ignore deleted graphics objects
    if (not _ishandle(ruler)) or (not _ishandle(ax)) or (not _isappdata(ax, app_key)):
        return

    # Update the engineering exponent
    _local_update(ruler)

    # Run the pre-existing callback if there was one
    state = _getappdata(ax, app_key)
    if not _isempty(state['old_fcn']):
        old_fcn = state['old_fcn']
        if callable(old_fcn):
            old_fcn(ruler, event)
        elif isinstance(old_fcn, list):
            old_fcn[0](ruler, event, *old_fcn[1:])
        elif isinstance(old_fcn, str):
            # DIV: bb990988b1e383aeb3369c
            _evalin_base(old_fcn)


def _local_update(ruler: Axis) -> None:
    """Local exponent updater for kxtickfix."""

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
    ruler : Axis
        Axis whose major tick labels are to carry the exponent.
    exponent : int
        Power of ten to be factored out of the tick labels.
    """

    # Reuse the ruler's own scalar formatter when it already has one
    # DIV: a02bc537485cbec24e082c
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


def _isappdata(ax: Axes, app_key: str) -> bool:
    """True when the axes carries application data under app_key."""

    # DIV: f57748820dc4c86e636096
    return app_key in getattr(ax, _APPDATA_ATTR, {})


def _getappdata(ax: Axes, app_key: str) -> dict:
    """Returns a copy of the application data held under app_key.

    A copy is returned, so that changing it leaves the stored state alone.
    """

    # DIV: f57748820dc4c86e636096
    return dict(getattr(ax, _APPDATA_ATTR, {})[app_key])


def _setappdata(ax: Axes, app_key: str, state: dict) -> None:
    """Stores a copy of state on the axes under app_key."""

    # Create the application data store on first use
    # DIV: f57748820dc4c86e636096
    app_data = getattr(ax, _APPDATA_ATTR, None)
    if app_data is None:
        app_data = {}
        setattr(ax, _APPDATA_ATTR, app_data)

    # Store a copy, so that later changes to state do not reach the store
    app_data[app_key] = dict(state)


def _limits_changed_fcn(ruler: Axis) -> object:
    """Reads the limit-change callback slot of an X ruler."""

    # DIV: bde3d7b82e495b06698aed
    return getattr(ruler, _LIMITS_FCN_ATTR, None)


def _set_limits_changed_fcn(ruler: Axis, fcn: object) -> None:
    """Writes the limit-change callback slot of an X ruler."""

    # The slot holds one callback, so it is simply overwritten
    # DIV: bde3d7b82e495b06698aed
    setattr(ruler, _LIMITS_FCN_ATTR, fcn)

    # Subscribe the bridge that drives the slot; the callback registry
    # deduplicates on the function object, so re-subscribing is a no-op
    ruler.axes.callbacks.connect('xlim_changed', _limits_changed_bridge)


def _limits_changed_bridge(ax: Axes) -> None:
    """Turns an xlim_changed signal into a call of the slot's callback with the ruler."""

    # matplotlib supplies the axes and no event data
    # DIV: bde3d7b82e495b06698aed
    ruler = ax.xaxis
    fcn = _limits_changed_fcn(ruler)
    if callable(fcn):
        fcn(ruler, None)


def _ishandle(obj: Axes | Axis) -> bool:
    """True while the graphics object is still attached to a figure."""

    # DIV: b56b8ae46a3834370faa01
    return obj.get_figure(root=False) is not None


def _isempty(value: object) -> bool:
    """True for an empty callback slot value: None, an empty list or an empty string."""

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
    """Runs a source string in the top-level workspace."""

    # DIV: bb990988b1e383aeb3369c
    exec(source, vars(__main__))


def _grumble(ruler: Axis) -> None:
    """Consistency enforcement.

    Parameters
    ----------
    ruler : Axis
        Must be a linear numeric axis.
    """

    # A ruler carrying a unit converter is a date or category ruler
    # DIV: 94a072a189feafc2154777
    if (not isinstance(ruler, Axis)) or ruler.have_units():
        raise ValueError('X axis must be numeric.')

    # The exponent is only meaningful on a linear ruler
    if ruler.get_scale() != 'linear':
        raise ValueError('X axis scale must be linear.')
