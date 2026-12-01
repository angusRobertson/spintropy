"""
Switches Y axis tick labels to engineering notation by
setting the numeric-ruler exponent to a multiple of three and
installs a pan/zoom auto-updater. Syntax:

    kytickfix(ax=None)

Parameters:

    ax  - optional matplotlib axes object; defaults to
          the current axes (plt.gca())

Outputs:

    updates the current axis system and installs an auto-updater

Translated from kytickfix.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kytickfix.m

"""

from __future__ import annotations

import __main__
import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.ticker import ScalarFormatter

# Attribute holding the single limit-change callback of a ruler
# DIV: 5e6ed22367219746576578
_LIMITS_CHANGED_FCN = '_spinach_ylimits_changed_fcn'


def kytickfix(ax: Axes | None = None) -> None:
    """Engineering-notation Y tick labels, with a pan and zoom auto-updater.

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        Axes to act on; the current axes when it is not supplied.
    """

    # Current Y axis ruler
    axes: Axes = plt.gca() if ax is None else ax
    ruler = axes.yaxis

    # Check consistency
    _grumble(ruler)

    # Preserve any existing limit-change callback
    app_key = 'SpinachKYTickFix'
    state: dict = {}
    if hasattr(axes, app_key):
        state = getattr(axes, app_key)
        if 'callback' in state and _get_limits_changed_fcn(ruler) is state['callback']:
            old_fcn = state['old_fcn']
        else:
            old_fcn = _get_limits_changed_fcn(ruler)
    else:
        old_fcn = _get_limits_changed_fcn(ruler)

    # Install the automatic exponent updater
    callback = lambda source, event: _local_callback(source, event, axes, app_key)
    state['callback'] = callback
    state['old_fcn'] = old_fcn
    setattr(axes, app_key, state)
    _set_limits_changed_fcn(axes, ruler, callback)

    # Set the current exponent
    _local_update(ruler)


def _local_callback(ruler: Axis, event: Any, axes: Axes, app_key: str) -> None:
    """Local update callback."""

    # Ignore deleted graphics objects
    if not _ishandle(ruler) or not _ishandle(axes) or not hasattr(axes, app_key):
        return

    # Update the engineering exponent
    _local_update(ruler)

    # Run the pre-existing callback if there was one
    state = getattr(axes, app_key)
    old_fcn = state['old_fcn']
    if not _isempty(old_fcn):
        if callable(old_fcn):
            old_fcn(ruler, event)
        elif isinstance(old_fcn, list):
            old_fcn[0](ruler, event, *old_fcn[1:])
        elif isinstance(old_fcn, str):
            # DIV: 35cf6e8fb0b5157198873f
            exec(old_fcn, vars(__main__))


def _local_update(ruler: Axis) -> None:
    """Local exponent updater."""

    # Ignore non-linear axis state after installation
    if ruler.get_scale() != 'linear':
        return

    # Extract finite non-zero tick values
    ticks = np.asarray(ruler.get_majorticklocs(), dtype=float)
    ticks = ticks[np.isfinite(ticks) & (ticks != 0)]

    # Use finite non-zero limits when tick values are unavailable
    if ticks.size == 0:
        ticks = np.asarray(ruler.get_view_interval(), dtype=float)
        ticks = ticks[np.isfinite(ticks) & (ticks != 0)]

    # Use unscaled labels for zero axes
    if ticks.size == 0:
        _set_exponent(ruler, 0)
    else:
        _set_exponent(ruler, 3 * math.floor(math.log10(np.max(np.abs(ticks))) / 3))


def _set_exponent(ruler: Axis, exponent: int) -> None:
    """Pin the common exponent of the tick labels of a ruler.

    Parameters
    ----------
    ruler : matplotlib.axis.Axis
        Axis whose tick labels are to carry the exponent.
    exponent : int
        Power of ten to factor out of every tick label.
    """

    # Scalar formatters carry the exponent, anything else is replaced by one
    # DIV: a3a26226885324dd21e0aa
    formatter = ruler.get_major_formatter()
    if not isinstance(formatter, ScalarFormatter):
        formatter = ScalarFormatter()
        ruler.set_major_formatter(formatter)

    # Tick labels are the values themselves divided by the common power of ten
    formatter.set_useOffset(False)

    # Write the power of ten as a times sign and a raised exponent
    formatter.set_useMathText(True)

    # A zero exponent is plain unscaled labels, anything else is a fixed power
    if exponent == 0:
        formatter.set_scientific(False)
    else:
        formatter.set_scientific(True)
        formatter.set_powerlimits((exponent, exponent))


def _get_limits_changed_fcn(ruler: Axis) -> Any:
    """Read the limit-change callback currently installed on a ruler.

    Parameters
    ----------
    ruler : matplotlib.axis.Axis
        Axis to interrogate.

    Returns
    -------
    fcn : callable or list or str or None
        Installed callback, None when the slot is empty.
    """

    # An empty slot reads back as an empty callback
    slot = getattr(ruler, _LIMITS_CHANGED_FCN, None)
    if slot is None:
        return None
    return slot[0]


def _set_limits_changed_fcn(axes: Axes, ruler: Axis, fcn: Any) -> None:
    """Install a limit-change callback on a ruler, replacing any predecessor.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes owning the ruler and the callback registry.
    ruler : matplotlib.axis.Axis
        Axis whose limit-change callback slot is being written.
    fcn : callable or None
        Callback taking a ruler and an event, None to uninstall.
    """

    # The slot holds one callback, so any previous wiring goes first
    # DIV: 5e6ed22367219746576578
    slot = getattr(ruler, _LIMITS_CHANGED_FCN, None)
    if slot is not None:
        axes.callbacks.disconnect(slot[1])
        setattr(ruler, _LIMITS_CHANGED_FCN, None)

    # An empty callback leaves the slot empty
    if _isempty(fcn):
        return

    # Y axis limits change on set_ylim, and on every interactive pan and zoom
    # DIV: b765c9cf2119e3fc34c65d
    cid = axes.callbacks.connect('ylim_changed', lambda _axes: fcn(ruler, None))
    setattr(ruler, _LIMITS_CHANGED_FCN, (fcn, cid))


def _ishandle(obj: Axes | Axis) -> bool:
    """True when a graphics object is still attached to a figure.

    Parameters
    ----------
    obj : matplotlib.axes.Axes or matplotlib.axis.Axis
        Graphics object to test.

    Returns
    -------
    alive : bool
        True when the object still belongs to a figure.
    """

    # A ruler is alive exactly when the axes carrying it is
    parent: Axes | None = obj.axes if isinstance(obj, Axis) else obj
    return parent is not None and parent.get_figure() is not None


def _isempty(value: Any) -> bool:
    """True for the values a limit-change callback slot counts as empty.

    Parameters
    ----------
    value : callable or list or str or None
        Callback slot content.

    Returns
    -------
    empty : bool
        True for an absent, zero-length string or zero-length list callback.
    """

    # An absent callback is empty, and so is an empty string or list
    if value is None:
        return True
    if isinstance(value, (str, list)):
        return len(value) == 0
    return False


def _get_converter(ruler: Axis) -> Any:
    """Unit converter attached to a ruler, across matplotlib versions.

    Parameters
    ----------
    ruler : matplotlib.axis.Axis
        Axis to interrogate.

    Returns
    -------
    converter : matplotlib.units.ConversionInterface or None
        Converter installed on the axis, None on a plain numeric axis.
    """

    # Axis.get_converter arrived in matplotlib 3.10 and replaced an attribute
    # DIV: d5c126bd35b0fcaa5440c2
    if hasattr(ruler, 'get_converter'):
        return ruler.get_converter()
    return ruler.converter


def _grumble(ruler: Axis) -> None:
    """Consistency enforcement for kytickfix.

    Parameters
    ----------
    ruler : matplotlib.axis.Axis
        Y axis of the axes being fixed; must be numeric and linearly scaled.
    """

    # Categorical, datetime and duration axes carry a unit converter
    # DIV: c7776ad39a025ecfb0c8cb
    if _get_converter(ruler) is not None:
        raise ValueError('Y axis must be numeric.')

    # The exponent is only meaningful on a linearly scaled axis
    if ruler.get_scale() != 'linear':
        raise ValueError('Y axis scale must be linear.')
