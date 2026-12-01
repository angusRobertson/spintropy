"""
Regularly spaced vector with MATLAB's colon convention. Syntax:

    y = marange(start, step, stop)

Parameters:

    start - interval start, the first of two or more points. A lone
            point is start too, unless start and step are not both
            whole numbers and stop lies beyond start by less than
            MATLAB's tolerance: it is then halfway between the two,
            which can round back to start

    step  - increment between consecutive points

    stop  - interval end. The last point is stop itself when a step
            lands within MATLAB's tolerance of it; with a whole-number
            start and step no point is moved onto stop, and a step of
            exactly 1 then takes no tolerance at all (see below)

Outputs:

    y     - a vector running from start towards stop in steps of step

Argument ORDER follows MATLAB's `start:step:stop` and its function
form `colon(j,i,k)`, NOT `np.arange(start, stop, step)`.

MATLAB's colon and np.arange disagree at the far end, and it bites:

 1. The endpoint. MATLAB INCLUDES stop when it lands on it;
    np.arange always excludes. So `0:0.5:1` is three points and
    `np.arange(0,1,0.5)` is two.

 2. The count. MATLAB takes floor((stop-start)/step) and adds one;
    np.arange takes ceil((stop-start)/step). Float error aside,
    the two differ exactly when the interval is a whole number of
    steps, which is where point 1 bites.

The idiom that looks like it bridges them - padding the stop - does
not. `np.arange(start, stop + step, step)` is right only when the
interval is a whole number of steps, and adds a point everywhere
else; `+ step/2` adds one whenever the fractional part of
(stop-start)/step exceeds one half.

MATLAB's colon also carries a tolerance of 2*eps*max(|start|,|stop|)
on the far end, in every case but the last one listed below: a step
landing within it of stop counts, and one landing further past stop
does not, so float error in the division does not drop the last
point - `0:0.1:0.3` is four points in MATLAB, although (0.3-0)/0.1
evaluates to 2.9999999999999996 and a floor plus one gives three.
The count, the tolerance and the values reproduce what MATLAB R2026a
was measured to return, including its handling of a whole-number
start and step:

 - The values are built from both ends, so the last element is stop
   itself whenever a step lands within the tolerance of it - unless
   start and step are both whole numbers, where every point is
   start + k*step, never moved onto stop, and the last can lie up to
   the tolerance beyond it: `18:2:247.99999999999994` ends on 248.

 - A whole-number start with a step of exactly 1 takes no tolerance
   at all. It counts floor(stop) - start intervals, so its last point
   never passes stop: `-37:1:39.999999999999986` ends on 39, although
   40 lies inside the tolerance.

This function has no MATLAB counterpart of its own - it is the one
obvious way to reproduce MATLAB's colon, in the same spirit as
mlinspace.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://www.mathworks.com/help/matlab/ref/double.colon.html

"""

from __future__ import annotations

import numpy as np


def marange(
    start: int | float | np.integer | np.floating,
    step: int | float | np.integer | np.floating,
    stop: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Returns points from start towards stop in steps of step, MATLAB style.

    Note the argument order is MATLAB's ``start:step:stop``, which is
    NOT ``np.arange``'s ``(start, stop, step)``.

    Parameters
    ----------
    start : float
        Start of the interval, the first of two or more elements. A
        lone element is *start* too, unless *start* and *step* are not
        both whole numbers and *stop* lies beyond *start* by less than
        the tolerance given under *stop*: it is then halfway between
        the two, which can round back to *start*.
    step : float
        Increment between consecutive points; may be negative.
    stop : float
        End of the interval. Unless *start* and *step* are both whole
        numbers, a step landing within MATLAB's tolerance,
        ``2*eps*max(|start|,|stop|)``, of *stop* ends the vector on
        *stop* itself. With whole numbers it ends on ``start + n*step``
        instead, which can lie up to the tolerance beyond *stop*; and
        with a *step* of exactly 1 there is no tolerance, so it ends on
        ``floor(stop)``.

    Returns
    -------
    ndarray
        The sample points, as doubles. Empty when *step* points away
        from *stop*, as MATLAB's colon returns an empty row vector.
    """

    # Check consistency
    _grumble(start, step, stop)

    # MATLAB's colon works in doubles, with a tolerance on the far end
    start, step, stop = float(start), float(step), float(stop)
    tol = 2.0 * np.finfo(float).eps * max(abs(start), abs(stop))
    sig = np.sign(step)

    # A step pointing away from stop yields nothing, as in MATLAB
    if sig * (stop - start) < 0:
        return np.array([])

    # Number of intervals: consecutive integers are counted exactly
    integers = start == np.floor(start) and step == np.floor(step)
    if integers and step == 1:
        n = int(np.floor(stop) - start)

    # Otherwise round, halves away from zero, and step back on overshoot
    else:
        span = (stop - start) / step
        n = int(np.floor(span))
        if span - n >= 0.5:
            n = n + 1
        if sig * (start + n * step - stop) > tol:
            n = n - 1

    # Far end point, moved onto stop when within the tolerance
    last = start + n * step
    if not integers and sig * (last - stop) > -tol:
        last = stop

    # Fill from both ends, so the vector is symmetric about its middle
    y = np.zeros(n + 1)
    k = np.arange(n // 2 + 1)
    y[k] = start + k * step
    y[n - k] = last - k * step

    # An odd-length vector takes its middle element from both ends
    if n % 2 == 0:
        if np.sign(start) == np.sign(last):
            y[n // 2] = start + (last - start) / 2
        else:
            y[n // 2] = (start + last) / 2

    return y


def _grumble(
    start: int | float | np.integer | np.floating,
    step: int | float | np.integer | np.floating,
    stop: int | float | np.integer | np.floating,
) -> None:
    """Input validation for marange.

    Parameters
    ----------
    start, stop : float
        Interval endpoints, must be real scalars.
    step : float
        Increment, must be a non-zero real scalar.
    """

    # Endpoints must be real scalars
    if not (np.isscalar(start) and np.isreal(start)):
        raise ValueError('start must be a real scalar.')
    if not (np.isscalar(stop) and np.isreal(stop)):
        raise ValueError('stop must be a real scalar.')

    # Step must be a real scalar
    if not (np.isscalar(step) and np.isreal(step)):
        raise ValueError('step must be a real scalar.')

    # A zero step would never terminate
    if step == 0:
        raise ValueError('step must be non-zero.')

    # A non-finite argument gives a meaningless count
    if not (np.isfinite(start) and np.isfinite(step) and np.isfinite(stop)):
        raise ValueError('start, step and stop must all be finite.')
