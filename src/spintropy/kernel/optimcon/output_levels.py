"""
The two output-level enumerations of the optimal-control module.

An optimal-control function is told how much of its answer the caller
wants: one caller asks for a waveform, the next for a waveform and a
Jacobian. That request is the `n_outputs` argument, which is one of
these two enumerations. Every function that takes it returns the same
number of values on every path, and puts None in the slots the
requested level did not fill.

There are two of them because the two families count from different
places. A distortion function's first output is the waveform, so its
levels are 1, 2, 3. A GRAPE function's first output is the trajectory
data, and its levels are 2, 3, 4, counting that leading output.

    DistortionOutputs.WAVEFORM  = 1     GrapeOutputs.FIDELITY = 2
    DistortionOutputs.JACOBIAN  = 2     GrapeOutputs.GRADIENT = 3
    DistortionOutputs.HESSIAN   = 3     GrapeOutputs.HESSIAN  = 4

Both are IntEnum, so a level compares with an integer, and threshold
tests such as `if n_outputs > 2:` read as they would with a plain int.

Usage:

    from spintropy.kernel.optimcon.output_levels import DistortionOutputs

    def my_distortion(w, n_outputs=DistortionOutputs.WAVEFORM):
        ...
        return w_dist, jacobian

The names are also reachable from the top-level package, which is what
a user writing their own cost function or distortion function should
import:

    from spintropy import DistortionOutputs, GrapeOutputs

No MATLAB counterpart.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from enum import IntEnum


class DistortionOutputs(IntEnum):
    """How much of a distortion function's answer the caller wants.

    A distortion function maps a waveform to a distorted waveform, and
    can also report the Jacobian and the Hessian of that map. The
    numbers count the outputs the caller wants, the waveform itself
    being the first.

    Members
    -------
    WAVEFORM
        The distorted waveform alone.
    JACOBIAN
        The waveform and the Jacobian of the distortion.
    HESSIAN
        The waveform, the Jacobian and the Hessian.
    """

    WAVEFORM = 1
    JACOBIAN = 2
    HESSIAN = 3


class GrapeOutputs(IntEnum):
    """How much of a GRAPE objective's answer the caller wants.

    A GRAPE objective returns trajectory data first and the fidelity
    second, so the lowest level any caller can ask for is 2. The
    numbers count the outputs the caller wants, the trajectory data
    being the first.

    Members
    -------
    FIDELITY
        Trajectory data and fidelity.
    GRADIENT
        Trajectory data, fidelity and gradient.
    HESSIAN
        Trajectory data, fidelity, gradient and Hessian.
    """

    FIDELITY = 2
    GRADIENT = 3
    HESSIAN = 4
