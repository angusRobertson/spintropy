"""
One gradient amplitude of a pulsed-field-gradient diffusion attenuation
curve: the parfor loop body shared by the gradient amplitude loops in
conv_test and idosyzs_test_1.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The pulse sequence arrives as a broadcast argument rather than being named
in the body: conv_test passes st_ideal to imaging() and idosyzs_test_1
passes idosyzs, and that sequence is the whole of the difference between
the two loop bodies -- there is no transform, no scaling and no
accumulation in either, and both normalisations sit outside the parfor and
stay at the call sites.

Syntax:

    intensity_n = gradient_amp_intensity(n, parameters, grad_amps,
                                         spin_system, sequence)

Parameters:

    n           - index of the gradient ampli-
                  tude in the grad_amps list

    parameters  - imaging parameters, copied
                  before g_amp is set

    grad_amps   - gradient amplitude list, T/m

    spin_system - spin system object

    sequence    - pulse sequence handle, the
                  second argument of imaging()

Outputs:

    intensity_n - whatever imaging() returns
                  for this gradient amplitude,
                  passed back untouched

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from spintropy import imaging


def gradient_amp_intensity(n, parameters, grad_amps, spin_system, sequence):
    """
    One gradient amplitude of a diffusion attenuation curve.

    Parameters
    ----------
    n : int
        Index of the gradient amplitude in ``grad_amps``.

    parameters : dict
        Imaging parameters. Copied before ``g_amp`` is set, so
        the broadcast is never mutated -- which matters at
        conv_test, where the enclosing serial loops rewrite this
        dict in place between calls.

    grad_amps : ndarray
        Gradient amplitude list in T/m.

    spin_system : dict
        Spin system object.

    sequence : callable
        Pulse sequence handle passed on to ``imaging()``.

    Returns
    -------
    intensity_n : object
        Whatever ``imaging()`` returns for this gradient
        amplitude, passed back untouched.
    """

    # Localise parameters
    # KEEP: 5b8137a48d2d18d6decd3a
    localpar = dict(parameters)

    # Set gradient amplitude
    localpar['g_amp'] = grad_amps[n]

    # Run the simulation
    return imaging(spin_system, sequence, localpar)
