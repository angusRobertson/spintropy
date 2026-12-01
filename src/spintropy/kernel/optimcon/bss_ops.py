"""
Bloch-Siegert response operators for the optimal control module. For
each control channel, returns the operator whose coefficient in every
time slice of a GRAPE optimisation is the square of the physical con-
trol amplitude on that channel. The operator collects the second-order
Bloch-Siegert frequency shifts of every spin in the system:

    B=sum_n (gamma_n/gamma_c)^2*[1/(2*(omega_n+omega_c))
        +(foreign isotopes only) 1/(2*(omega_n-omega_c))]*Lz_n

where omega_n are signed laboratory frame Zeeman frequencies from
spin_system.inter.basefrqs and omega_c is the signed carrier frequen-
cy of the channel. Spins belonging to the isotope that the channel
addresses receive only the never-resonant term because their resonant
term is the control operator itself, which GRAPE propagates exactly.
Foreign isotopes receive both terms, which sum into the Ramsey shift
omega_n*omega_1n^2/(omega_n^2-omega_c^2). Syntax:

         resp_ops = bss_ops(spin_system, channels, carrier_frq)

Parameters:

   channels     - list of isotope strings, one per
                  control operator, e.g. ['1H','1H'] for
                  an X,Y control operator pair

   carrier_frq  - vector of signed carrier frequencies
                  (rad/s), one per control operator; for a
                  transmitter on resonance this is the value
                  of inter.basefrqs for the channel isotope

Outputs:

   resp_ops     - list of Bloch-Siegert response ope-
                  rators, one per control operator, in the
                  formalism of the spin system provided

Translated from bss_ops.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=bss_ops.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import mprealloc, operator, spin


def bss_ops(
    spin_system: dict,
    channels: list[str] | tuple[str, ...],
    carrier_frq: np.ndarray | list | tuple | int | float | np.integer | np.floating,
) -> list[sps.spmatrix]:
    """Bloch-Siegert response operators, one per control channel.

    Parameters
    ----------
    spin_system : dict
        Spinach data structure, after basis().
    channels : list of str
        Isotope string of each control operator.
    carrier_frq : array_like
        Signed carrier frequency of each control operator, rad/s.

    Returns
    -------
    list of scipy.sparse.spmatrix
        Bloch-Siegert response operators, one per control operator,
        in the formalism of the spin system provided.
    """

    # Check consistency
    _grumble(spin_system, channels, carrier_frq)

    # Flatten the carrier vector column-major
    # DIV: ee7851a056e3374d14193c
    carrier_frq = np.ravel(np.asarray(carrier_frq, dtype=float), order='F')

    # Preallocate the answer
    resp_ops: list[sps.spmatrix] = [None] * len(channels)

    # Loop over control channels
    for c in range(len(channels)):
        # Get the channel magnetogyric ratio
        # DIV: bb1fa88694ad75196bd513
        gamma_chan = spin(channels[c])[1]

        # Preallocate the response operator
        resp_op = mprealloc(spin_system, 1)

        # Loop over the spins
        for n in range(spin_system['comp']['nspins']):
            # Skip non-spin particles
            if spin_system['comp']['types'][n] != 'S':
                continue

            # Field scaling factor and Zeeman frequency
            scal = (spin_system['inter']['gammas'][n] / gamma_chan) ** 2
            omega_n = spin_system['inter']['basefrqs'][n]

            # Never-resonant term for every spin
            coeff = scal / (2 * (omega_n + carrier_frq[c]))

            # Resonant-capable term for foreign isotopes
            if spin_system['comp']['isotopes'][n] != channels[c]:
                coeff = coeff + scal / (2 * (omega_n - carrier_frq[c]))

            # Add the weighted longitudinal operator
            resp_op = resp_op + coeff * operator(spin_system, ['Lz'], [n])

        # Store without clean-up, elements scale as inverse Zeeman frequencies
        resp_ops[c] = resp_op

    return resp_ops


def _grumble(
    spin_system: dict,
    channels: list[str] | tuple[str, ...],
    carrier_frq: np.ndarray | list | tuple | int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement."""

    # The spin system must be a Spinach data structure
    if (not isinstance(spin_system, dict)) or ('comp' not in spin_system):
        raise ValueError('spin_system must be a Spinach data structure.')

    # The channels must be a cell array of character strings
    if (not isinstance(channels, (list, tuple))) or any(not isinstance(item, str) for item in channels):
        raise ValueError('channels must be a cell array of character strings.')

    # The carrier frequencies must be a finite real vector, one per channel
    # DIV: e572e8fcb7f8dd0cf264e2
    frq = np.asarray(carrier_frq)
    if (
        (not np.issubdtype(frq.dtype, np.number))
        or np.issubdtype(frq.dtype, np.complexfloating)
        or (frq.ndim > 2)
        or ((frq.ndim == 2) and (min(frq.shape) != 1))
        or (not np.all(np.isfinite(frq)))
        or (frq.size != len(channels))
    ):
        raise ValueError('carrier_frq must be a finite real vector with one element per channel.')

    # Flatten the carrier vector column-major
    frq = np.ravel(frq.astype(float), order='F')

    # Loop over control channels
    for c in range(len(channels)):
        # The channel isotope must be present in the system
        if channels[c] not in spin_system['comp']['isotopes']:
            raise ValueError('channel isotope ' + channels[c] + ' is not present in the system.')

        # A zero carrier frequency makes both denominators undefined
        if frq[c] == 0:
            raise ValueError('zero carrier frequency, Bloch-Siegert denominators are undefined.')

        # Loop over the spins
        for n in range(spin_system['comp']['nspins']):
            # Skip non-spin particles
            if spin_system['comp']['types'][n] != 'S':
                continue

            # Zeeman frequency of this spin
            omega_n = spin_system['inter']['basefrqs'][n]

            # The never-resonant denominator must not vanish
            if abs(omega_n + frq[c]) < 1e-6 * abs(frq[c]):
                raise ValueError('degenerate omega_n+omega_c denominator in the system.')

            # The resonant-capable denominator must not vanish for foreign isotopes
            if (spin_system['comp']['isotopes'][n] != channels[c]) and (abs(omega_n - frq[c]) < 1e-6 * abs(frq[c])):
                raise ValueError('degenerate omega_n-omega_c denominator in the system.')


# There is nothing noble in being superior to your fellow
# man; true nobility is being superior to your former self.
#
# Ernest Hemingway
