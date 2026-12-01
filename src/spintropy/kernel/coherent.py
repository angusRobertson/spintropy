"""
Coherent state of a bosonic mode. Builds the normalised
truncation of the coherent state with the specified amplitude on the
specified bosonic mode, with unit operators on all other particles
of the system. Syntax:

    rho = coherent(spin_system, mode, alpha)

Parameters:

    mode   - index of a bosonic mode in sys.isotopes,
             counted from zero

    alpha  - coherent state amplitude, a complex scalar

Outputs:

    rho    - coherent state density matrix (zeeman-hilb)
             or its vectorisation (zeeman-liouv)

Note: the Fock space truncation of the mode chops the tail of
      the Poisson distribution; the state is renormalised after
      the truncation and the lost weight is reported.

Translated from coherent.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=coherent.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import report, num2str


def coherent(
    spin_system: dict,
    mode: int | float | np.integer | np.floating,
    alpha: int | float | complex | np.integer | np.floating | np.complexfloating,
) -> np.ndarray | sps.spmatrix:
    """Coherent state of a bosonic mode."""

    # Check consistency
    _grumble(spin_system, mode, alpha)

    # Take the mode index as a Python integer
    # DIV: a5d78e758b932f9568729f
    mode = int(mode)

    # Take the amplitude as a double
    # DIV: 4724043cb98b1f3e05a67e
    alpha = np.complex128(alpha) if np.iscomplexobj(alpha) else np.float64(alpha)

    # Fock state amplitudes up to the truncation level
    nlev = int(spin_system['comp']['mults'][mode])
    # DIV: bfd994d7e8357320d60f10
    facts = np.cumprod(np.concatenate(([1.0], np.arange(1.0, nlev))))
    amps = np.power(alpha, np.arange(nlev)) / np.sqrt(facts)

    # Report the Poisson distribution weight lost to the truncation
    lost_weight = 1 - np.exp(-(np.abs(alpha) ** 2)) * np.sum(np.abs(amps) ** 2)
    # DIV: 77bd88c0c932eabba62550
    report(spin_system, 'coherent state truncation lost ' + num2str(lost_weight, 5) + ' of the norm.')

    # Normalise the truncated state
    amps = amps / np.linalg.norm(amps, 2)

    # Build the mode density matrix
    rho_mode = sps.csc_matrix(np.outer(amps, np.conj(amps)))

    # Kron up the unit operators of the other particles
    rho = sps.eye(1, format='csc')
    for n in range(spin_system['comp']['nspins']):
        if n == mode:
            rho = sps.kron(rho, rho_mode, format='csc')

        else:
            rho = sps.kron(rho, sps.eye(int(spin_system['comp']['mults'][n]), format='csc'), format='csc')

    # Convert into the current formalism
    # KEEP: 25076751df4554d08ddc68
    if spin_system['bas']['formalism'] == 'zeeman-hilb':
        # Density matrix is already built
        rho = rho.toarray()

    elif spin_system['bas']['formalism'] == 'zeeman-liouv':
        # Stretch the density matrix
        # KEEP: 43cd1492f1de677bdd7b78
        rho = sps.csc_matrix(rho.toarray().flatten(order='F').reshape(-1, 1))

    else:
        # Complain and bomb out
        raise ValueError('coherent states are only available in Zeeman formalisms.')

    return rho


def _grumble(spin_system: dict, mode: object, alpha: object) -> None:
    """Consistency enforcement for coherent function inputs."""

    if 'bas' not in spin_system:
        raise ValueError('basis set information is missing, run basis() before calling this function.')

    # DIV: a7666456fd27c1450f4074
    if (
        (not isinstance(mode, (int, float, np.integer, np.floating)))
        or isinstance(mode, bool)
        or (np.mod(mode, 1) != 0)
        or (mode < 0)
        or (mode >= spin_system['comp']['nspins'])
    ):
        raise ValueError('mode must be the index of a particle in sys.isotopes.')

    if spin_system['comp']['types'][int(mode)] not in ('C', 'V', 'T'):
        raise ValueError('the specified particle is not a bosonic mode.')

    if (
        (not isinstance(alpha, (int, float, complex, np.integer, np.floating, np.complexfloating)))
        or isinstance(alpha, bool)
        or (not np.isfinite(alpha))
    ):
        raise ValueError('alpha must be a finite complex scalar.')
