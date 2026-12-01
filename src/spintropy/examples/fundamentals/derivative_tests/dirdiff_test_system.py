"""
Spin system generator for directional derivative tests.

The ten dirdiff_* examples in this directory all need the same
non-interacting 13C system; it is built in this one function so
that the Zeeman formalisms can be given a compact system without
touching the Liouville-space one.

Syntax:

    spin_system, Sx, Sy, Sz, Lx, Ly, H = dirdiff_test_system(formalism)

Parameters:

    formalism - basis set formalism, one of 'sphten-liouv',
                'zeeman-liouv' or 'zeeman-hilb'

Outputs:

    spin_system - Spinach spin system object with the
                  basis set already applied

    Sx, Sy, Sz  - 13C states, each normalised to unit
                  2-norm

    Lx, Ly      - 13C control operators

    H           - drift Hamiltonian under NMR
                  assumptions

Translated from dirdiff_test_system.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.linalg import norm as npnorm

from spintropy import assume, basis, create, hamiltonian, operator, state


def dirdiff_test_system(formalism: str) -> tuple[dict, Any, Any, Any, Any, Any, Any]:
    """Spin system generator for the directional derivative tests."""

    # Check consistency
    _grumble(formalism)

    # Select system size
    if formalism == 'sphten-liouv':
        # Keep the original large Liouville-space test
        n_spins = 100

    elif formalism in ('zeeman-liouv', 'zeeman-hilb'):
        # Use a compact system for full Zeeman formalisms
        n_spins = 2

    # Set the magnetic field
    sys: dict = {}
    sys['magnet'] = 28.18
    sys['output'] = 'hush'

    # Put non-interacting spins at equal intervals
    # within the [-100,+100] ppm chemical shift range
    sys['isotopes'] = ['13C'] * n_spins
    inter: dict = {}
    inter['zeeman'] = {'scalar': list(np.linspace(-100, 100, n_spins))}

    # Select the requested basis set
    bas: dict = {}
    bas['formalism'] = formalism
    if formalism == 'sphten-liouv':
        # Keep complete single-spin terms only
        bas['approximation'] = 'IK-2'
        bas['prox_level'] = 1
        bas['connectivity'] = 'scalar_couplings'

    elif formalism in ('zeeman-liouv', 'zeeman-hilb'):
        # Keep the full Zeeman basis
        bas['approximation'] = 'none'

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up spin states
    Sx = state(spin_system, 'Lx', '13C')
    Sx = Sx / npnorm(Sx.toarray() if hasattr(Sx, 'toarray') else Sx, 2)
    Sy = state(spin_system, 'Ly', '13C')
    Sy = Sy / npnorm(Sy.toarray() if hasattr(Sy, 'toarray') else Sy, 2)
    Sz = state(spin_system, 'Lz', '13C')
    Sz = Sz / npnorm(Sz.toarray() if hasattr(Sz, 'toarray') else Sz, 2)

    # Get control operators
    Lx = operator(spin_system, 'Lx', '13C')
    Ly = operator(spin_system, 'Ly', '13C')

    # Get the drift Hamiltonian
    # DIV: 034cef93536906dbb681c1
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    return spin_system, Sx, Sy, Sz, Lx, Ly, H


def _grumble(formalism: str) -> None:
    """Input validation for dirdiff_test_system."""

    # The formalism must be one of the three the function knows about
    if (not isinstance(formalism, str)) or (formalism not in ('sphten-liouv', 'zeeman-liouv', 'zeeman-hilb')):
        raise ValueError("formalism must be 'sphten-liouv', 'zeeman-liouv', or 'zeeman-hilb'.")
