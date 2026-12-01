"""
Tests SRSK formalism restrictions and supported source relaxation. Syntax:

    test_srsk_form()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

A rapidly relaxing 14N source broadens its scalar-coupled proton in
spherical-tensor Liouville space. Zeeman Liouville SRSK must be refused
explicitly rather than selecting a different high-spin relaxation model.

Translated from test_srsk_form.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from spintropy import relaxation, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_srsk_form() -> None:
    """SRSK requires the spherical-tensor Liouville formalism."""

    # Build an applicable rapidly relaxing nitrogen source and proton partner
    sys: dict[str, Any] = {}
    sys['magnet'] = 1e-3
    sys['isotopes'] = ['1H', '14N']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0, 0]}
    inter['coupling'] = {'scalar': [[None] * 2 for _ in range(2)]}
    inter['coupling']['scalar'][0][1] = 100
    inter['relaxation'] = ['lindblad', 'SRSK']
    inter['srsk_sources'] = 1
    inter['lind_r1_rates'] = [1, 1e5]
    inter['lind_r2_rates'] = [1, 1e5]
    inter['equilibrium'] = 'zero'
    inter['temperature'] = 298
    inter['rlx_keep'] = 'labframe'
    inter['rlx_dfs'] = 'keep'
    bas: dict[str, Any] = {}
    bas['formalism'] = 'zeeman-liouv'
    bas['approximation'] = 'none'
    spin_z = test_spin_system(sys, inter, bas)

    # Require the explicit refusal across retention and equilibrium choices
    retentions = ['labframe', 'secular', 'diagonal']
    equilibria = ['zero', 'IME', 'dibari']
    for n in range(len(retentions)):
        for k in range(len(equilibria)):
            spin_z['rlx']['keep'] = retentions[n]
            spin_z['rlx']['equilibrium'] = equilibria[k]
            message = ''
            try:
                relaxation(spin_z)
            except Exception as err:
                message = str(err)
            test_true(
                'Zeeman ' + retentions[n] + ' ' + equilibria[k],
                'SRSK' in message and 'not implemented' in message and 'zeeman-liouv' in message,
                'unsupported SRSK must be refused before constructing relaxation terms',
            )

    # Keep the SRSK refusal specific even when extended T1/T2 is requested
    spin_z['rlx']['theories'] = ['t1_t2', 'SRSK']
    message = ''
    try:
        relaxation(spin_z)
    except Exception as err:
        message = str(err)
    test_true(
        'Zeeman T1/T2 plus SRSK',
        'SRSK' in message and 'not implemented' in message,
        'the public SRSK guard must precede the recursive model restriction',
    )

    # Preserve the supported Zeeman Lindblad control without SRSK
    spin_z['rlx']['theories'] = ['lindblad']
    spin_z['rlx']['keep'] = 'labframe'
    spin_z['rlx']['equilibrium'] = 'zero'
    R = relaxation(spin_z)
    rho = state(spin_z, 'L+', '1H')
    test_close(
        'Zeeman transverse decay',
        R @ rho,
        -rho,
        1e-10,
        1e-10,
        'removing SRSK leaves the specified proton transverse rate unchanged',
    )

    # Obtain the additive SRSK contribution in the supported formalism
    bas['formalism'] = 'sphten-liouv'
    spin_s = test_spin_system(sys, inter, bas)
    R = relaxation(spin_s)
    spin_s['rlx']['theories'] = ['lindblad']
    R = R - relaxation(spin_s)

    # Check Abragam rates on longitudinal and complex non-Hermitian states
    freq_diff = spin_s['inter']['basefrqs'][0] - spin_s['inter']['basefrqs'][1]
    coupling = 2 * np.pi * 100
    r1_add = (4 / 3) * coupling**2 * (1e-5 / (1 + freq_diff**2 * 1e-10))
    r2_add = (2 / 3) * coupling**2 * (1e-5 + 1e-5 / (1 + freq_diff**2 * 1e-10))
    rho_z = state(spin_s, 'Lz', '1H')
    rho_p = (1 + 2j) * state(spin_s, 'L+', '1H')
    test_close(
        'Spherical longitudinal SRSK',
        R @ rho_z,
        -r1_add * rho_z,
        1e-10,
        1e-10,
        'the supported nitrogen source adds the Abragam longitudinal rate',
    )
    test_close(
        'Spherical transverse SRSK',
        R @ rho_p,
        -r2_add * rho_p,
        1e-10,
        1e-10,
        'the supported nitrogen source adds the Abragam transverse rate',
    )
