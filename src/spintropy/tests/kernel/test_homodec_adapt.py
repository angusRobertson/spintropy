"""
Tests acquisition irradiation through Hilbert admission. Syntax:

    test_homodec_adapt()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

A complex-phase soft pulse and transverse acquisition irradiation
must give the same FID after Hilbert admission and native Liouville
execution. Zero power, absent irradiation, and no-op formalisms are
checked separately. Optional operator caching is not enabled.

Translated from test_homodec_adapt.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, hamiltonian, hilb2liouv, liquid, operator, sim2liouv, sp_acquire, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_homodec_adapt() -> None:
    """Hilbert irradiation must become a commutation superoperator."""

    # Build coupled nuclei with unequal offsets
    sys: dict[str, Any] = {}
    sys['magnet'] = 9.4
    sys['isotopes'] = ['1H', '13C']
    sys['output'] = 'hush'
    sys['disable'] = ['hygiene']
    sys['parallel'] = ['processes', 1]
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [1, 3]}
    inter['coupling'] = {'scalar': [[0, 150], [0, 0]]}
    bas: dict[str, Any] = {}
    bas['approximation'] = 'none'
    formalisms = ['zeeman-hilb', 'zeeman-liouv', 'sphten-liouv', 'zeeman-wavef']
    fids: list[list[Any]] = [[None] * 3 for _ in range(2)]
    parameters: dict[str, Any] = {}

    # Compare admitted and native requests with identical physical parameters
    for n in range(1, len(formalisms) + 1):
        # Build operators in the specified representation
        bas['formalism'] = formalisms[n - 1]
        spin_system = basis(create(sys, inter), bas)
        spin_system = assume(spin_system, 'nmr')
        H = hamiltonian(spin_system)[0]
        parameters['homodec_oper'] = np.cos(0.4) * operator(spin_system, 'Lx', '1H') + np.sin(0.4) * operator(
            spin_system, 'Ly', '1H'
        )
        parameters['homodec_pwr'] = 100

        # Require genuinely noncommuting drift and irradiation
        comm_norm = _fro(H @ parameters['homodec_oper'] - parameters['homodec_oper'] @ H)
        test_true(
            'noncommuting irradiation',
            comm_norm > 1,
            'offsets and scalar coupling do not commute with transverse irradiation',
        )

        # Check conversion and unchanged native formalism inputs
        converted, admitted, _, _, _ = sim2liouv(spin_system, parameters, H, np.array([]), np.array([]))
        if n == 1:
            expected = hilb2liouv(parameters['homodec_oper'], 'comm')
            test_close(
                'commutation operator',
                admitted['homodec_oper'],
                expected,
                1e-14,
                1e-14,
                'irradiation uses the standard commutator conversion',
            )
        else:
            # DIV: 67a43a1ba834a13d7d13b7
            test_true(
                'no-op formalism',
                converted is spin_system and admitted is parameters,
                'native Liouville and wavefunction inputs are returned unchanged',
            )
        if n > 2:
            continue

        # Specify a soft pulse and non-Hermitian detection operator
        parameters['spins'] = ['1H']
        parameters['offset'] = 100
        parameters['sweep'] = 2000
        parameters['npoints'] = 8
        parameters['rho0'] = state(spin_system, 'Lz', '1H')
        parameters['coil'] = state(spin_system, 'L+', '1H')
        parameters['pulse_frq'] = 50
        parameters['pulse_phi'] = 0.3
        parameters['pulse_pwr'] = 2 * np.pi * 1000
        parameters['pulse_dur'] = 0.00025
        parameters['pulse_rnk'] = 2
        parameters['method'] = 'expm'
        parameters['dead_time'] = 0.00013
        fids[n - 1][0] = liquid(spin_system, sp_acquire, parameters, 'nmr')

        # Compare zero irradiation with complete absence of the optional fields
        parameters['homodec_pwr'] = 0
        fids[n - 1][1] = liquid(spin_system, sp_acquire, parameters, 'nmr')
        parameters = {key: value for key, value in parameters.items() if key not in ('homodec_oper', 'homodec_pwr')}
        fids[n - 1][2] = liquid(spin_system, sp_acquire, parameters, 'nmr')
        _, admitted, _, _, _ = sim2liouv(spin_system, parameters, H, np.array([]), np.array([]))
        test_true(
            'absent operator',
            'homodec_oper' not in admitted,
            'admission does not invent optional irradiation',
        )
        test_close(
            'zero power',
            fids[n - 1][1],
            fids[n - 1][2],
            1e-10,
            1e-10,
            'zero irradiation gives the unirradiated signal',
        )

    # Check physical signal and a measurable acquisition-stage irradiation effect
    test_true(
        'nonzero signal',
        np.linalg.norm(fids[1][0]) > 0.1,
        'formalism agreement is not a comparison of vanishing signals',
    )
    test_true(
        'irradiation effect',
        np.linalg.norm(fids[1][0] - fids[1][2]) > 0.01,
        'the acquisition-stage field changes the measured signal',
    )
    for n in range(1, 4):
        test_close(
            'Hilbert/native FID',
            fids[0][n - 1],
            fids[1][n - 1],
            1e-7,
            1e-7,
            'admitted and native Liouville trajectories agree',
        )


def _fro(matrix: Any) -> float:
    """Frobenius norm of a dense or a sparse matrix."""

    if sps.issparse(matrix):
        matrix = matrix.toarray()
    return float(np.linalg.norm(matrix, 'fro'))
