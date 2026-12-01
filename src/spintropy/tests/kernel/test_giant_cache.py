"""
Tests giant-spin cache identity in both insertion orders. Syntax:

    test_giant_cache()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

Physical non-axial rank-two and rank-four terms have nonzero tensor and
sample frames. Uncached production assembly supplies the references.

Translated from test_giant_cache.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, crystal, hamiltonian, orientation
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_giant_cache(tmp_path_factory: pytest.TempPathFactory) -> None:
    """cached assembly must preserve giant coefficients and retention."""

    # Locate a scratch root for the cache store and create an isolated directory
    # DIV: 9636f4b3ce0f7d122b17fb
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        scratch_root = tmp_path_factory.mktemp('giant_cache')
    scratch = tempfile.mkdtemp(dir=scratch_root)
    try:
        # Specify physical Hermitian giant terms in rotated tensor frames
        sys: dict[str, Any] = {}
        sys['magnet'] = 0.73
        sys['output'] = 'hush'
        sys['disable'] = ['hygiene']
        sys['enable'] = ['ham_cache']
        sys['parallel'] = ['processes', 1]
        sys['parprops'] = []
        sys['scratch'] = scratch
        inter: dict[str, Any] = {}
        # fmt: off
        inter['giant'] = {'coeff': [[np.array([0.0, 0.0, 0.0]), np.array([2e5, 3e5, 7e5, -3e5, 2e5]),
                                     np.zeros(7), np.array([4e4, 0, 2e4, 0, 8e4, 0, 2e4, 0, 4e4])]],
                          'euler': [[np.array([0.0, 0.0, 0.0]), np.array([0.31, 0.53, 0.17]),
                                     np.array([0.0, 0.0, 0.0]), np.array([0.19, 0.41, 0.37])]]}
        # fmt: on
        bas: dict[str, Any] = {}
        bas['formalism'] = 'zeeman-hilb'
        bas['approximation'] = 'none'
        angles = np.array([0.29, 0.47, 0.61])
        isotopes = ['E5', 'E6']
        parameters: dict[str, Any] = {}

        # Exercise opposite cache insertion orders on distinct physical systems
        for ordering in (1, 2):
            # Build independently retained full and Zeeman-only systems
            sys['isotopes'] = [isotopes[ordering - 1]]
            spin_system = basis(create(sys, inter), bas)
            full_system = assume(spin_system, 'labframe')
            zeeman_system = assume(spin_system, 'labframe', 'zeeman')
            systems = [full_system, zeeman_system]
            references: list[Any] = [None, None]
            invariants: list[Any] = [None, None]

            # Obtain uncached references with identical physical inputs
            for n in (1, 2):
                reference = copy.deepcopy(systems[n - 1])
                reference['sys']['enable'] = []
                H, Q = hamiltonian(reference, compute_aniso=True)
                invariants[n - 1] = H
                references[n - 1] = H + orientation(Q, angles)

            # Require a Hermitian complex Hamiltonian with noncommuting giant terms
            if not _fro(references[0] - references[0].conj().T) < 1e-7:
                raise AssertionError('Assertion failed.')
            if not _fro(references[0].imag) > 1e5:
                raise AssertionError('Assertion failed.')
            if not _fro(references[0] - references[1]) > 1e6:
                raise AssertionError('Assertion failed.')
            if not _fro(references[0] @ references[1] - references[1] @ references[0]) > 1e12:
                raise AssertionError('Assertion failed.')

            # Compare both cache insertion orders and repeat cache hits
            # DIV: 09f34262e69b49ebbf26ac
            for n in (ordering, 3 - ordering, ordering):
                H, Q = hamiltonian(systems[n - 1], compute_aniso=True)
                test_close(
                    f'order {ordering} retention {n}',
                    H + orientation(Q, angles),
                    references[n - 1],
                    1e-7,
                    1e-12,
                    'giant retention must distinguish cache entries',
                )
                test_close(
                    'one-output invariant',
                    hamiltonian(systems[n - 1])[0],
                    invariants[n - 1],
                    1e-7,
                    1e-12,
                    'output arity must preserve the invariant',
                )

            # Change only giant coefficients with the existing cache still populated
            changed = copy.deepcopy(full_system)
            changed['inter']['giant']['coeff'][0][1] = 1.3 * changed['inter']['giant']['coeff'][0][1]
            reference = copy.deepcopy(changed)
            reference['sys']['enable'] = []
            H, Q = hamiltonian(reference, compute_aniso=True)
            changed_ref = H + orientation(Q, angles)
            if not _fro(changed_ref - references[0]) > 1e5:
                raise AssertionError('Assertion failed.')
            H, Q = hamiltonian(changed, compute_aniso=True)
            test_close(
                'changed coefficients',
                H + orientation(Q, angles),
                changed_ref,
                1e-7,
                1e-12,
                'giant coefficients must distinguish cache entries',
            )

            # Confirm that ignored coefficients do not affect the Zeeman Hamiltonian
            changed = assume(changed, 'labframe', 'zeeman')
            H, Q = hamiltonian(changed, compute_aniso=True)
            test_close(
                'ignored coefficients',
                H + orientation(Q, angles),
                references[1],
                1e-7,
                1e-12,
                'Zeeman retention must ignore giant terms',
            )

            # Exercise the production crystal full and Zeeman split
            parameters['spins'] = list(sys['isotopes'])
            parameters['offset'] = 0
            parameters['orientation'] = angles
            parameters['needs'] = ['zeeman_op']
            observed = crystal(spin_system, cache_generators, parameters, 'labframe')
            reference = copy.deepcopy(spin_system)
            reference['sys']['enable'] = []
            expected = crystal(reference, cache_generators, parameters, 'labframe')
            test_close(
                'crystal decomposition',
                observed,
                expected,
                1e-7,
                1e-12,
                'crystal must receive distinct full and Zeeman Hamiltonians',
            )

        # Preserve ordinary systems in both existing cache-key branches
        for modes_present in (0, 1):
            sys['isotopes'] = ['1H']
            inter = {}
            inter['zeeman'] = {'scalar': [2]}
            if modes_present:
                sys['isotopes'] = ['1H', 'C3']
                inter['zeeman']['scalar'] = [2, None]
                inter['modes'] = {'frqs': [None, 1000], 'anharms': [None, 23]}
            spin_system = assume(basis(create(sys, inter), bas), 'labframe')
            reference = copy.deepcopy(spin_system)
            reference['sys']['enable'] = []
            expected = hamiltonian(reference)[0]
            for n in (1, 2):
                test_close(
                    'ordinary cache branch',
                    hamiltonian(spin_system)[0],
                    expected,
                    1e-7,
                    1e-12,
                    'non-giant cached assembly must be unchanged',
                )

    finally:
        # Remove the scratch directory and every cache record in it
        if os.path.isdir(scratch):
            shutil.rmtree(scratch)


def cache_generators(spin_system: dict, parameters: dict, H: Any, R: Any, K: Any) -> np.ndarray | sps.csc_matrix:
    """Capture both physical context generators for each insertion order."""

    # Validate the context boundary arguments
    _grumble(spin_system, parameters, H, R, K)

    # Return the full and Zeeman Hamiltonians without altering them
    # DIV: a599cc43141ff1a9ac20b9
    if sps.issparse(H) or sps.issparse(parameters['hzeeman']):
        answer = sps.hstack([sps.csc_matrix(H), sps.csc_matrix(parameters['hzeeman'])], format='csc')
    else:
        answer = np.hstack([np.asarray(H), np.asarray(parameters['hzeeman'])])

    return answer


def _grumble(spin_system: Any, parameters: Any, H: Any, R: Any, K: Any) -> None:
    """Consistency enforcement."""

    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')
    if not isinstance(parameters, dict) or 'hzeeman' not in parameters:
        raise ValueError('parameters must contain hzeeman.')
    if not _isnumeric(H) or H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError('H must be a numeric square matrix.')
    if (
        not _isnumeric(R)
        or not _isnumeric(K)
        or not _isnumeric(parameters['hzeeman'])
        or not (H.shape == R.shape == K.shape == parameters['hzeeman'].shape)
    ):
        raise ValueError('all generators must have matching numeric dimensions.')


def _isnumeric(value: Any) -> bool:
    """True for a dense or a sparse matrix of a number dtype that is not logical."""

    return (isinstance(value, np.ndarray) or sps.issparse(value)) and value.dtype.kind in 'iufc'


def _fro(matrix: Any) -> float:
    """Frobenius norm of a dense or a sparse matrix."""

    if sps.issparse(matrix):
        matrix = matrix.toarray()
    return float(np.linalg.norm(matrix, 'fro'))
