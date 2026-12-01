"""
Tests retained mode data after removing spins or bosonic modes. Syntax:

    test_mode_removal()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The cases include pair couplings, nested first and second derivatives,
spin-one quadratic terms, complex transverse operators, mode decay,
assumption resets, and spin-only rebuilding after the final mode is removed.

Translated from test_mode_removal.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from spintropy import assume, basis, create, hamiltonian, kill_spin, operator, orientation, relaxation
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_mode_removal() -> None:
    """particle removal must preserve retained mode Hamiltonians and decay."""

    # Cover spectator, spin, mode, simultaneous, logical, and no-op removals
    hit_lists: list[Any] = [1, 2, 0, [1, 3], [False, True, False, False, False], 4, [], [0, 4], [1, 2, 3], [0, 1, 2, 3]]
    formalisms = ['zeeman-hilb', 'zeeman-liouv']
    for n in range(len(hit_lists)):
        # Reconstruct the retained physical system from its particle identities
        keep = np.delete(np.arange(1, 6), hit_lists[n]).tolist()
        original = build_system([1, 2, 3, 4, 5])
        trimmed = kill_spin(original, hit_lists[n])
        reference = build_system(keep)
        label = 'case ' + str(n + 1)
        if 'modes' in reference['inter']:
            test_true(
                label + ' mode data',
                _isequal(trimmed['inter']['modes'], reference['inter']['modes']),
                'all particle indices, including nested spin leaves, must match',
            )
        else:
            passed = test_true(
                label + ' no mode container',
                'modes' not in trimmed['inter'],
                'removing every mode must leave a spin-only system',
            )
            if not passed:
                continue

        # Rebuild the basis and assumptions required by kill_spin
        for k in range(len(formalisms)):
            bas = {'formalism': formalisms[k], 'approximation': 'none'}
            observed = assume(basis(trimmed, bas), 'labframe')
            expected = assume(basis(reference, bas), 'labframe')
            H_obs, Q_obs = hamiltonian(observed, compute_aniso=True)
            H_ref, Q_ref = hamiltonian(expected, compute_aniso=True)
            H_obs = H_obs + orientation(Q_obs, [0.17, 0.31, 0.23])
            H_ref = H_ref + orientation(Q_ref, [0.17, 0.31, 0.23])
            test_close(
                label + ' ' + formalisms[k],
                H_obs,
                H_ref,
                1e-10,
                1e-12,
                'retained interactions must match independent reconstruction',
            )

            # Prove that transverse and noncommuting contributions are exercised
            if (n == 0) and (k == 0):
                test_true(
                    'complex Hamiltonian',
                    _fro(H_ref.imag) > 1,
                    'transverse y fields must produce genuinely complex matrix elements',
                )
                mode_num = operator(expected, 'N', 0)
                test_true(
                    'noncommuting mode terms',
                    _fro(H_ref @ mode_num - mode_num @ H_ref) > 1,
                    'mode couplings and modulation must not commute with mode energy',
                )
                test_close(
                    'Hermitian Hamiltonian',
                    H_ref,
                    H_ref.conj().T,
                    1e-10,
                    1e-12,
                    'real tensor and field derivatives must give a Hermitian Hamiltonian',
                )

            # Compare finite-temperature dissipators in Liouville space
            if k == 1:
                R_obs = relaxation(observed)
                R_ref = relaxation(expected)
                if 'modes' in reference['inter']:
                    test_true(
                        label + ' nonzero decay',
                        _fro(R_ref) > 1,
                        'the decay comparison must have a nonzero reference',
                    )
                test_close(
                    label + ' mode decay',
                    R_obs,
                    R_ref,
                    1e-10,
                    1e-12,
                    'retained damping and dephasing must match independent reconstruction',
                )

    # Check assumption resets and spin-only rebuilding for all bosonic particle types
    mode_types = ['C3', 'V3', 'T3']
    assumptions = ['labframe', 'cavity', 'spin-phonon']
    for n in range(len(mode_types)):
        # Construct independent mixed and spin-only systems with nonzero spin shifts
        sys: dict = {
            'isotopes': ['1H', '13C', mode_types[n]],
            'magnet': 1,
            'output': 'hush',
            'disable': ['hygiene'],
            'parallel': ['processes', 1],
            'parprops': [],
        }
        inter: dict = {
            'zeeman': {'scalar': [1, 2, None]},
            'modes': {'frqs': [None, None, 1000], 'carriers': [None, None, 1000]},
        }
        original = create(sys, inter)
        sys['isotopes'] = ['1H', '13C']
        spin_inter = {'zeeman': {'scalar': [1, 2]}}
        spin_reference = create(sys, spin_inter)
        sys['isotopes'] = ['1H', mode_types[n]]
        inter['zeeman']['scalar'] = [1, None]
        inter['modes']['frqs'] = [None, 1000]
        inter['modes']['carriers'] = [None, 1000]
        mode_reference = create(sys, inter)

        # Clear old mode assumptions and reconstruct each supported assumption set
        for k in range(len(assumptions)):
            # DIV: 9364f796758bd717c339e5
            trimmed = kill_spin(copy.deepcopy(assume(original, assumptions[k])), 1)
            label = mode_types[n] + ' ' + assumptions[k]
            test_true(
                label + ' strength reset',
                'strength' not in trimmed['inter']['modes'],
                'particle removal must destroy derived mode assumptions',
            )
            for p in range(len(formalisms)):
                bas = {'formalism': formalisms[p], 'approximation': 'none'}
                observed = assume(basis(trimmed, bas), assumptions[k])
                expected = assume(basis(mode_reference, bas), assumptions[k])
                test_close(
                    label + ' rebuild ' + formalisms[p],
                    hamiltonian(observed)[0],
                    hamiltonian(expected)[0],
                    1e-10,
                    1e-12,
                    'fresh assumptions must reproduce the independent mixed system',
                )

        # Remove the final mode from both unassumed and previously assumed systems
        sources = [
            original,
            assume(original, 'labframe'),
            assume(original, 'cavity'),
            assume(original, 'spin-phonon'),
        ]
        for k in range(len(sources)):
            # DIV: 9364f796758bd717c339e5
            trimmed = kill_spin(copy.deepcopy(sources[k]), 2)
            label = mode_types[n] + ' final mode source ' + str(k + 1)
            passed = test_true(
                label + ' container reset',
                'modes' not in trimmed['inter'],
                'no mode metadata may remain in a spin-only system',
            )
            if not passed:
                continue
            for p in range(len(formalisms)):
                bas = {'formalism': formalisms[p], 'approximation': 'none'}
                observed = basis(trimmed, bas)
                expected = basis(spin_reference, bas)
                for assumption in ['nmr', 'esr']:
                    for retention in ['', 'zeeman', 'couplings']:
                        # Exercise standard and restricted spin-only Hamiltonian rebuilding
                        if retention == '':
                            H_obs = hamiltonian(assume(observed, assumption))[0]
                            H_ref = hamiltonian(assume(expected, assumption))[0]
                        else:
                            H_obs = hamiltonian(assume(observed, assumption, retention))[0]
                            H_ref = hamiltonian(assume(expected, assumption, retention))[0]
                        test_close(
                            label + ' ' + formalisms[p] + ' ' + assumption + ' ' + retention,
                            H_obs,
                            H_ref,
                            1e-10,
                            1e-12,
                            'spin-only Hamiltonians must match independent reconstruction',
                        )


def build_system(keep: list) -> dict:
    """Builds the specified physical particles without trimming any input arrays."""

    # Check consistency
    _grumble(keep)

    # Assign particle identities and isolated execution settings
    isotopes = ['C3', '13C', '2H', '1H', 'V3']
    sys = {
        'isotopes': [isotopes[identity - 1] for identity in keep],
        'magnet': 0,
        'output': 'hush',
        'disable': ['hygiene'],
        'parallel': ['processes', 1],
        'parprops': [],
    }
    inter: dict = {'temperature': 1e-7, 'modes': {}}
    count = len(keep)

    # Set distinct mode frequencies, carriers, anharmonicities, and decay rates
    fields = ['frqs', 'carriers', 'anharms', 'linewidths', 't2_times']
    values = np.array([[800, 1300], [10000, 17000], [13, 29], [11, 19], [0.003, 0.007]])
    for n in range(len(fields)):
        inter['modes'][fields[n]] = [None] * count
        for k in range(2):
            index = keep.index(1 + 4 * k) if 1 + 4 * k in keep else None
            if index is not None:
                inter['modes'][fields[n]][index] = values[n, k]

    # Insert the four pair channels by physical particle identity
    fields = ['exchange', 'kerr', 'longitudinal', 'dispersive']
    pairs = [[1, 5], [1, 5], [5, 3], [1, 4]]
    strengths = [17, 19, 23, 29]
    for n in range(len(fields)):
        inter['modes'][fields[n]] = [[None] * count for _ in range(count)]
        row = keep.index(pairs[n][0]) if pairs[n][0] in keep else None
        col = keep.index(pairs[n][1]) if pairs[n][1] in keep else None
        if (row is not None) and (col is not None):
            inter['modes'][fields[n]][row][col] = strengths[n]

    # Build spin-indexed leaves from retained physical spin identities
    spin_one = keep.index(3) if 3 in keep else None
    spin_half = keep.index(4) if 4 in keep else None
    tensors: list = [[None] * count for _ in range(count)]
    vectors: list = [None] * count
    if spin_one is not None:
        tensors[spin_one][spin_one] = np.array([[7, 2, 3], [2, -5, 4], [3, 4, -2]], dtype=float)
        vectors[spin_one] = np.array([[13, 17, 19]], dtype=float)
    if spin_half is not None:
        vectors[spin_half] = np.array([[-7, 11, 3]], dtype=float)
    if (spin_one is not None) and (spin_half is not None):
        tensors[spin_one][spin_half] = np.array([[3, 5, 7], [11, 13, 17], [19, 23, 29]], dtype=float)

    # Declare first derivatives, diagonal Raman terms, and mixed Raman terms
    inter['modes']['coupling_mod'] = [[None] * count for _ in range(count)]
    inter['modes']['zeeman_mod'] = [[None] * count for _ in range(count)]
    mode_one = keep.index(1) if 1 in keep else None
    mode_two = keep.index(5) if 5 in keep else None
    for mode in [m for m in (mode_one, mode_two) if m is not None]:
        inter['modes']['coupling_mod'][mode][mode] = [tensors, tensors]
        inter['modes']['zeeman_mod'][mode][mode] = [vectors, vectors]
    if (mode_one is not None) and (mode_two is not None):
        inter['modes']['coupling_mod'][mode_one][mode_two] = [None, tensors]
        inter['modes']['zeeman_mod'][mode_one][mode_two] = [None, vectors]

    # Omit the mode container when constructing an independent spin-only system
    if not any(identity in (1, 5) for identity in keep):
        del inter['modes']

    # Create a fresh system rather than using the production removal path
    return create(sys, inter)


def _grumble(keep: Any) -> None:
    """Consistency enforcement for build_system inputs."""

    if (
        (not isinstance(keep, list))
        or (not all(isinstance(identity, (int, np.integer)) and not isinstance(identity, bool) for identity in keep))
        or (len(keep) == 0)
        or any(identity not in range(1, 6) for identity in keep)
        or any(second - first <= 0 for first, second in zip(keep, keep[1:]))
    ):
        raise ValueError('keep must be an increasing row vector of particle identities from 1 to 5.')


def _isequal(first: Any, second: Any) -> bool:
    """Exact equality over the dict, list, None, scalar and array leaves of a mode container."""

    # Recurse through dicts and lists, then compare the None and array leaves
    # DIV: a4e1d5cbbc49984d50b714
    if isinstance(first, dict) or isinstance(second, dict):
        if not (isinstance(first, dict) and isinstance(second, dict)) or (first.keys() != second.keys()):
            return False
        return all(_isequal(first[key], second[key]) for key in first)
    if isinstance(first, list) or isinstance(second, list):
        if not (isinstance(first, list) and isinstance(second, list)) or (len(first) != len(second)):
            return False
        return all(_isequal(first_item, second_item) for first_item, second_item in zip(first, second))
    if (first is None) or (second is None):
        return (first is None) and (second is None)
    return bool(np.array_equal(np.asarray(first), np.asarray(second)))


def _fro(matrix: Any) -> float:
    """Frobenius norm of a dense or a sparse matrix, without densifying a sparse one."""

    if sps.issparse(matrix):
        return float(spla.norm(matrix, 'fro'))
    return float(np.linalg.norm(np.asarray(matrix), 'fro'))
