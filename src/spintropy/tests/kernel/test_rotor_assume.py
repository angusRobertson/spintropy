"""
Tests explicit assumptions throughout rotor-stack construction. Syntax:

    test_rotor_assume()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

Fresh, stale, and matching objects must give identical numerical-frame
stacks. Both MAS frames and Hilbert/Liouville representations are tested.
Already-rotating spins are rejected across all frame assumption sets,
while laboratory nuclei in mixed-frame systems remain transformable.
Carrier-free solid-effect components retain valid empty-frame stacks,
but direct and fresh/stale numerical-frame requests are refused.

Translated from test_rotor_assume.m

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

from spintropy import assume, basis, carrier, create, rotframe, rotor_stack
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_rotor_assume() -> None:
    """Explicit assumptions must reach numerical rotating frames."""

    # Specify an anisotropic heteronuclear pair with noncommuting lab Hamiltonians
    sys: dict[str, Any] = {}
    sys['magnet'] = 9.4
    sys['isotopes'] = ['1H', '13C']
    sys['output'] = 'hush'
    sys['disable'] = ['hygiene']
    sys['parallel'] = ['processes', 1]
    inter: dict[str, Any] = {}
    inter['zeeman'] = {}
    inter['zeeman']['eigs'] = [[-12, 5, 20], [-30, 10, 45]]
    inter['zeeman']['euler'] = [[0.2, 0.5, 0.7], [0.6, 0.4, 0.3]]
    inter['coupling'] = {}
    inter['coupling']['scalar'] = [[None] * 2 for _ in range(2)]
    inter['coupling']['scalar'][0][1] = 150
    bas: dict[str, Any] = {}
    bas['approximation'] = 'none'

    # Specify a tilted rotor and a nonzero transmitter offset
    parameters: dict[str, Any] = {}
    parameters['axis'] = np.array([1, 2, 3]) / np.sqrt(14)
    parameters['offset'] = [70, -35]
    parameters['spins'] = ['1H', '13C']
    parameters['max_rank'] = 1
    parameters['orientation'] = [0.3, 0.7, 0.2]
    formalisms = ['zeeman-hilb', 'sphten-liouv']
    masframes = ['rotor', 'magnet']

    # Exercise both formalisms and both MAS orientation conventions
    for f in range(len(formalisms)):
        bas['formalism'] = formalisms[f]
        spin_system = basis(create(sys, inter), bas)
        matched = assume(spin_system, 'labframe')
        stale = assume(spin_system, 'nmr')

        # Scale comparison accuracy to the laboratory carriers used by dirdiff
        carrier_norm = np.linalg.norm(_full(carrier(matched, '1H')), 'fro') + np.linalg.norm(
            _full(carrier(matched, '13C')), 'fro'
        )
        frame_tol = 1e-14 * carrier_norm * np.sqrt(2 * parameters['max_rank'] + 1)
        for m in range(len(masframes)):
            parameters['masframe'] = masframes[m]
            parameters['rframes'] = [['1H', 1], ['13C', 1]]

            # Compare fresh and stale objects against matching explicit assumptions
            reference, phases = rotor_stack(matched, parameters, 'labframe')
            fresh, fresh_phases = rotor_stack(spin_system, parameters, 'labframe')
            old, old_phases = rotor_stack(stale, parameters, 'labframe')
            repeated, _ = rotor_stack(matched, parameters, 'labframe')
            test_close(
                'repeated matching frames',
                _cat3(repeated),
                _cat3(reference),
                frame_tol,
                1e-12,
                'repeated matching objects bound numerical-frame repeatability',
            )
            test_close(
                'fresh numerical frames',
                _cat3(fresh),
                _cat3(reference),
                frame_tol,
                1e-12,
                'fresh objects must use the requested laboratory assumptions',
            )
            test_close(
                'stale numerical frames',
                _cat3(old),
                _cat3(reference),
                frame_tol,
                1e-12,
                'previous NMR assumptions must not leak into frame validation',
            )
            test_close(
                'fresh rotor phases',
                fresh_phases,
                phases,
                0,
                0,
                'assumption history must not change the rotor phase grid',
            )
            test_close(
                'stale rotor phases',
                old_phases,
                phases,
                0,
                0,
                'assumption history must not change the rotor phase grid',
            )

            # Keep rejection of explicitly inconsistent numerical-frame requests
            rejected = False
            try:
                rotor_stack(matched, parameters, 'nmr')
            except Exception as failure:
                rejected = 'already in the rotating frame' in str(failure)
            test_true(
                'explicit NMR frame rejection',
                rejected,
                'numerical frames require laboratory-frame spins',
            )

            # Check ordinary empty-frame NMR stacks against matching NMR assumptions
            parameters['rframes'] = []
            ordinary, _ = rotor_stack(spin_system, parameters, 'nmr')
            normal_ref, _ = rotor_stack(stale, parameters, 'nmr')
            test_close(
                'ordinary NMR stack',
                _cat3(ordinary),
                _cat3(normal_ref),
                0,
                0,
                'ordinary rotor stacks must remain independent of prior assumptions',
            )

            # Verify that the laboratory control is complex and genuinely noncommuting
            lab, _ = rotor_stack(spin_system, parameters, 'labframe')
            test_true(
                'complex laboratory stack',
                np.linalg.norm(np.imag(_full(lab[0])), 'fro') > 1,
                'tilted anisotropic interactions must exercise complex matrices',
            )
            test_true(
                'noncommuting laboratory stack',
                np.linalg.norm(_full(lab[0]) @ _full(lab[1]) - _full(lab[1]) @ _full(lab[0]), 'fro') > 1,
                'different rotor phases must not share a diagonal eigenbasis',
            )

    # Specify a hyperfine-coupled pair with laboratory-frame nuclear dynamics
    sys['magnet'] = 0.35
    sys['isotopes'] = ['E', '1H']
    inter['zeeman']['eigs'] = [[2.0023, 2.0023, 2.0023], [-12, 5, 20]]
    inter['coupling']['scalar'] = [[None] * 2 for _ in range(2)]
    inter['coupling']['eigs'] = [[None] * 2 for _ in range(2)]
    inter['coupling']['euler'] = [[None] * 2 for _ in range(2)]
    inter['coupling']['eigs'][0][1] = [1e4, 2e4, 4e4]
    inter['coupling']['euler'][0][1] = [0.4, 0.6, 0.8]
    parameters['spins'] = ['E', '1H']
    parameters['masframe'] = 'rotor'
    assumptions = ['nmr', 'cavity', 'esr', 'deer', 'deer-zz', 'spin-phonon']

    # Cover every all-spin and electron-only rotating-frame assumption set
    for f in range(len(formalisms)):
        bas['formalism'] = formalisms[f]
        spin_system = basis(create(sys, inter), bas)
        stale = assume(spin_system, 'labframe')
        for a in range(len(assumptions)):
            assumed = assume(spin_system, assumptions[a])
            parameters['rframes'] = []
            ordinary, _ = rotor_stack(spin_system, parameters, assumptions[a])
            normal_ref, _ = rotor_stack(assumed, parameters, assumptions[a])
            test_close(
                f'{assumptions[a]} ordinary stack',
                _cat3(ordinary),
                _cat3(normal_ref),
                0,
                0,
                'empty frame requests must remain valid',
            )
            targets = ['E']
            if assumptions[a] in ('nmr', 'cavity'):
                targets = ['E', '1H']
            for t in range(len(targets)):
                # Reject direct numerical transformations of already-rotating spins
                H0 = carrier(assumed, targets[t])
                H = (ordinary[0] + ordinary[0].conj().T) / 2
                rejected = False
                try:
                    rotframe(assumed, H0, H, targets[t], 1)
                except Exception as failure:
                    rejected = 'already in the rotating frame' in str(failure)
                test_true(
                    f'{assumptions[a]} direct {targets[t]}',
                    rejected,
                    'rotframe must reject a second carrier subtraction',
                )

                # Reject the same request from fresh and stale rotor-stack inputs
                parameters['rframes'] = [[targets[t], 1]]
                inputs = [spin_system, stale]
                for s in range(len(inputs)):
                    rejected = False
                    try:
                        rotor_stack(inputs[s], parameters, assumptions[a])
                    except Exception as failure:
                        rejected = 'already in the rotating frame' in str(failure)
                    test_true(
                        f'{assumptions[a]} rotor {targets[t]}',
                        rejected,
                        'explicit assumptions must reject fresh and stale inputs alike',
                    )

        # Retain nuclear numerical frames under all electron-only rotating sets
        parameters['rframes'] = [['1H', 1]]
        reference, _ = rotor_stack(spin_system, parameters, 'esr')
        for a in range(2, len(assumptions)):
            fresh, _ = rotor_stack(spin_system, parameters, assumptions[a])
            old, _ = rotor_stack(stale, parameters, assumptions[a])
            frame_tol = 1e-14 * np.linalg.norm(_full(carrier(spin_system, '1H')), 'fro') * np.sqrt(len(fresh))
            test_close(
                f'{assumptions[a]} nuclear frame',
                _cat3(fresh),
                _cat3(reference),
                frame_tol,
                1e-12,
                'one-electron systems share the ESR nuclear-frame Hamiltonian',
            )
            test_close(
                f'{assumptions[a]} stale nuclear frame',
                _cat3(old),
                _cat3(reference),
                frame_tol,
                1e-12,
                'laboratory nuclear spins must remain eligible for transformation',
            )

        # Verify that the mixed-frame control is complex and noncommuting
        parameters['rframes'] = []
        mixed, _ = rotor_stack(spin_system, parameters, 'spin-phonon')
        test_true(
            'complex mixed-frame stack',
            np.linalg.norm(np.imag(_full(mixed[0])), 'fro') > 1,
            'pseudosecular hyperfine terms must exercise complex matrices',
        )
        test_true(
            'noncommuting mixed-frame stack',
            np.linalg.norm(_full(mixed[0]) @ _full(mixed[1]) - _full(mixed[1]) @ _full(mixed[0]), 'fro') > 1,
            'rotor phases must retain noncommuting nuclear dynamics',
        )

    # Refuse numerical frames on carrier-free solid-effect Hamiltonian components
    inter['coupling']['eigs'][0][1] = [0, 0, 0]
    parameters['offset'] = [0, 0]
    components = ['se_dnp_h+', 'se_dnp_h-', 'se_dnp_h0']
    for f in range(len(formalisms)):
        bas['formalism'] = formalisms[f]
        spin_system = basis(create(sys, inter), bas)
        stale = assume(spin_system, 'labframe')
        for a in range(len(components)):
            assumed = assume(spin_system, components[a])
            parameters['rframes'] = []
            ordinary, _ = rotor_stack(spin_system, parameters, components[a])
            test_true(
                f'{components[a]} zero component',
                all(_nnz(H) == 0 for H in ordinary),
                'uncoupled solid-effect components contain no Zeeman carrier',
            )
            for isotope in ['E', '1H']:
                H0 = carrier(assumed, isotope)
                rejected = False
                try:
                    rotframe(assumed, H0, ordinary[0], isotope, 1)
                except Exception as failure:
                    rejected = 'solid-effect Hamiltonian components' in str(failure)
                test_true(
                    f'{components[a]} direct {isotope}',
                    rejected,
                    'a carrier-free component is not a laboratory Hamiltonian',
                )
                parameters['rframes'] = [[isotope, 1]]
                for input_system in [spin_system, stale]:
                    rejected = False
                    try:
                        rotor_stack(input_system, parameters, components[a])
                    except Exception as failure:
                        rejected = 'solid-effect Hamiltonian components' in str(failure)
                    test_true(
                        f'{components[a]} rotor {isotope}',
                        rejected,
                        'fresh and stale inputs must not acquire a false carrier',
                    )

    # Specify a quadrupolar nucleus alongside an already-rotating spin-half nucleus
    parameters['offset'] = [70, -35]
    sys['magnet'] = 9.4
    sys['isotopes'] = ['1H', '14N']
    inter['zeeman']['eigs'] = [[-12, 5, 20], [-30, 10, 45]]
    inter['coupling']['eigs'] = [[None] * 2 for _ in range(2)]
    inter['coupling']['euler'] = [[None] * 2 for _ in range(2)]
    inter['coupling']['eigs'][1][1] = [-1e5, -2e5, 3e5]
    inter['coupling']['euler'][1][1] = [0.4, 0.6, 0.8]
    parameters['spins'] = ['1H', '14N']
    for f in range(len(formalisms)):
        bas['formalism'] = formalisms[f]
        spin_system = basis(create(sys, inter), bas)
        assumed = assume(spin_system, 'qnmr')
        stale = assume(spin_system, 'nmr')
        parameters['rframes'] = [['14N', 1]]
        reference, _ = rotor_stack(assumed, parameters, 'qnmr')
        fresh, _ = rotor_stack(spin_system, parameters, 'qnmr')
        old, _ = rotor_stack(stale, parameters, 'qnmr')
        frame_tol = 1e-14 * np.linalg.norm(_full(carrier(assumed, '14N')), 'fro') * np.sqrt(len(fresh))
        test_close(
            'quadrupolar laboratory frame',
            _cat3(fresh),
            _cat3(reference),
            frame_tol,
            1e-12,
            'qnmr must permit numerical frames for spin-one nuclei',
        )
        test_close(
            'stale quadrupolar laboratory frame',
            _cat3(old),
            _cat3(reference),
            frame_tol,
            1e-12,
            'stale NMR assumptions must not reject a laboratory-frame nucleus',
        )

        # Preserve refusal of a spin-half numerical frame under qnmr
        parameters['rframes'] = [['1H', 1]]
        rejected = False
        try:
            rotor_stack(spin_system, parameters, 'qnmr')
        except Exception as failure:
            rejected = 'already in the rotating frame' in str(failure)
        test_true(
            'qnmr spin-half rejection',
            rejected,
            'qnmr already removes the spin-half nuclear carrier',
        )


def _full(block: Any) -> np.ndarray:
    """Dense copy of one rotor-stack block or carrier.

    Parameters
    ----------
    block : ndarray, numpy.matrix or sparse matrix
        A block as rotor_stack, carrier or clean_up returns it.

    Returns
    -------
    dense : ndarray
        The same values as a plain two-dimensional array.
    """

    # Sparse blocks have no dense arithmetic of their own
    if sps.issparse(block):
        return block.toarray()

    # np.asarray also strips the numpy.matrix subclass
    return np.asarray(block)


def _cat3(blocks: list) -> np.ndarray:
    """Stack a list of equally sized rotor-stack blocks along a third dimension.

    Parameters
    ----------
    blocks : list
        Blocks as rotor_stack returns them, dense, numpy.matrix or sparse.

    Returns
    -------
    stack : ndarray
        The blocks stacked along a third dimension.
    """

    # numpy.matrix cannot be stacked, and sparse blocks cannot be stacked at all
    return np.stack([_full(block) for block in blocks], axis=2)


def _nnz(block: Any) -> int:
    """The number of nonzero elements of one rotor-stack block.

    Parameters
    ----------
    block : ndarray, numpy.matrix or sparse matrix
        A block as rotor_stack returns it.

    Returns
    -------
    count : int
        The number of nonzero elements, not the number of stored ones.
    """

    # A sparse matrix's nnz attribute counts stored entries, zeros included
    if sps.issparse(block):
        return int(block.count_nonzero())

    return int(np.count_nonzero(block))
