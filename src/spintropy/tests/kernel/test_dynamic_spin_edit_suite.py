"""
Tests deterministic spin-system editing support utilities. Syntax:

    test_dynamic_spin_edit_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks spin removal, dilute-isotope subsystem generation,
assumption overrides, and merging of Spinach input structures.

Translated from test_dynamic_spin_edit_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import dictum, dilute, kill_spin, md5_hash, merge_inp, spin
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_spin_edit_suite():
    """local spin-system editing helpers must update dependent metadata without touching external state."""

    # Build a small but structurally complete spin-system descriptor
    spin_system = local_edit_spin_system()

    # Check numeric spin removal updates identities, labels, coordinates, and parts
    # DIV: c930a16b1a49522cb312fe
    trimmed = kill_spin(copy.deepcopy(spin_system), 1)
    test_true(
        'kill_spin numeric identities',
        trimmed['comp']['nspins'] == 2
        and trimmed['comp']['isotopes'] == ['1H', '13C']
        and trimmed['comp']['labels'] == ['h', 'c2'],
        'removing spin two must delete the second isotope and label, and decrement nspins',
    )
    test_true(
        'kill_spin numeric dimensions',
        len(trimmed['inter']['coordinates']) == 2
        and len(trimmed['inter']['coupling']['matrix']) == 2
        and len(trimmed['inter']['coupling']['matrix'][0]) == 2
        and trimmed['inter']['proxmatrix'].shape == (2, 2),
        'coordinate, coupling, and proximity arrays must shrink with the spin count',
    )
    test_true(
        'kill_spin chemical part update',
        trimmed['chem']['parts'] == [[0, 1]],
        'chemical part indices must be renumbered after a spin is removed',
    )
    test_true(
        'kill_spin particle types',
        trimmed['comp']['types'] == ['S', 'S'],
        'particle type codes must shrink with the spin count',
    )
    test_true(
        'kill_spin isotope hash',
        trimmed['comp']['iso_hash'] == md5_hash(['1H', '13C']),
        'the isotope list hash must be recomputed after spin removal',
    )
    test_true(
        'kill_spin SRSK sources',
        np.array_equal(trimmed['rlx']['srsk_sources'], [0, 1]),
        'scalar relaxation source spins must be renumbered after spin removal',
    )

    # Check chemical part renumbering across multiple subsystems
    multipart = copy.deepcopy(spin_system)
    multipart['chem']['parts'] = [[0, 1], [2]]
    multipart = kill_spin(multipart, 2)
    test_true(
        'kill_spin multi-part update',
        multipart['chem']['parts'] == [[0, 1], []],
        'killing the last spin must renumber every chemical subsystem without an error',
    )

    # Check destruction of stale basis, connectivity, symmetry, and assumption data
    stale = copy.deepcopy(spin_system)
    stale['bas'] = {'formalism': 'sphten-liouv'}
    stale['inter']['conmatrix'] = sps.eye(3, dtype=bool)
    stale['comp']['sym_group'] = ['S2']
    stale['comp']['sym_spins'] = [[1, 2]]
    stale['comp']['sym_a1g_only'] = True
    stale['inter']['assumptions'] = 'nmr'
    stale['inter']['zeeman']['strength'] = ['secular', 'secular', 'secular']
    stale['inter']['giant']['strength'] = [None, None, None]
    stale['inter']['coupling']['strength'] = [[None] * 3 for _ in range(3)]
    stale = kill_spin(stale, 1)
    test_true(
        'kill_spin stale metadata',
        'bas' not in stale
        and 'conmatrix' not in stale['inter']
        and 'sym_group' not in stale['comp']
        and 'assumptions' not in stale['inter']
        and 'strength' not in stale['inter']['zeeman']
        and 'strength' not in stale['inter']['giant']
        and 'strength' not in stale['inter']['coupling'],
        'basis, connectivity, symmetry, and assumption data must be destroyed on spin removal',
    )

    # Check logical spin removal follows the same path
    logical_trimmed = kill_spin(copy.deepcopy(spin_system), [False, True, False])
    test_true(
        'kill_spin logical mask',
        logical_trimmed['comp']['isotopes'] == trimmed['comp']['isotopes']
        and logical_trimmed['comp']['labels'] == trimmed['comp']['labels'],
        'a logical hit mask must remove the same spin as the equivalent numeric list',
    )

    # Check dilute-isotope subsystem generation through kill_spin
    subsystems = dilute(spin_system, '13C', 1)
    carbon_counts = [subsystem['comp']['isotopes'].count('13C') for subsystem in subsystems]
    spin_counts = [subsystem['comp']['nspins'] for subsystem in subsystems]
    test_true(
        'dilute singles',
        len(subsystems) == 2
        and all(count == 1 for count in carbon_counts)
        and all(count == 2 for count in spin_counts),
        'two labelled 13C spins must produce two two-spin dilute subsystems with one 13C each',
    )

    # Check assumption overrides by numeric and isotope specifications
    assumed = local_assumed_spin_system()
    assumed = dictum(assumed, [0], 'strong')
    assumed = dictum(assumed, [0, 1], 'weak')
    test_true(
        'dictum numeric overrides',
        assumed['inter']['zeeman']['strength'][0] == 'strong'
        and assumed['inter']['coupling']['strength'][0][1] == 'weak',
        'numeric dictum calls must replace Zeeman and coupling strength assumptions in place',
    )
    assumed = dictum(assumed, ['13C'], 'secular')
    test_true(
        'dictum isotope override',
        assumed['inter']['zeeman']['strength'][1] == 'secular',
        'isotope dictum calls must replace the matching Zeeman strength assumptions',
    )

    # Check merging of independent Spinach input structure fragments
    sys_parts, inter_parts = local_merge_parts()
    sys, inter = merge_inp(sys_parts, inter_parts)
    test_true(
        'merge_inp sys fields',
        sys['magnet'] == 14.1 and sys['isotopes'] == ['1H', '13C', '15N'] and sys['labels'] == ['h', 'c', 'n'],
        'merge_inp must concatenate isotope and label row-cell fields while preserving a common magnet',
    )
    test_true(
        'merge_inp coordinates',
        len(inter['coordinates']) == 3
        and np.array_equal(inter['coordinates'][0], np.array([0, 0, 0]))
        and np.array_equal(inter['coordinates'][2], np.array([0, 1, 0])),
        'merge_inp must concatenate coordinate column-cell fields in subsystem order',
    )
    test_true(
        'merge_inp common values',
        inter['temperature'] == 298 and inter['relaxation'] == ['redfield'] and sys['enable'] == ['greedy'],
        'merge_inp must keep non-extensive fields that are identical in all subsystems',
    )
    test_true(
        'merge_inp square blocks',
        len(inter['coupling']['scalar']) == 3
        and len(inter['coupling']['scalar'][0]) == 3
        and inter['coupling']['scalar'][1][2] == 5.0
        and inter['coupling']['scalar'][0][2] is None
        and inter['srfk_mdepth'][2][1] == 7.0
        and inter['srfk_mdepth'][0][1] is None
        and np.array_equal(inter['weiz_r1d'], sla.block_diag(0.1, np.array([[0, 0.2], [0.2, 0]]))),
        'merge_inp must block-merge square fields with empty cell or zero numeric padding',
    )
    test_true(
        'merge_inp rate arrays',
        inter['r1_rates'] == [0.1, 0.2, 0.3] and inter['r2_rates'] == [1.1, 1.2, 1.3],
        'merge_inp must merge per-spin rate cell arrays of either orientation into columns',
    )
    test_true(
        'merge_inp index offsets',
        np.array_equal(inter['srsk_sources'], [0, 2])
        and inter['ignore'] == [[2, 3]]
        and inter['chem']['parts'] == [[0], [1, 2]]
        and np.array_equal(inter['chem']['rates'], np.zeros((2, 2)))
        and inter['chem']['concs'] == [1, 1],
        'merge_inp must offset spin and subsystem indices by preceding spin counts',
    )
    test_true(
        'merge_inp suscept centres',
        len(inter['suscept']['chi']) == 1
        and np.array_equal(inter['suscept']['chi'][0], 0.01 * np.eye(3))
        and len(inter['suscept']['xyz']) == 1
        and np.array_equal(inter['suscept']['xyz'][0], np.array([5, 5, 5])),
        'merge_inp must concatenate susceptibility centre lists across subsystems',
    )

    # Check column-oriented subsystem lists and partless chemistry
    sys_parts, inter_parts = local_merge_parts()
    inter_parts[1]['chem']['parts'] = [[0], [1]]
    _, inter = merge_inp(sys_parts, inter_parts)
    test_true(
        'merge_inp column parts',
        inter['chem']['parts'] == [[0], [1], [2]],
        'column-oriented chemical part lists must merge into offset row lists',
    )
    sys_parts, inter_parts = local_merge_parts()
    inter_parts[0]['chem'] = {'rp_theory': 'haberkorn', 'rp_electrons': [1], 'rp_rates': [1e6, 2e6]}
    inter_parts[1]['chem'] = {'rp_theory': 'haberkorn', 'rp_electrons': [1], 'rp_rates': [1e6, 2e6]}
    inter_parts[0]['tau_c'] = [1e-9]
    inter_parts[1]['tau_c'] = [1e-9]
    _, inter = merge_inp(sys_parts, inter_parts)
    test_true(
        'merge_inp partless chem',
        inter['tau_c'] == [1e-9] and np.array_equal(inter['chem']['rp_electrons'], [1, 2]),
        'chemistry without a species split must keep tau_c common and offset electron indices',
    )

    # Check that non-extensive differences and malformed inputs are refused
    sys_parts, inter_parts = local_merge_parts()
    inter_parts[1]['temperature'] = 300
    test_true(
        'merge_inp value mismatch',
        local_merge_fails(sys_parts, inter_parts),
        'differing non-extensive field values must be refused',
    )
    sys_parts, inter_parts = local_merge_parts()
    del inter_parts[1]['chem']
    test_true(
        'merge_inp partial group',
        local_merge_fails(sys_parts, inter_parts),
        'a nested group present in only some subsystems must be refused',
    )
    sys_parts, inter_parts = local_merge_parts()
    inter_parts[0]['bogus'] = 1
    test_true(
        'merge_inp unknown field',
        local_merge_fails(sys_parts, inter_parts),
        'unknown inter subfields must be refused',
    )
    sys_parts, inter_parts = local_merge_parts()
    inter_parts[1]['zeeman']['bogus'] = 1
    test_true(
        'merge_inp unknown group field',
        local_merge_fails(sys_parts, inter_parts),
        'unknown subfields inside nested groups must be refused',
    )
    sys_parts, inter_parts = local_merge_parts()
    del sys_parts[1]['isotopes']
    test_true(
        'merge_inp missing isotopes',
        local_merge_fails(sys_parts, inter_parts),
        'sys structures without isotope lists must be refused',
    )


# Check that a merge attempt throws an error
def local_merge_fails(sys_parts: list[dict], inter_parts: list[dict]) -> bool:
    """Check that a merge attempt throws an error."""
    try:
        merge_inp(sys_parts, inter_parts)
        failed = False
    except Exception:
        failed = True
    return failed


# Small but structurally complete spin-system descriptor
def local_edit_spin_system() -> dict:
    """Build a small but structurally complete spin-system descriptor."""

    # Create quiet system output settings
    spin_system: dict = {'sys': {}, 'comp': {}, 'inter': {}, 'rlx': {}, 'chem': {}}
    spin_system['sys']['output'] = 'hush'
    spin_system['sys']['enable'] = []
    spin_system['sys']['disable'] = []

    # Define spin identities and basis-independent metadata
    spin_system['comp']['nspins'] = 3
    spin_system['comp']['isotopes'] = ['1H', '13C', '13C']
    spin_system['comp']['types'] = ['S', 'S', 'S']
    spin_system['comp']['labels'] = ['h', 'c1', 'c2']
    spin_system['comp']['mults'] = [2, 2, 2]
    spin_system['comp']['iso_hash'] = 'unused'

    # Define interaction arrays affected by spin removal
    spin_system['inter']['gammas'] = np.array([spin('1H')[1], spin('13C')[1], spin('13C')[1]])
    spin_system['inter']['basefrqs'] = 2 * np.pi * np.array([100e6, 25e6, 25e6])
    spin_system['inter']['zeeman'] = {}
    spin_system['inter']['zeeman']['matrix'] = [np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))]
    spin_system['inter']['zeeman']['ddscal'] = [np.eye(3), np.eye(3), np.eye(3)]
    spin_system['inter']['giant'] = {}
    spin_system['inter']['giant']['coeff'] = [None, None, None]
    spin_system['inter']['coupling'] = {}
    spin_system['inter']['coupling']['matrix'] = [[None] * 3 for _ in range(3)]
    spin_system['inter']['coordinates'] = [np.array([0, 0, 0]), np.array([1, 0, 0]), np.array([0, 1, 0])]
    spin_system['inter']['proxmatrix'] = np.zeros((3, 3))

    # Define relaxation arrays affected by spin removal
    spin_system['rlx']['r1_rates'] = []
    spin_system['rlx']['r2_rates'] = []
    spin_system['rlx']['lind_r1_rates'] = None
    spin_system['rlx']['lind_r2_rates'] = None
    spin_system['rlx']['srfk_mdepth'] = None
    spin_system['rlx']['weiz_r1d'] = None
    spin_system['rlx']['weiz_r2d'] = None
    spin_system['rlx']['srsk_sources'] = [0, 2]

    # Define chemistry arrays affected by spin removal
    spin_system['chem']['parts'] = [[0, 1, 2]]
    spin_system['chem']['flux_rate'] = None
    spin_system['chem']['rp_electrons'] = None
    spin_system['chem']['rp_rates'] = None

    return spin_system


# Edit fixture extended with assumption fields
def local_assumed_spin_system() -> dict:
    """Build the edit fixture with assumption fields added."""

    # Start from the edit fixture and add assumption fields
    spin_system = local_edit_spin_system()
    spin_system['inter']['zeeman']['strength'] = ['secular', 'secular', 'secular']
    spin_system['inter']['coupling']['strength'] = [['secular'] * 3 for _ in range(3)]

    return spin_system


# Subsystem input structure fragments for merge_inp
# DIV: ce2216f4fe88cb1a7dd26e
def local_merge_parts() -> tuple[list[dict], list[dict]]:
    """Build subsystem input structure fragments for merge_inp."""

    # Build first subsystem input structures
    sys_parts: list[dict] = [{}, {}]
    inter_parts: list[dict] = [{}, {}]
    sys_parts[0]['magnet'] = 14.1
    sys_parts[0]['isotopes'] = ['1H']
    sys_parts[0]['labels'] = ['h']
    sys_parts[0]['enable'] = ['greedy']
    inter_parts[0]['coordinates'] = [np.array([0, 0, 0])]
    inter_parts[0]['temperature'] = 298
    inter_parts[0]['relaxation'] = ['redfield']
    inter_parts[0]['zeeman'] = {}
    inter_parts[0]['coupling'] = {}
    inter_parts[0]['coupling']['scalar'] = [[0.0]]
    inter_parts[0]['r1_rates'] = [0.1]
    inter_parts[0]['r2_rates'] = [1.1]
    inter_parts[0]['srfk_mdepth'] = [[None]]
    inter_parts[0]['weiz_r1d'] = 0.1
    inter_parts[0]['srsk_sources'] = [0]
    inter_parts[0]['ignore'] = []
    inter_parts[0]['suscept'] = {}
    inter_parts[0]['suscept']['chi'] = [0.01 * np.eye(3)]
    inter_parts[0]['suscept']['xyz'] = [np.array([5, 5, 5])]
    inter_parts[0]['chem'] = {}
    inter_parts[0]['chem']['parts'] = [[0]]
    inter_parts[0]['chem']['rates'] = 0
    inter_parts[0]['chem']['concs'] = [1]

    # Build second subsystem input structures
    sys_parts[1]['magnet'] = 14.1
    sys_parts[1]['isotopes'] = ['13C', '15N']
    sys_parts[1]['labels'] = ['c', 'n']
    sys_parts[1]['enable'] = ['greedy']
    inter_parts[1]['coordinates'] = [np.array([1, 0, 0]), np.array([0, 1, 0])]
    inter_parts[1]['temperature'] = 298
    inter_parts[1]['relaxation'] = ['redfield']
    inter_parts[1]['zeeman'] = {}
    inter_parts[1]['coupling'] = {}
    inter_parts[1]['coupling']['scalar'] = [[0.0, 5.0], [0.0, 0.0]]
    inter_parts[1]['r1_rates'] = [0.2, 0.3]
    inter_parts[1]['r2_rates'] = [1.2, 1.3]
    inter_parts[1]['srfk_mdepth'] = [[None, None], [7.0, None]]
    inter_parts[1]['weiz_r1d'] = np.array([[0, 0.2], [0.2, 0]])
    inter_parts[1]['srsk_sources'] = [1]
    inter_parts[1]['ignore'] = [[1, 2]]
    inter_parts[1]['suscept'] = {}
    inter_parts[1]['suscept']['chi'] = []
    inter_parts[1]['suscept']['xyz'] = []
    inter_parts[1]['chem'] = {}
    inter_parts[1]['chem']['parts'] = [[0, 1]]
    inter_parts[1]['chem']['rates'] = 0
    inter_parts[1]['chem']['concs'] = [1]

    return sys_parts, inter_parts
