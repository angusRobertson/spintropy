"""Contract tests for basis().

Target: src/spintropy/kernel/basis.py

In the sphten-liouv branch of `basis.m`, subgraphs are generated per chemical
substance and in the substance's own spin index. The level fields are
`inter_level`, `prox_level` and `longitudinal`, and the three state filters are
per-substance. Enclosed subgraphs are pruned, the unit state is prepended
before deduplication, and `tot_proj` / `tot_cord` are stored. The IK-SBS basis
set is for systems with both spins and bosonic modes, and IK-1 / IK-2 refuse
bosonic modes.

**What the numbers here rest on.** Every state count in `MATLAB_R2026A_COUNTS`
and every quoted report line and refusal was produced by MATLAB R2026a running
`basis.m` on the same hand-built systems. The arrays themselves are too large
to inline, so only the counts are pinned here. Every structural assertion below
is independent of basis()'s own arithmetic: an analytic count, a set identity,
or an equality between two routes to the same basis.

Coverage, section by section:

- The descriptor loop is item-independent. A candidate `parfor()` body
  is tethered to the shipped loop and agrees on both `parfor()` paths.
- The per-substance filter grammar: projections, longitudinal, zero_quantum.
  This includes the overlapping zero-quantum union (20 states) and string
  resolution inside the named substance.
- Per-substance subgraphs: IK-0 clipping, embedding, manual rows, dedup before
  prune, the ghost-only unit-state path (`bootstrap`), `tot_proj` / `tot_cord`,
  and the stored dtype.
- IK-SBS connectivity: the four pairwise channels, the threshold, both
  derivative loops, the bb / sb / ss split, the pure-bb and pure-ss drops, the
  report arithmetic and the undiagonalised `conmatrix`.
- The refusals, the retired names outside the sphten block, and the dead
  IK-SBS "requires both" branch.

Tests whose outcome depends on which substance a subgraph belongs to
monkeypatch `np.random.permutation` to a reversal. Code that shuffles
`subgraphs` without `subgraph_subst` then fails every time rather than half the
time.

NOT covered here: `symmetry()`, the zeeman-liouv branch beyond a refusal, and
the large IK examples. Their `prune_subgraphs` row counts and peak RSS are a
separate measurement.
"""

from __future__ import annotations

import importlib
import io
import os
from itertools import combinations
from math import comb

import numpy as np
import pytest
import scipy.sparse as sps
from conftest import needs_a_pool

import spintropy.kernel.basis as basis_module
from spintropy import basis, bootstrap, create, kill_spin, lin2lm, parfor

# report() writes '[' + a 50-column caller field + ' ]  ' before the text
_PREFIX_SEPARATOR = ' ]  '

# The spherical tensor index of the three single-spin-1/2 projection states
M_PLUS, M_ZERO, M_MINUS = 1, 2, 3


# ---------------------------------------------------------------------------
# Systems. Every one of them is also a MATLAB oracle case (see the docstring).
# ---------------------------------------------------------------------------


def _cells(n):
    """An n x n cell array of empties."""
    return [[None] * n for _ in range(n)]


def _proton_system(nspins, **bas_extra):
    """An uncoupled proton system and a sphten-liouv basis specification."""
    sys_dict = {'isotopes': ['1H'] * nspins, 'magnet': 14.1, 'output': 'hush'}
    inter = {
        'zeeman': {'scalar': [0.0] * nspins},
        'coupling': {'scalar': [[None] * nspins for _ in range(nspins)]},
    }
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    bas.update(bas_extra)
    return create(sys_dict, inter), bas


def _chain4():
    """Four protons, J-coupled in a chain, on a line 1.8 Angstrom apart."""
    scalar = _cells(4)
    scalar[0][1] = scalar[1][2] = scalar[2][3] = 7.0
    return (
        {'isotopes': ['1H'] * 4, 'magnet': 14.1},
        {
            'zeeman': {'scalar': [1.0, 2.0, 3.0, 4.0]},
            'coupling': {'scalar': scalar},
            'coordinates': [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 0.0, 3.6], [0.0, 0.0, 5.4]],
        },
    )


def _three_protons():
    """Three J-coupled protons, one substance."""
    scalar = _cells(3)
    scalar[0][1] = scalar[1][2] = 7.0
    return {'isotopes': ['1H'] * 3, 'magnet': 14.1}, {'zeeman': {'scalar': [0.0] * 3}, 'coupling': {'scalar': scalar}}


def _two_substances():
    """{1H, 1H, 13C} and {1H, 1H}: parts [[0, 1, 2], [3, 4]]."""
    scalar = _cells(5)
    scalar[0][1] = 7.0
    scalar[0][2] = 140.0
    scalar[3][4] = 5.0
    return (
        {'isotopes': ['1H', '1H', '13C', '1H', '1H'], 'magnet': 14.1},
        {
            'zeeman': {'scalar': [0.0] * 5},
            'coupling': {'scalar': scalar},
            'chem': {'parts': [[0, 1, 2], [3, 4]], 'concs': [1.0, 1.0]},
        },
    )


def _interleaved_isotopes():
    """{1H, 13C} twice, parts [[0, 1], [2, 3]]: each isotope occurs in BOTH substances."""
    scalar = _cells(4)
    scalar[0][1] = scalar[2][3] = 140.0
    return (
        {'isotopes': ['1H', '13C', '1H', '13C'], 'magnet': 14.1},
        {
            'zeeman': {'scalar': [0.0] * 4},
            'coupling': {'scalar': scalar},
            'chem': {'parts': [[0, 1], [2, 3]], 'concs': [1.0, 1.0]},
        },
    )


def _ghost_pair():
    """{1H, G, 1H} with a J coupling across the ghost."""
    scalar = _cells(3)
    scalar[0][2] = 7.0
    return {'isotopes': ['1H', 'G', '1H'], 'magnet': 14.1}, {'coupling': {'scalar': scalar}}


def _dnp_four():
    """{E, 1H, 1H, 13C}: three hyperfine couplings and one J."""
    scalar = _cells(4)
    scalar[0][1] = 1e6
    scalar[0][2] = 5e5
    scalar[0][3] = 2e6
    scalar[1][2] = 7.0
    return (
        {'isotopes': ['E', '1H', '1H', '13C'], 'magnet': 3.4},
        {'zeeman': {'scalar': [2.0023, 0.0, 0.0, 0.0]}, 'coupling': {'scalar': scalar}},
    )


def _dnp_two_substances():
    """{E, 1H} twice, parts [[0, 1], [2, 3]], one hyperfine coupling in each."""
    scalar = _cells(4)
    scalar[0][1] = scalar[2][3] = 1e6
    return (
        {'isotopes': ['E', '1H', 'E', '1H'], 'magnet': 3.4},
        {
            'zeeman': {'scalar': [2.0023, 0.0, 2.0023, 0.0]},
            'coupling': {'scalar': scalar},
            'chem': {'parts': [[0, 1], [2, 3]], 'concs': [1.0, 1.0]},
        },
    )


def _dnp_three():
    """{E, 1H, 1H}, the electron hyperfine-coupled to both protons."""
    scalar = _cells(3)
    scalar[0][1] = scalar[0][2] = 1e6
    return {'isotopes': ['E', '1H', '1H'], 'magnet': 3.4}, {
        'zeeman': {'scalar': [2.0023, 0.0, 0.0]},
        'coupling': {'scalar': scalar},
    }


def _sbs_pair(modes=True):
    """{E, E, V3}: J on E1-E2 and longitudinal couplings E1-V3 and E2-V3."""
    scalar = _cells(3)
    scalar[0][1] = 100.0
    inter = {'coupling': {'scalar': scalar}}
    if modes:
        longitudinal = _cells(3)
        longitudinal[0][2] = 1e3
        longitudinal[1][2] = -1e3
        inter['modes'] = {'frqs': [None, None, 1e6], 'longitudinal': longitudinal}
    return {'isotopes': ['E', 'E', 'V3'], 'magnet': 0}, inter


def _sb_chain():
    """{E, E, V3}: J on E1-E2 and a longitudinal coupling on E1-V3 only."""
    scalar = _cells(3)
    scalar[0][1] = 100.0
    longitudinal = _cells(3)
    longitudinal[0][2] = 1e3
    return {'isotopes': ['E', 'E', 'V3'], 'magnet': 0}, {
        'coupling': {'scalar': scalar},
        'modes': {'frqs': [None, None, 1e6], 'longitudinal': longitudinal},
    }


def _bb_isolated():
    """{V3, E, V3}: longitudinal couplings V1-E and E-V2, no V-V coupling."""
    longitudinal = _cells(3)
    longitudinal[0][1] = longitudinal[1][2] = 1e3
    return {'isotopes': ['V3', 'E', 'V3'], 'magnet': 0}, {
        'modes': {'frqs': [1e6, None, 2e6], 'longitudinal': longitudinal}
    }


def _two_modes():
    """{E, V3, V3}: longitudinal E-V1 and E-V2, exchange V1-V2."""
    longitudinal = _cells(3)
    longitudinal[0][1] = longitudinal[0][2] = 1e3
    exchange = _cells(3)
    exchange[1][2] = 1e4
    return {'isotopes': ['E', 'V3', 'V3'], 'magnet': 0}, {
        'modes': {'frqs': [None, 1e6, 2e6], 'longitudinal': longitudinal, 'exchange': exchange}
    }


def _coupling_mod(block):
    """{E, E, V3, V3}: a second-derivative coupling_mod block on modes (2,3) for spin pair (0,1)."""
    modes = {'frqs': [None, None, 1e6, 2e6]}
    if block is not None:
        second_order = _cells(4)
        second_order[0][1] = block
        coupling_mod = _cells(4)
        coupling_mod[2][3] = [None, second_order]
        modes['coupling_mod'] = coupling_mod
    return {'isotopes': ['E', 'E', 'V3', 'V3'], 'magnet': 0}, {'modes': modes}


def _zeeman_mod(vector):
    """{E, V3}: a first-derivative zeeman_mod on the diagonal mode pair (1,1), vector on the electron."""
    modes = {'frqs': [None, 1e6]}
    if vector is not None:
        zeeman_mod = _cells(2)
        zeeman_mod[1][1] = [[[vector], None]]
        modes['zeeman_mod'] = zeeman_mod
    return {'isotopes': ['E', 'V3'], 'magnet': 0}, {'modes': modes}


def _channel(name):
    """A system with exactly one pairwise mode channel entry, or none ('empty', 'kerr_empty')."""
    if name in ('kerr', 'kerr_empty'):
        modes = {'frqs': [None, 1e6, 2e6]}
        if name == 'kerr':
            modes['kerr'] = _cells(3)
            modes['kerr'][1][2] = 1e3
        return {'isotopes': ['E', 'V3', 'V3'], 'magnet': 0}, {'modes': modes}
    modes = {'frqs': [None, 1e6]}
    if name == 'longitudinal_lower':
        modes['longitudinal'] = _cells(2)
        modes['longitudinal'][1][0] = 1e3
    elif name != 'empty':
        modes[name] = _cells(2)
        modes[name][0][1] = 1e3
    return {'isotopes': ['E', 'V3'], 'magnet': 0}, {'modes': modes}


def _mode_c5(with_modes=True):
    """{1H, 1H, C5}: J on the protons, an exchange coupling proton 2 - cavity."""
    scalar = _cells(3)
    scalar[0][1] = 100.0
    inter = {'coupling': {'scalar': scalar}}
    if with_modes:
        exchange = _cells(3)
        exchange[1][2] = 1e6
        inter['modes'] = {'frqs': [None, None, 5e9], 'exchange': exchange}
    return {'isotopes': ['1H', '1H', 'C5'], 'magnet': 0.33}, inter


def _ghost_boson():
    """{E, G, V3}: one spin, one ghost, one mode."""
    longitudinal = _cells(3)
    longitudinal[0][2] = 1e3
    return {'isotopes': ['E', 'G', 'V3'], 'magnet': 0}, {
        'modes': {'frqs': [None, None, 1e6], 'longitudinal': longitudinal}
    }


# ---------------------------------------------------------------------------
# Basis specifications and the runner
# ---------------------------------------------------------------------------


def _none(**extra):
    """'none', plus any extra bas fields."""
    return {'formalism': 'sphten-liouv', 'approximation': 'none', **extra}


def _ik0(depth, **extra):
    """IK-0 at inter_level `depth`, plus any extra bas fields (a retired 'level' among them)."""
    return {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': depth, **extra}


def _ik1(connectivity, depth, proximity, **extra):
    """IK-1 at inter_level `depth` and prox_level `proximity`, plus any extra bas fields."""
    return {
        'formalism': 'sphten-liouv',
        'approximation': 'IK-1',
        'connectivity': connectivity,
        'inter_level': depth,
        'prox_level': proximity,
        **extra,
    }


def _ik2(connectivity, prox, **extra):
    return {
        'formalism': 'sphten-liouv',
        'approximation': 'IK-2',
        'connectivity': connectivity,
        'prox_level': prox,
        **extra,
    }


def _dnp(levels, **extra):
    return {'formalism': 'sphten-liouv', 'approximation': 'IK-DNP', 'inter_level': levels, **extra}


def _sbs(connectivity, levels, **extra):
    return {
        'formalism': 'sphten-liouv',
        'approximation': 'IK-SBS',
        'connectivity': connectivity,
        'inter_level': levels,
        **extra,
    }


FULL, SCALAR = 'full_tensors', 'scalar_couplings'


def _quiet(system, bas, post=None):
    """create() and basis() both hushed, optionally editing create()'s result; returns the spin system.

    For tests that read no report line: the basis summary table goes through
    report()'s call-stack walk once per row, which is most of a small basis() call.
    """
    sys_dict, inter = system()
    sys_dict['output'] = 'hush'
    spin_system = create(sys_dict, inter)
    if post is not None:
        post(spin_system)
    return basis(spin_system, bas)


def _run(system, bas, post=None):
    """create() hushed, optionally edit the result, then basis() into a sink.

    Returns the spin system and the report lines basis() printed, prefix stripped.
    """
    sys_dict, inter = system()
    sys_dict['output'] = 'hush'
    spin_system = create(sys_dict, inter)
    if post is not None:
        post(spin_system)
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    spin_system = basis(spin_system, bas)
    lines = [line.split(_PREFIX_SEPARATOR, 1)[1] for line in sink.getvalue().splitlines()]
    return spin_system, lines


def _states(spin_system):
    """The basis descriptor as a dense integer array."""
    return spin_system['bas']['basis'].toarray()


def _rows_on(table, spins):
    """Rows that are nonzero on at least one of the given spins."""
    return table[table[:, spins].any(axis=1)]


def _block(lines, substance):
    """The indented report lines under 'chemical substance S, N spins:' (S is 1-based)."""
    start = next(k for k, line in enumerate(lines) if line.startswith('chemical substance %d, ' % substance))
    block = []
    for line in lines[start + 1 :]:
        if not line.startswith('    '):
            break
        block.append(line)
    return block


@pytest.fixture
def reversed_shuffle(monkeypatch):
    """Replace the subgraph shuffle by a deterministic reversal."""
    monkeypatch.setattr(np.random, 'permutation', lambda n: np.arange(n)[::-1])


# ---------------------------------------------------------------------------
# MATLAB R2026a state counts for the oracle cases that run through basis()
# ---------------------------------------------------------------------------


def _set_e1_mode_longitudinal_to_zero(spin_system):
    """Edit create()'s output: a MATLAB-nonempty pairwise entry whose norm is zero."""
    spin_system['inter']['modes']['longitudinal'][0][2] = 0.0


# fmt: off
MATLAB_R2026A_COUNTS = {
    'O01_chain_none':           (_chain4, _none(), None, 256),
    'O02_chain_ik0_2':          (_chain4, _ik0(2), None, 67),
    'O03_chain_ik1_scal_2_2':   (_chain4, _ik1(SCALAR, 2, 2), None, 67),
    'O04_chain_ik1_full_3_1':   (_chain4, _ik1(FULL, 3, 1), None, 175),
    'O05a_chain_ik2_scal_1':    (_chain4, _ik2(SCALAR, 1), None, 112),
    'O05b_chain_ik2_scal_2':    (_chain4, _ik2(SCALAR, 2), None, 121),
    'O06a_chain_proj_1':        (_chain4, _none(projections=[1]), None, 57),
    'O06b_chain_proj_m101':     (_chain4, _none(projections=[[-1, 0, 1]]), None, 182),
    'O06c_chain_proj_empty':    (_chain4, _none(projections=[[]]), None, 256),
    'O06d_chain_ik1_proj_01':   (_chain4, _ik1(SCALAR, 2, 1, projections=[[0, 1]]), None, 24),
    'O07a_chain_long_2':        (_chain4, _none(longitudinal=[[1]]), None, 128),
    'O07b_chain_long_1H':       (_chain4, _none(longitudinal=[['1H']]), None, 16),
    'O07c_chain_long_22':       (_chain4, _none(longitudinal=[[[1, 1]]]), None, 128),
    'O08a_chain_zq_12_34':      (_chain4, _none(zero_quantum=[[[0, 1], [2, 3]]]), None, 70),
    'O08b_chain_zq_1234':       (_chain4, _none(zero_quantum=[[[0, 1, 2, 3]]]), None, 70),
    'O08c_chain_zq_1_2_3_4':    (_chain4, _none(zero_quantum=[[0, 1, 2, 3]]), None, 70),
    'O08d_three_zq_12_23':      (_three_protons, _none(zero_quantum=[[[0, 1], [1, 2]]]), None, 20),
    'O09a_chain_ik0_1_manual':  (_chain4, _ik0(1, manual=np.array([[1, 1, 1, 0], [0, 0, 0, 0]])), None, 67),
    'O09b_chain_ik0_2_subset':  (_chain4, _ik0(2, manual=np.array([[1, 0, 0, 0]])), None, 67),
    'O09c_chain_ik0_2_dup':     (_chain4, _ik0(2, manual=np.array([[1, 1, 0, 0]])), None, 67),
    'O10_two_none':             (_two_substances, _none(), None, 79),
    'O11a_two_ik0_3':           (_two_substances, _ik0(3), None, 79),
    'O11b_two_ik0_2':           (_two_substances, _ik0(2), None, 52),
    'O12a_two_ik1_scal_3_1':    (_two_substances, _ik1(SCALAR, 3, 1), None, 79),
    'O12b_two_ik2_scal_1':      (_two_substances, _ik2(SCALAR, 1), None, 79),
    'O13a_two_proj_1_empty':    (_two_substances, _none(projections=[1, []]), None, 31),
    'O13b_two_proj_01_m1':      (_two_substances, _none(projections=[[0, 1], -1]), None, 39),
    'O14a_two_long_13C':        (_two_substances, _none(longitudinal=[['13C'], []]), None, 47),
    'O14b_two_long_3_4':        (_two_substances, _none(longitudinal=[[2], [3]]), None, 39),
    'O15a_two_zq_1H':           (_two_substances, _none(zero_quantum=[['1H'], []]), None, 39),
    'O15b_two_zq_45':           (_two_substances, _none(zero_quantum=[[], [[3, 4]]]), None, 69),
    'O15c_two_zq_12':           (_two_substances, _none(zero_quantum=[[[0, 1]], []]), None, 39),
    'O16_two_ik0_1_manual':     (_two_substances, _ik0(1, manual=np.array([[0, 0, 0, 1, 1], [1, 1, 0, 0, 0],
                                                                         [0, 0, 0, 0, 0]])), None, 34),
    'A15a_long_13C_subst1':     (_interleaved_isotopes, _none(longitudinal=[['13C'], []]), None, 23),
    'A15b_zq_1H_subst1':        (_interleaved_isotopes, _none(zero_quantum=[['1H'], []]), None, 23),
    'G1b_ghost2_none':          (_ghost_pair, _none(), None, 16),
    'G1c_ghost2_ik0_2':         (_ghost_pair, _ik0(2), None, 16),
    'O17a_dnp1_122':            (_dnp_four, _dnp([1, 2, 2]), None, 49),
    'O17b_dnp1_131':            (_dnp_four, _dnp([1, 3, 1]), None, 121),
    'O18_dnp2_121':             (_dnp_two_substances, _dnp([1, 2, 1]), None, 31),
    'A16a_dnp3_131_proj2':      (_dnp_three, _dnp([1, 3, 1], projections=[2]), None, 6),
    'A16b_dnp3_131':            (_dnp_three, _dnp([1, 3, 1]), None, 55),
    'O19a_sbs1_121':            (_sbs_pair, _sbs(FULL, [1, 2, 1]), None, 63),
    'O19b_sbs1_132':            (_sbs_pair, _sbs(FULL, [1, 3, 2]), None, 144),
    'O19c_sbs1_131':            (_sbs_pair, _sbs(FULL, [1, 3, 1]), None, 135),
    'O19d_sbs1_none':           (_sbs_pair, _none(), None, 144),
    'O19e_sbs1_132_long13zero': (_sbs_pair, _sbs(FULL, [1, 3, 2]), _set_e1_mode_longitudinal_to_zero, 48),
    'O19f_sbs1_132_scal':       (_sbs_pair, _sbs(SCALAR, [1, 3, 2]), None, 144),
    'A5a_sbchain_132':          (_sb_chain, _sbs(FULL, [1, 3, 2]), None, 48),
    'A5b_sbchain_none':         (_sb_chain, _none(), None, 144),
    'A5c_bbiso_211':            (_bb_isolated, _sbs(FULL, [2, 1, 1]), None, 20),
    'A5d_bbiso_none':           (_bb_isolated, _none(), None, 324),
    'O20_sbs1_nomodes_121':     (lambda: _sbs_pair(False), _sbs(FULL, [1, 2, 1]), None, 15),
    'O21a_sbs2_131':            (_two_modes, _sbs(FULL, [1, 3, 1]), None, 260),
    'O21b_sbs2_231':            (_two_modes, _sbs(FULL, [2, 3, 1]), None, 324),
    'O22a_sbs3_eye_scal':       (lambda: _coupling_mod(1e6 * np.eye(3)), _sbs(SCALAR, [1, 4, 2]), None, 1232),
    'O22b_sbs3_eye_full':       (lambda: _coupling_mod(1e6 * np.eye(3)), _sbs(FULL, [1, 4, 2]), None, 1232),
    'O22c_sbs3_tiny_scal':      (lambda: _coupling_mod(1e-30 * np.eye(3)), _sbs(SCALAR, [1, 4, 2]), None, 23),
    'O22d_sbs3_tiny_full':      (lambda: _coupling_mod(1e-30 * np.eye(3)), _sbs(FULL, [1, 4, 2]), None, 23),
    'O22e_sbs3_traceless_scal': (lambda: _coupling_mod(np.diag([1e6, 1e6, -2e6])), _sbs(SCALAR, [1, 4, 2]), None, 23),
    'O22f_sbs3_traceless_full': (lambda: _coupling_mod(np.diag([1e6, 1e6, -2e6])), _sbs(FULL, [1, 4, 2]), None, 1232),
    'O22g_sbs3_none_full':      (lambda: _coupling_mod(None), _sbs(FULL, [1, 4, 2]), None, 23),
    'O23a_sbs4_big_scal':       (lambda: _zeeman_mod([0.0, 0.0, 1e6]), _sbs(SCALAR, [1, 2, 1]), None, 36),
    'O23b_sbs4_tiny_scal':      (lambda: _zeeman_mod([0.0, 0.0, 1e-30]), _sbs(SCALAR, [1, 2, 1]), None, 12),
    'O23c_sbs4_none_scal':      (lambda: _zeeman_mod(None), _sbs(SCALAR, [1, 2, 1]), None, 12),
    'A7a_chan_exchange':        (lambda: _channel('exchange'), _sbs(FULL, [1, 2, 1]), None, 36),
    'A7b_chan_dispersive':      (lambda: _channel('dispersive'), _sbs(FULL, [1, 2, 1]), None, 36),
    'A7c_chan_longitudinal':    (lambda: _channel('longitudinal'), _sbs(FULL, [1, 2, 1]), None, 36),
    'A7d_chan_longitudinal_lo': (lambda: _channel('longitudinal_lower'), _sbs(FULL, [1, 2, 1]), None, 36),
    'A7e_chan_kerr':            (lambda: _channel('kerr'), _sbs(FULL, [2, 2, 1]), None, 84),
    'A7f_chan_kerr_empty':      (lambda: _channel('kerr_empty'), _sbs(FULL, [2, 2, 1]), None, 20),
    'A8_chan_empty':            (lambda: _channel('empty'), _sbs(FULL, [1, 2, 1]), None, 12),
    'M1_modeC5_none':           (_mode_c5, _none(), None, 400),
    'M2_modeC5_ik0_2':          (_mode_c5, _ik0(2), None, 184),
}
# fmt: on


@pytest.mark.parametrize('case', sorted(MATLAB_R2026A_COUNTS))
def test_state_count_matches_matlab_r2026a(case):
    """basis() gives MATLAB R2026a's state count on every oracle system.

    The exact arrays, tot_proj / tot_cord, conmatrix and report text were
    compared by the oracle script. The count is the part small enough to pin.
    """
    system, bas, post, expected = MATLAB_R2026A_COUNTS[case]
    spin_system = _quiet(system, bas, post)
    assert spin_system['bas']['basis'].shape[0] == expected


# ---------------------------------------------------------------------------
# The descriptor loop is item-independent
# ---------------------------------------------------------------------------
#
# The .m's descriptor loop is a `parfor`; basis() runs it serially, because the
# per-item work is far below a task dispatch. What is asserted is that the loop
# is correct in any order and on either parfor() path


def _basis_algorithm(n, subgraphs, spin_dims, spin_state_lists, spin_system):
    """One subgraph. Candidate parfor() body for the descriptor loop, filters omitted.

    Mirrors the .m blocks "Preallocate the local descriptor array", "Populate the
    local descriptor array" and "Embed the descriptor into the full spin index".
    It is only used on systems with no projections / zero_quantum filter and
    no IK-DNP / IK-SBS drop mask, and test_candidate_body_reproduces_the_shipped_loop
    ties it to the shipped loop so it cannot drift.
    """

    # Determine which spins belong to the current subgraph
    spins_involved = np.flatnonzero(subgraphs[n, :])
    nspins_involved = spins_involved.size

    # Determine the total number of states in the current subgraph
    nstates = int(np.prod(spin_dims[spins_involved]))

    # Preallocate the local descriptor array
    local_basis_spec = np.zeros((nstates, nspins_involved), dtype=int)

    # Populate the local descriptor array
    for k in range(nspins_involved):
        dim_before = int(np.prod(spin_dims[spins_involved[:k]]))
        current_states = spin_state_lists[spins_involved[k]]
        dim_after = int(np.prod(spin_dims[spins_involved[k + 1 :]]))
        local_basis_spec[:, k] = np.tile(np.repeat(current_states, dim_after), dim_before)

    # Embed the descriptor into the full spin index
    full_basis_spec = np.zeros((nstates, spin_system['comp']['nspins']), dtype=int)
    full_basis_spec[:, spins_involved] = local_basis_spec
    return full_basis_spec


def _pid_algorithm(n, tag):
    """Stamp the executing process id onto item n, to prove the pool forked."""
    return (n, os.getpid(), tag[0])


def _loop_operands(nspins, level):
    """The operands the descriptor loop would broadcast, for IK-0 on uncoupled protons.

    `subgraphs` is reconstructed analytically: IK-0 on one substance gives every
    `level`-subset of the spins, all of one size, so `prune_subgraphs` keeps them
    all and the dedup only reorders them.
    """
    spin_system, bas = _proton_system(nspins, approximation='IK-0', inter_level=level)
    spin_system = basis(spin_system, bas)

    subgraphs = np.zeros((comb(nspins, level), nspins), dtype=bool)
    for row, group in enumerate(combinations(range(nspins), level)):
        subgraphs[row, list(group)] = True

    mults = np.asarray(spin_system['comp']['mults'])
    spin_state_lists = [np.arange(m**2) for m in mults]
    spin_dims = np.array([len(s) for s in spin_state_lists])
    return spin_system, subgraphs, spin_dims, spin_state_lists


def test_none_two_spins_is_the_full_product_table():
    """approximation='none' on two spins spans the whole 16-state Liouville space, sorted."""
    spin_system, bas = _proton_system(2)
    spin_system = basis(spin_system, bas)
    basis_table = spin_system['bas']['basis'].toarray()

    expected = np.array([[a, b] for a in range(4) for b in range(4)])
    assert basis_table.shape == (16, 2)
    assert np.array_equal(basis_table, expected)


def test_none_on_one_substance_is_one_subgraph():
    """create() defaults chem.parts to one part covering every spin, so 'none' is one subgraph."""
    spin_system, bas = _proton_system(4)
    assert len(spin_system['chem']['parts']) == 1

    spin_system = basis(spin_system, bas)
    assert spin_system['bas']['basis'].shape == (4**4, 4)


def test_subgraph_loop_is_order_independent(monkeypatch):
    """Four real shuffles, four distinct loop orders, one bit-identical basis.

    The shuffle is recorded as it is drawn, not replayed from a seed, so the trip
    count is observed: one draw per basis() call, over comb(7, 3) == 35 subgraphs.
    """
    drawn = []
    real_permutation = np.random.permutation

    def recording_permutation(n):
        order = real_permutation(n)
        drawn.append(order)
        return order

    monkeypatch.setattr(np.random, 'permutation', recording_permutation)

    bases = []
    for seed in (0, 1, 12345, 999):
        np.random.seed(seed)
        spin_system, bas = _proton_system(7, approximation='IK-0', inter_level=3)
        before = len(drawn)
        spin_system = basis(spin_system, bas)
        assert len(drawn) == before + 1
        assert drawn[-1].size == comb(7, 3)
        bases.append(spin_system['bas']['basis'].toarray())

    assert len({tuple(order.tolist()) for order in drawn}) == 4
    for other in bases[1:]:
        assert np.array_equal(bases[0], other)


def test_candidate_body_reproduces_the_shipped_loop():
    """The tether: _basis_algorithm's output, unit row first, deduplicated and sorted, is the shipped basis."""
    spin_system, subgraphs, spin_dims, spin_state_lists = _loop_operands(6, 2)

    results = parfor(
        _basis_algorithm,
        range(subgraphs.shape[0]),
        (subgraphs, spin_dims, spin_state_lists, spin_system),
        serial=True,
    )

    # Unit state first, then the dedup, then sortrows -- np.unique(axis=0) sorts lexicographically
    assembled = np.unique(np.vstack([np.zeros((1, 6), dtype=int)] + results), axis=0)
    assert np.array_equal(assembled, spin_system['bas']['basis'].toarray())


@needs_a_pool
def test_candidate_body_agrees_on_both_parfor_paths():
    """The parity assertion: serial=True and serial=False give identical results."""
    spin_system, subgraphs, spin_dims, spin_state_lists = _loop_operands(6, 2)
    items = range(subgraphs.shape[0])
    broadcast = (subgraphs, spin_dims, spin_state_lists, spin_system)

    serial = parfor(_basis_algorithm, items, broadcast, serial=True)
    parallel = parfor(_basis_algorithm, items, broadcast, serial=False)

    assert len(serial) == len(parallel) == subgraphs.shape[0]
    for one, other in zip(serial, parallel):
        assert one.shape == other.shape
        assert np.array_equal(one, other)


@needs_a_pool
def test_parallel_path_really_forks():
    """A serial fallback must not be able to pass the parity test as a green tick."""
    stamps = parfor(_pid_algorithm, range(8), (['tag'],), serial=False)

    assert [n for n, _, _ in stamps] == list(range(8))
    assert all(tag == 'tag' for _, _, tag in stamps)
    assert {pid for _, pid, _ in stamps} != {os.getpid()}


@pytest.mark.parametrize('serial', [True, pytest.param(False, marks=needs_a_pool)])
def test_broadcast_operands_are_unchanged_on_both_paths(serial):
    """The .m marks subgraphs, spin_dims and spin_state_lists as broadcast; none is assigned into."""
    spin_system, subgraphs, spin_dims, spin_state_lists = _loop_operands(6, 2)
    before_subgraphs = subgraphs.copy()
    before_spin_dims = spin_dims.copy()
    before_state_lists = [s.copy() for s in spin_state_lists]
    before_nspins = spin_system['comp']['nspins']
    before_isotopes = list(spin_system['comp']['isotopes'])

    parfor(
        _basis_algorithm,
        range(subgraphs.shape[0]),
        (subgraphs, spin_dims, spin_state_lists, spin_system),
        serial=serial,
    )

    assert np.array_equal(subgraphs, before_subgraphs)
    assert np.array_equal(spin_dims, before_spin_dims)
    assert all(np.array_equal(a, b) for a, b in zip(spin_state_lists, before_state_lists))
    assert spin_system['comp']['nspins'] == before_nspins
    assert list(spin_system['comp']['isotopes']) == before_isotopes


# ---------------------------------------------------------------------------
# The stored basis, tot_proj and tot_cord
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('system', 'bas'),
    [
        (_chain4, _none()),
        (_chain4, _ik1(SCALAR, 2, 2)),
        (_two_substances, _none(projections=[1, []])),
        (_sbs_pair, _sbs(FULL, [1, 3, 2])),
    ],
)
def test_stored_basis_is_csc_int64(system, bas):
    """The descriptor is built in uint8, but the stored basis is a csc_matrix of int64."""
    spin_system = _quiet(system, bas)
    stored = spin_system['bas']['basis']
    assert sps.issparse(stored)
    assert stored.format == 'csc'
    assert stored.dtype == np.int64


@pytest.mark.parametrize(
    ('system', 'bas'),
    [
        (_chain4, _none()),
        (_two_substances, _none(projections=[[0, 1], -1])),
        (_dnp_four, _dnp([1, 2, 2])),
        (_two_modes, _sbs(FULL, [2, 3, 1])),
    ],
)
def test_tot_proj_and_tot_cord_equal_the_dense_formula(system, bas):
    """tot_proj == sum(M, 2) and tot_cord == sum(logical(L), 2), as 1-D int64 of length nstates."""
    spin_system = _quiet(system, bas)
    table = _states(spin_system)
    ranks, projections = lin2lm(table)

    tot_proj = spin_system['bas']['tot_proj']
    tot_cord = spin_system['bas']['tot_cord']
    assert tot_proj.shape == tot_cord.shape == (table.shape[0],)
    assert tot_proj.dtype == tot_cord.dtype == np.int64
    assert np.array_equal(tot_proj, np.sum(projections, axis=1))
    assert np.array_equal(tot_cord, np.count_nonzero(ranks, axis=1))

    # A state index is zero exactly when its rank is zero
    assert np.array_equal(tot_cord, np.count_nonzero(table, axis=1))


def test_tot_proj_is_zero_only_on_the_unit_state_under_a_projection_filter():
    """projections=[1]: every state but the unit state carries total M == 1."""
    spin_system = _quiet(_chain4, _none(projections=[1]))
    tot_proj = spin_system['bas']['tot_proj']
    assert tot_proj[0] == 0
    assert np.all(tot_proj[1:] == 1)
    assert not _states(spin_system)[0].any()


def test_basis_no_longer_writes_subgraphs_or_xmemlist():
    """basis() stores neither the subgraphs nor an xmemlist, and basis.m keeps neither."""
    spin_system = _quiet(_chain4, _ik0(2))
    assert 'subgraphs' not in spin_system['bas']
    assert 'xmemlist' not in spin_system['bas']


# ---------------------------------------------------------------------------
# The ghost-only path: the only place the unit-state prepend is observable
# ---------------------------------------------------------------------------


def test_ghost_only_system_gets_the_unit_state_alone():
    """create(['G']) has no subgraph at all; the prepended unit row is the whole basis."""
    spin_system, lines = _run(
        lambda: ({'isotopes': ['G'], 'magnet': 0}, {'zeeman': {'matrix': [None]}, 'coupling': {'matrix': [[None]]}}),
        _none(),
    )
    assert spin_system['bas']['basis'].shape == (1, 1)
    assert spin_system['bas']['basis'].nnz == 0
    assert spin_system['bas']['tot_proj'].tolist() == [0]
    assert spin_system['bas']['tot_cord'].tolist() == [0]

    # MATLAB R2026a prints the substance header, no size line, and zero states
    assert 'chemical substance 1, 1 spins:' in lines
    assert not any('keeping' in line for line in lines)
    assert 'chemical substance 1: 0 states.' in lines


def test_bootstrap_still_builds_its_ghost_basis():
    """bootstrap() is the shipped ghost-only caller of basis(); its basis is the unit state."""
    spin_system = bootstrap('hush')
    assert spin_system['bas']['basis'].shape == (1, 1)
    assert spin_system['bas']['basis'].nnz == 0
    assert spin_system['bas']['tot_proj'].tolist() == [0]


def test_ghost_columns_are_pruned_from_every_subgraph():
    """A ghost between two coupled protons never carries a state, and IK-0 at level 2 equals 'none'."""
    none_system = _quiet(_ghost_pair, _none())
    ik0_system, lines = _run(_ghost_pair, _ik0(2))
    assert not _states(none_system)[:, 1].any()
    assert np.array_equal(_states(none_system), _states(ik0_system))
    assert '    keeping 1 subgraphs with 2 spins each.' in lines


# ---------------------------------------------------------------------------
# Per-substance subgraphs
# ---------------------------------------------------------------------------


def test_two_substances_never_share_a_state():
    """'none' on {3 spin-1/2} + {2 spin-1/2}: 1 + (4**3 - 1) + (4**2 - 1) == 79 states, no row in both."""
    spin_system, lines = _run(_two_substances, _none())
    table = _states(spin_system)
    assert table.shape[0] == 1 + (4**3 - 1) + (4**2 - 1)
    assert not np.any(table[:, :3].any(axis=1) & table[:, 3:].any(axis=1))
    assert np.count_nonzero(~table.any(axis=1)) == 1
    assert not table[0].any()
    assert 'chemical substance 1: 63 states.' in lines
    assert 'chemical substance 2: 15 states.' in lines


def test_ik0_level_is_clipped_to_the_substance_size():
    """IK-0 at level 3 on a two-spin substance takes the whole substance, so it equals 'none'.

    Unclipped, the two-spin substance would have no three-spin combination and no states.
    """
    clipped, lines = _run(_two_substances, _ik0(3))
    complete = _quiet(_two_substances, _none())
    assert np.array_equal(_states(clipped), _states(complete))
    assert _block(lines, 2) == [
        '    1 subgraphs generated by combinatorial analysis.',
        '    keeping 1 subgraphs with 2 spins each.',
    ]


@pytest.mark.parametrize('substance', [0, 1])
def test_each_substance_block_equals_that_substance_alone(substance):
    """IK-0 level 2 on two substances, restricted to one of them, is IK-0 level 2 on that substance alone."""
    parts = [[0, 1, 2], [3, 4]]
    isotopes = ['1H', '1H', '13C', '1H', '1H']
    both = _quiet(_two_substances, _ik0(2))
    table = _states(both)
    restricted = table[~table[:, [s for s in range(5) if s not in parts[substance]]].any(axis=1)]
    restricted = restricted[:, parts[substance]]

    alone_isotopes = [isotopes[s] for s in parts[substance]]
    n = len(alone_isotopes)
    alone = create(
        {'isotopes': alone_isotopes, 'magnet': 14.1, 'output': 'hush'},
        {'zeeman': {'scalar': [0.0] * n}, 'coupling': {'scalar': _cells(n)}},
    )
    alone = basis(alone, _ik0(2))
    assert np.array_equal(restricted, alone['bas']['basis'].toarray())


def test_ik1_on_a_fully_coupled_triad_at_full_level_is_complete():
    """IK-1 with inter_level 3 on three mutually J-coupled spins equals 'none'."""

    def triad():
        scalar = _cells(3)
        scalar[0][1] = scalar[0][2] = scalar[1][2] = 7.0
        return {'isotopes': ['1H'] * 3, 'magnet': 14.1}, {
            'zeeman': {'scalar': [0.0] * 3},
            'coupling': {'scalar': scalar},
        }

    truncated = _quiet(triad, _ik1(SCALAR, 3, 1))
    complete = _quiet(triad, _none())
    assert np.array_equal(_states(truncated), _states(complete))


def test_ik_dnp_on_two_substances_reports_per_substance_counts():
    """The subtraction lines use each substance's own electron / nucleus counts.

    A global count would subtract 2 and print -1 or 0. MATLAB R2026a prints each line twice.
    """
    spin_system, lines = _run(_dnp_two_substances, _dnp([1, 2, 1]))
    table = _states(spin_system)
    assert not np.any(table[:, :2].any(axis=1) & table[:, 2:].any(axis=1))
    expected_block = [
        '    generated 1 inter-electron subgraphs.',
        '    generated 1 electron-nuclear subgraphs.',
        '    generated 1 inter-nuclear subgraphs.',
        '    keeping 1 subgraphs with 2 spins each.',
    ]
    assert _block(lines, 1) == expected_block
    assert _block(lines, 2) == expected_block


def test_manual_rows_are_taken_per_substance_and_a_zero_row_counts_in_each():
    """An all-zero manual row lies inside every substance, so each 'added' count includes it."""
    manual = np.array([[0, 0, 0, 1, 1], [1, 1, 0, 0, 0], [0, 0, 0, 0, 0]])
    _, lines = _run(_two_substances, _ik0(1, manual=manual))
    assert _block(lines, 1) == [
        '    3 subgraphs generated by combinatorial analysis.',
        '    added 2 subgraphs specified by the user.',
        '    keeping 1 subgraphs with 1 spins each.',
        '    keeping 1 subgraphs with 2 spins each.',
    ]
    assert _block(lines, 2) == [
        '    2 subgraphs generated by combinatorial analysis.',
        '    added 2 subgraphs specified by the user.',
        '    keeping 1 subgraphs with 2 spins each.',
    ]


def test_a_zero_row_manual_matrix_still_prints_added_zero_in_every_substance():
    """The 'added' report is gated on the field existing, not on the matrix being non-empty."""
    _, lines = _run(_two_substances, _ik0(1, manual=np.zeros((0, 5), dtype=int)))
    assert _block(lines, 1)[1] == '    added 0 subgraphs specified by the user.'
    assert _block(lines, 2)[1] == '    added 0 subgraphs specified by the user.'


def test_manual_none_still_means_absent():
    """bas['manual'] = None means absent: no manual rows and no 'added' line."""
    with_none, lines = _run(_two_substances, _ik0(1, manual=None))
    without = _quiet(_two_substances, _ik0(1))
    assert np.array_equal(_states(with_none), _states(without))
    assert not any('added' in line for line in lines)


def test_an_enclosed_manual_subgraph_is_pruned_without_changing_the_basis():
    """A manual {0} inside IK-0 level 2 pairs: same basis, still 6 two-spin subgraphs, no one-spin line."""
    plain, plain_lines = _run(_chain4, _ik0(2))
    augmented, lines = _run(_chain4, _ik0(2, manual=np.array([[1, 0, 0, 0]])))
    assert np.array_equal(_states(plain), _states(augmented))
    assert '    added 1 subgraphs specified by the user.' in lines
    assert '    keeping 6 subgraphs with 2 spins each.' in lines
    assert '    keeping 6 subgraphs with 2 spins each.' in plain_lines
    assert not any('1 spins each' in line for line in lines)


def test_identical_subgraphs_are_removed_before_pruning():
    """A manual row equal to an IK-0 pair still leaves 6 kept subgraphs, not 7.

    prune_subgraphs keeps equal-size duplicates, so only the dedup before it can remove this one.
    """
    _, lines = _run(_chain4, _ik0(2, manual=np.array([[1, 1, 0, 0]])))
    assert '    added 1 subgraphs specified by the user.' in lines
    assert '    keeping 6 subgraphs with 2 spins each.' in lines
    assert '    keeping 7 subgraphs with 2 spins each.' not in lines


# ---------------------------------------------------------------------------
# The coherence-order filter
# ---------------------------------------------------------------------------


def test_projections_filter_keeps_only_the_requested_orders():
    """projections=[1] on three protons: every non-unit state carries total M == 1.

    This does NOT pin the `state_mask[0] = True` line: the unit state is
    prepended before the dedup, so deleting that line leaves this basis unchanged.
    test_the_unit_row_exemption_is_observable_under_ik_dnp pins it.
    """
    spin_system, bas = _proton_system(3, projections=[1])
    spin_system = basis(spin_system, bas)
    basis_table = spin_system['bas']['basis'].toarray()

    _, projections = lin2lm(basis_table)
    order = np.sum(projections, axis=1)
    assert np.all(basis_table[0] == 0)
    assert set(np.unique(order).tolist()) == {0, 1}
    assert np.count_nonzero(order != 1) == 1


def test_the_unit_row_exemption_is_observable_under_ik_dnp():
    """IK-DNP [1, 3, 1] with projections [2] on {E, 1H, 1H}: the pure two-proton state is dropped.

    In the {E, H1, H2} subgraph the first total-M == 2 row is (0, +1, +1). If the
    projections filter did not keep the unit row, that state would become row 0,
    and `pure_nn_state[0] = False` would exempt it from the inter-nuclear drop.
    MATLAB R2026a keeps exactly the 6 states listed.
    """
    spin_system = _quiet(_dnp_three, _dnp([1, 3, 1], projections=[2]))
    table = _states(spin_system)
    assert [0, M_PLUS, M_PLUS] not in table.tolist()
    # fmt: off
    assert table.tolist() == [[0, 0, 0],
                              [M_PLUS, 0, M_PLUS],
                              [M_PLUS, M_PLUS, 0],
                              [M_PLUS, M_PLUS, M_ZERO],
                              [M_PLUS, M_ZERO, M_PLUS],
                              [M_ZERO, M_PLUS, M_PLUS]]
    # fmt: on


def test_projections_apply_per_substance(reversed_shuffle):
    """projections=[[1], []]: substance 1 filtered to M == 1, substance 2 untouched, one M report line."""
    filtered, lines = _run(_two_substances, _none(projections=[[1], []]))
    complete = _quiet(_two_substances, _none())
    table, full = _states(filtered), _states(complete)

    _, projections = lin2lm(_rows_on(table, [0, 1, 2]))
    assert np.all(np.sum(projections, axis=1) == 1)
    assert np.array_equal(_rows_on(table, [3, 4]), _rows_on(full, [3, 4]))
    assert _block(lines, 1)[-1] == '    keeping only coherence orders with M=[1]...'
    assert sum('keeping only coherence orders' in line for line in lines) == 1


def test_each_substance_reports_its_own_coherence_orders():
    """projections=[[0, 1], -1]: substance 1 reports M=[0  1] and substance 2 reports M=[-1].

    MATLAB R2026a prints exactly these two blocks (oracle case O13b). A report
    that read substance 1's entry for every substance would print M=[0  1] twice.
    """
    _, lines = _run(_two_substances, _none(projections=[[0, 1], -1]))
    assert _block(lines, 1) == [
        '    keeping 1 subgraphs with 3 spins each.',
        '    keeping only coherence orders with M=[0  1]...',
    ]
    assert _block(lines, 2) == [
        '    keeping 1 subgraphs with 2 spins each.',
        '    keeping only coherence orders with M=[-1]...',
    ]


def test_an_empty_projection_entry_is_no_filter():
    """projections=[[]] and a size-0 ndarray both leave the complete basis."""
    complete = _quiet(_chain4, _none())
    empty: list[int] | np.ndarray
    for empty in ([], np.array([], dtype=int)):
        filtered, lines = _run(_chain4, _none(projections=[empty]))
        assert np.array_equal(_states(filtered), _states(complete))
        assert not any('coherence orders' in line for line in lines)


@pytest.mark.parametrize('spelling', [[1], [np.int64(1)], [1.0], [np.array([[1]])], [(1,)]])
def test_every_accepted_projection_spelling_gives_the_same_basis(spelling):
    """A Python scalar, a numpy integer, an integer-valued float, a 1x1 row and a tuple are all the order 1."""
    reference = _quiet(_chain4, _none(projections=[1]))
    probe = _quiet(_chain4, _none(projections=spelling))
    assert np.array_equal(_states(probe), _states(reference))


def test_a_flat_projection_list_as_long_as_the_substance_count_is_one_value_per_substance():
    """The accepted legacy coincidence: [1, 0] on two substances means [[1], [0]]."""
    flat = _quiet(_two_substances, _none(projections=[1, 0]))
    nested = _quiet(_two_substances, _none(projections=[[1], [0]]))
    assert np.array_equal(_states(flat), _states(nested))


# ---------------------------------------------------------------------------
# The zero-quantum filter
# ---------------------------------------------------------------------------


def test_zero_quantum_filter_keeps_only_zero_quantum_states():
    """zero_quantum=[[[0, 1]]] on two protons: 6 of the 16 product states have total M == 0."""
    spin_system, bas = _proton_system(2, zero_quantum=[[[0, 1]]])
    spin_system = basis(spin_system, bas)
    basis_table = spin_system['bas']['basis'].toarray()

    _, projections = lin2lm(basis_table)
    assert np.all(np.sum(projections, axis=1) == 0)
    assert basis_table.shape == (6, 2)


def test_zero_quantum_entries_are_a_union_not_separate_groups():
    """[[[0, 1], [2, 3]]] == [[[0, 1, 2, 3]]] == the legacy-looking [[0, 1, 2, 3]].

    The union keeps a state with M0 + M1 = +1 and M2 + M3 = -1, which a
    per-group rule would delete.
    """
    grouped, lines = _run(_chain4, _none(zero_quantum=[[[0, 1], [2, 3]]]))
    single = _quiet(_chain4, _none(zero_quantum=[[[0, 1, 2, 3]]]))
    scalars = _quiet(_chain4, _none(zero_quantum=[[0, 1, 2, 3]]))
    table = _states(grouped)
    assert np.array_equal(table, _states(single))
    assert np.array_equal(table, _states(scalars))

    _, projections = lin2lm(table)
    assert np.all(np.sum(projections, axis=1) == 0)
    assert [M_PLUS, 0, M_MINUS, 0] in table.tolist()
    assert lines.count('keeping only the zero-quantum states on spins 1  2  3  4...') == 1


def test_overlapping_zero_quantum_entries_keep_twenty_states():
    """zero_quantum=[[[0, 1], [1, 2]]] on three spin-1/2: the constant term of (1/x + 2 + x)**3 is 20.

    Making each group separately zero-quantum would keep 10 states, and
    neither basis contains the other. MATLAB R2026a gives 20.
    """
    spin_system = _quiet(_three_protons, _none(zero_quantum=[[[0, 1], [1, 2]]]))
    table = _states(spin_system)
    assert table.shape[0] == 20
    rows = table.tolist()
    assert [M_MINUS, M_PLUS, M_MINUS] not in rows
    assert [M_PLUS, M_MINUS, M_PLUS] not in rows
    assert [M_PLUS, M_ZERO, M_MINUS] in rows


def test_the_zero_quantum_gate_leaves_other_substances_untouched(reversed_shuffle):
    """zero_quantum=[[[0, 1]], []]: substance 2's states are exactly the unfiltered ones."""
    filtered, lines = _run(_two_substances, _none(zero_quantum=[[[0, 1]], []]))
    complete = _quiet(_two_substances, _none())
    table = _states(filtered)

    assert np.array_equal(_rows_on(table, [3, 4]), _rows_on(_states(complete), [3, 4]))
    _, projections = lin2lm(_rows_on(table, [0, 1, 2])[:, [0, 1]])
    assert np.all(np.sum(projections, axis=1) == 0)
    assert lines.count('keeping only the zero-quantum states on spins 1  2...') == 1


def test_a_zero_quantum_isotope_resolves_inside_its_substance_only():
    """['1H'] on substance 1 of {1H, 13C} x 2 names spin 1 only, not spin 3."""
    _, lines = _run(_interleaved_isotopes, _none(zero_quantum=[['1H'], []]))
    assert 'keeping only the zero-quantum states on spins 1...' in lines
    assert not any('spins 1  3' in line for line in lines)


# ---------------------------------------------------------------------------
# The longitudinal filter
# ---------------------------------------------------------------------------


def test_longitudinal_filter_restricts_only_the_named_spin():
    """longitudinal=[[1]]: spin 1's column holds only L=0 and L=1,M=0; the others are unrestricted."""
    spin_system, lines = _run(_chain4, _none(longitudinal=[[1]]))
    table = _states(spin_system)
    assert set(table[:, 1].tolist()) == {0, M_ZERO}
    for other in (0, 2, 3):
        assert set(table[:, other].tolist()) == {0, M_PLUS, M_ZERO, M_MINUS}
    assert lines.count('keeping only longitudinal states on spin 2...') == 1


def test_a_longitudinal_isotope_resolves_inside_its_substance_only():
    """['13C'] on substance 1 of {1H, 13C} x 2 restricts spin 1 and leaves spin 3 unrestricted."""
    spin_system, lines = _run(_interleaved_isotopes, _none(longitudinal=[['13C'], []]))
    table = _states(spin_system)
    assert set(table[:, 1].tolist()) == {0, M_ZERO}
    assert set(table[:, 3].tolist()) == {0, M_PLUS, M_ZERO, M_MINUS}
    assert [line for line in lines if 'longitudinal' in line] == ['keeping only longitudinal states on spin 2...']


def test_a_repeated_longitudinal_spin_is_reported_each_time():
    """No dedup: [[[1, 1]]] reports spin 2 twice and filters it once. MATLAB R2026a prints both lines."""
    spin_system, lines = _run(_chain4, _none(longitudinal=[[[1, 1]]]))
    reference = _quiet(_chain4, _none(longitudinal=[[1]]))
    assert np.array_equal(_states(spin_system), _states(reference))
    assert lines.count('keeping only longitudinal states on spin 2...') == 2


# ---------------------------------------------------------------------------
# The amplitude cut-off report
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('system', 'bas', 'count'),
    [
        (_chain4, {'formalism': 'zeeman-hilb', 'approximation': 'none'}, 1),
        (_chain4, _none(), 1),
        (_chain4, _ik1(SCALAR, 2, 2), 1),
        (_sbs_pair, _sbs(FULL, [1, 3, 2]), 1),
        (_dnp_four, _dnp([1, 2, 2]), 2),
    ],
)
def test_the_cutoff_line_is_printed_once_and_twice_under_ik_dnp(system, bas, count):
    """basis() prints the cutoff line at its top for every formalism, and IK-DNP prints its own copy too."""
    _, lines = _run(system, bas)
    assert lines.count('coupling tensors with norm below 1e-10 Hz will be ignored.') == count


_CUTOFF = 'coupling tensors with norm below 1e-10 Hz will be ignored.'
_SPHTEN_LIOUV = 'spherical tensor basis set using Liouville space matrix formalism.'


@pytest.mark.parametrize(
    ('system', 'bas', 'expected'),
    [
        pytest.param(
            _chain4,
            {'formalism': 'zeeman-hilb', 'approximation': 'none'},
            [
                'Zeeman basis set using Hilbert space matrix formalism.',
                _CUTOFF,
                'matrix dimension for all operators and states: 16',
            ],
            id='Z1_chain_hilb',
        ),
        pytest.param(
            _chain4,
            _none(),
            [
                _SPHTEN_LIOUV,
                'starting with complete basis set on all spins...',
                _CUTOFF,
                'chemical substance 1, 4 spins:',
            ],
            id='O01_chain_none',
        ),
        pytest.param(
            _chain4,
            _ik1(SCALAR, 2, 2),
            [
                _SPHTEN_LIOUV,
                'IK-1 approximation - spin correlations up to order 2 between directly coupled spins.',
                'IK-1 approximation - spin correlations up to order 2 '
                'between all spins within 100 Angstrom of each other.',
                'IK-1 approximation - coupling graph from scalar couplings, '
                'tensors with 2-norm below 1e-10 Hz dropped.',
                _CUTOFF,
                'scalar couplings will be used to build the coupling graph.',
            ],
            id='O03_chain_ik1_scal_2_2',
        ),
        pytest.param(
            _dnp_four,
            _dnp([1, 2, 2]),
            [
                _SPHTEN_LIOUV,
                'IK-DNP approximation | Max inter-electron correlation level:   1',
                'IK-DNP approximation | max electron-nuclear correlation level: 2',
                'IK-DNP approximation | max inter-nuclear correlation level:    2',
                'IK-DNP approximation | with nearest neighbours on the coupling graph.',
                'IK-DNP approximation | tensors with 2-norm below 1e-10 Hz dropped.',
                _CUTOFF,
                _CUTOFF,
                'chemical substance 1, 4 spins:',
            ],
            id='O17a_dnp1_122',
        ),
        pytest.param(
            _sbs_pair,
            _sbs(FULL, [1, 2, 1]),
            [
                _SPHTEN_LIOUV,
                'IK-SBS approximation | max boson-boson correlation level: 1',
                'IK-SBS approximation | max spin-boson correlation level:  2',
                'IK-SBS approximation | max spin-spin correlation level:   1',
                'IK-SBS approximation | coupling graph from full tensors, tensors with 2-norm below 1e-10 Hz dropped.',
                _CUTOFF,
                'full coupling tensors will be used to build the coupling graph.',
            ],
            id='O19a_sbs1_121',
        ),
    ],
)
def test_the_cutoff_line_follows_the_basis_settings_summary(system, bas, expected):
    """summary_basis_opts prints first, then the cut-off reminder, then the branch's own lines.

    Each expected run of lines is copied from MATLAB R2026a's log for the named
    oracle case. Printing the cut-off line before the settings summary fails every case.
    """
    _, lines = _run(system, bas)
    start = lines.index(expected[0])
    assert lines[start : start + len(expected)] == expected


# ---------------------------------------------------------------------------
# IK-1 / IK-2
# ---------------------------------------------------------------------------


def test_ik1_connectivity_and_proximity_are_stored_as_boolean_csc_with_a_forced_diagonal():
    """IK-1 stores both graphs as csc bool, reciprocal, with every spin connected to itself."""
    spin_system, lines = _run(_chain4, _ik1(SCALAR, 2, 2))
    for key in ('conmatrix', 'proxmatrix'):
        stored = spin_system['inter'][key]
        assert stored.format == 'csc'
        assert stored.dtype == np.bool_
        dense = stored.toarray()
        assert np.all(dense.diagonal())
        assert np.array_equal(dense, dense.T)

    # The chain: three J edges each way plus the diagonal is 10 of 16 entries
    assert np.count_nonzero(spin_system['inter']['conmatrix'].toarray()) == 10
    assert 'connectivity matrix density 62.5%' in lines
    assert _block(lines, 1) == [
        '    3 subgraphs generated from coupling data.',
        '    6 subgraphs generated from proximity data.',
        '    keeping 6 subgraphs with 2 spins each.',
    ]


def test_ik2_uses_the_substance_conmatrix_rows_as_its_subgraphs():
    """IK-2: the unique rows of the 4x4 chain conmatrix are 4 subgraphs, pruned to 2 three-spin ones."""
    _, lines = _run(_chain4, _ik2(SCALAR, 1))
    assert _block(lines, 1) == [
        '    4 subgraphs generated from coupling data.',
        '    4 subgraphs generated from proximity data.',
        '    keeping 2 subgraphs with 3 spins each.',
    ]


@pytest.mark.parametrize('approximation', ['IK-1', 'IK-2'])
@pytest.mark.parametrize('with_modes', [True, False])
def test_ik1_and_ik2_refuse_bosonic_modes(approximation, with_modes):
    """A C/V/T particle is refused whether or not inter['modes'] is present."""
    bas = _ik1(SCALAR, 2, 1) if approximation == 'IK-1' else _ik2(SCALAR, 1)
    with pytest.raises(ValueError) as caught:
        _run(lambda: _mode_c5(with_modes), bas)
    assert str(caught.value) == (
        'IK-1 and IK-2 basis sets are for spin-only systems, use IK-SBS when bosonic modes are present.'
    )


@pytest.mark.parametrize(('approximation', 'count'), [('none', 400), ('IK-0', 184)])
def test_none_and_ik0_accept_modes_and_build_no_conmatrix(approximation, count):
    """'none' and IK-0 are not refused on a mode system and never build a coupling graph.

    Analytic counts for {1H, 1H, C5}: 'none' is 4 * 4 * 25 == 400; IK-0 pairs are
    1 + (3 + 3 + 24) + (3 * 3 + 3 * 24 + 3 * 24) == 184. MATLAB R2026a agrees.
    """
    bas = _none() if approximation == 'none' else _ik0(2)
    spin_system = _quiet(_mode_c5, bas)
    assert 'conmatrix' not in spin_system['inter']
    assert spin_system['bas']['basis'].shape[0] == count


# ---------------------------------------------------------------------------
# IK-SBS: connectivity
# ---------------------------------------------------------------------------


def test_ik_sbs_conmatrix_has_no_forced_diagonal():
    """Unlike IK-1 / IK-2, the stored IK-SBS conmatrix is only reciprocal."""
    spin_system = _quiet(_sbs_pair, _sbs(FULL, [1, 3, 2]))
    stored = spin_system['inter']['conmatrix']
    assert stored.format == 'csc'
    assert stored.dtype == np.bool_
    # fmt: off
    assert stored.toarray().tolist() == [[False, True, True],
                                         [True, False, True],
                                         [True, True, False]]
    # fmt: on


def test_ik_sbs_reports_the_split_graph_densities_and_per_substance_counts():
    """The bb / sb / ss densities follow from the graph, and each subtraction gives 1.

    Graph {E1-E2 (J), E1-V, E2-V}, each split then given the full diagonal:
    bb = 3 diagonal of 9, sb = 4 mode edges + 3 of 9, ss = 2 J entries + 3 of 9.
    Swapping b_idx and ~b_idx in the subtractions would print 2 and 0.
    """
    _, lines = _run(_sbs_pair, _sbs(FULL, [1, 3, 2]))
    assert 'full coupling tensors will be used to build the coupling graph.' in lines
    assert 'bosonic mode couplings above the cut-off added to the coupling graph.' in lines
    assert 'boson-boson connectivity matrix density 33.3333%' in lines
    assert 'spin-boson connectivity matrix density 77.7778%' in lines
    assert 'spin-spin connectivity matrix density 55.5556%' in lines
    assert _block(lines, 1) == [
        '    generated 1 boson-boson subgraphs.',
        '    generated 1 spin-boson subgraphs.',
        '    generated 1 spin-spin subgraphs.',
        '    keeping 1 subgraphs with 3 spins each.',
    ]


def test_ik_sbs_split_graphs_with_a_mode_mode_edge():
    """{E-V1, E-V2, V1-V2}: the only fixture whose boson-boson block has an off-diagonal edge.

    bb = 2 V1-V2 entries + 3 diagonal of 9, sb = 4 spin-mode entries + 3 of 9,
    ss = 3 diagonal of 9. An sb graph that kept the V1-V2 edge would read 100%.
    The bb count is 3 singleton walks less 1 non-boson. MATLAB R2026a prints these lines.
    """
    _, lines = _run(_two_modes, _sbs(FULL, [1, 3, 1]))
    assert 'boson-boson connectivity matrix density 55.5556%' in lines
    assert 'spin-boson connectivity matrix density 77.7778%' in lines
    assert 'spin-spin connectivity matrix density 33.3333%' in lines
    assert _block(lines, 1) == [
        '    generated 2 boson-boson subgraphs.',
        '    generated 1 spin-boson subgraphs.',
        '    generated 1 spin-spin subgraphs.',
        '    keeping 1 subgraphs with 3 spins each.',
    ]


def test_the_modes_block_is_reached_only_when_inter_modes_exists():
    """Without inter['modes'] there is no mode edge, no spin-mode state and no mode report line."""
    with_modes, with_lines = _run(_sbs_pair, _sbs(FULL, [1, 2, 1]))
    without, without_lines = _run(lambda: _sbs_pair(False), _sbs(FULL, [1, 2, 1]))

    def spin_mode_rows(table):
        return np.count_nonzero(table[:, :2].any(axis=1) & table[:, 2].astype(bool))

    assert spin_mode_rows(_states(with_modes)) > 0
    assert spin_mode_rows(_states(without)) == 0
    assert 'bosonic mode couplings above the cut-off added to the coupling graph.' in with_lines
    assert not any('bosonic mode couplings' in line for line in without_lines)


def test_the_mode_report_line_fires_when_every_channel_is_empty():
    """The line sits inside the isfield, not behind any edge being found."""
    spin_system, lines = _run(lambda: _channel('empty'), _sbs(FULL, [1, 2, 1]))
    assert 'bosonic mode couplings above the cut-off added to the coupling graph.' in lines
    assert not spin_system['inter']['conmatrix'].toarray().any()


def test_pairwise_mode_couplings_are_thresholded_not_tested_for_emptiness():
    """A MATLAB-nonempty longitudinal entry of 0.0 adds no edge: the norm is thresholded."""
    zeroed = _quiet(_sbs_pair, _sbs(FULL, [1, 3, 2]), post=_set_e1_mode_longitudinal_to_zero)
    dense = zeroed['inter']['conmatrix'].toarray()
    assert not dense[0, 2] and not dense[2, 0]
    assert dense[1, 2] and dense[2, 1]
    assert zeroed['bas']['basis'].shape[0] == 48


@pytest.mark.parametrize(
    ('channel', 'levels', 'pair'),
    [
        ('exchange', [1, 2, 1], (0, 1)),
        ('dispersive', [1, 2, 1], (0, 1)),
        ('longitudinal', [1, 2, 1], (0, 1)),
        ('longitudinal_lower', [1, 2, 1], (0, 1)),
        ('kerr', [2, 2, 1], (1, 2)),
    ],
)
def test_every_pairwise_channel_adds_its_edge(channel, levels, pair):
    """exchange, dispersive, longitudinal (either triangle) and kerr each connect their pair."""
    coupled = _quiet(lambda: _channel(channel), _sbs(FULL, levels))
    empty_name = 'kerr_empty' if channel == 'kerr' else 'empty'
    uncoupled = _quiet(lambda: _channel(empty_name), _sbs(FULL, levels))

    p, q = pair
    assert coupled['inter']['conmatrix'].toarray()[p, q]
    assert coupled['inter']['conmatrix'].toarray()[q, p]
    assert not uncoupled['inter']['conmatrix'].toarray().any()

    table = _states(coupled)
    assert np.count_nonzero(table[:, p].astype(bool) & table[:, q].astype(bool)) > 0
    assert np.count_nonzero(_states(uncoupled)[:, p].astype(bool) & _states(uncoupled)[:, q].astype(bool)) == 0


@pytest.mark.parametrize('connectivity', [SCALAR, FULL])
def test_a_coupling_mod_block_connects_the_whole_particle_block(connectivity):
    """A 1e6 * eye(3) second derivative joins modes 2, 3 and spins 0, 1 into one clique.

    All six off-diagonal pairs are asserted, so code that dropped the second
    spin index from `particles` fails.
    """
    spin_system = _quiet(lambda: _coupling_mod(1e6 * np.eye(3)), _sbs(connectivity, [1, 4, 2]))
    dense = spin_system['inter']['conmatrix'].toarray()
    for p, q in combinations(range(4), 2):
        assert dense[p, q] and dense[q, p]


@pytest.mark.parametrize('connectivity', [SCALAR, FULL])
def test_a_negligible_coupling_mod_block_adds_no_edge(connectivity):
    """A 1e-30 * eye(3) block is below 2*pi*inter_cutoff, so it adds no edge."""
    spin_system = _quiet(lambda: _coupling_mod(1e-30 * np.eye(3)), _sbs(connectivity, [1, 4, 2]))
    assert not spin_system['inter']['conmatrix'].toarray().any()


def test_coupling_mod_uses_the_connectivity_norm():
    """A traceless diag(1e6, 1e6, -2e6) block: full_tensors connects, scalar_couplings does not."""
    full = _quiet(lambda: _coupling_mod(np.diag([1e6, 1e6, -2e6])), _sbs(FULL, [1, 4, 2]))
    scalar = _quiet(lambda: _coupling_mod(np.diag([1e6, 1e6, -2e6])), _sbs(SCALAR, [1, 4, 2]))
    assert full['inter']['conmatrix'].toarray()[0, 2]
    assert not scalar['inter']['conmatrix'].toarray().any()
    assert full['bas']['basis'].shape[0] == 1232
    assert scalar['bas']['basis'].shape[0] == 23


def test_zeeman_mod_uses_the_two_norm_under_scalar_couplings_too():
    """A (1, 3) field derivative of 1e6 connects the electron to the mode; 1e-30 does not."""
    big = _quiet(lambda: _zeeman_mod([0.0, 0.0, 1e6]), _sbs(SCALAR, [1, 2, 1]))
    tiny = _quiet(lambda: _zeeman_mod([0.0, 0.0, 1e-30]), _sbs(SCALAR, [1, 2, 1]))
    assert big['inter']['conmatrix'].toarray()[0, 1]
    assert not tiny['inter']['conmatrix'].toarray().any()
    assert big['bas']['basis'].shape[0] == 4 * 9
    assert tiny['bas']['basis'].shape[0] == 1 + 3 + 8


# ---------------------------------------------------------------------------
# IK-SBS: the three split graphs and the two drop masks
# ---------------------------------------------------------------------------


def test_the_spin_boson_graph_does_not_walk_spin_spin_edges():
    """{E1-E2 (J), E1-V}, [1, 3, 2]: no state spans all three particles; 'none' has such states."""
    truncated = _quiet(_sb_chain, _sbs(FULL, [1, 3, 2]))
    complete = _quiet(_sb_chain, _none())
    assert np.count_nonzero(_states(truncated).all(axis=1)) == 0
    assert np.count_nonzero(_states(complete).all(axis=1)) > 0


def test_the_boson_boson_graph_does_not_walk_spin_mode_edges():
    """{V1-E, E-V2}, [2, 1, 1]: no state touches both the electron and a mode."""
    spin_system = _quiet(_bb_isolated, _sbs(FULL, [2, 1, 1]))
    table = _states(spin_system).astype(bool)
    assert not np.any(table[:, 1] & (table[:, 0] | table[:, 2]))
    assert spin_system['bas']['basis'].shape[0] == 1 + 8 + 3 + 8


def test_pure_spin_spin_correlations_above_the_level_are_dropped():
    """[1, 3, 1] drops the 9 pure E1-E2 states that [1, 3, 2] keeps; three-particle states survive both."""
    tight = _quiet(_sbs_pair, _sbs(FULL, [1, 3, 1]))
    loose = _quiet(_sbs_pair, _sbs(FULL, [1, 3, 2]))

    def pure_ee(table):
        return np.count_nonzero(table[:, 0].astype(bool) & table[:, 1].astype(bool) & ~table[:, 2].astype(bool))

    assert pure_ee(_states(tight)) == 0
    assert pure_ee(_states(loose)) == 9
    assert np.count_nonzero(_states(tight).all(axis=1)) == 3 * 3 * 8
    assert loose['bas']['basis'].shape[0] - tight['bas']['basis'].shape[0] == 9


def test_pure_boson_boson_correlations_above_the_level_are_dropped():
    """[1, 3, 1] drops the 64 pure V1-V2 states that [2, 3, 1] keeps; E-V1-V2 states survive both."""
    tight = _quiet(_two_modes, _sbs(FULL, [1, 3, 1]))
    loose = _quiet(_two_modes, _sbs(FULL, [2, 3, 1]))

    def pure_vv(table):
        return np.count_nonzero(~table[:, 0].astype(bool) & table[:, 1].astype(bool) & table[:, 2].astype(bool))

    assert pure_vv(_states(tight)) == 0
    assert pure_vv(_states(loose)) == 8 * 8
    assert np.count_nonzero(_states(tight).all(axis=1)) == 3 * 8 * 8


def test_ik_sbs_at_full_levels_is_the_complete_basis():
    """[1, 3, 2] on {E, E, V3} truncates nothing: it equals 'none' (4 * 4 * 9 == 144 states)."""
    truncated = _quiet(_sbs_pair, _sbs(FULL, [1, 3, 2]))
    complete = _quiet(_sbs_pair, _none())
    assert np.array_equal(_states(truncated), _states(complete))
    assert truncated['bas']['basis'].shape[0] == 4 * 4 * 9


def test_the_requires_both_body_error_exists_but_basis_cannot_reach_it(monkeypatch):
    """The body refuses IK-SBS without modes; the grumble refuses first, so only a bypass reaches it."""
    bas = _sbs(FULL, [1, 1, 1])
    with pytest.raises(ValueError) as through_grumble:
        _run(_chain4, bas)
    assert str(through_grumble.value) == (
        "bas['inter_level'][0] cannot exceed the number of bosonic modes in the system."
    )

    monkeypatch.setattr(basis_module, '_grumble', lambda spin_system, bas: None)
    with pytest.raises(ValueError) as in_body:
        _run(_chain4, bas)
    assert str(in_body.value) == 'IK-SBS approximation requires both spins and bosonic modes.'


# ---------------------------------------------------------------------------
# Refusals. For every case NOT in PYTHON_ONLY_REFUSALS, MATLAB R2026a raised the
# same message, in its own spelling, on the MATLAB twin of the input. The cases in
# PYTHON_ONLY_REFUSALS have no MATLAB twin, and their messages are not oracle-verified
# ---------------------------------------------------------------------------

_BOSONIC_MODES = "bas['inter_level'][0] cannot exceed the number of bosonic modes in the system."
_SBS_VECTOR = "bas['inter_level'] must be a vector with three positive integers."
_PROJ_LIST = "bas['projections'] must be a list with one element per chemical substance."
_PROJ_ELEMENT = "elements of bas['projections'] must be empty or row vectors of integers."
_HILB = {'formalism': 'zeeman-hilb', 'approximation': 'none'}
_ZLIOUV = {'formalism': 'zeeman-liouv', 'approximation': 'none'}

REFUSALS = {
    # The retired names, checked after the whole sphten block and outside it
    'level_on_none': (_chain4, _none(level=2), "bas['level'] has been renamed bas['inter_level']."),
    'level_on_zeeman_hilb': (_chain4, {**_HILB, 'level': 2}, "bas['level'] has been renamed bas['inter_level']."),
    'level_beside_inter_level': (_chain4, _ik0(2, level=2), "bas['level'] has been renamed bas['inter_level']."),
    'space_level_on_none': (_chain4, _none(space_level=1), "bas['space_level'] has been renamed bas['prox_level']."),
    'space_level_beside_prox_level': (
        _chain4,
        _ik2(SCALAR, 1, space_level=1),
        "bas['space_level'] has been renamed bas['prox_level'].",
    ),
    'longitudinals_on_none': (
        _chain4,
        _none(longitudinals=['1H']),
        "bas['longitudinals'] has been renamed bas['longitudinal'], with one list per chemical substance.",
    ),
    'longitudinals_on_zeeman_liouv': (
        _chain4,
        {**_ZLIOUV, 'longitudinals': ['1H']},
        "bas['longitudinals'] has been renamed bas['longitudinal'], with one list per chemical substance.",
    ),
    # ... which is why a legacy IK dict meets the "must be specified" message first
    'level_alone_on_ik0': (
        _chain4,
        {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'level': 2},
        "connectivity tracing depth must be specified in bas['inter_level'] variable.",
    ),
    'space_level_alone_on_ik1': (
        _chain4,
        {
            'formalism': 'sphten-liouv',
            'approximation': 'IK-1',
            'connectivity': SCALAR,
            'inter_level': 2,
            'space_level': 1,
        },
        "proximity tracing depth must be specified in bas['prox_level'] variable.",
    ),
    # Projections
    'projections_scalar': (_chain4, _none(projections=1), _PROJ_LIST),
    'projections_too_long': (_chain4, _none(projections=[1, 1]), _PROJ_LIST),
    'projections_tuple': (_chain4, _none(projections=(1,)), _PROJ_LIST),
    'projections_column': (_chain4, _none(projections=[np.array([[1], [2]])]), _PROJ_ELEMENT),
    'projections_matrix': (_chain4, _none(projections=[np.array([[1, 2], [3, 4]])]), _PROJ_ELEMENT),
    'projections_bool': (_chain4, _none(projections=[True]), _PROJ_ELEMENT),
    'projections_string': (_chain4, _none(projections=['1']), _PROJ_ELEMENT),
    'projections_none': (_chain4, _none(projections=[None]), _PROJ_ELEMENT),
    'projections_fraction': (_chain4, _none(projections=[1.5]), _PROJ_ELEMENT),
    'projections_complex': (_chain4, _none(projections=[1j]), _PROJ_ELEMENT),
    # Manual rows that cross substances, with the 1-based row number
    'manual_crosses_row_1': (
        _two_substances,
        _ik0(1, manual=np.array([[0, 0, 1, 1, 0]])),
        "row 1 of bas['manual'] crosses chemical substance boundaries.",
    ),
    'manual_crosses_row_2': (
        _two_substances,
        _ik0(1, manual=np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]])),
        "row 2 of bas['manual'] crosses chemical substance boundaries.",
    ),
    # IK-SBS levels; the ghost is not a spin
    'sbs_two_levels': (_sbs_pair, _sbs(FULL, [1, 2]), _SBS_VECTOR),
    'sbs_zero_level': (_sbs_pair, _sbs(FULL, [0, 1, 1]), _SBS_VECTOR),
    'sbs_string_levels': (_sbs_pair, _sbs(FULL, 'abc'), _SBS_VECTOR),
    'sbs_more_modes_than_present': (_sbs_pair, _sbs(FULL, [2, 1, 1]), _BOSONIC_MODES),
    'sbs_more_particles_than_present': (
        _sbs_pair,
        _sbs(FULL, [1, 4, 1]),
        "bas['inter_level'][1] cannot exceed the number of particles in the system.",
    ),
    'sbs_ghost_is_not_a_spin': (
        _ghost_boson,
        _sbs(FULL, [1, 2, 2]),
        "bas['inter_level'][2] cannot exceed the number of spins in the system.",
    ),
    'sbs_on_a_spin_only_system': (_chain4, _sbs(FULL, [1, 1, 1]), _BOSONIC_MODES),
    'sbs_without_connectivity': (
        _sbs_pair,
        {'formalism': 'sphten-liouv', 'approximation': 'IK-SBS', 'inter_level': [1, 2, 1]},
        "connectivity type must be specified in bas['connectivity'] variable.",
    ),
    'sbs_without_inter_level': (
        _sbs_pair,
        {'formalism': 'sphten-liouv', 'approximation': 'IK-SBS', 'connectivity': FULL},
        "connectivity tracing depth must be specified in bas['inter_level'] variable.",
    ),
    'dnp_more_electrons_than_present': (
        _dnp_four,
        _dnp([2, 2, 2]),
        "bas['inter_level'][0] cannot exceed the number of electrons in the system.",
    ),
    # Applicability
    'inter_level_on_none': (
        _chain4,
        _none(inter_level=2),
        "bas['inter_level'] is only applicable to IK-0,1,2,DNP,SBS basis sets.",
    ),
    'connectivity_on_ik0': (
        _chain4,
        _ik0(2, connectivity=SCALAR),
        "bas['connectivity'] is only applicable to IK-1,2,SBS basis sets.",
    ),
    'prox_level_on_ik0': (_chain4, _ik0(2, prox_level=1), "bas['prox_level'] is only applicable to IK-1,2 basis sets."),
    # The three state filters outside sphten-liouv
    'zero_quantum_on_zeeman_hilb': (
        _chain4,
        {**_HILB, 'zero_quantum': [['1H']]},
        "bas['zero_quantum'] option is only available for sphten-liouv formalism.",
    ),
    'longitudinal_on_zeeman_hilb': (
        _chain4,
        {**_HILB, 'longitudinal': [['1H']]},
        "bas['longitudinal'] option is only available for sphten-liouv formalism.",
    ),
    'projections_on_zeeman_hilb': (
        _chain4,
        {**_HILB, 'projections': [1]},
        "bas['projections'] option is only available for sphten-liouv formalism.",
    ),
}

for _key in ('longitudinal', 'zero_quantum'):
    REFUSALS.update(
        {
            _key + '_outer_ndarray': (
                _chain4,
                _none(**{_key: np.array([1, 2])}),
                "bas['" + _key + "'] must be a list with one element per chemical substance.",
            ),
            _key + '_outer_too_long': (
                _chain4,
                _none(**{_key: [[], []]}),
                "bas['" + _key + "'] must be a list with one element per chemical substance.",
            ),
            _key + '_element_string': (
                _chain4,
                _none(**{_key: ['1H']}),
                "elements of bas['" + _key + "'] must be lists.",
            ),
            _key + '_element_none': (
                _chain4,
                _none(**{_key: [None]}),
                "elements of bas['" + _key + "'] must be lists.",
            ),
            _key + '_element_tuple': (
                _chain4,
                _none(**{_key: [(0,)]}),
                "elements of bas['" + _key + "'] must be lists.",
            ),
            _key + '_index_too_high': (
                _chain4,
                _none(**{_key: [[4]]}),
                "numeric entries in bas['" + _key + "'] must be non-negative integers within the system bounds.",
            ),
            _key + '_index_negative': (
                _chain4,
                _none(**{_key: [[-1]]}),
                "numeric entries in bas['" + _key + "'] must be non-negative integers within the system bounds.",
            ),
            _key + '_absent_isotope': (
                _chain4,
                _none(**{_key: [['13C']]}),
                "bas['" + _key + "'] refers to spins that are not present in the system.",
            ),
            _key + '_entry_none': (
                _chain4,
                _none(**{_key: [[None]]}),
                "bas['" + _key + "'] must contain isotope strings or vectors of spin numbers.",
            ),
            _key + '_entry_bool': (
                _chain4,
                _none(**{_key: [[True]]}),
                "bas['" + _key + "'] must contain isotope strings or vectors of spin numbers.",
            ),
            _key + '_isotope_missing_in_substance_2': (
                _two_substances,
                _none(**{_key: [[], ['13C']]}),
                'no 13C spins in substance 2.',
            ),
        }
    )
REFUSALS['longitudinal_spin_outside_substance_1'] = (
    _two_substances,
    _none(longitudinal=[[3], []]),
    "bas['longitudinal'][0] refers to spins outside substance 1.",
)
REFUSALS['zero_quantum_spin_outside_substance_2'] = (
    _two_substances,
    _none(zero_quantum=[[], [0]]),
    "bas['zero_quantum'][1] refers to spins outside substance 2.",
)


PYTHON_ONLY_REFUSALS = {
    'level_beside_inter_level',
    'projections_tuple',
    'projections_none',
    'longitudinal_element_none',
    'longitudinal_element_tuple',
    'longitudinal_entry_bool',
    'zero_quantum_element_none',
    'zero_quantum_element_tuple',
    'zero_quantum_entry_bool',
}


def _leave_a_spin_out(spin_system):
    """Empties the partition's last spin from its substance, after create() has checked it."""
    spin_system['chem']['parts'][-1] = spin_system['chem']['parts'][-1][:-1]


# create() refuses parts that overlap or run out of range, so a complete partition is what remains to check
PARTITION_MESSAGE = 'chemical substance parts must include every spin exactly once.'


@pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv', 'zeeman-hilb', 'zeeman-wavef'])
def test_a_spin_outside_every_part_is_refused_in_every_formalism(formalism):
    """basis() refuses a partition that leaves a spin out, as Spinach's Spinach:basis:incompletePartition does."""
    with pytest.raises(ValueError) as caught:
        _run(_chain4, {'formalism': formalism, 'approximation': 'none'}, post=_leave_a_spin_out)
    assert str(caught.value) == PARTITION_MESSAGE


def test_a_spin_outside_every_part_of_two_substances_is_refused():
    with pytest.raises(ValueError) as caught:
        _run(_two_substances, _none(), post=_leave_a_spin_out)
    assert str(caught.value) == PARTITION_MESSAGE


def test_a_part_left_out_of_create_is_refused_by_basis():
    """create() accepts this partition, the way create.m does, and basis() is what refuses it."""

    def incomplete_substances():
        sys_dict, inter = _two_substances()
        inter['chem']['parts'] = [[0, 1], [3, 4]]
        return sys_dict, inter

    with pytest.raises(ValueError) as caught:
        _run(incomplete_substances, _none())
    assert str(caught.value) == PARTITION_MESSAGE


def test_a_complete_partition_is_accepted_in_column_form_too():
    """Coverage counts elements, whatever the orientation of the spin-index vector."""

    def make_columns(spin_system):
        spin_system['chem']['parts'] = [np.array(part).reshape(-1, 1) for part in spin_system['chem']['parts']]

    system, _ = _run(_two_substances, _none())
    grumble = importlib.import_module('spintropy.kernel.basis')._grumble
    make_columns(system)
    grumble(system, _none())


def test_a_complete_partition_is_accepted_in_row_form_too():
    """numel counts a row the way it counts a column, where len() would read a 1 x n row as one."""
    system, _ = _run(_two_substances, _none())
    system['chem']['parts'] = [np.array(part).reshape(1, -1) for part in system['chem']['parts']]
    basis_module._grumble(system, _none())


def test_parts_counting_a_spin_twice_are_refused():
    """The refusal is on any total but nspins, as ~= is, and not only on a total that falls short."""

    def repeat_a_spin(spin_system):
        spin_system['chem']['parts'][-1] = [*spin_system['chem']['parts'][-1], 0]

    with pytest.raises(ValueError) as caught:
        _run(_two_substances, _none(), post=repeat_a_spin)
    assert str(caught.value) == PARTITION_MESSAGE


def test_a_system_after_kill_spin_still_passes_with_the_state_count_by_hand():
    """Corpus examples call kill_spin() before basis(), so it must leave the parts complete.

    Two substances of two spins-1/2 are 4**2 states each, sharing the one unit state: 16 + 16 - 1.
    """
    sys_dict, inter = _two_substances()
    sys_dict['output'] = 'hush'
    spin_system = kill_spin(create(sys_dict, inter), [2])
    assert sum(np.size(part) for part in spin_system['chem']['parts']) == spin_system['comp']['nspins'] == 4
    spin_system = basis(spin_system, _none())
    assert _states(spin_system).shape == (31, 4)


def test_every_python_only_refusal_is_in_the_table():
    """The Python-only set names real cases, so the section comment's split stays true."""
    assert PYTHON_ONLY_REFUSALS <= set(REFUSALS)


@pytest.mark.parametrize('case', sorted(REFUSALS))
def test_refusal_message(case):
    """Each input is refused with exactly this message."""
    system, bas, message = REFUSALS[case]
    with pytest.raises(ValueError) as caught:
        _run(system, bas)
    assert str(caught.value) == message


def test_the_retired_name_check_follows_the_sphten_checks():
    """An IK-SBS dict with both a bad inter_level and a retired name meets the level message first.

    The .m checks retired names after the whole sphten-liouv block; hoisting them
    would print the rename message here instead.
    """
    bas = _sbs(FULL, [0, 1, 1], level=2)
    with pytest.raises(ValueError) as caught:
        _run(_sbs_pair, bas)
    assert str(caught.value) == _SBS_VECTOR
