"""Bosonic mode absorption and validation in create().

Target: src/spintropy/kernel/create.py

Everything asserted here is derived from MATLAB Spinach's `kernel/create.m` --
its bosonic mode absorption block and its two bosonic grumble blocks -- never
from what the Python happens to do: a test derived from the code under test
inherits that code's misreading of the `.m`.

The two error strings in `test_default_temperature_refusal_message_is_exact` and
`test_dephasing_floor_message_is_exact` were measured against MATLAB R2025b
(a pure string probe that never reaches `create()`), and the
column-major `find` order asserted in
`test_below_cutoff_warnings_come_out_in_column_major_order` was measured the same
way: `find(logical([0 1; 1 0]))` gives `rows=[2 1]`, `cols=[1 2]`.

What is covered: the eleven preallocated fields, the three branches of `isfield(inter,'modes')`,
every Hz -> rad/s conversion and the two places that deliberately have no `2*pi`,
the damping precedence chain, the carrier override of the physical frequency, the
three routes to a zero thermal occupancy, the interaction-cutoff filter and its
column-major warning order, the derivative-tensor nesting, all 42 grumble
conditions, the two absorption errors byte-for-byte, and the `inter` sweep.

NOT covered here: `hamiltonian()`, `basis()`, `assume()` and `relaxation()` on a
bosonic system, and the console layout of the three mode summary tables beyond
the presence or absence of their headers.

The section on what `create()` leaves behind is the exception to the paragraph that
starts "Everything asserted here": most of it pins deliberate divergences from
`create.m` (`DIV: 98e6ee92d6087e471c0b69`, `DIV: bc92410033c81a47e51544`), and what
those tests assert comes from the divergences and not from the `.m`. Its tests of the
job identifier and of a missing explicit scratch keep what `create.m` does, and those
come from the `.m`.

The section on `sys['parallel']` is a second exception. Its re-use of a running pool,
its report lines, the cap on the count and the worker's silence come from
`create.m`'s parallel pool block; where `create()` starts no pool, what it
asserts comes from the divergences it pins (`DIV: 1cbfeb855aa93355b540a8`,
`DIV: 9d4d579dcb69b73945e21d`, `DIV: e07304b8cee976bd7669e5`).
"""

from __future__ import annotations

import importlib
import os
import re
import sys
import tempfile
import time
import types
from collections.abc import Iterator
from pathlib import Path

# The one definition of the guard on a reachable pool
from conftest import needs_a_pool
import numpy as np
import pytest
import scipy.sparse as sps

from _device_standin import DeviceArray, DeviceBackend, install_cupy_backend
from spintropy import assume, basis, spin, create, hamiltonian, kinetics, poolsize, state, step
from spintropy.kernel.backend._numpy_backend import NumpyBackend

# The constants of tolerances.m: the reduced Planck constant is derived from h,
# and both values are exact under the 2019 SI redefinition
HBAR = 6.62607015e-34 / (2 * np.pi)
KBOL = 1.380649e-23

# The default interaction cutoff of tolerances.m, in Hz
INTER_CUTOFF = 1e-10

# The complete inter.modes schema, in create.m's source order
MODE_FIELDS = (
    'frqs',
    'carriers',
    'anharms',
    'lifetimes',
    'linewidths',
    'qfactors',
    't2_times',
    'exchange',
    'kerr',
    'longitudinal',
    'dispersive',
    'coupling_mod',
    'zeeman_mod',
)

# The five per-particle parameter arrays
MODE_ARRAYS = ('frqs', 'carriers', 'anharms', 'damp', 'dephase')

# The six pairwise cell arrays
MODE_CELLS = ('exchange', 'kerr', 'longitudinal', 'dispersive', 'coupling_mod', 'zeeman_mod')

# The 33 keys create() consumes, plus 'modes' and the two Nakajima-Zwanzig fields
INTER_FIELDS = {
    'chem',
    'coordinates',
    'coupling',
    'damp_rate',
    'equilibrium',
    'giant',
    'ignore',
    'lind_r1_rates',
    'lind_r2_rates',
    'modes',
    'nott_r1e',
    'nott_r1n',
    'nott_r2e',
    'nott_r2n',
    'nz_onshell',
    'nz_shift',
    'order_matrix',
    'pbc',
    'r1_rates',
    'r2_rates',
    'relaxation',
    'rlx_dfs',
    'rlx_keep',
    'srfk_mdepth',
    'srfk_tau_c',
    'srsk_sources',
    'suscept',
    'tau_c',
    'temperature',
    'weiz_r1d',
    'weiz_r1e',
    'weiz_r1n',
    'weiz_r2d',
    'weiz_r2e',
    'weiz_r2n',
    'zeeman',
}


def _sys(isotopes, magnet=0.0, output='hush'):
    """A minimal sys specification; the bosonic examples all run at zero field."""
    return {'magnet': magnet, 'isotopes': list(isotopes), 'output': output}


def _cell(n):
    """MATLAB cell(n): an n x n array of empties."""
    return [[None] * n for _ in range(n)]


def _pair(n, row, col, value):
    """An n x n cell array carrying one scalar entry."""
    cells = _cell(n)
    cells[row][col] = value
    return cells


def _coupling_block(niso, p, q, value):
    """An L3 coupling-derivative block: niso x niso of empties with one 3x3 leaf."""
    block = _cell(niso)
    block[p][q] = np.full((3, 3), float(value))
    return block


def _field_block(niso, p, value):
    """An L3 field-derivative block: a flat list of niso empties with one 1x3 leaf."""
    block = [None] * niso
    block[p] = np.full((1, 3), float(value))
    return block


def _nbar(phys_frq, temperature):
    """Bose occupancy at a physical mode frequency in rad/s, as create.m computes it."""
    return 1.0 / (np.exp(HBAR * phys_frq / (KBOL * temperature)) - 1.0)


def _raises_exactly(message):
    """pytest.raises for a ValueError whose message is exactly `message`."""
    return pytest.raises(ValueError, match=r'\A' + re.escape(message) + r'\Z')


# ---------------------------------------------------------------------------
# T1 -- the anti-silent-drop test.
# ---------------------------------------------------------------------------


def test_inter_modes_is_absorbed_not_dropped():
    """inter['modes'] is absorbed into the spin system, as create.m absorbs it, and not dropped in silence."""

    sys = {'magnet': 0.33, 'isotopes': ['E', 'C5'], 'output': 'hush'}
    inter = {'modes': {'frqs': [None, 6.0e9]}}
    spin_system = create(sys, inter)

    assert 'modes' in spin_system['inter']
    assert spin_system['inter']['modes']['frqs'][1] == pytest.approx(2 * np.pi * 6.0e9)
    assert spin_system['inter']['modes']['frqs'][0] == 0.0


# ---------------------------------------------------------------------------
# T2 -- the eleven fields exist unconditionally
# ---------------------------------------------------------------------------


def test_all_eleven_mode_fields_are_preallocated_from_a_frqs_only_deck():
    """create.m allocates all eleven whatever the user declared.

    Five downstream files index them after only an isfield test, so a field that
    appears only when its own user key was supplied is a latent KeyError.
    """

    spin_system = create(_sys(['E', 'C5', 'C4']), {'modes': {'frqs': [None, 6.0e9, 7.0e9]}})
    modes = spin_system['inter']['modes']
    nspins = spin_system['comp']['nspins']

    for name in MODE_ARRAYS:
        assert name in modes, name
        assert np.asarray(modes[name]).shape == (nspins,), name

    for name in MODE_CELLS:
        assert name in modes, name
        assert len(modes[name]) == nspins, name
        assert all(len(row) == nspins for row in modes[name]), name
        assert all(entry is None for row in modes[name] for entry in row), name

    # only frqs was declared, so the other four arrays are still zeros(1,nspins)
    for name in ('carriers', 'anharms', 'damp', 'dephase'):
        assert np.all(np.asarray(modes[name]) == 0.0), name

    # the ordinary-spin slot stays zero forever
    assert modes['frqs'][0] == 0.0


# ---------------------------------------------------------------------------
# T3 -- the elseif branch creates NO field
# ---------------------------------------------------------------------------


def test_bosonic_particle_without_modes_warns_and_creates_no_field(capsys):
    """create.m's elseif branch warns "zeros assumed" and creates nothing.

    The negative half is the load-bearing one: assume, basis, relaxation, device
    and hamiltonian all gate on the mere existence of the field, so an eagerly
    materialised zeros structure flips five downstream guards at once.
    """

    spin_system = create(_sys(['E', 'C5'], output='console'), {})
    out = capsys.readouterr().out

    assert 'modes' not in spin_system['inter']
    assert 'WARNING - no bosonic mode parameters given, zeros assumed.\n' in out


def test_no_bosonic_particle_and_no_modes_is_silent(capsys):
    """The third case of create.m's isfield(inter,'modes') test does nothing at all."""

    spin_system = create(_sys(['1H', '13C'], magnet=14.1, output='console'), {})
    out = capsys.readouterr().out

    assert 'modes' not in spin_system['inter']
    assert 'bosonic mode parameters' not in out


# ---------------------------------------------------------------------------
# T4 -- the 2*pi table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('field', 'value', 'target', 'expected'),
    [
        ('frqs', 5.0e9, 'frqs', 2 * np.pi * 5.0e9),
        ('carriers', 5.0e9, 'carriers', 2 * np.pi * 5.0e9),
        ('anharms', -1.0e7, 'anharms', 2 * np.pi * -1.0e7),
        ('linewidths', 1.0e6, 'damp', 2 * np.pi * 1.0e6),
    ],
)
def test_hertz_inputs_are_scaled_to_radians_per_second(field, value, target, expected):
    """The frqs, carriers, anharms and linewidths absorptions each carry a 2*pi."""

    modes = {'frqs': [5.0e9]}
    modes[field] = [value]
    spin_system = create(_sys(['C5']), {'modes': modes, 'temperature': 0})

    assert spin_system['inter']['modes'][target][0] == pytest.approx(expected)


def test_lifetimes_give_one_over_tau_with_no_two_pi():
    """The lifetimes branch: kappa = 1/tau, and there is NO 2*pi on this branch.

    The linewidths branch does carry one; harmonising the two breaks every mode
    specified by lifetime. The absorption block is the only place any of the
    three conversions is written down.
    """

    spin_system = create(_sys(['C5']), {'modes': {'frqs': [5.0e9], 'lifetimes': [2.0e-6]}, 'temperature': 0})

    damp = spin_system['inter']['modes']['damp'][0]
    assert damp == pytest.approx(1.0 / 2.0e-6)
    assert damp != pytest.approx(2 * np.pi / 2.0e-6)


def test_qfactors_divide_the_physical_frequency():
    """The qfactors branch: phys_frqs(n)/Q, which with no carrier declared is 2*pi|w|/Q.

    With no carrier, phys_frqs is abs(frqs). The frqs array has already been
    through the frequency absorption, so the 2*pi is carried by the stored value
    rather than written in this branch.
    """

    spin_system = create(_sys(['C5']), {'modes': {'frqs': [5.0e9], 'qfactors': [1000.0]}, 'temperature': 0})

    assert spin_system['inter']['modes']['damp'][0] == pytest.approx(2 * np.pi * 5.0e9 / 1000.0)


def test_qfactors_divide_the_carrier_plus_detuning_not_the_detuning():
    """With a carrier, frqs is a detuning, and the qfactors branch divides the physical frequency.

    This deck stores 2*pi*(9.5e9 + 5e6)/1e6, upstream's own measured 5.97e4 s^-1,
    and not the detuning's 2*pi*5e6/1e6 = 31.4 s^-1, orders of magnitude below
    the physical value that the nbar and T2-floor bookkeeping use.
    """

    inter = {'modes': {'frqs': [5.0e6], 'carriers': [9.5e9], 'qfactors': [1.0e6]}, 'temperature': 0}

    damp = create(_sys(['C5']), inter)['inter']['modes']['damp'][0]

    assert damp == pytest.approx(2 * np.pi * (9.5e9 + 5.0e6) / 1.0e6)
    assert damp != pytest.approx(2 * np.pi * 5.0e6 / 1.0e6)


def test_a_carrier_makes_an_on_resonance_qfactor_mode_legal():
    """The grumble gates the zero-frequency refusal of a Q-factor mode on the carrier.

    A zero detuning under a declared carrier is a well-defined on-resonance mode:
    the physical frequency is the carrier, so the Q-factor branch has something
    non-zero to divide. Without a carrier the refusal still fires, which is row14
    of the grumble table.
    """

    inter = {'modes': {'frqs': [0.0], 'carriers': [9.5e9], 'qfactors': [1.0e6]}, 'temperature': 0}

    damp = create(_sys(['C5']), inter)['inter']['modes']['damp'][0]

    assert damp == pytest.approx(2 * np.pi * 9.5e9 / 1.0e6)


def test_t2_times_subtract_the_damping_floor_with_no_two_pi():
    """dephase = 1/T2 - kappa(1+2 nbar)/2, all in raw s^-1, as create.m subtracts it."""

    spin_system = create(
        _sys(['C5']),
        {'modes': {'frqs': [5.0e9], 'lifetimes': [1.0e-6], 't2_times': [1.0e-6]}, 'temperature': 0},
    )

    # temperature 0 skips the occupancy computation entirely, so nbar is 0
    assert spin_system['inter']['modes']['dephase'][0] == pytest.approx(1.0e6 - 1.0e6 / 2)


def test_the_slash_two_binds_to_the_whole_damping_product():
    """The damping product is (kappa*(1+2*nbar))/2, not kappa*(1+2*nbar/2)."""

    temperature = 4.0
    frq = 6.0e9
    tau = 1.0e-6
    t2 = 1.0e-8
    spin_system = create(
        _sys(['C5']),
        {'modes': {'frqs': [frq], 'lifetimes': [tau], 't2_times': [t2]}, 'temperature': temperature},
    )

    nbar = _nbar(2 * np.pi * frq, temperature)
    kappa = 1.0 / tau
    right = 1 / t2 - kappa * (1 + 2 * nbar) / 2
    wrong = 1 / t2 - kappa * (1 + 2 * nbar / 2)

    assert nbar > 1.0e-3
    assert spin_system['inter']['modes']['dephase'][0] == pytest.approx(right, rel=1e-12)
    assert right != pytest.approx(wrong, rel=1e-9)


# ---------------------------------------------------------------------------
# T5 -- the damping precedence chain
# ---------------------------------------------------------------------------


def test_three_damping_forms_land_on_three_different_modes():
    """create.m's damping loop is a per-mode if/elseif/elseif, one form per mode."""

    inter = {
        'modes': {
            'frqs': [1.0e9, 2.0e9, 4.0e9],
            'lifetimes': [1.0e-6, None, None],
            'linewidths': [None, 2.0e6, None],
            'qfactors': [None, None, 500.0],
        },
        'temperature': 0,
    }
    damp = create(_sys(['C5', 'C4', 'C3']), inter)['inter']['modes']['damp']

    assert damp[0] == pytest.approx(1.0 / 1.0e-6)
    assert damp[1] == pytest.approx(2 * np.pi * 2.0e6)
    assert damp[2] == pytest.approx(2 * np.pi * 4.0e9 / 500.0)


def test_the_damping_loop_is_unguarded_and_falls_through_per_mode():
    """The damping loop has no outer isfield; the field tests are inside the loop.

    Mode 1 takes the lifetimes branch and mode 2 falls through an EMPTY
    lifetimes cell into linewidths. Hoisting the isfield tests out of the loop
    would leave mode 2 undamped.
    """

    inter = {
        'modes': {
            'frqs': [1.0e9, 2.0e9],
            'lifetimes': [1.0e-6, None],
            'linewidths': [None, 3.0e6],
        },
        'temperature': 0,
    }
    damp = create(_sys(['C5', 'C4']), inter)['inter']['modes']['damp']

    assert damp[0] == pytest.approx(1.0 / 1.0e-6)
    assert damp[1] == pytest.approx(2 * np.pi * 3.0e6)


# ---------------------------------------------------------------------------
# T6 -- the grumble table, 42 conditions
# ---------------------------------------------------------------------------

GRUMBLE_CASES = [
    # -- the preamble ---------------------------------------------------------
    (
        'row01_modes_not_a_struct',
        ['C5'],
        {'modes': 'not a struct'},
        "inter['modes'] must be a dict.",
    ),
    (
        'row02_unrecognised_field_sorted_first',
        ['C5'],
        {'modes': {'frqs': [1.0e9], 'zeta': 1, 'alpha': 1}},
        'unrecognised inter.modes field: alpha',
    ),
    (
        'row03_no_bosonic_particle',
        ['1H'],
        {'modes': {'frqs': [1.0e9]}},
        "inter['modes'] is specified, but sys['isotopes'] contains no bosonic modes.",
    ),
    (
        'row04_frqs_missing',
        ['C5'],
        {'modes': {'carriers': [1.0e9]}},
        "inter['modes']['frqs'] must be specified when inter['modes'] is present.",
    ),
    # -- loop A over the seven scalar fields ----------------------------------
    (
        'row05_scalar_field_wrong_length',
        ['C5'],
        {'modes': {'frqs': [1.0e9, 2.0e9]}},
        "inter['modes']['frqs'] must be a list with one element per particle.",
    ),
    (
        'row06_scalar_element_not_finite',
        ['C5'],
        {'modes': {'frqs': [np.inf]}},
        "non-empty elements of inter['modes']['frqs'] must be real finite scalars.",
    ),
    (
        'row07_scalar_field_on_a_spin',
        ['1H', 'C5'],
        {'modes': {'frqs': [1.0e9, 2.0e9]}},
        "inter['modes']['frqs'] is specified for particle 1, which is not a bosonic mode.",
    ),
    # -- loop B over the bosonic modes ----------------------------------------
    (
        'row08_frqs_empty_for_a_mode',
        ['E', 'C5'],
        {'modes': {'frqs': [None, None]}},
        "inter['modes']['frqs'] must be specified for bosonic mode 2",
    ),
    (
        'row09_carrier_not_positive',
        ['C5'],
        {'modes': {'frqs': [1.0e9], 'carriers': [-5.0e9]}},
        "inter['modes']['carriers'] element for mode 1 must be positive.",
    ),
    (
        'row10_negative_frequency_without_a_carrier',
        ['C5'],
        {'modes': {'frqs': [-5.0e9]}},
        "negative frequency specified for bosonic mode 1, declare inter['modes']['carriers'] to make it a detuning.",
    ),
    (
        'row11_lifetime_not_positive',
        ['C5'],
        {'modes': {'frqs': [1.0e9], 'lifetimes': [-1.0e-6]}},
        "inter['modes']['lifetimes'] element for mode 1 must be positive.",
    ),
    (
        'row12_linewidth_not_positive',
        ['C5'],
        {'modes': {'frqs': [1.0e9], 'linewidths': [0.0]}},
        "inter['modes']['linewidths'] element for mode 1 must be positive.",
    ),
    (
        'row13_qfactor_not_positive',
        ['C5'],
        {'modes': {'frqs': [1.0e9], 'qfactors': [-100.0]}},
        "inter['modes']['qfactors'] element for mode 1 must be positive.",
    ),
    (
        'row14_qfactor_on_a_zero_frequency_carrierless_mode',
        ['C5'],
        {'modes': {'frqs': [0.0], 'qfactors': [1000.0]}},
        "inter['modes']['qfactors'] for mode 1 needs a non-zero physical frequency, "
        "use inter['modes']['lifetimes'] or inter['modes']['linewidths'].",
    ),
    (
        'row15_two_damping_specifications',
        ['C5'],
        {'modes': {'frqs': [1.0e9], 'lifetimes': [1.0e-6], 'linewidths': [1.0e6]}},
        'multiple damping specifications for bosonic mode 1',
    ),
    (
        'row16_damped_mode_physical_frequency_not_positive',
        ['C5'],
        {'modes': {'frqs': [-9.0e9], 'carriers': [1.0e9], 'lifetimes': [1.0e-6]}},
        'the physical frequency of damped bosonic mode 1 must be positive, '
        "check inter['modes']['carriers'] and inter['modes']['frqs'].",
    ),
    (
        'row17_t2_time_not_positive',
        ['C5'],
        {'modes': {'frqs': [1.0e9], 't2_times': [-1.0e-6]}},
        "inter['modes']['t2_times'] element for mode 1 must be positive.",
    ),
    # -- loop C over the four pairwise fields ---------------------------------
    (
        'row18_pair_field_wrong_dimensions',
        ['E', 'C5'],
        {'modes': {'frqs': [None, 1.0e9], 'exchange': [[None]]}},
        "inter['modes']['exchange'] must be a list with dimensions nspins x nspins.",
    ),
    (
        'row19_pair_element_not_finite',
        ['E', 'C5'],
        {'modes': {'frqs': [None, 1.0e9], 'exchange': _pair(2, 0, 1, np.inf)}},
        "non-empty elements of inter['modes']['exchange'] must be real finite scalars.",
    ),
    (
        'row20_longitudinal_on_the_diagonal',
        ['E', 'C5'],
        {'modes': {'frqs': [None, 1.0e9], 'longitudinal': _pair(2, 1, 1, 1.0e6)}},
        "inter['modes']['longitudinal'] must not have entries on the main diagonal.",
    ),
    (
        'row21_longitudinal_in_both_triangles',
        ['E', 'C5'],
        {
            'modes': {
                'frqs': [None, 1.0e9],
                'longitudinal': [[None, 1.0e6], [2.0e6, None]],
            }
        },
        "inter['modes']['longitudinal'] is declared for both {1,2} and {2,1}, which is ambiguous.",
    ),
    (
        'row22_exchange_below_the_diagonal',
        ['E', 'C5'],
        {'modes': {'frqs': [None, 1.0e9], 'exchange': _pair(2, 1, 0, 1.0e6)}},
        "inter['modes']['exchange'] must only have entries above the main diagonal.",
    ),
    (
        'row23_exchange_between_two_spins',
        ['E', '1H', 'C5'],
        {'modes': {'frqs': [None, None, 1.0e9], 'exchange': _pair(3, 0, 1, 1.0e6)}},
        "inter['modes']['exchange'] between particles 1 and 2: spin-spin couplings belong in inter['coupling'].",
    ),
    (
        'row24_kerr_without_two_modes',
        ['E', 'C5'],
        {'modes': {'frqs': [None, 1.0e9], 'kerr': _pair(2, 0, 1, 1.0e6)}},
        "inter['modes']['kerr'] between particles 1 and 2 requires two bosonic modes.",
    ),
    (
        'row25_longitudinal_between_two_spins',
        ['E', '1H', 'C5'],
        {'modes': {'frqs': [None, None, 1.0e9], 'longitudinal': _pair(3, 0, 1, 1.0e6)}},
        "inter['modes']['longitudinal'] between particles 1 and 2 requires at least one bosonic mode.",
    ),
    (
        'row26_dispersive_between_two_modes',
        ['C5', 'C4'],
        {'modes': {'frqs': [1.0e9, 2.0e9], 'dispersive': _pair(2, 0, 1, 1.0e6)}},
        "inter['modes']['dispersive'] between particles 1 and 2 requires one spin and one "
        "bosonic mode; number-number couplings between modes belong in inter['modes']['kerr'].",
    ),
    # -- loop D over the two derivative fields --------------------------------
    (
        'row27_deriv_field_wrong_dimensions',
        ['C5', 'C4'],
        {'modes': {'frqs': [1.0e9, 2.0e9], 'coupling_mod': [[None]]}},
        "inter['modes']['coupling_mod'] must be a list with dimensions nspins x nspins.",
    ),
    (
        'row28_deriv_entry_needs_two_modes',
        ['E', 'C5'],
        {
            'modes': {
                'frqs': [None, 1.0e9],
                'coupling_mod': _pair(2, 0, 1, [_coupling_block(2, 0, 0, 1.0)]),
            }
        },
        "inter['modes']['coupling_mod'] entry {1,2} requires two bosonic mode indices.",
    ),
    (
        'row29_deriv_entry_below_the_diagonal',
        ['C5', 'C4'],
        {
            'modes': {
                'frqs': [1.0e9, 2.0e9],
                'coupling_mod': _pair(2, 1, 0, [_coupling_block(2, 0, 0, 1.0)]),
            }
        },
        "inter['modes']['coupling_mod'] must only have entries on or above the main diagonal.",
    ),
    (
        'row30_deriv_entry_with_three_orders',
        ['C5', 'C4'],
        {
            'modes': {
                'frqs': [1.0e9, 2.0e9],
                'coupling_mod': _pair(2, 0, 1, [_coupling_block(2, 0, 0, 1.0)] * 3),
            }
        },
        "inter['modes']['coupling_mod'] entries must be lists with at most two derivative orders.",
    ),
    (
        'row31_first_derivative_off_the_diagonal',
        ['C5', 'C4'],
        {
            'modes': {
                'frqs': [1.0e9, 2.0e9],
                'coupling_mod': _pair(2, 0, 1, [_coupling_block(2, 0, 0, 1.0)]),
            }
        },
        "first derivative in inter['modes']['coupling_mod'] entry {1,2} requires a diagonal mode pair.",
    ),
    (
        'row32_coupling_block_wrong_dimensions',
        ['C5', 'C4'],
        {'modes': {'frqs': [1.0e9, 2.0e9], 'coupling_mod': _pair(2, 0, 0, [[[None]]])}},
        'coupling derivative blocks must be lists with dimensions nspins x nspins.',
    ),
    (
        'row33_coupling_tensor_on_a_mode_index',
        ['C5', 'C4'],
        {
            'modes': {
                'frqs': [1.0e9, 2.0e9],
                'coupling_mod': _pair(2, 0, 0, [_coupling_block(2, 0, 0, 1.0)]),
            }
        },
        'coupling derivative tensors may only connect spin index pairs.',
    ),
    (
        'row34_coupling_tensor_not_three_by_three',
        ['C5', 'C4', 'E'],
        {
            'modes': {
                'frqs': [1.0e9, 2.0e9, None],
                'coupling_mod': _pair(3, 0, 0, [_pair(3, 2, 2, np.zeros((2, 2)))]),
            }
        },
        'coupling derivative tensors must be real finite 3x3 matrices.',
    ),
    (
        'row35_field_block_wrong_length',
        ['C5', 'C4', 'E'],
        {'modes': {'frqs': [1.0e9, 2.0e9, None], 'zeeman_mod': _pair(3, 0, 0, [[None, None]])}},
        'field derivative blocks must be flat lists with one element per particle.',
    ),
    (
        'row36_field_vector_on_a_mode_index',
        ['C5', 'C4', 'E'],
        {
            'modes': {
                'frqs': [1.0e9, 2.0e9, None],
                'zeeman_mod': _pair(3, 0, 0, [_field_block(3, 0, 1.0)]),
            }
        },
        'field derivative vectors may only be specified for spins.',
    ),
    (
        'row37_field_vector_not_one_by_three',
        ['C5', 'C4', 'E'],
        {
            'modes': {
                'frqs': [1.0e9, 2.0e9, None],
                'zeeman_mod': _pair(3, 0, 0, [[None, None, np.zeros((3, 3))]]),
            }
        },
        'field derivative vectors must be real finite 1x3 vectors.',
    ),
    # -- the adjacent block ---------------------------------------------------
    (
        'row38_zeeman_on_a_mode',
        ['1H', 'C5'],
        {'zeeman': {'scalar': [1.0, 2.0]}},
        'Zeeman interactions cannot be specified for bosonic modes, particle 2',
    ),
    (
        'row39_coupling_on_a_mode',
        ['1H', 'C5'],
        {'coupling': {'scalar': [[None, 10.0], [None, None]]}},
        'spin-spin couplings cannot be specified for bosonic modes, particle pair {1,2}',
    ),
    (
        'row40_coordinates_on_a_mode',
        ['1H', 'C5'],
        {'coordinates': [None, [0.0, 0.0, 0.0]]},
        'coordinates cannot be specified for bosonic modes, particle 2',
    ),
    (
        'row41_r1_rate_on_a_mode',
        ['1H', 'C5'],
        {
            'relaxation': ['t1_t2'],
            'rlx_keep': 'secular',
            'equilibrium': 'zero',
            'r1_rates': [0.0, 5.0],
            'r2_rates': [0.0, 0.0],
        },
        "inter['r1_rates'] must be zero for bosonic modes, particle 2; use inter['modes'] damping instead.",
    ),
    (
        'row42_lindblad_rate_on_a_mode',
        ['1H', 'C5'],
        {
            'relaxation': ['lindblad'],
            'rlx_keep': 'secular',
            'equilibrium': 'zero',
            'lind_r1_rates': [0.0, 5.0],
            'lind_r2_rates': [0.0, 5.0],
        },
        "inter['lind_r1_rates'] must be zero for bosonic modes; use inter['modes'] damping instead.",
    ),
]


def test_the_grumble_table_has_all_forty_two_rows():
    """create.m's grumble carries 37 bosonic-mode error sites, and 5 in the adjacent block."""

    assert len(GRUMBLE_CASES) == 42
    assert len({case[0] for case in GRUMBLE_CASES}) == 42


@pytest.mark.parametrize(
    ('isotopes', 'inter', 'message'),
    [pytest.param(iso, inter, msg, id=case_id) for case_id, iso, inter, msg in GRUMBLE_CASES],
)
def test_bosonic_grumble_conditions(isotopes, inter, message):
    """One case per error() site, asserting the message exactly.

    Six of the 42 carry no trailing period, so a substring match would not see
    code that tidied them up.
    """

    with _raises_exactly(message) as excinfo:
        create(_sys(isotopes), inter)

    assert str(excinfo.value) == message


@pytest.mark.parametrize(
    'case_id',
    [
        'row02_unrecognised_field_sorted_first',
        'row08_frqs_empty_for_a_mode',
        'row15_two_damping_specifications',
        'row38_zeeman_on_a_mode',
        'row39_coupling_on_a_mode',
        'row40_coordinates_on_a_mode',
    ],
)
def test_the_six_periodless_messages_really_have_no_period(case_id):
    """The six messages that create.m ends without a full stop have none here either."""

    message = next(msg for cid, _, _, msg in GRUMBLE_CASES if cid == case_id)
    assert not message.endswith('.')


def test_unrecognised_mode_fields_are_reported_in_setdiff_order():
    """create.m uses setdiff, whose cellstr result comes back SORTED.

    Python's dict preserves insertion order, so code that reports the first
    key the user declared gives a different answer whenever two are misspelled.
    """

    inter = {'modes': {'frqs': [1.0e9], 'zeta': 1, 'alpha': 1}}
    with _raises_exactly('unrecognised inter.modes field: alpha'):
        create(_sys(['C5']), inter)

    reversed_order = {'modes': {'zeta': 1, 'alpha': 1, 'frqs': [1.0e9]}}
    with _raises_exactly('unrecognised inter.modes field: alpha'):
        create(_sys(['C5']), reversed_order)


def test_a_transmon_may_carry_a_negative_frequency_and_a_cavity_may_not():
    """The negative-frequency refusal exempts only names whose first character is 'T'."""

    spin_system = create(_sys(['T5']), {'modes': {'frqs': [-5.0e9]}})
    assert spin_system['inter']['modes']['frqs'][0] == pytest.approx(2 * np.pi * -5.0e9)

    with _raises_exactly(
        "negative frequency specified for bosonic mode 1, declare inter['modes']['carriers'] to make it a detuning."
    ):
        create(_sys(['C5']), {'modes': {'frqs': [-5.0e9]}})


def test_a_declared_carrier_makes_a_negative_frequency_legal():
    """The negative-frequency refusal also passes when carrier_n is non-empty, on any mode type."""

    inter = {'modes': {'frqs': [-5.0e9], 'carriers': [9.0e9]}}
    spin_system = create(_sys(['C5']), inter)

    assert spin_system['inter']['modes']['frqs'][0] == pytest.approx(2 * np.pi * -5.0e9)
    assert spin_system['inter']['modes']['carriers'][0] == pytest.approx(2 * np.pi * 9.0e9)


def test_longitudinal_may_sit_below_the_diagonal_and_exchange_may_not():
    """In the grumble's pairwise loop, longitudinal takes either triangle, the others do not."""

    lower = {'modes': {'frqs': [None, 1.0e9], 'longitudinal': _pair(2, 1, 0, 1.0e6)}}
    spin_system = create(_sys(['E', 'C5']), lower)
    assert spin_system['inter']['modes']['longitudinal'][1][0] == pytest.approx(2 * np.pi * 1.0e6)

    with _raises_exactly("inter['modes']['exchange'] must only have entries above the main diagonal."):
        create(_sys(['E', 'C5']), {'modes': {'frqs': [None, 1.0e9], 'exchange': _pair(2, 1, 0, 1.0e6)}})


# ---------------------------------------------------------------------------
# T7 -- the two absorption errors, byte for byte
# ---------------------------------------------------------------------------

TEMPERATURE_REFUSAL = (
    'bosonic mode damping is specified, but inter.temperature is not; the 298 Kelvin default would give'
    ' mode 1: nbar=1031; mode 2: nbar=6.209e+06; supply inter.temperature explicitly,'
    ' zero selects the zero temperature limit for mode baths.'
)

DEPHASING_FLOOR = (
    'inter.modes.t2_times for mode 1 exceeds the coherence lifetime floor of 2e-08 seconds'
    ' set by the damping at 0.05 Kelvin.'
)


def test_default_temperature_refusal_message_is_exact():
    """The default-temperature refusal, measured against MATLAB R2025b.

    The message names inter.temperature in running prose, so it is NOT respelled
    into Python subscript form, and the fragments are ' mode N: nbar=X;' with a
    leading space and no trailing one.
    """

    inter = {'modes': {'frqs': [6.02e9, 1.0e6], 'lifetimes': [10.0e-9, 1.0e-6]}}

    with _raises_exactly(TEMPERATURE_REFUSAL) as excinfo:
        create(_sys(['C5', 'C4']), inter)

    assert str(excinfo.value) == TEMPERATURE_REFUSAL


def test_an_undamped_deck_does_not_demand_a_temperature():
    """The refusal is gated on any(damp>0), not on the modes field."""

    spin_system = create(_sys(['C5']), {'modes': {'frqs': [6.02e9]}})
    assert np.all(spin_system['inter']['modes']['damp'] == 0.0)


def test_a_declared_zero_temperature_defeats_the_refusal():
    """The refusal's message says so: zero selects the zero temperature limit."""

    inter = {'modes': {'frqs': [6.02e9], 'lifetimes': [10.0e-9]}, 'temperature': 0}
    spin_system = create(_sys(['C5']), inter)

    assert spin_system['inter']['modes']['damp'][0] == pytest.approx(1.0 / 10.0e-9)


def test_dephasing_floor_message_is_exact():
    """The dephasing-floor refusal, measured against MATLAB R2025b.

    kappa = 1/10 ns and nbar = 0 -- the mode sits at zero frequency, so
    create.m's therm_mask excludes it whatever the temperature.
    num2str(floor,'%0.6g') gives '2e-08' and num2str(0.05) gives '0.05'.
    """

    inter = {
        'modes': {'frqs': [0.0], 'lifetimes': [10.0e-9], 't2_times': [3.0e-8]},
        'temperature': 0.050,
    }

    with _raises_exactly(DEPHASING_FLOOR) as excinfo:
        create(_sys(['C5']), inter)

    assert str(excinfo.value) == DEPHASING_FLOOR


# ---------------------------------------------------------------------------
# T8 -- the dephasing floor at the boundary, on the resonator_decay.m deck
# ---------------------------------------------------------------------------


def _resonator_decay_deck(t2_time):
    """The resonator_decay.m deck verbatim, with the coherence time made settable."""

    return (
        _sys(['C5']),
        {
            'modes': {'frqs': [6.02e9], 'lifetimes': [10.0e-9], 't2_times': [t2_time]},
            'temperature': 0.050,
        },
    )


# resonator_decay.m computes its own Bose factor from h, f and k
RESONATOR_NEQ = 1 / (np.exp(6.62607015e-34 * 6.02e9 / (1.380649e-23 * 0.050)) - 1)
RESONATOR_KAPPA = 1 / 10.0e-9
RESONATOR_FLOOR = 2 / (RESONATOR_KAPPA * (1 + 2 * RESONATOR_NEQ))


def test_the_resonator_decay_deck_sits_just_inside_the_floor():
    """resonator_decay.m sets t2 from a 5 us pure dephasing time.

    The whole kappa(1+2 nbar)/2 term cancels out of create.m's dephasing
    subtraction, so dephase must come back as exactly 1/5e-6. That pins the
    thermal occupancy, the association of the /2, and the strict < in one shot.
    """

    sys, inter = _resonator_decay_deck(1 / (1 / 5.0e-6 + (1 + 2 * RESONATOR_NEQ) / (2 * 10.0e-9)))
    spin_system = create(sys, inter)

    assert spin_system['inter']['modes']['dephase'][0] == pytest.approx(1 / 5.0e-6, rel=1e-12)


def test_a_coherence_time_just_past_the_floor_is_refused():
    """The floor test is a strict <, so a T2 above the floor raises."""

    sys, inter = _resonator_decay_deck(RESONATOR_FLOOR * (1 + 1e-9))

    with pytest.raises(ValueError, match='exceeds the coherence lifetime floor'):
        create(sys, inter)


def test_a_coherence_time_just_inside_the_floor_is_accepted():
    """The floor test permits equality and everything below it."""

    sys, inter = _resonator_decay_deck(RESONATOR_FLOOR * (1 - 1e-9))
    spin_system = create(sys, inter)

    dephase = spin_system['inter']['modes']['dephase'][0]
    assert dephase > 0
    assert dephase == pytest.approx(1e-9 / RESONATOR_FLOOR, rel=1e-5)


# ---------------------------------------------------------------------------
# T9 -- the carrier override
# ---------------------------------------------------------------------------


def test_a_declared_carrier_adds_a_signed_detuning_to_the_physical_frequency():
    """phys = carriers + frqs, with no abs() on the sum, as create.m assembles it.

    Mode 3 is declared as a 10 GHz carrier with a -9 GHz detuning, so its
    physical frequency is 1 GHz. Code that leaves phys at abs(detuning) gets
    9 GHz, and code that adds magnitudes gets 19 GHz; both give a visibly
    different thermal occupancy and therefore a different dephasing rate. The
    detuning itself is unobservable in the mode arrays, so this is the only
    place the override can be seen.
    """

    temperature = 298
    t2 = 1.0e-11
    tau = 1.0e-6
    inter = {
        'modes': {
            'frqs': [2.0e9, -3.0e9, -9.0e9],
            'carriers': [None, None, 1.0e10],
            'lifetimes': [tau, tau, tau],
            't2_times': [t2, t2, t2],
        },
        'temperature': temperature,
    }
    dephase = create(_sys(['C5', 'T5', 'C4']), inter)['inter']['modes']['dephase']

    phys = [2 * np.pi * 2.0e9, 2 * np.pi * 3.0e9, 2 * np.pi * 1.0e9]
    for n in range(3):
        expected = 1 / t2 - (1 / tau) * (1 + 2 * _nbar(phys[n], temperature)) / 2
        assert dephase[n] == pytest.approx(expected, rel=1e-12), n

    # the two wrong readings of the carrier override, spelled out
    unoverridden = 1 / t2 - (1 / tau) * (1 + 2 * _nbar(2 * np.pi * 9.0e9, temperature)) / 2
    magnitudes = 1 / t2 - (1 / tau) * (1 + 2 * _nbar(2 * np.pi * 1.9e10, temperature)) / 2
    assert dephase[2] != pytest.approx(unoverridden, rel=1e-6)
    assert dephase[2] != pytest.approx(magnitudes, rel=1e-6)


# ---------------------------------------------------------------------------
# T10 -- three ways to reach a zero thermal occupancy
# ---------------------------------------------------------------------------


def test_an_undamped_mode_has_no_thermal_occupancy():
    """therm_mask requires damp>0, so an undamped mode keeps nbar=0."""

    inter = {'modes': {'frqs': [6.0e9], 't2_times': [1.0e-6]}}
    spin_system = create(_sys(['C5']), inter)

    assert spin_system['inter']['modes']['dephase'][0] == pytest.approx(1.0e6)


def test_a_damped_mode_below_the_interaction_cutoff_takes_the_zero_temperature_floor():
    """phys_frqs must exceed 2*pi*tols.inter_cutoff to be thermalised.

    This is the consequence a reader will assume is a bug: mode_temp is 298 K,
    the mode is damped, and create.m still subtracts the zero-temperature
    floor kappa/2 because therm_mask excluded it. spin_cavity_purcell_effect.m
    declares exactly this shape, frqs={[] 0} with a linewidth.
    """

    kappa = 2 * np.pi * 1.0e6
    inter = {
        'modes': {'frqs': [0.0], 'linewidths': [1.0e6], 't2_times': [1.0e-7]},
        'temperature': 298,
    }
    spin_system = create(_sys(['C5']), inter)

    assert spin_system['inter']['modes']['damp'][0] == pytest.approx(kappa)
    assert spin_system['inter']['modes']['dephase'][0] == pytest.approx(1.0e7 - kappa / 2, rel=1e-12)


@pytest.mark.parametrize('temperature', [0, -5.0])
def test_a_non_positive_temperature_skips_the_occupancy_computation(temperature):
    """The occupancy computation is gated on `if mode_temp>0`, so T<=0 leaves nbars at zero, silently."""

    inter = {
        'modes': {'frqs': [6.0e9], 'lifetimes': [1.0e-6], 't2_times': [1.0e-6]},
        'temperature': temperature,
    }
    spin_system = create(_sys(['C5']), inter)

    assert spin_system['inter']['modes']['dephase'][0] == pytest.approx(1.0e6 - 1.0e6 / 2)


# ---------------------------------------------------------------------------
# T11 -- the cutoff filter, its warning order and the summary gate
# ---------------------------------------------------------------------------


def test_couplings_below_the_interaction_cutoff_are_dropped_and_the_rest_keep_their_sign():
    """The RAW Hz value is compared against the BARE cutoff.

    The 2*pi is applied only after the test passes, which is the opposite
    convention from create.m's clean-up of the coupling tensors. The comparison
    is a strict >, so a value exactly at the cutoff is dropped, and a dropped
    value leaves its cell empty rather than clamping it.
    """

    inter = {
        'modes': {
            'frqs': [1.0e9, 2.0e9, 4.0e9],
            'exchange': [
                [None, -3.0e6, 1.0e-11],
                [None, None, INTER_CUTOFF],
                [None, None, None],
            ],
        }
    }
    exchange = create(_sys(['C5', 'C4', 'C3']), inter)['inter']['modes']['exchange']

    assert exchange[0][1] == pytest.approx(2 * np.pi * -3.0e6)
    assert exchange[0][2] is None
    assert exchange[1][2] is None


def test_below_cutoff_warnings_come_out_in_column_major_order(capsys):
    """create.m's [rows,cols]=find(...) walks MATLAB's columns, not numpy's rows.

    Entries at {2,1} and {1,3} come back as rows=[2 1], cols=[1 3] under
    column-major order and in the opposite order under row-major, and each
    below-cutoff hit emits a report(), so the order is observable in the
    console text the corpus parity harness compares.
    """

    longitudinal = _cell(3)
    longitudinal[1][0] = 1.0e-11
    longitudinal[0][2] = 5.0e-11
    inter = {'modes': {'frqs': [1.0e9, 2.0e9, 4.0e9], 'longitudinal': longitudinal}}

    create(_sys(['C5', 'C4', 'C3'], output='console'), inter)
    out = capsys.readouterr().out

    first = 'WARNING - longitudinal coupling 2,1 is below the interaction cutoff, ignored.\n'
    second = 'WARNING - longitudinal coupling 1,3 is below the interaction cutoff, ignored.\n'
    assert first in out
    assert second in out
    assert out.index(first) < out.index(second)


@pytest.mark.parametrize(
    ('field', 'noun'),
    [
        ('exchange', 'exchange'),
        ('kerr', 'cross-Kerr'),
        ('longitudinal', 'longitudinal'),
        ('dispersive', 'dispersive'),
    ],
)
def test_each_coupling_channel_names_itself_in_its_cutoff_warning(capsys, field, noun):
    """The four cutoff warnings: four nouns, one message shape."""

    isotopes = {'dispersive': ['E', 'C5']}.get(field, ['C5', 'C4'])
    frqs = [None, 1.0e9] if field == 'dispersive' else [1.0e9, 2.0e9]
    inter = {'modes': {'frqs': frqs, field: _pair(2, 0, 1, 1.0e-11)}}

    create(_sys(isotopes, output='console'), inter)
    out = capsys.readouterr().out

    assert 'WARNING - ' + noun + ' coupling 1,2 is below the interaction cutoff, ignored.\n' in out


def test_the_coupling_summary_gate_reads_the_filtered_cells_not_the_user_input(capsys):
    """create.m's coupling summary gate tests spin_system.inter.modes.*, after the cutoff filter.

    A run in which every declared coupling was warned about and dropped prints
    the warnings and no table at all. Gating on the user's input instead prints
    an empty table where MATLAB prints none.
    """

    dropped = {'modes': {'frqs': [1.0e9, 2.0e9], 'exchange': _pair(2, 0, 1, 1.0e-11)}}
    create(_sys(['C5', 'C4'], output='console'), dropped)
    out = capsys.readouterr().out
    assert 'bosonic mode summary' in out
    assert 'summary of bosonic mode couplings (Hz)' not in out

    kept = {'modes': {'frqs': [1.0e9, 2.0e9], 'exchange': _pair(2, 0, 1, 1.0e6)}}
    create(_sys(['C5', 'C4'], output='console'), kept)
    out = capsys.readouterr().out
    assert 'summary of bosonic mode couplings (Hz)' in out


def test_the_mode_summary_is_unconditional(capsys):
    """summary_modes fires even when only frqs was declared."""

    create(_sys(['C5'], output='console'), {'modes': {'frqs': [1.0e9]}})
    out = capsys.readouterr().out

    assert 'bosonic mode summary' in out
    assert 'summary of bosonic mode couplings (Hz)' not in out
    assert 'summary of spin Hamiltonian modulation by modes' not in out


# ---------------------------------------------------------------------------
# T12 -- coupling_mod and zeeman_mod
# ---------------------------------------------------------------------------


def test_coupling_mod_scales_every_derivative_order_by_the_same_two_pi():
    """The factor is exactly 2*pi, with no 1/m! and no Taylor 1/2.

    cart2mode.m's header says raw Taylor derivatives are supplied and the factors
    are applied internally; hamiltonian() is where that happens, not here.
    """

    orders = [_coupling_block(3, 2, 2, 1.0), _coupling_block(3, 2, 2, 1.0)]
    inter = {'modes': {'frqs': [1.0e9, 2.0e9, None], 'coupling_mod': _pair(3, 0, 0, orders)}}

    absorbed = create(_sys(['C5', 'C4', 'E']), inter)['inter']['modes']['coupling_mod'][0][0]

    assert len(absorbed) == 2
    for m in range(2):
        assert len(absorbed[m]) == 3
        assert all(len(row) == 3 for row in absorbed[m])
        assert np.asarray(absorbed[m][2][2]).shape == (3, 3)
        assert np.allclose(np.asarray(absorbed[m][2][2]), 2 * np.pi)
        assert absorbed[m][0][0] is None
        assert absorbed[m][0][1] is None


def test_an_order_two_derivative_without_an_order_one_grows_a_none_slot():
    """`{m}=` on an empty grows the cell to m, leaving slot 1 empty.

    Both consumers (hamiltonian.m and summary_mode_mods.m) test isempty and
    continue, so the skipped slot must exist and must be empty rather than absent.
    """

    orders = [None, _coupling_block(3, 2, 2, 2.0)]
    inter = {'modes': {'frqs': [1.0e9, 2.0e9, None], 'coupling_mod': _pair(3, 0, 0, orders)}}

    absorbed = create(_sys(['C5', 'C4', 'E']), inter)['inter']['modes']['coupling_mod'][0][0]

    assert len(absorbed) == 2
    assert absorbed[0] is None
    assert np.allclose(np.asarray(absorbed[1][2][2]), 2 * np.pi * 2.0)


def test_zeeman_mod_leaves_are_flat_one_by_three_vectors():
    """The L3 level of zeeman_mod is a flat list of length nspins, not a matrix.

    hamiltonian.m collapses the spin-pair indexing with `if f==2, ns=ps;`,
    which is why this level is flat where coupling_mod's is square.
    """

    block = [None, None, np.array([[1.0, 2.0, 3.0]])]
    inter = {'modes': {'frqs': [1.0e9, 2.0e9, None], 'zeeman_mod': _pair(3, 1, 1, [block])}}

    absorbed = create(_sys(['C5', 'C4', 'E']), inter)['inter']['modes']['zeeman_mod'][1][1]

    assert len(absorbed) == 1
    assert len(absorbed[0]) == 3
    assert absorbed[0][0] is None
    assert absorbed[0][1] is None
    assert np.asarray(absorbed[0][2]).shape == (1, 3)
    assert np.allclose(np.asarray(absorbed[0][2]), 2 * np.pi * np.array([[1.0, 2.0, 3.0]]))


def test_undeclared_modulation_cells_stay_empty():
    """create.m visits only the non-empty entries; everything else stays None."""

    orders = [_coupling_block(3, 2, 2, 1.0)]
    inter = {'modes': {'frqs': [1.0e9, 2.0e9, None], 'coupling_mod': _pair(3, 0, 0, orders)}}

    modes = create(_sys(['C5', 'C4', 'E']), inter)['inter']['modes']
    coupling_mod = modes['coupling_mod']

    assert coupling_mod[0][1] is None
    assert coupling_mod[1][1] is None
    assert all(entry is None for row in modes['zeeman_mod'] for entry in row)


def test_the_modulation_summary_gate_fires_only_when_an_order_landed(capsys):
    """The modulation summary gate reads spin_system.inter.modes.*_mod."""

    plain = {'modes': {'frqs': [1.0e9, 2.0e9, None]}}
    create(_sys(['C5', 'C4', 'E'], output='console'), plain)
    assert 'summary of spin Hamiltonian modulation by modes' not in capsys.readouterr().out

    orders = [_coupling_block(3, 2, 2, 1.0)]
    modulated = {'modes': {'frqs': [1.0e9, 2.0e9, None], 'coupling_mod': _pair(3, 0, 0, orders)}}
    create(_sys(['C5', 'C4', 'E'], output='console'), modulated)
    assert 'summary of spin Hamiltonian modulation by modes' in capsys.readouterr().out


# ---------------------------------------------------------------------------
# T13 -- the inter sweep warning (a deliberate Spintropy divergence)
# ---------------------------------------------------------------------------


def test_an_unrecognised_inter_key_warns_and_does_not_raise(capsys):
    """Warn, do not raise. create.m sweeps sys and inter.modes only."""

    spin_system = create(_sys(['1H'], magnet=14.1, output='console'), {'not_a_field': 1})
    out = capsys.readouterr().out

    assert spin_system['comp']['nspins'] == 1
    assert 'WARNING - unrecognised interaction specification - not_a_field\n' in out


def test_two_unrecognised_inter_keys_are_both_reported_in_sorted_order(capsys):
    """sorted() gives the order setdiff gives in create.m's grumble, and pins it."""

    inter = {'zzz_unknown': 1, 'aaa_unknown': 2}
    create(_sys(['1H'], magnet=14.1, output='console'), inter)
    out = capsys.readouterr().out

    first = 'WARNING - unrecognised interaction specification - aaa_unknown\n'
    second = 'WARNING - unrecognised interaction specification - zzz_unknown\n'
    assert first in out
    assert second in out
    assert out.index(first) < out.index(second)


def test_a_deck_of_known_keys_including_modes_is_swept_in_silence(capsys):
    """'modes' is on the whitelist with every other key create() reads."""

    inter = {'modes': {'frqs': [6.0e9]}, 'temperature': 298}
    create(_sys(['C5'], output='console'), inter)
    out = capsys.readouterr().out

    assert 'unrecognised interaction specification' not in out


def test_the_inter_whitelist_is_the_thirty_six_consumed_keys():
    """A guard so the list cannot drift silently away from what create() reads."""

    from spintropy.kernel import create as create_module

    assert set(create_module._INTER_FIELDS) == INTER_FIELDS
    assert len(INTER_FIELDS) == 36


# ---------------------------------------------------------------------------
# T14 -- the four corpus decks that later stages need working
# ---------------------------------------------------------------------------


def test_jaynes_cummings_a_deck():
    """The jaynes_cummings_a.m deck: a cavity resonant with the electron."""

    magnet = 0.33
    e_frq = -magnet * spin('E')[1] / (2 * np.pi)
    inter = {'modes': {'frqs': [None, e_frq], 'exchange': _pair(2, 0, 1, 2.828e6)}}

    modes = create(_sys(['E', 'C5'], magnet=magnet), inter)['inter']['modes']

    assert modes['frqs'][0] == 0.0
    assert modes['frqs'][1] == pytest.approx(2 * np.pi * e_frq)
    assert modes['exchange'][0][1] == pytest.approx(2 * np.pi * 2.828e6)
    assert modes['exchange'][1][0] is None


def test_spin_phonon_dephasing_deck():
    """The spin_phonon_dephasing.m deck: a phonon with a longitudinal coupling."""

    inter = {'modes': {'frqs': [None, 20e6], 'longitudinal': _pair(2, 0, 1, 4e6 * np.sqrt(2))}}

    modes = create(_sys(['E', 'V7']), inter)['inter']['modes']

    assert modes['frqs'][1] == pytest.approx(2 * np.pi * 20e6)
    assert modes['longitudinal'][0][1] == pytest.approx(2 * np.pi * 4e6 * np.sqrt(2))


def test_transmon_transfer_deck(capsys):
    """The transmon_transfer.m deck: two transmons, one with a negative frequency.

    Both anharmonicities are negative, so create.m's anharmonicity warning must
    stay quiet: the warning is on a strict > 0 and only for type 'T'.
    """

    inter = {
        'modes': {
            'frqs': [100e6, -200e6],
            'anharms': [-10e6, -20e6],
            'exchange': _pair(2, 0, 1, 50e6),
        }
    }

    modes = create(_sys(['T3', 'T5'], output='console'), inter)['inter']['modes']
    out = capsys.readouterr().out

    assert modes['frqs'][0] == pytest.approx(2 * np.pi * 100e6)
    assert modes['frqs'][1] == pytest.approx(2 * np.pi * -200e6)
    assert modes['anharms'][0] == pytest.approx(2 * np.pi * -10e6)
    assert modes['anharms'][1] == pytest.approx(2 * np.pi * -20e6)
    assert modes['exchange'][0][1] == pytest.approx(2 * np.pi * 50e6)
    assert 'positive anharmonicity' not in out


def test_cavity_fock_grape_b_deck():
    """The cavity_fock_grape_b.m deck: a dispersive mode-spin coupling."""

    inter = {'modes': {'frqs': [0, None], 'dispersive': _pair(2, 0, 1, 656.2e3)}}

    modes = create(_sys(['C4', 'E']), inter)['inter']['modes']

    assert modes['frqs'][0] == 0.0
    assert modes['dispersive'][0][1] == pytest.approx(2 * np.pi * 656.2e3)


def test_spin_cavity_purcell_effect_deck():
    """The spin_cavity_purcell_effect.m deck: a zero-frequency damped cavity."""

    loss_rate = 2 * np.pi * 2e6
    inter = {
        'modes': {
            'frqs': [None, 0],
            'linewidths': [None, loss_rate / (2 * np.pi)],
            'exchange': _pair(2, 0, 1, 0.35e6),
        },
        'temperature': 0,
    }

    modes = create(_sys(['E', 'C3']), inter)['inter']['modes']

    assert modes['damp'][1] == pytest.approx(loss_rate)
    assert modes['exchange'][0][1] == pytest.approx(2 * np.pi * 0.35e6)


def test_a_positive_anharmonicity_warns_only_on_a_transmon(capsys):
    """The anharmonicity warning: strict > 0, and comp.types{n} must be exactly 'T'.

    The message carries no trailing period, unlike the four coupling warnings.
    """

    create(_sys(['T5'], output='console'), {'modes': {'frqs': [100e6], 'anharms': [10e6]}})
    out = capsys.readouterr().out
    assert 'WARNING - positive anharmonicity on transmon 1\n' in out

    create(_sys(['C5'], output='console'), {'modes': {'frqs': [100e6], 'anharms': [10e6]}})
    assert 'positive anharmonicity' not in capsys.readouterr().out

    create(_sys(['T5'], output='console'), {'modes': {'frqs': [100e6], 'anharms': [0.0]}})
    assert 'positive anharmonicity' not in capsys.readouterr().out


def test_a_positive_anharmonicity_is_still_absorbed():
    """create.m writes the value before it warns; nothing is clamped."""

    modes = create(_sys(['T5']), {'modes': {'frqs': [100e6], 'anharms': [10e6]}})['inter']['modes']

    assert modes['anharms'][0] == pytest.approx(2 * np.pi * 10e6)


# ---------------------------------------------------------------------------
# T15 -- Nakajima-Zwanzig theory
# ---------------------------------------------------------------------------


def _nz_deck(**overrides):
    """The smallest deck that satisfies every NZ gate of create.m's grumble."""

    inter = {
        'relaxation': ['naka-zwan'],
        'equilibrium': 'zero',
        'rlx_keep': 'labframe',
        'tau_c': [1e-9],
        'nz_shift': 0.0,
        'nz_onshell': True,
    }
    inter.update(overrides)
    return _sys(['1H'], magnet=14.1), inter


def test_naka_zwan_is_an_accepted_relaxation_theory():
    """'naka-zwan' is on the relaxation theory whitelist."""

    sys, inter = _nz_deck()
    spin_system = create(sys, inter)

    assert spin_system['rlx']['theories'] == ['naka-zwan']


def test_the_two_nz_fields_are_absorbed_into_rlx():
    """relaxation() is the sole consumer of both."""

    sys, inter = _nz_deck(nz_shift=1.5e9, nz_onshell=False)
    spin_system = create(sys, inter)

    assert spin_system['rlx']['nz_shift'] == 1.5e9
    assert spin_system['rlx']['nz_onshell'] is False


def test_the_absorbed_nz_fields_are_announced(capsys):
    """The nz_shift report branches on ischar."""

    sys, inter = _nz_deck(nz_shift=1.5e9, nz_onshell=False)
    sys['output'] = 'console'
    create(sys, inter)
    out = capsys.readouterr().out

    assert 'NZ kernel evaluation point (Hz): 1500000000' in out
    assert 'NZ kernel form: off-shell, resolvent' in out


def test_a_chem_evaluation_point_is_announced_without_a_number(capsys):
    """'chem' is resolved in relaxation(), not here."""

    sys, inter = _nz_deck(
        nz_shift='chem',
        chem={'rp_theory': 'exponential', 'rp_electrons': [1, 2], 'rp_rates': [3e7, 3e7]},
    )
    sys['output'] = 'console'
    sys['isotopes'] = ['E', 'E']
    create(sys, inter)
    out = capsys.readouterr().out

    assert 'NZ kernel evaluation point: from radical pair kinetics' in out
    assert 'NZ kernel form: on-shell, back-rotated' in out


def test_redfield_and_naka_zwan_together_are_refused():
    """Two evaluations of one kernel: specify one."""

    sys, inter = _nz_deck(relaxation=['redfield', 'naka-zwan'])

    with _raises_exactly('redfield and naka-zwan are alternative evaluations of the same kernel, specify one.'):
        create(sys, inter)


def test_naka_zwan_requires_a_correlation_time():
    """The same enforcement Redfield theory carries."""

    sys, inter = _nz_deck()
    del inter['tau_c']

    with _raises_exactly('correlation time(s) must be specified with Nakajima-Zwanzig theory.'):
        create(sys, inter)


def test_naka_zwan_requires_an_evaluation_point():
    """Repository policy forbids a default here."""

    sys, inter = _nz_deck()
    del inter['nz_shift']

    with _raises_exactly(
        "kernel evaluation point must be specified in inter['nz_shift'] with Nakajima-Zwanzig theory."
    ):
        create(sys, inter)


def test_naka_zwan_requires_a_kernel_form():
    """nz_onshell chooses the physical model."""

    sys, inter = _nz_deck()
    del inter['nz_onshell']

    with _raises_exactly("kernel form must be specified in inter['nz_onshell'] with Nakajima-Zwanzig theory."):
        create(sys, inter)


def test_the_nz_fields_are_refused_without_the_theory():
    """Neither field means anything alone."""

    sys, inter = _nz_deck(relaxation=['t1_t2'], r1_rates=[1.0], r2_rates=[1.0])

    with _raises_exactly("inter['nz_shift'] requires naka-zwan relaxation theory."):
        create(sys, inter)

    del inter['nz_shift']
    with _raises_exactly("inter['nz_onshell'] requires naka-zwan relaxation theory."):
        create(sys, inter)


def test_the_only_character_evaluation_point_is_chem():
    """Any other string is a typo, not a feature."""

    sys, inter = _nz_deck(nz_shift='kaboom')

    with _raises_exactly("the only character value allowed in inter['nz_shift'] is 'chem'."):
        create(sys, inter)


def test_a_chem_evaluation_point_needs_radical_pair_kinetics():
    """Without radical pair kinetics there is nothing to resolve the shift from."""

    sys, inter = _nz_deck(nz_shift='chem')

    with _raises_exactly("inter['nz_shift']='chem' requires radical pair kinetics in inter['chem']."):
        create(sys, inter)


@pytest.mark.parametrize('bad', [-1.0, np.inf, np.nan, [1.0, 2.0], True])
def test_a_numeric_evaluation_point_must_be_a_finite_non_negative_scalar(bad):
    """The numeric clause: isnumeric, isscalar, isfinite, real part >= 0."""

    sys, inter = _nz_deck(nz_shift=bad)

    with _raises_exactly("inter['nz_shift'] must be 'chem' or a finite scalar with a non-negative real part."):
        create(sys, inter)


def test_a_complex_evaluation_point_with_a_non_negative_real_part_is_accepted():
    """isnumeric admits complex; only real(s0) is gated."""

    sys, inter = _nz_deck(nz_shift=1e9 + 2e9j)
    spin_system = create(sys, inter)

    assert spin_system['rlx']['nz_shift'] == 1e9 + 2e9j


@pytest.mark.parametrize('bad', [1, 0, 1.0, 'true', [True]])
def test_the_kernel_form_must_be_a_logical_scalar(bad):
    """The clause is islogical, so an integer 1 is not a substitute."""

    sys, inter = _nz_deck(nz_onshell=bad)

    with _raises_exactly("inter['nz_onshell'] must be a logical scalar."):
        create(sys, inter)


def test_tau_c_now_also_accepts_nakajima_zwanzig_theory():
    """The tau_c gate admits Nakajima-Zwanzig theory, and its message names both theories."""

    sys, inter = _nz_deck(relaxation=['t1_t2'], r1_rates=[1.0], r2_rates=[1.0])
    del inter['nz_shift']
    del inter['nz_onshell']

    with _raises_exactly("inter['tau_c'] requires Redfield or Nakajima-Zwanzig relaxation theory."):
        create(sys, inter)


def test_the_nz_fields_do_not_trip_the_unrecognised_key_sweep(capsys):
    """DIV: fce02a6e6ae7c6d2ac6f3a -- _INTER_FIELDS is a Spintropy-only whitelist."""

    sys, inter = _nz_deck()
    sys['output'] = 'console'
    create(sys, inter)
    out = capsys.readouterr().out

    assert 'unrecognised interaction specification' not in out


# ---------------------------------------------------------------------------
# The conservation-of-matter guard admits equality
#
# `create.m` tests `abs(sum(rates,1)) <= 10*eps*norm(rates,1)`. The right-hand
# side is ZERO for an all-zero rate matrix, so a strict `<` would reject a
# chemical-parts system with no exchange between its subsystems, a legitimate input.
# ---------------------------------------------------------------------------


def _chem_deck(rates):
    """Two one-proton subsystems and the exchange matrix between them."""

    inter = {'chem': {'parts': [[0], [1]], 'rates': rates, 'concs': [1.0, 1.0]}}
    return _sys(['1H', '1H'], magnet=14.1), inter


def test_a_zero_exchange_rate_matrix_is_accepted():
    """The degenerate case a strict comparison rejects.

    |column sums| = [0, 0] and the tolerance `10*eps*norm(rates,1)` is also 0,
    so `0 < 0` is False where `0 <= 0` is True.
    """

    sys_spec, inter = _chem_deck([[0.0, 0.0], [0.0, 0.0]])
    spin_system = create(sys_spec, inter)
    assert len(spin_system['chem']['parts']) == 2


def test_a_conserving_exchange_matrix_is_still_accepted():
    """The non-degenerate case, which never depended on the comparison.

    Any non-zero entry gives a non-zero `norm(rates,1)`, so the tolerance is
    non-zero and strict-versus-equal cannot be distinguished here: only the
    all-zero matrix collapses the tolerance onto the value being tested.
    """

    sys_spec, inter = _chem_deck([[-1.0, 2.0], [1.0, -2.0]])
    spin_system = create(sys_spec, inter)
    assert len(spin_system['chem']['parts']) == 2


def test_a_non_conserving_exchange_matrix_is_still_refused():
    """`<=` costs no strictness that means anything: a real violation is still refused."""

    sys_spec, inter = _chem_deck([[-1.0, 2.0], [5.0, -2.0]])
    with _raises_exactly("inter['chem']['rates'] violates conservation of matter: column sums must be negligible."):
        create(sys_spec, inter)


# ---------------------------------------------------------------------------
# create() makes no per-job directory, and sys['job_dir'] does not exist
#
# create.m makes a directory under scratch on every call for its parallel pool's job
# records. create() has no such pool, and a directory per call fills a quota on files
# (DIV: 98e6ee92d6087e471c0b69). The tests read the whole cache root, not only scratch,
# because a directory made beside scratch costs what one made inside it costs.
# ---------------------------------------------------------------------------

# create()'s whitelists, each switch a gate could hang from, and the three caches
# together. 'gpu' is left out: its branch needs a device, and changes the process's backend.
NO_DIRECTORY_SWITCHES = (
    *(('enable', [switch]) for switch in ('op_cache', 'greedy', 'paranoia', 'sodd', 'cowboy')),
    *(('enable', [switch]) for switch in ('polyadic', 'dafuq', 'prop_cache', 'ham_cache', 'zte')),
    *(('disable', [switch]) for switch in ('pt', 'symmetry', 'krylov', 'clean-up', 'hygiene')),
    *(('disable', [switch]) for switch in ('dss', 'expv', 'trajlevel', 'merge', 'colorbar', 'asyredf')),
    ('enable', ['op_cache', 'ham_cache', 'prop_cache']),
)

# A permission test means nothing to root, who passes all of them, or where there are no POSIX modes
needs_permission_bits = pytest.mark.skipif(
    not hasattr(os, 'geteuid') or os.geteuid() == 0,
    reason='permission bits refuse nothing here: this is root, or not a POSIX system',
)


def _small_deck(**sys_fields):
    """Two coupled protons, with the sys fields given."""

    sys_spec = _sys(['1H', '1H'], magnet=5.9)
    sys_spec.update(sys_fields)
    return sys_spec, {'zeeman': {'scalar': [1.0, 2.0]}, 'coupling': {'scalar': [[None, 10.0], [None, None]]}}


def _everything_under(root):
    """Every path under a directory, files and directories alike, relative to it and sorted."""

    return sorted(path.relative_to(root).as_posix() for path in Path(root).rglob('*'))


def _create_on_a_worker(item, scratch):
    """A parfor body: build a spin system where the item runs, and say what that process was."""

    from spintropy import isworkernode

    spin_system = create(*_small_deck(scratch=scratch))
    return {'is_worker': isworkernode(), 'keys': set(spin_system['sys']), 'job_id': spin_system['sys']['job_id']}


class _OneSecondPerReading:
    """Stands in for the time module of a cache's module: each reading is a second after the last.

    Each cache writes its record only when the computation took longer than a
    threshold, which a small system usually does not reach, and then the branch
    that writes never runs. This opens those gates on every run.
    """

    def __init__(self):
        self.now = 0.0

    def time(self):
        self.now += 1.0
        return self.now


@pytest.fixture
def lockable_scratch(isolated_cache: Path) -> Iterator[Path]:
    """The default scratch, made in advance, and given back writable so that the cache root can be removed."""

    scratch = isolated_cache / 'scratch'
    scratch.mkdir()
    yield scratch
    scratch.chmod(0o700)


def test_the_default_location_holds_an_empty_scratch_and_nothing_else(isolated_cache):
    """The cache root after create(): scratch, empty, and no key to name anything in it."""

    spin_system = create(*_small_deck())

    assert spin_system['sys']['scratch'] == str(isolated_cache / 'scratch')
    assert 'job_dir' not in spin_system['sys']
    assert _everything_under(isolated_cache) == ['scratch']

    # A path kept under another key invites a later writer into the cache
    held = {key: value for key, value in spin_system['sys'].items() if isinstance(value, str)}
    assert [key for key, value in held.items() if str(isolated_cache) in value] == ['scratch']


def test_an_explicit_scratch_stays_empty_and_the_default_one_is_not_made(isolated_cache):
    """An explicit scratch under the root: nothing in it, nothing beside it, and no default one either."""

    explicit = isolated_cache / 'explicit'
    explicit.mkdir()

    spin_system = create(*_small_deck(scratch=str(explicit)))

    assert spin_system['sys']['scratch'] == str(explicit)
    assert 'job_dir' not in spin_system['sys']
    assert _everything_under(isolated_cache) == ['explicit']


@pytest.mark.parametrize(
    'field, switches', NO_DIRECTORY_SWITCHES, ids=lambda value: value if isinstance(value, str) else '-'.join(value)
)
def test_no_switch_makes_anything(isolated_cache, field, switches):
    """A directory behind a switch would pass every test that leaves the switch off."""

    spin_system = create(*_small_deck(**{field: list(switches)}))

    assert 'job_dir' not in spin_system['sys']
    assert _everything_under(isolated_cache) == ['scratch']


def test_nothing_goes_to_the_temporary_or_the_working_directory(isolated_cache, monkeypatch):
    """The two places a call that names no root writes to, watched from inside the cache root."""

    temporary, working = isolated_cache / 'temporary', isolated_cache / 'working'
    temporary.mkdir()
    working.mkdir()
    with monkeypatch.context() as patched:
        patched.setattr(tempfile, 'tempdir', str(temporary))
        patched.chdir(working)
        create(*_small_deck())

    assert _everything_under(isolated_cache) == ['scratch', 'temporary', 'working']


def test_the_job_identifier_is_a_new_md5_on_every_call(isolated_cache):
    """sys['job_id'] is the 32 hex digits md5_hash() prints, drawn again on each call."""

    first, second = (create(*_small_deck())['sys']['job_id'] for _ in range(2))

    assert re.fullmatch(r'[0-9a-f]{32}', first)
    assert re.fullmatch(r'[0-9a-f]{32}', second)
    assert first != second


def test_the_job_identifier_is_still_reported(isolated_cache, capsys):
    """The job identifier's one reader is this line of the report."""

    spin_system = create(*_small_deck(output='console'))

    assert f'job identifier: {spin_system["sys"]["job_id"]}' in capsys.readouterr().out


def test_a_whole_simulation_with_every_cache_on_leaves_only_records(isolated_cache, monkeypatch):
    """Records of all three caches, each a file directly in scratch; no directory there, and beside it only tables."""

    from spintropy import acquire, assume, basis, hamiltonian, liquid, propagator, state

    # Open each cache's gate, so that the branch that writes its record runs
    for name in ('operator', 'hamiltonian', 'propagator'):
        monkeypatch.setattr(importlib.import_module(f'spintropy.kernel.{name}'), 'time', _OneSecondPerReading())

    # A whole liquid-state simulation
    sys_spec, inter = _small_deck(enable=['op_cache', 'ham_cache', 'prop_cache'])
    spin_system = create(sys_spec, inter)
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    spin_system = assume(spin_system, 'nmr')
    parameters = {
        'spins': ['1H'],
        'rho0': state(spin_system, 'L+', '1H'),
        'coil': state(spin_system, 'L+', '1H'),
        'decouple': [],
        'offset': 1200,
        'sweep': 3000,
        'npoints': 64,
        'zerofill': 128,
        'axis_units': 'ppm',
        'invert_axis': 1,
    }
    fid = liquid(spin_system, acquire, parameters, 'nmr')
    assert fid.size == 64

    # A propagator of that Hamiltonian, which the FID above did not need, past the size at which caching starts
    spin_system['tols']['small_matrix'] = 2
    propagator(spin_system, hamiltonian(spin_system)[0], 1e-3)

    # Only records, directly in scratch, and all three kinds of them
    entries = list((isolated_cache / 'scratch').iterdir())
    assert [entry.name for entry in entries if not entry.is_file()] == []
    names = [re.fullmatch(r'spinach_(ham|op|prop)_[0-9a-f]{32}\.pkl', entry.name) for entry in entries]
    assert None not in names
    assert {name.group(1) for name in names} == {'ham', 'op', 'prop'}

    # Beside scratch, at most the tables a build may compute, and nothing else
    assert {path.split('/')[0] for path in _everything_under(isolated_cache)} <= {'scratch', 'tables'}


@needs_a_pool
def test_create_on_a_pool_worker_makes_nothing(isolated_cache):
    """The same on a worker, which every test above would miss if a branch ran only there."""

    from spintropy import parfor

    scratch = isolated_cache / 'scratch'
    scratch.mkdir()

    results = parfor(_create_on_a_worker, range(2), (str(scratch),), serial=False)

    # A run in which no worker built anything says nothing about workers
    assert [result['is_worker'] for result in results] == [True, True]
    assert ['job_dir' in result['keys'] for result in results] == [False, False]
    assert results[0]['job_id'] != results[1]['job_id']
    assert _everything_under(isolated_cache) == ['scratch']


@needs_permission_bits
@pytest.mark.parametrize('explicit', [False, True], ids=['default_scratch', 'explicit_scratch'])
@pytest.mark.parametrize('mode', [0o500, 0o600, 0o000], ids=['no_write', 'no_search', 'neither'])
def test_a_scratch_that_cannot_be_written_into_is_refused(lockable_scratch, mode, explicit):
    """The refusal, for each way a mode can stop a write, and only where a real write fails too."""

    lockable_scratch.chmod(mode)
    with pytest.raises(PermissionError):
        (lockable_scratch / 'a_real_write').write_text('')

    sys_fields = {'scratch': str(lockable_scratch)} if explicit else {}
    with pytest.raises(ValueError, match='Unable to write into') as refusal:
        create(*_small_deck(**sys_fields))

    assert str(lockable_scratch) in str(refusal.value)


@needs_permission_bits
def test_a_scratch_that_can_be_written_into_but_not_listed_passes(lockable_scratch):
    """Writing into a directory needs write and search, and not read, so the refusal asks for those two."""

    lockable_scratch.chmod(0o300)
    (lockable_scratch / 'a_real_write').write_text('')
    (lockable_scratch / 'a_real_write').unlink()

    assert 'job_id' in create(*_small_deck())['sys']


@needs_permission_bits
@pytest.mark.parametrize(
    'is_worker, sys_fields',
    [(True, {}), (False, {'disable': ['hygiene']})],
    ids=['on_a_worker', 'with_hygiene_disabled'],
)
def test_the_refusal_is_gated_on_nothing(lockable_scratch, monkeypatch, is_worker, sys_fields):
    """A worker writes into scratch too, and hygiene is about old records, not about whether a write can work."""

    if is_worker:
        monkeypatch.setenv('SPINTROPY_WORKER', '1')
    lockable_scratch.chmod(0o500)

    with pytest.raises(ValueError, match='Unable to write into'):
        create(*_small_deck(**sys_fields))


def test_a_missing_default_scratch_is_still_created(isolated_cache):
    """create() makes a missing scratch itself, which is the one directory it should make."""

    assert not (isolated_cache / 'scratch').exists()

    create(*_small_deck())

    assert (isolated_cache / 'scratch').is_dir()


def test_a_missing_cache_root_is_created_with_its_scratch(isolated_cache, monkeypatch):
    """The default location may not exist at all, on the first run on a machine."""

    monkeypatch.setenv('SPINTROPY_CACHE', str(isolated_cache / 'not' / 'yet'))

    create(*_small_deck())

    assert _everything_under(isolated_cache) == ['not', 'not/yet', 'not/yet/scratch']


def test_a_missing_explicit_scratch_is_refused_and_not_made(isolated_cache):
    """create.m's grumble: an explicit scratch must exist, and create() does not make one for it."""

    with _raises_exactly('the specified scratch directory does not exist.'):
        create(*_small_deck(scratch=str(isolated_cache / 'absent')))

    assert _everything_under(isolated_cache) == []


@needs_permission_bits
def test_a_default_scratch_that_cannot_be_made_raises_what_makedirs_raises(isolated_cache, monkeypatch):
    """The refusal is for a scratch that exists. One that cannot be made still fails at the makedirs."""

    root = isolated_cache / 'locked_root'
    root.mkdir()
    root.chmod(0o500)
    monkeypatch.setenv('SPINTROPY_CACHE', str(root))
    try:
        with pytest.raises(PermissionError):
            create(*_small_deck())
    finally:
        root.chmod(0o700)


# ---------------------------------------------------------------------------
# 'xmemlist' is not a sys['enable'] switch
#
# Both refusals below fire inside the grumble, before any other work, and the
# whitelist is checked before the isotope list, so a recognised switch with an
# empty isotope list reaches the isotope message and an unrecognised one does not.
# ---------------------------------------------------------------------------

# The sys.enable whitelist of create.m's grumble
ENABLE_SWITCHES = (
    'zte',
    'gpu',
    'op_cache',
    'greedy',
    'paranoia',
    'sodd',
    'cowboy',
    'polyadic',
    'dafuq',
    'prop_cache',
    'ham_cache',
)


def test_xmemlist_is_an_unrecognised_enable_switch():
    """create.m does not list 'xmemlist' among the legal sys.enable switches."""

    with _raises_exactly("unrecognised switch in sys['enable'] field."):
        create({'magnet': 1, 'isotopes': [], 'enable': ['xmemlist'], 'output': 'hush'}, {})


@pytest.mark.parametrize('switch', ENABLE_SWITCHES)
def test_every_remaining_enable_switch_passes_the_whitelist(switch):
    """Each legal switch, 'zte' among them, gets past the whitelist and stops at the empty isotope list."""

    with _raises_exactly("sys['isotopes'] list cannot be empty."):
        create({'magnet': 1, 'isotopes': [], 'enable': [switch], 'output': 'hush'}, {})


# The sys.disable whitelist of create.m's grumble
DISABLE_SWITCHES = (
    'pt',
    'symmetry',
    'krylov',
    'clean-up',
    'hygiene',
    'dss',
    'expv',
    'trajlevel',
    'merge',
    'colorbar',
    'asyredf',
)


def test_zte_is_an_unrecognised_disable_switch():
    """create.m does not list 'zte' among the legal sys.disable switches: zero track elimination is opt-in."""

    with _raises_exactly("unrecognised switch in sys['disable'] field."):
        create({'magnet': 1, 'isotopes': [], 'disable': ['zte'], 'output': 'hush'}, {})
    with _raises_exactly("unrecognised switch in sys['disable'] field."):
        create({'magnet': 1, 'isotopes': [], 'disable': ['pt', 'zte'], 'enable': ['zte'], 'output': 'hush'}, {})


@pytest.mark.parametrize('switch', DISABLE_SWITCHES)
def test_every_disable_switch_passes_the_whitelist(switch):
    """Each legal switch gets past the whitelist and stops at the empty isotope list."""

    with _raises_exactly("sys['isotopes'] list cannot be empty."):
        create({'magnet': 1, 'isotopes': [], 'disable': [switch], 'output': 'hush'}, {})


# ---------------------------------------------------------------------------
# What create.m's isempty branches and grumble let through
#
# create.m completes on each input below, and the numbers are create.m's own,
# printed by MATLAB R2025b at 17 significant digits. Each block also pins an
# equal input in another spelling, which must give the same answer.
# ---------------------------------------------------------------------------

# 14.1 T, MATLAB's zeeman.matrix for a bare 1H and a 13C with eigenvalues [1 2 -3] ppm
PROTON_MATRIX = -3772062837.8280001 * np.eye(3)
CARBON_MATRIX = np.diag([-948631982.17724049, -948632930.80827427, -948628187.65310645])

# 14.1 T, MATLAB's zeeman.matrix for a 1H at [1 2 3], chi=diag([1 1 -2])*1e-30 at the origin
SHIFTED_PROTON_MATRIX = np.array(
    [
        [-3772062837.8280001, -2.4558408332014624e-24, 7.3675224996043863e-24],
        [-2.4558408332014624e-24, -3772062837.8280001, 1.4735044999208773e-23],
        [-3.6837612498021932e-24, -7.3675224996043863e-24, -3772062837.8280001],
    ]
)


def _suscept_deck(empty_coordinate):
    """Two protons, the second with no coordinate, beside one susceptibility centre."""
    inter = {
        'coordinates': [[1.0, 2.0, 3.0], empty_coordinate],
        'suscept': {'chi': [np.diag([1e-30, 1e-30, -2e-30])], 'xyz': [[0.0, 0.0, 0.0]]},
    }
    return _sys(['1H', '1H'], magnet=14.1), inter


@pytest.mark.parametrize('empty_coordinate', [[], np.array([]), np.zeros((0, 3))], ids=['list', 'array', '0x3'])
def test_an_empty_coordinate_is_skipped_by_the_paramagnetic_shift_block(empty_coordinate):
    sys_spec, inter = _suscept_deck(empty_coordinate)

    spin_system = create(sys_spec, inter)

    np.testing.assert_allclose(spin_system['inter']['zeeman']['matrix'][0], SHIFTED_PROTON_MATRIX, rtol=1e-10)
    np.testing.assert_allclose(spin_system['inter']['zeeman']['matrix'][1], PROTON_MATRIX, rtol=1e-14)
    assert spin_system['inter']['coordinates'][1] is None


def test_a_none_coordinate_gives_what_an_empty_one_gives():
    from_none = create(*_suscept_deck(None))
    from_empty = create(*_suscept_deck([]))

    for n in range(2):
        np.testing.assert_array_equal(
            from_none['inter']['zeeman']['matrix'][n], from_empty['inter']['zeeman']['matrix'][n]
        )


def _eigs_deck(empty_eigs):
    """A bare proton and a 13C with a chemical shift tensor."""
    inter = {'zeeman': {'eigs': [empty_eigs, [1.0, 2.0, -3.0]], 'euler': [empty_eigs, [0.0, 0.0, 0.0]]}}
    return _sys(['1H', '13C'], magnet=14.1), inter


@pytest.mark.parametrize('empty_eigs', [[], np.array([])], ids=['list', 'array'])
def test_an_empty_eigenvalue_cell_is_skipped_as_in_the_m(empty_eigs):
    spin_system = create(*_eigs_deck(empty_eigs))

    np.testing.assert_allclose(spin_system['inter']['zeeman']['matrix'][0], PROTON_MATRIX, rtol=1e-14)
    np.testing.assert_allclose(spin_system['inter']['zeeman']['matrix'][1], CARBON_MATRIX, rtol=1e-14)


def test_a_none_eigenvalue_cell_gives_what_an_empty_one_gives():
    from_none = create(*_eigs_deck(None))
    from_empty = create(*_eigs_deck([]))

    for n in range(2):
        np.testing.assert_array_equal(
            from_none['inter']['zeeman']['matrix'][n], from_empty['inter']['zeeman']['matrix'][n]
        )


QUADRUPOLAR_TENSOR = [[1e3, 0.0, 0.0], [0.0, 1e3, 0.0], [0.0, 0.0, -2e3]]


def test_a_coupling_matrix_given_as_a_nested_list_is_absorbed():
    spin_system = create(_sys(['14N'], magnet=14.1), {'coupling': {'matrix': [[QUADRUPOLAR_TENSOR]]}})

    # MATLAB's coupling.matrix{1,1} for the same 3x3 literal
    expected = np.diag([6283.1853071795858, 6283.1853071795858, -12566.370614359172])
    np.testing.assert_allclose(spin_system['inter']['coupling']['matrix'][0][0], expected, rtol=1e-14)


def test_a_nested_list_coupling_gives_what_an_array_gives():
    as_list = create(_sys(['14N'], magnet=14.1), {'coupling': {'matrix': [[QUADRUPOLAR_TENSOR]]}})
    as_array = create(_sys(['14N'], magnet=14.1), {'coupling': {'matrix': [[np.array(QUADRUPOLAR_TENSOR)]]}})

    np.testing.assert_array_equal(
        as_list['inter']['coupling']['matrix'][0][0], as_array['inter']['coupling']['matrix'][0][0]
    )


def _parts_deck(parts, nspins=4):
    """Protons in the given chemical subsystems, at unit concentration."""
    return _sys(['1H'] * nspins, magnet=14.1), {'chem': {'parts': parts, 'concs': [1.0] * len(parts)}}


@pytest.mark.parametrize(
    ('parts', 'expected'),
    [
        ([[[0], [1]], [[2], [3]]], [[0, 1], [2, 3]]),
        ([np.array([[0], [1]]), np.array([[2], [3]])], [[0, 1], [2, 3]]),
        ([np.arange(4).reshape(4, 1)], [[0, 1, 2, 3]]),
        ([[[0, 1]], [[2, 3]]], [[0, 1], [2, 3]]),
        ([np.array([[3], [2]]), np.array([[1], [0]])], [[2, 3], [0, 1]]),
        ([0, 1], [[0], [1]]),
        ([np.int64(2), [0, 1]], [[2], [0, 1]]),
    ],
    ids=['list-columns', 'array-columns', 'one-column', 'one-by-n-rows', 'unsorted-columns', 'scalars', 'numpy-scalar'],
)
def test_every_vector_the_m_s_isvector_admits_is_a_part(parts, expected):
    spin_system = create(*_parts_deck(parts))

    assert spin_system['chem']['parts'] == expected


@pytest.mark.parametrize(
    ('parts', 'expected'),
    [
        ([[0, 1], [2, 3]], [[0, 1], [2, 3]]),
        ([np.array([0, 1]), np.array([2, 3])], [[0, 1], [2, 3]]),
        ([(0, 1), (2, 3)], [[0, 1], [2, 3]]),
        ([[3, 2], [1, 0]], [[2, 3], [0, 1]]),
    ],
    ids=['lists', 'arrays', 'tuples', 'unsorted'],
)
def test_a_flat_part_is_stored_as_it_always_was(parts, expected):
    spin_system = create(*_parts_deck(parts))

    assert spin_system['chem']['parts'] == expected


@pytest.mark.parametrize(
    'part',
    [
        np.arange(4).reshape(2, 2),
        [[0, 1], [2, 3]],
        [[0], [1, 2]],
        np.arange(2).reshape(1, 1, 2),
        np.zeros((0, 0)),
        np.zeros((0, 3)),
    ],
    ids=['array-matrix', 'nested-matrix', 'ragged', 'three-dimensional', 'empty-0x0-array', 'empty-0x3-array'],
)
def test_what_is_not_a_vector_is_refused_as_the_m_refuses_it(part):
    with _raises_exactly("inter['chem']['parts'] must be a list of vectors."):
        create(*_parts_deck([part]))


@pytest.mark.parametrize(
    'part',
    [[[0], [4]], [[0], [0]], [[-1], [0]]],
    ids=['beyond-the-last-spin', 'repeated', 'negative'],
)
def test_a_column_goes_through_the_indexing_check_like_any_other_part(part):
    with _raises_exactly(
        "elements of inter['chem']['parts'] must be vectors of unique non-negative integers "
        'not exceeding the total number of spins minus one.'
    ):
        create(*_parts_deck([part]))


def test_two_column_parts_overlapping_are_refused_like_two_flat_ones():
    with _raises_exactly("a given spin can only belong to one chemical subsystem in inter['chem']['parts'] variable."):
        create(*_parts_deck([[[0], [1]], [[1], [2]]]))


def test_columns_with_exchange_rates_give_the_kinetics_of_rows():
    rates = [[-1.0, 2.0], [1.0, -2.0]]
    answers = []
    for parts in ([[[0], [1]], [[2], [3]]], [[0, 1], [2, 3]]):
        inter = {'chem': {'parts': parts, 'rates': rates, 'concs': [1.0, 1.0]}}
        spin_system = create(_sys(['1H'] * 4, magnet=14.1), inter)
        spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
        answers.append(kinetics(spin_system).toarray())

    np.testing.assert_array_equal(answers[0], answers[1])

    # MATLAB's K for both spellings, its summary print patched as upstream patched it: size,
    # nonzeros, and the sum of (one-based row)*(one-based column)*value over the nonzeros
    rows, cols = np.nonzero(answers[0])
    assert answers[0].shape == (31, 31)
    assert rows.size == 60
    assert np.sum((rows + 1) * (cols + 1) * answers[0][rows, cols]) == pytest.approx(-1350.0)


def test_a_supplied_but_empty_temperature_completes_with_none_stored():
    spin_system = create({'magnet': 0.33, 'isotopes': ['1H', '13C'], 'output': 'hush'}, {'temperature': None})

    assert spin_system['rlx']['temperature'] is None


def test_a_supplied_but_empty_temperature_prints_what_num2str_of_empty_prints(capsys):
    create({'magnet': 0.33, 'isotopes': ['1H', '13C']}, {'temperature': None})

    # MATLAB prints the two spaces, because num2str([]) is empty
    assert 'spin temperature:  Kelvin' in capsys.readouterr().out


def test_a_number_as_the_temperature_prints_as_it_always_did(capsys):
    spin_system = create({'magnet': 0.33, 'isotopes': ['1H', '13C']}, {'temperature': 77.5})

    assert spin_system['rlx']['temperature'] == 77.5
    assert 'spin temperature: 77.5 Kelvin' in capsys.readouterr().out


def _empty_temperature_mode_deck(t2_time):
    modes = {'frqs': [6.02e9], 'lifetimes': [1e-6], 't2_times': [t2_time]}
    return _sys(['C5'], magnet=14.1), {'temperature': None, 'modes': modes}


def test_an_empty_temperature_selects_the_zero_temperature_limit_for_modes():
    spin_system = create(*_empty_temperature_mode_deck(1e-9))

    # MATLAB's inter.modes.dephase for the same deck with inter.temperature=[]
    assert spin_system['inter']['modes']['dephase'][0] == pytest.approx(999499999.99999988, rel=1e-14)


def test_an_empty_temperature_gives_the_dephasing_of_a_zero_temperature():
    from_empty = create(*_empty_temperature_mode_deck(1e-9))
    sys_spec, inter = _empty_temperature_mode_deck(1e-9)
    inter['temperature'] = 0
    from_zero = create(sys_spec, inter)

    assert from_empty['inter']['modes']['dephase'][0] == from_zero['inter']['modes']['dephase'][0]


def test_the_dephasing_floor_message_names_no_temperature_when_it_is_empty():
    with _raises_exactly(
        'inter.modes.t2_times for mode 1 exceeds the coherence lifetime floor of 2e-06 seconds set by the damping at '
        ' Kelvin.'
    ):
        create(*_empty_temperature_mode_deck(1e-3))


# ---------------------------------------------------------------------------
# The damping tensor's eigenvalues are those of the matrix as given
#
# `create.m` takes `eig(inter.damp_rate,'vector')>=0`, the general eigenvalues, where
# `np.linalg.eigvalsh` reads only the lower triangle. For a complex eigenvalue `>=` compares the real part.
# ---------------------------------------------------------------------------


def _damp_deck(damp_rate):
    """One proton with damping relaxation theory and the given damping rate."""

    inter = {'relaxation': ['damp'], 'damp_rate': damp_rate, 'rlx_keep': 'secular', 'equilibrium': 'zero'}
    return _sys(['1H'], magnet=14.1), inter


def test_a_non_symmetric_damping_tensor_with_a_negative_eigenvalue_is_refused():
    """eig of this matrix is 1+sqrt(2), 1-sqrt(2) and 1; eigvalsh of its lower triangle is 0.5, 1 and 1.5."""

    damp_rate = np.array([[1.0, 4.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with _raises_exactly("inter['damp_rate'] must have non-negative eigenvalues."):
        create(*_damp_deck(damp_rate))


def test_a_non_symmetric_damping_tensor_with_non_negative_eigenvalues_is_accepted():
    """This triangular matrix has eigenvalues 1, 1 and 1, where eigvalsh of its lower triangle gives -9, 1 and 11."""

    damp_rate = np.array([[1.0, 0.0, 0.0], [10.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    spin_system = create(*_damp_deck(damp_rate))
    assert np.array_equal(spin_system['rlx']['damp_rate'], damp_rate)


def test_a_rotation_like_damping_tensor_is_judged_by_the_real_parts_of_its_eigenvalues():
    """The eigenvalues are +i, -i and 1, with real parts 0, 0 and 1, so `>=0` holds as it does for complex numbers."""

    damp_rate = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    spin_system = create(*_damp_deck(damp_rate))
    assert np.array_equal(spin_system['rlx']['damp_rate'], damp_rate)


def test_a_symmetric_damping_tensor_is_judged_as_before():
    """A symmetric tensor keeps the symmetric eigenvalue solver, so a positive semi-definite one is accepted."""

    accepted = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
    assert np.array_equal(create(*_damp_deck(accepted))['rlx']['damp_rate'], accepted)
    refused = np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
    with _raises_exactly("inter['damp_rate'] must have non-negative eigenvalues."):
        create(*_damp_deck(refused))


# ---------------------------------------------------------------------------
# A sparse exchange or flux matrix is validated as a matrix, not turned into a zero-dimensional object array
# ---------------------------------------------------------------------------


def test_a_sparse_exchange_rate_matrix_is_accepted_and_stays_sparse():
    """`create.m` accepts sparse([-1 2;1 -2]), which np.asarray would turn into a 0-d object array and refuse."""

    sys_spec, inter = _chem_deck(sps.csc_matrix(np.array([[-1.0, 2.0], [1.0, -2.0]])))
    spin_system = create(sys_spec, inter)
    assert sps.issparse(spin_system['chem']['rates'])
    assert np.array_equal(spin_system['chem']['rates'].toarray(), [[-1.0, 2.0], [1.0, -2.0]])


def test_a_sparse_exchange_rate_matrix_meets_the_same_clauses_as_a_dense_one():
    """Conservation of matter, squareness and the subsystem count are checked on the sparse matrix itself."""

    sys_spec, inter = _chem_deck(sps.csc_matrix(np.array([[-1.0, 2.0], [5.0, -2.0]])))
    with _raises_exactly("inter['chem']['rates'] violates conservation of matter: column sums must be negligible."):
        create(sys_spec, inter)
    sys_spec, inter = _chem_deck(sps.csc_matrix(np.array([[-1.0, 2.0, 0.0], [1.0, -2.0, 0.0], [0.0, 0.0, 0.0]])))
    with _raises_exactly(
        "both dimensions of inter['chem']['rates'] matrix must be equal to the number of chemical subsystems."
    ):
        create(sys_spec, inter)
    sys_spec, inter = _chem_deck(sps.csc_matrix(np.array([[-1.0, 2.0, 0.0], [1.0, -2.0, 0.0]])))
    with _raises_exactly("inter['chem']['rates'] must be a real square matrix."):
        create(sys_spec, inter)


def test_a_sparse_exchange_rate_matrix_gives_the_dense_kinetics():
    """The sparse and the dense spelling of one matrix give one kinetics matrix."""

    answers = []
    for rates in (np.array([[-1.0, 2.0], [1.0, -2.0]]), sps.csc_matrix(np.array([[-1.0, 2.0], [1.0, -2.0]]))):
        inter = {'chem': {'parts': [[0, 1], [2, 3]], 'rates': rates, 'concs': [1.0, 1.0]}}
        spin_system = create(_sys(['1H'] * 4, magnet=14.1), inter)
        spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
        answers.append(kinetics(spin_system).toarray())

    np.testing.assert_array_equal(answers[0], answers[1])


def test_a_sparse_flux_rate_matrix_is_accepted():
    """The flux matrix takes the same route as the exchange matrix: validated sparse, and left sparse."""

    flux = sps.csc_matrix(np.array([[-1.0, 1.0], [1.0, -1.0]]))
    inter = {'chem': {'flux_rate': flux, 'flux_type': 'intermolecular'}}
    spin_system = create(_sys(['1H', '1H'], magnet=14.1), inter)
    assert sps.issparse(spin_system['chem']['flux_rate'])
    with _raises_exactly("both dimensions of inter['chem']['flux_rate'] matrix must be equal to the number of spins."):
        create(_sys(['1H', '1H', '1H'], magnet=14.1), inter)


def test_a_complex_pair_of_damping_eigenvalues_is_judged_by_its_real_part():
    """Measured in R2025b: the pair -0.5 +/- 1i is refused and the pair 0.5 +/- 1i is accepted."""

    negative_pair = np.array([[-0.5, -1.0, 0.0], [1.0, -0.5, 0.0], [0.0, 0.0, 1.0]])
    with _raises_exactly("inter['damp_rate'] must have non-negative eigenvalues."):
        create(*_damp_deck(negative_pair))
    positive_pair = np.array([[0.5, -1.0, 0.0], [1.0, 0.5, 0.0], [0.0, 0.0, 1.0]])
    assert np.array_equal(create(*_damp_deck(positive_pair))['rlx']['damp_rate'], positive_pair)


def test_a_sparse_flux_rate_matrix_gives_the_dense_kinetics():
    """The sparse and the dense spelling of one flux matrix give one kinetics matrix, and it is not empty."""

    answers = []
    dense_flux = np.array([[-1.0, 1.0], [1.0, -1.0]])
    for flux in (dense_flux, sps.csc_matrix(dense_flux)):
        inter = {'chem': {'flux_rate': flux, 'flux_type': 'intermolecular'}}
        spin_system = create(_sys(['1H', '1H'], magnet=14.1), inter)
        spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
        answers.append(kinetics(spin_system).toarray())

    assert np.count_nonzero(answers[0]) > 0
    np.testing.assert_array_equal(answers[0], answers[1])


def _sparse_chem_deck(field, matrix):
    """Two protons in two subsystems, with an exchange or a flux matrix as given."""

    if field == 'rates':
        chem = {'parts': [[0], [1]], 'rates': matrix, 'concs': [1, 1]}
    else:
        chem = {'flux_rate': matrix, 'flux_type': 'intermolecular'}
    return _sys(['1H', '1H'], magnet=14.1), {'chem': chem}


@pytest.mark.parametrize('sparse_format', ['csc', 'csr', 'coo', 'lil', 'dok', 'dia'])
@pytest.mark.parametrize('field', ['rates', 'flux_rate'])
def test_a_real_sparse_matrix_is_accepted_in_every_format(field, sparse_format):
    """A format is scipy's storage, not a property of the matrix: each holds the one matrix the reference holds."""

    dense = np.array([[-1.0, 2.0], [1.0, -2.0]])
    spin_system = create(*_sparse_chem_deck(field, sps.csc_matrix(dense).asformat(sparse_format)))
    np.testing.assert_array_equal(spin_system['chem'][field].toarray(), dense)


@pytest.mark.parametrize('sparse_format', ['csc', 'csr', 'coo', 'lil', 'dok', 'dia'])
@pytest.mark.parametrize('field', ['rates', 'flux_rate'])
def test_a_complex_sparse_matrix_is_refused_in_every_format(field, sparse_format):
    """The columns of this matrix sum to zero, so only the realness clause can refuse it, as the reference's isreal."""

    dense = np.array([[-1.0 + 1.0j, 2.0], [1.0 - 1.0j, -2.0]])
    with _raises_exactly(f"inter['chem']['{field}'] must be a real square matrix."):
        create(*_sparse_chem_deck(field, sps.csc_matrix(dense).asformat(sparse_format)))


def test_the_disabled_pt_and_enabled_zte_report_lines_read_as_the_m_does(capsys):
    """create.m prints '> detection of non-interacting subspaces' and '> elimination of unpopulated states'."""

    sys_spec = _sys(['1H'], output='console')
    sys_spec['disable'] = ['pt']
    sys_spec['enable'] = ['greedy', 'zte']
    create(sys_spec, {})
    out = capsys.readouterr().out

    assert '         > detection of non-interacting subspaces\n' in out
    assert '         > elimination of unpopulated states\n' in out
    assert 'automatic' not in out

    # The lines of the two reports, in the order MATLAB R2025b printed them for the same request
    reported = [line.split('] ', 1)[-1].strip() for line in out.splitlines()]
    reported = [line for line in reported if line.startswith('> ') or 'the following functionality' in line]
    assert reported[:5] == [
        'WARNING: the following functionality is disabled by the user',
        '> detection of non-interacting subspaces',
        'WARNING: the following functionality is enabled by the user',
        '> elimination of unpopulated states',
        '> greedy parallelisation',
    ]


def test_the_zte_report_line_is_printed_only_when_zte_is_enabled(capsys):
    """Zero track elimination is reported among the enabled features, and not at all when it is not enabled."""

    sys_spec = _sys(['1H'], output='console')
    sys_spec['enable'] = ['greedy']
    sys_spec['disable'] = ['pt']
    create(sys_spec, {})
    out = capsys.readouterr().out

    assert 'the following functionality is enabled by the user' in out
    assert 'elimination of unpopulated states' not in out


class _GpuNamedBackend:
    """Stands in for the GPU backend as create() reads it: by its name."""

    name = 'gpu'


class _OneDeviceCupy:
    """Stands in for the cupy module as create()'s GPU block reads it, recording what the block does to the device."""

    def __init__(self, current_device=0):
        self.calls: list[tuple] = []
        self.current_device = current_device
        record = self.calls.append

        class Device:
            def __init__(self, device=None):
                self.id = current_device if device is None else device
                self.mem_info = (1 << 30, 2 << 30)

            def use(self):
                record(('use', self.id))

        pool = types.SimpleNamespace(free_all_blocks=lambda: record(('free_all_blocks',)))
        self.cuda = types.SimpleNamespace(
            Device=Device,
            runtime=types.SimpleNamespace(
                getDeviceCount=lambda: 2, getDeviceProperties=lambda device: {'name': b'stand-in device'}
            ),
        )
        self.get_default_memory_pool = lambda: pool
        self.get_default_pinned_memory_pool = lambda: pool


class _GpuStandIn(DeviceBackend):
    """The stand-in device backend under the GPU backend's name, which create() and backend_is_gpu() read."""

    name = 'gpu'


def _host_dense(value):
    """A host operand as a dense array, so that the device path multiplies dense device arrays."""

    return value.toarray() if sps.issparse(value) else np.asarray(value)


class TestTheBackendCreateLeaves:
    """MATLAB has no process backend: each site uploads only when its own spin system says 'gpu', a gpuArray stays one
    whatever spin system is created next, and create.m selects the device, the backend and the memory reset on the
    head node only (`create.m`'s `~isworkernode` guards). The package's backend is one setting for the process, and
    create() on the head node leaves it where it was for a spin system without 'gpu', so that an earlier GPU spin
    system's device arrays still compute; in a pool worker it leaves the device and the backend the pool gave it."""

    @pytest.fixture
    def recorded_backends(self, monkeypatch):
        """Every backend create() selects, without building one."""
        import spintropy.kernel.create as create_module

        selected: list[str] = []
        monkeypatch.setattr(create_module, 'set_backend', selected.append, raising=False)
        return selected

    def test_the_head_node_leaves_the_backend_for_a_spin_system_without_gpu(self, monkeypatch, recorded_backends):
        monkeypatch.setattr('spintropy.kernel.backend._active_backend', _GpuNamedBackend())
        create(*_small_deck())
        assert recorded_backends == []

    def test_a_worker_leaves_the_backend_it_was_given(self, monkeypatch, recorded_backends):
        monkeypatch.setenv('SPINTROPY_WORKER', '1')
        monkeypatch.setattr('spintropy.kernel.backend._active_backend', _GpuNamedBackend())
        create(*_small_deck())
        assert recorded_backends == []

    def test_under_the_cpu_backend_nothing_is_selected(self, monkeypatch, recorded_backends):
        from spintropy.kernel.backend import get_backend

        before = get_backend()
        create(*_small_deck())
        assert recorded_backends == []
        assert get_backend() is before

    def test_the_head_node_selects_the_device_resets_its_memory_and_selects_the_gpu(
        self, monkeypatch, recorded_backends
    ):
        fake_cupy = _OneDeviceCupy()
        monkeypatch.setitem(sys.modules, 'cupy', fake_cupy)
        spin_system = create(*_small_deck(enable=['gpu']))
        assert fake_cupy.calls == [('use', 0), ('free_all_blocks',), ('free_all_blocks',)]
        assert recorded_backends == ['gpu']
        assert spin_system['sys']['gpu_info']['device_id'] == 0

    def test_a_worker_keeps_its_device_its_memory_and_its_backend(self, monkeypatch, recorded_backends):
        monkeypatch.setenv('SPINTROPY_WORKER', '1')
        fake_cupy = _OneDeviceCupy(current_device=1)
        monkeypatch.setitem(sys.modules, 'cupy', fake_cupy)
        spin_system = create(*_small_deck(enable=['gpu']))
        assert fake_cupy.calls == []
        assert recorded_backends == []
        assert spin_system['sys']['gpu_info']['device_id'] == 1
        assert 'gpu' in spin_system['sys']['enable']

    @staticmethod
    def _steps_after_a_cpu_create(monkeypatch):
        """A GPU spin system steps a state onto the device, a spin system without 'gpu' is created on the head node,
        and the GPU spin system steps that device state again: the stepped state and the host answer."""
        from spintropy.kernel.backend import get_backend

        # The hamiltonian's loop runs in this process, where the stand-in backend is
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        spin_system = basis(
            create(*_small_deck(enable=['gpu'], output='hush')), {'formalism': 'sphten-liouv', 'approximation': 'none'}
        )
        generator = _host_dense(hamiltonian(assume(spin_system, 'nmr'))[0])
        rho = _host_dense(state(spin_system, 'Lz', 'all'))
        gpu_backend = get_backend()
        first = step(spin_system, generator, rho, 1e-3)

        # The spin system without 'gpu' leaves the backend that the device state needs
        create(*_small_deck(output='hush'))
        second = step(spin_system, generator, first, 1e-3)
        assert get_backend() is gpu_backend

        # The host answer, from the same spin system without 'gpu', under the CPU backend
        host_system = {**spin_system, 'sys': {**spin_system['sys'], 'enable': []}}
        monkeypatch.setattr('spintropy.kernel.backend._active_backend', NumpyBackend())
        host = step(host_system, generator, step(host_system, generator, rho, 1e-3), 1e-3)
        return first, second, host

    def test_an_earlier_gpu_spin_systems_device_state_still_steps(self, monkeypatch):
        """A switch to the CPU backend here would make the earlier GPU spin system's device state invisible to the
        backend, and its next step() would raise TypeError, on a GPU as here."""
        import spintropy.kernel.create as create_module

        # create() selects backends by name: the GPU one is the stand-in, the CPU one is real
        stand_in = _GpuStandIn()

        def select(name):
            monkeypatch.setattr(
                'spintropy.kernel.backend._active_backend', stand_in if name == 'gpu' else NumpyBackend()
            )

        monkeypatch.setattr(create_module, 'set_backend', select)
        monkeypatch.setitem(sys.modules, 'cupy', _OneDeviceCupy())
        first, second, host = self._steps_after_a_cpu_create(monkeypatch)
        assert isinstance(first, DeviceArray) and isinstance(second, DeviceArray)
        np.testing.assert_allclose(second.array, host, rtol=0, atol=1e-12 * np.abs(host).max())

    def test_on_cupy_an_earlier_gpu_spin_systems_device_state_still_steps(self, monkeypatch):
        """The same on a GPU, with CuPy's own backend selected by create(). Skipped where CuPy or a device is absent."""
        cupy = install_cupy_backend(monkeypatch)
        first, second, host = self._steps_after_a_cpu_create(monkeypatch)
        assert isinstance(first, cupy.ndarray) and isinstance(second, cupy.ndarray)
        np.testing.assert_allclose(second.get(), host, rtol=0, atol=1e-12 * np.abs(host).max())


# ---------------------------------------------------------------------------
# sys['parallel'] sets the width of the session pool that parfor() builds
#
# create.m, on the head node: without sys.parallel the default asks for
# the cores; a running Spinach pool is re-used whatever the new call asks for,
# its profile and NumWorkers recorded in spin_system.sys.parallel and reported;
# with none, the profile and the count asked for are absorbed and reported, the
# count is capped by the cluster's NumWorkers, and the pool is started. On a
# worker nothing is set up. parfor() builds its pool at the first parallel
# loop, so create() sets the width that pool is built with, the count capped
# by the CPUs, which poolsize() reports as poolsize.m reports the running pool's
# NumWorkers (DIV: 1cbfeb855aa93355b540a8, DIV: 915def9dbbf7f55a72fe68,
# DIV: 13de32de710447ad3feb82).
# 'local' is the process profile, any other profile is reported and served by
# process workers (DIV: 9d4d579dcb69b73945e21d), and the grumble refuses a
# malformed value, which create.m does not check (DIV: e07304b8cee976bd7669e5).
# ---------------------------------------------------------------------------

# The three refusals of a malformed sys['parallel']
PARALLEL_SHAPE_MESSAGE = "sys['parallel'] must be a list of two elements: a profile name and a number of workers."
PARALLEL_PROFILE_MESSAGE = "the first element of sys['parallel'] must be a character string."
PARALLEL_COUNT_MESSAGE = "the second element of sys['parallel'] must be a positive integer."

# create.m's report of a running pool, less the job identifier line: parfor()'s pool keeps no job records
REUSE_LINES = (
    'a running Spinach parallel pool found:',
    '         > parallel profile: processes',
    '         > worker processes: {width}',
    'WARNING - this pool will be re-used',
)


@pytest.fixture
def six_cpus(monkeypatch):
    """No session pool before the test or after it, and six CPUs, as os.sched_getaffinity reports them to
    poolsize() and to is_serial(), wherever the package counts them.

    Gives the parallel module, whose session state the tests read.
    """
    from spintropy.kernel.utilities import parallel

    parallel._shutdown_pool()
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(6)))
    yield parallel
    parallel._shutdown_pool()


def _parallel_deck(parallel_spec=None, output='hush'):
    """Two coupled protons, with sys['parallel'] set to the value given unless that is None."""

    sys_fields = {'output': output}
    if parallel_spec is not None:
        sys_fields['parallel'] = parallel_spec
    return _small_deck(**sys_fields)


def _report_lines(text):
    """The messages report() printed, each without the call-stack prefix in brackets before it."""

    return [line.split(' ]  ', 1)[1] for line in text.splitlines() if ' ]  ' in line]


def _pid_of_item(item):
    """A parfor body: the process that ran this item, after long enough for every worker to be handed some."""

    time.sleep(0.05)
    return os.getpid()


def _create_asking_for_one_worker(item, scratch):
    """A parfor body: create() given a worker count where the item runs; what it recorded and left behind there."""

    from spintropy import isworkernode

    spin_system = create(*_small_deck(scratch=scratch, parallel=['processes', 1]))
    return {
        'is_worker': isworkernode(),
        'recorded': 'parallel' in spin_system['sys'],
        'request': getattr(
            importlib.import_module('spintropy.kernel.utilities.poolsize'), '_REQUESTED_WIDTH', 'absent'
        ),
    }


def test_without_sys_parallel_the_width_is_the_cpus_and_follows_them(six_cpus, monkeypatch):
    """The default asks for no count: the CPUs are recorded, are poolsize() and the width, and follow the CPU set."""

    spin_system = create(*_parallel_deck())

    assert spin_system['sys']['parallel'] == ['processes', 6]
    assert poolsize() == six_cpus._pool_width() == 6

    # An affinity mask narrowed after create() still narrows the pool
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(3)))
    assert poolsize() == six_cpus._pool_width() == 3


@pytest.mark.parametrize('asked, width', [(1, 1), (3, 3), (6, 6), (240, 6)])
def test_the_width_is_the_worker_count_capped_by_the_cpus(six_cpus, asked, width):
    """min(N, CPUs), recorded as create.m records min(N, c.NumWorkers) after its cap, and reported by poolsize(),
    as poolsize.m reports the NumWorkers of the pool create.m starts."""

    spin_system = create(*_parallel_deck(['processes', asked]))

    assert spin_system['sys']['parallel'] == ['processes', width]
    assert poolsize() == six_cpus._pool_width() == width


@pytest.mark.parametrize(
    'parallel_spec',
    [['processes', 3.0], ['processes', np.int64(3)], ['processes', np.float64(3.0)], ('processes', 3)],
    ids=['float', 'numpy_integer', 'numpy_float', 'tuple'],
)
def test_a_whole_number_of_any_numeric_type_in_a_list_or_a_tuple_is_a_count(six_cpus, parallel_spec):
    """MATLAB's counts are doubles, so an integral float is a count, as a numpy integer and a tuple are."""

    spin_system = create(*_parallel_deck(parallel_spec))

    assert spin_system['sys']['parallel'] == ['processes', 3]
    assert six_cpus._pool_width() == 3


@pytest.mark.parametrize(
    'parallel_spec, requested', [(['processes', 240], '240'), (['processes', 3], '3'), (None, '6')], ids=str
)
def test_with_no_pool_running_the_profile_and_the_count_asked_for_are_reported(
    six_cpus, capsys, parallel_spec, requested
):
    """create.m reports the count asked for before it caps it; create() starts no pool, so it claims none."""

    create(*_parallel_deck(parallel_spec, output='console'))
    lines = _report_lines(capsys.readouterr().out)

    at = lines.index('         > parallel profile:  processes')
    assert lines[at + 1] == '         > workers requested: ' + requested
    assert [line for line in lines if 'starting a parallel pool' in line] == []
    assert REUSE_LINES[0] not in lines


def test_two_creates_before_the_first_loop_leave_the_second_ones_width(six_cpus):
    """No pool is running until a loop builds one, so each create() before then sets the width again."""

    widths = []
    for parallel_spec in (['processes', 2], ['processes', 4], None, ['processes', 3]):
        create(*_parallel_deck(parallel_spec))
        widths.append(six_cpus._pool_width())

    assert widths == [2, 4, 6, 3]


@needs_a_pool
def test_a_running_pool_is_reused_whatever_a_later_create_asks_for(six_cpus, capsys):
    """As in create.m: the pool's width is recorded and reported, the new count is discarded, the pool is kept."""

    from spintropy import parfor

    create(*_parallel_deck(['processes', 2]))
    first = set(parfor(_pid_of_item, range(8), serial=False))
    pool = six_cpus._POOL
    capsys.readouterr()

    for parallel_spec in (['processes', 5], None, ['local', 1], ['processes', 1], ['cluster', 4]):
        spin_system = create(*_parallel_deck(parallel_spec, output='console'))
        lines = _report_lines(capsys.readouterr().out)

        # The four lines, in create.m's order, and nothing about a new pool or a profile
        at = lines.index(REUSE_LINES[0])
        assert lines[at : at + 4] == [line.format(width=2) for line in REUSE_LINES], parallel_spec
        assert [line for line in lines if 'workers requested' in line or 'not available' in line] == []
        assert spin_system['sys']['parallel'] == ['processes', 2]
        assert poolsize() == six_cpus._pool_width() == 2

    # The next loop runs on the same two workers of the same pool
    second = set(parfor(_pid_of_item, range(8), serial=False))
    assert len(first) == 2 and os.getpid() not in first
    assert second == first
    assert six_cpus._POOL is pool


def test_local_is_the_process_profile(six_cpus, capsys):
    """MATLAB's older name of the process profile: no warning, and its count is the width."""

    spin_system = create(*_parallel_deck(['local', 3], output='console'))
    lines = _report_lines(capsys.readouterr().out)

    assert spin_system['sys']['parallel'] == ['processes', 3]
    assert six_cpus._pool_width() == 3
    assert [line for line in lines if line.startswith('WARNING') and 'profile' in line] == []
    assert '         > parallel profile:  processes' in lines


def test_another_profile_is_reported_and_served_by_its_count_of_process_workers(six_cpus, capsys):
    """Only a process pool exists here: one line names the profile, and the count is still honoured."""

    spin_system = create(*_parallel_deck(['HPC_cluster_2', 4], output='console'))
    lines = _report_lines(capsys.readouterr().out)

    named = [line for line in lines if 'HPC_cluster_2' in line]
    assert len(named) == 1
    assert named[0].startswith('WARNING') and "'HPC_cluster_2'" in named[0]
    assert spin_system['sys']['parallel'] == ['processes', 4]
    assert six_cpus._pool_width() == 4


def test_create_on_a_worker_sets_no_width_and_records_none(six_cpus, monkeypatch):
    """As in create.m, a worker strips the fields and sets nothing up, so the client's width stands."""

    create(*_parallel_deck(['processes', 3]))

    with monkeypatch.context() as on_a_worker:
        on_a_worker.setenv('SPINTROPY_WORKER', '1')
        spin_system = create(*_parallel_deck(['processes', 2]))

    assert 'parallel' not in spin_system['sys']
    assert six_cpus._pool_width() == 3


@needs_a_pool
def test_create_on_a_pool_worker_leaves_that_worker_no_count(isolated_cache):
    """The same in real workers: a count given there is neither recorded nor kept."""

    from spintropy import parfor

    scratch = isolated_cache / 'scratch'
    scratch.mkdir()

    results = parfor(_create_asking_for_one_worker, range(2), (str(scratch),), serial=False)

    # A run in which no worker built anything says nothing about workers
    assert [result['is_worker'] for result in results] == [True, True]
    assert [result['recorded'] for result in results] == [False, False]
    assert [result['request'] for result in results] == [None, None]


@needs_a_pool
def test_a_width_of_one_runs_every_loop_in_the_client(six_cpus):
    """MATLAB runs a one-worker pool; here a width of one is the serial path, in this process, with no pool."""

    from spintropy import parfor

    create(*_parallel_deck(['processes', 1]))

    assert parfor(_pid_of_item, range(4), serial=False) == [os.getpid()] * 4
    assert six_cpus._POOL is None


@pytest.mark.parametrize(
    'parallel_spec, message',
    [
        ('processes', PARALLEL_SHAPE_MESSAGE),
        ({'processes': 2}, PARALLEL_SHAPE_MESSAGE),
        (4, PARALLEL_SHAPE_MESSAGE),
        ([], PARALLEL_SHAPE_MESSAGE),
        (['processes'], PARALLEL_SHAPE_MESSAGE),
        (['processes', 2, 'greedy'], PARALLEL_SHAPE_MESSAGE),
        ([4, 'processes'], PARALLEL_PROFILE_MESSAGE),
        ([None, 2], PARALLEL_PROFILE_MESSAGE),
        (['processes', 0], PARALLEL_COUNT_MESSAGE),
        (['processes', -1], PARALLEL_COUNT_MESSAGE),
        (['processes', -2.0], PARALLEL_COUNT_MESSAGE),
        (['processes', 2.5], PARALLEL_COUNT_MESSAGE),
        (['processes', '2'], PARALLEL_COUNT_MESSAGE),
        (['processes', None], PARALLEL_COUNT_MESSAGE),
        (['processes', True], PARALLEL_COUNT_MESSAGE),
        (['processes', np.True_], PARALLEL_COUNT_MESSAGE),
        (['processes', np.nan], PARALLEL_COUNT_MESSAGE),
        (['processes', np.inf], PARALLEL_COUNT_MESSAGE),
        (['processes', 2 + 0j], PARALLEL_COUNT_MESSAGE),
        (['processes', [2]], PARALLEL_COUNT_MESSAGE),
    ],
    ids=[
        'string',
        'dict',
        'number',
        'empty',
        'one_element',
        'three_elements',
        'numeric_profile',
        'none_profile',
        'zero',
        'negative',
        'negative_float',
        'fractional',
        'text_count',
        'none_count',
        'bool_count',
        'numpy_bool_count',
        'nan_count',
        'infinite_count',
        'complex_count',
        'list_count',
    ],
)
def test_a_malformed_parallel_specification_is_refused(six_cpus, parallel_spec, message):
    """The refusal comes from the grumble, before anything is set: the width is untouched."""

    with _raises_exactly(message):
        create(*_parallel_deck(parallel_spec))

    assert importlib.import_module('spintropy.kernel.utilities.poolsize')._REQUESTED_WIDTH is None
