"""Tests for the bosonic mode block of kernel/hamiltonian.py.

`hamiltonian.m`'s bosonic mode block, from "Process bosonic mode terms" to its
closing `end`, adds 465 lines of term generation that run *after* `clean_up`,
*outside* `if compute_aniso`, and *after* the cache early return. None
of that is visible from the outside: a system whose mode block never executes
still returns a Hamiltonian of the right size, the right sparsity pattern for
the spin part, and no error at all. So every test below asserts a POSITIVE
consequence of the block -- an operator that must be present with a specific
coefficient -- rather than the absence of an exception. Deleting the block
turns most of this file red; a test that merely called `hamiltonian()` on a
bosonic system would stay green.

Where the expected Hamiltonian is written out it is assembled from the package's
`operator()` at the operator specs and prefactors the `.m` names, so the
assertion is a statement about `hamiltonian.m` and not a snapshot of whatever
`hamiltonian()` happens to produce. Three properties make that exact rather than
approximate:

- `sys.magnet=0` makes every `basefrqs` zero, which removes the spin Zeeman
  terms entirely and leaves the mode terms alone in `H`;
- under `labframe` `mode_refs` is all-zero (`hamiltonian.m` initialises it with
  `mode_refs=zeros(...)` and the `offset` branch is skipped), so the mode energy
  is exactly `2*pi*frqs`;
- under `cavity` a spin with no chemical shift contributes nothing, because
  `create.m` sets `zeeman.matrix{n}=eye(3)*basefrqs(n)` and the `secular`
  branch subtracts `basefrqs(n)` straight back off.

Two MATLAB oracles are used, and both were measured rather than reasoned:

1. `mode_quads` and `spin_facts`, the last two subfunctions of `hamiltonian.m`,
   cannot be called from outside it, so they were EXTRACTED byte for byte, at
   Spinach `b7c40ad1`, into standalone `.m` files and called directly. Neither
   subfunction has changed a character since. Extraction rather than
   transcription is the point: a hand-copied probe could reproduce a misreading
   of the `.m`, an extracted one cannot. The tables below are that run's
   output; `create()` was not on the path.

2. The index base of every report and error string. `hamiltonian.m` prints
   1-based particle indices, and so does `hamiltonian()`, at every site that
   names a mode or a spin. The message assertions below pin the mode numbers,
   and the last section of the file pins the spin numbers of the Zeeman, NQI,
   bilinear coupling and giant-spin blocks against the lines `hamiltonian.m`
   printed in MATLAB R2025b for the same systems.

Coverage: the mode energy, anharmonicity, exchange, cross-Kerr, longitudinal,
dispersive and modulation channels; the `offset` connectivity graph and its
carrier check; the two factor-expansion helpers; the `ham_cache` key; and the
spin numbers printed by the Zeeman, NQI, bilinear coupling and giant-spin
blocks. NOT covered: agreement with MATLAB on a whole simulation, which is the
corpus's job -- and no corpus example reaches the modulation channels at all.

**The giant spin in the cache key.** `inter.giant` is in the `ham_cache` key,
fifth in both branches. The key tests below pin its place and prove that it
separates a full and a Zeeman-only giant spin, and two coefficient sets, whose
first four key items are identical. In the modes branch they prove that it
separates two coefficient sets and two strength lists, whose other seven key
items are identical. They spy on the key rather than on a cache
hit, because `hamiltonian()` writes a record only for a build over 0.1 s
(`BUG: 7afe63433fa091779c8bac`), so a hit is timing-dependent and the key is not.

**The policy in the cache key.** The key is hashed a second time with
`tols.liouv_zero`, `tols.small_matrix`, `tols.dense_matrix` and whether
`'clean-up'` is disabled. Those tests replace the module's clock, so that every
build writes its record, and check the answers the store serves: against what
MATLAB R2025b returned for the same five calls, and against each policy's own
uncached build.
"""

from __future__ import annotations

import copy
import io

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, hamiltonian, md5_hash, operator
from spintropy.kernel.hamiltonian import _mode_quads, _spin_facts

# report() writes '[' + a 50-character call stack + ' ]  ' before every payload
REPORT_PREFIX = 55

# hamiltonian.m's mode_quads subfunction, measured by calling the extracted subfunction
MATLAB_MODE_QUADS = {
    (1, 2, 2): ([['C'], ['A']], [[2], [2]], [0.70710678118654757, 0.70710678118654757]),
    (2, 2, 2): ([['CC'], ['CA'], ['AC'], ['AA']], [[2], [2], [2], [2]], [0.25, 0.25, 0.25, 0.25]),
    (2, 2, 3): (
        [['C', 'C'], ['C', 'A'], ['A', 'C'], ['A', 'A']],
        [[2, 3], [2, 3], [2, 3], [2, 3]],
        [0.5, 0.5, 0.5, 0.5],
    ),
}

# hamiltonian.m's spin_facts subfunction, the effective field branch, on dblock=[1 2 3], ns=2, ps=5
MATLAB_SPIN_FACTS_FIELD = (
    [['L+'], ['L-'], ['Lz']],
    [[2], [2], [2]],
    [0.5 - 1j, 0.5 + 1j, 3 + 0j],
)

# The same-spin branch, on the traceless symmetric [1 2 3; 2 4 5; 3 5 -5], ns=ps=2
MATLAB_SPIN_FACTS_SAME = (
    [['T2,+2'], ['T2,+1'], ['T2,0'], ['T2,-1'], ['T2,-2']],
    [[2], [2], [2], [2], [2]],
    [-1.5 - 2j, -3 + 5j, -6.123724356957946 + 0j, 3 + 5j, -1.5 + 2j],
)

# The bilinear branch, on the general [1 2 3; 4 5 6; 7 8 9], ns=1, ps=3
MATLAB_SPIN_FACTS_BILINEAR = (
    [
        ['L+', 'L+'],
        ['L+', 'L-'],
        ['L+', 'Lz'],
        ['L-', 'L+'],
        ['L-', 'L-'],
        ['L-', 'Lz'],
        ['Lz', 'L+'],
        ['Lz', 'L-'],
        ['Lz', 'Lz'],
    ],
    [[1, 3]] * 9,
    [
        -1 - 1.5j,
        1.5 - 0.5j,
        1.5 - 3j,
        1.5 + 0.5j,
        -1 + 1.5j,
        1.5 + 3j,
        3.5 - 4j,
        3.5 + 4j,
        9 + 0j,
    ],
)


def grid(nspins: int) -> list[list[None]]:
    """An empty nspins x nspins cell array, the shape every coupling channel takes."""

    return [[None] * nspins for _ in range(nspins)]


def build(isotopes, modes, magnet=0.0, formalism='zeeman-hilb', sys_extra=None):
    """A spin system with bosonic modes, through create() and basis().

    Reading create()'s absorbed arrays rather than hand-writing inter['modes']
    is deliberate: the block under test consumes the post-cutoff, 2*pi-scaled
    tables, and a hand-built fixture would silently skip both conversions.
    """

    sys_in = {'magnet': magnet, 'isotopes': list(isotopes), 'output': 'hush'}
    sys_in.update(sys_extra or {})
    spin_system = create(sys_in, {'modes': modes})
    return basis(spin_system, {'formalism': formalism, 'approximation': 'none'})


def build_h(spin_system, assumptions='labframe', sink=None, compute_aniso=True):
    """assume() then hamiltonian(), with report output optionally captured."""

    assumed = assume(spin_system, assumptions)
    if sink is not None:
        assumed['sys']['output'] = sink

    # hamiltonian() returns the same pair whatever compute_aniso is
    h, _ = hamiltonian(assumed, 'comm', compute_aniso)
    return h


def dense(matrix) -> np.ndarray:
    """A dense array from whatever hamiltonian() or operator() returned."""

    return np.asarray(matrix.todense()) if sps.issparse(matrix) else np.asarray(matrix)


def assert_matches(built, expected, tol=1e-13):
    """Element-for-element agreement, relative to the largest element of the expectation."""

    built, expected = dense(built), dense(expected)
    scale = np.abs(expected).max()
    assert scale > 0, 'the expected Hamiltonian is all zero, so this asserts nothing'
    assert np.abs(built - expected).max() <= tol * scale


def lines(sink) -> list[str]:
    """The report payloads, with report's fixed-width call-stack prefix stripped."""

    payloads = []
    for line in sink.getvalue().splitlines():
        assert line[0] == '[', 'report no longer opens its prefix with a bracket'
        assert line[REPORT_PREFIX - 4 : REPORT_PREFIX] == ' ]  ', 'report prefix width changed'
        payloads.append(line[REPORT_PREFIX:])

    return payloads


# ---------------------------------------------------------------------------
# Mode energy: hamiltonian.m, the "Process mode energy terms" block
# ---------------------------------------------------------------------------


def test_mode_only_labframe_energy_term():
    """THE anti-skip test. One C5 mode, no spins: H is the mode energy or it is zero.

    hamiltonian.m's mode energy block adds omega*N with omega=2*pi*frqs and mode_refs zero
    under labframe. There is nothing else in this system, so a skipped block
    leaves H identically zero and this fails on the first assertion.
    """

    spin_system = build(['C5'], {'frqs': [5e9]})
    built = dense(build_h(spin_system))

    assert np.abs(built).max() > 0, 'the mode energy term is missing entirely'
    assert_matches(built, 2 * np.pi * 5e9 * operator(spin_system, ['N'], [0], 'comm'))


def test_mode_energy_is_added_outside_the_compute_aniso_gate():
    """hamiltonian.m's "Process bosonic mode terms" sits at function-body indent, not inside `if compute_aniso`.

    The giant-spin block above it IS inside that gate, so an implementation that copied its
    placement would drop every mode term from an isotropic-only call -- silently,
    because compute_aniso=False is the fast path a great many contexts take.
    """

    spin_system = build(['C5'], {'frqs': [5e9]})
    isotropic_only = build_h(spin_system, compute_aniso=False)

    assert_matches(isotropic_only, 2 * np.pi * 5e9 * operator(spin_system, ['N'], [0], 'comm'))


def test_mode_energy_reports_its_frequency_in_hertz():
    """The two energy-term reports in hamiltonian.m, and the mode index is 1-based."""

    sink = io.StringIO()
    build_h(build(['C5'], {'frqs': [5e9]}), sink=sink)
    printed = lines(sink)

    assert 'energy term for bosonic mode 1...' in printed
    assert '           (N) x 5000000000 Hz' in printed


def test_missing_mode_strength_raises():
    """hamiltonian.m's missing-strength check. assume() writes strength; without it the block refuses.

    The strength dict is deleted after assume() rather than the call being
    skipped, because skipping assume() entirely trips the FILE-level assumption
    check first and never reaches the mode block.
    """

    spin_system = assume(build(['C5'], {'frqs': [5e9]}), 'labframe')
    del spin_system['inter']['modes']['strength']

    with pytest.raises(ValueError, match='mode assumption information is missing, run assume'):
        hamiltonian(spin_system, 'comm')


def test_unknown_energy_strength_raises_without_a_trailing_period():
    """The energy block's `otherwise` error. Every `otherwise` message in the block ends bare, unlike the reports."""

    spin_system = assume(build(['C5'], {'frqs': [5e9]}), 'labframe')
    spin_system['inter']['modes']['strength']['frqs'] = 'no-such-strength'

    with pytest.raises(ValueError) as excinfo:
        hamiltonian(spin_system, 'comm')

    assert str(excinfo.value) == 'unknown strength specification for the energy of mode 1'


def test_ignored_energy_reports_and_adds_nothing():
    """The energy block's 'ignore' report. Reachable only by mutating strength between assume() and here."""

    spin_system = assume(build(['C5'], {'frqs': [5e9]}), 'labframe')
    spin_system['inter']['modes']['strength']['frqs'] = 'ignore'
    sink = io.StringIO()
    spin_system['sys']['output'] = sink

    built, _ = hamiltonian(spin_system, 'comm')

    assert np.abs(dense(built)).max() == 0
    assert 'energy term ignored for bosonic mode 1.' in lines(sink)


# ---------------------------------------------------------------------------
# Anharmonicity: hamiltonian.m, the "Process mode anharmonicity terms" block
# ---------------------------------------------------------------------------


def test_anharmonicity_carries_the_one_half_here_not_in_create():
    """hamiltonian.m's anharmonicity term is `(modes.anharms(k)/2)*operator(...,{'CCAA'},...)`.

    create() stores 2*pi*anharms unscaled, so an implementation that moved the 1/2 into create()
    would be wrong by a factor of two here and correct nowhere.
    """

    alpha = 2 * np.pi * (-3e8)
    spin_system = build(['C5'], {'frqs': [5e9], 'anharms': [-3e8]})

    expected = 2 * np.pi * 5e9 * operator(spin_system, ['N'], [0], 'comm') + (alpha / 2) * operator(
        spin_system, ['CCAA'], [0], 'comm'
    )
    assert_matches(build_h(spin_system), expected)


def test_insignificant_anharmonicity_is_silent():
    """The anharmonicity block puts the significance test OUTSIDE the switch, alone among the channels.

    So a below-threshold anharmonicity produces no term AND no `ignore` report
    AND no `otherwise` error -- even when the strength is nonsense.
    """

    spin_system = assume(build(['C5'], {'frqs': [5e9], 'anharms': [1e-12]}), 'labframe')
    spin_system['inter']['modes']['strength']['anharms'] = 'no-such-strength'
    sink = io.StringIO()
    spin_system['sys']['output'] = sink

    built, _ = hamiltonian(spin_system, 'comm')

    assert_matches(built, 2 * np.pi * 5e9 * operator(spin_system, ['N'], [0], 'comm'))
    assert not [line for line in lines(sink) if 'anharmonicity' in line]


# ---------------------------------------------------------------------------
# Exchange: hamiltonian.m, the "Process exchange coupling terms" block
# ---------------------------------------------------------------------------


def jc_system(magnet=0.33, isotopes=('E', 'C3'), coupling=1e6):
    """A one-spin, one-mode Jaynes-Cummings pair with a single exchange coupling."""

    exchange = grid(2)
    exchange[0][1] = coupling
    return build(isotopes, {'frqs': [None, 5e9], 'exchange': exchange}, magnet=magnet)


def test_cavity_keeps_only_the_co_rotating_pair():
    """hamiltonian.m's Jaynes-Cummings branch under 'rwa', and the mode energy offset by the spin carrier.

    One assertion covering the whole cavity path: the mode energy is detuned by
    |basefrqs| and exactly one of the two Jaynes-Cummings pairs survives. With
    an electron at a positive basefrqs the `else` branch of `basefrqs(ss)<0`
    fires, so the co-rotating pair is {'A','C'}.
    """

    spin_system = jc_system()
    carrier = abs(spin_system['inter']['basefrqs'][0])
    assert carrier > 0, 'the electron carrier is zero, so this asserts nothing about the offset'

    coupling = 2 * np.pi * 1e6
    expected = (2 * np.pi * 5e9 - carrier) * operator(spin_system, ['N'], [1], 'comm') + coupling * (
        operator(spin_system, ['L+', 'A'], [0, 1], 'comm') + operator(spin_system, ['L-', 'C'], [0, 1], 'comm')
    )
    assert_matches(build_h(spin_system, 'cavity'), expected)


def test_labframe_adds_the_counter_rotating_pair_on_top():
    """hamiltonian.m's `if ~strcmp(mstr.exchange,'rwa')` block fires for 'strong' and 'nonelec' but not 'rwa'.

    The comparison is against the same system with the exchange entry removed,
    so the electron Zeeman term and the mode energy cancel and what is left is
    exactly the four exchange operators.
    """

    with_coupling = jc_system()
    without = build(['E', 'C3'], {'frqs': [None, 5e9]}, magnet=0.33)

    coupling = 2 * np.pi * 1e6
    expected = coupling * (
        operator(with_coupling, ['L+', 'A'], [0, 1], 'comm')
        + operator(with_coupling, ['L-', 'C'], [0, 1], 'comm')
        + operator(with_coupling, ['L+', 'C'], [0, 1], 'comm')
        + operator(with_coupling, ['L-', 'A'], [0, 1], 'comm')
    )
    assert_matches(dense(build_h(with_coupling)) - dense(build_h(without)), expected)


def test_jaynes_cummings_sign_branch_follows_the_spin_carrier():
    """hamiltonian.m's co-rotating branch test is a strict `basefrqs(ss)<0`, and it decides which half survives.

    A proton has a positive gamma and therefore a NEGATIVE basefrqs, which takes
    the `if`; the electron above takes the `else`. Under the RWA the two choices
    keep disjoint operator pairs, so getting the branch backwards keeps entirely
    the wrong half with no error anywhere.
    """

    spin_system = jc_system(magnet=14.1, isotopes=('1H', 'C3'))
    carrier = spin_system['inter']['basefrqs'][0]
    assert carrier < 0, 'the proton carrier is not negative, so the two branches are not distinguished'

    coupling = 2 * np.pi * 1e6
    expected = (2 * np.pi * 5e9 - abs(carrier)) * operator(spin_system, ['N'], [1], 'comm') + coupling * (
        operator(spin_system, ['L+', 'C'], [0, 1], 'comm') + operator(spin_system, ['L-', 'A'], [0, 1], 'comm')
    )
    assert_matches(build_h(spin_system, 'cavity'), expected)


def test_mode_mode_exchange_is_flip_flop_plus_counter_rotating():
    """hamiltonian.m's mode-mode exchange: {'C','A'}+{'A','C'} always, {'C','C'}+{'A','A'} unless RWA."""

    exchange = grid(2)
    exchange[0][1] = 1e6
    spin_system = build(['C3', 'C3'], {'frqs': [5e9, 7e9], 'exchange': exchange})

    coupling = 2 * np.pi * 1e6
    expected = (
        2 * np.pi * 5e9 * operator(spin_system, ['N'], [0], 'comm')
        + 2 * np.pi * 7e9 * operator(spin_system, ['N'], [1], 'comm')
        + coupling
        * (operator(spin_system, ['C', 'A'], [0, 1], 'comm') + operator(spin_system, ['A', 'C'], [0, 1], 'comm'))
        + coupling
        * (operator(spin_system, ['C', 'C'], [0, 1], 'comm') + operator(spin_system, ['A', 'A'], [0, 1], 'comm'))
    )
    assert_matches(build_h(spin_system), expected)


def test_nonelec_skips_electron_mode_exchange():
    """hamiltonian.m's 'nonelec' test: under spin-phonon an electron-mode exchange is dropped.

    The report names xr,xc -- the raw pair indices -- and not ss,ms, which is the
    one place in the channel where the two orderings differ observably.
    """

    sink = io.StringIO()
    with_coupling = jc_system()
    without = build(['E', 'C3'], {'frqs': [None, 5e9]}, magnet=0.33)

    built = build_h(with_coupling, 'spin-phonon', sink=sink)

    assert_matches(built, build_h(without, 'spin-phonon'))
    assert 'exchange coupling ignored for particles 1,2.' in lines(sink)


def test_nonelec_keeps_nucleus_mode_exchange():
    """The other side of hamiltonian.m's 'nonelec' test: only an 'E' partner is dropped.

    Without this the previous test passes just as well against a spin-phonon
    branch that dropped every exchange coupling it saw.
    """

    with_coupling = jc_system(magnet=14.1, isotopes=('1H', 'C3'))
    without = build(['1H', 'C3'], {'frqs': [None, 5e9]}, magnet=14.1)

    difference = dense(build_h(with_coupling, 'spin-phonon')) - dense(build_h(without, 'spin-phonon'))
    assert np.abs(difference).max() > 0


# ---------------------------------------------------------------------------
# Cross-Kerr, longitudinal and dispersive: hamiltonian.m, the "Process cross-Kerr coupling terms",
# "Process longitudinal coupling terms" and "Process dispersive coupling terms" blocks
# ---------------------------------------------------------------------------


def test_cross_kerr_is_a_bare_number_operator_product():
    """hamiltonian.m's cross-Kerr term: prefactor xj, no 1/2 and no 1/sqrt(2). Zero corpus examples reach it."""

    kerr = grid(2)
    kerr[0][1] = 1e6
    spin_system = build(['C3', 'C3'], {'frqs': [5e9, 7e9], 'kerr': kerr})

    expected = (
        2 * np.pi * 5e9 * operator(spin_system, ['N'], [0], 'comm')
        + 2 * np.pi * 7e9 * operator(spin_system, ['N'], [1], 'comm')
        + 2 * np.pi * 1e6 * operator(spin_system, ['N', 'N'], [0, 1], 'comm')
    )
    assert_matches(build_h(spin_system), expected)


def test_radiation_pressure_carries_one_over_sqrt_two_and_is_mode_first():
    """The mode-mode longitudinal term. The 1/sqrt(2) is the (a+a')/sqrt(2) quadrature normalisation of create.m.

    A bare xj disagrees by exactly that factor on every longitudinal system. The operands are
    {'N','C'} on {xr,xc}: the FIRST index supplies the number operator.
    """

    longitudinal = grid(2)
    longitudinal[0][1] = 1e6
    spin_system = build(['C3', 'C3'], {'frqs': [5e9, 7e9], 'longitudinal': longitudinal})

    coupling = 2 * np.pi * 1e6
    expected = (
        2 * np.pi * 5e9 * operator(spin_system, ['N'], [0], 'comm')
        + 2 * np.pi * 7e9 * operator(spin_system, ['N'], [1], 'comm')
        + (coupling / np.sqrt(2))
        * (operator(spin_system, ['N', 'C'], [0, 1], 'comm') + operator(spin_system, ['N', 'A'], [0, 1], 'comm'))
    )
    assert_matches(build_h(spin_system), expected)


def test_spin_mode_longitudinal_is_spin_first():
    """The spin-mode longitudinal term is {'Lz','C'} on {ss,ms}, the operand order opposite to the mode-mode one.

    The asymmetry is why create.m forbids declaring both {n,k} and {k,n} rather
    than symmetrising, so an implementation that used one ordering for both would be wrong
    in half the systems and would never raise.
    """

    longitudinal = grid(2)
    longitudinal[0][1] = 1e6
    spin_system = build(['1H', 'C3'], {'frqs': [None, 5e9], 'longitudinal': longitudinal})

    coupling = 2 * np.pi * 1e6
    expected = 2 * np.pi * 5e9 * operator(spin_system, ['N'], [1], 'comm') + (coupling / np.sqrt(2)) * (
        operator(spin_system, ['Lz', 'C'], [0, 1], 'comm') + operator(spin_system, ['Lz', 'A'], [0, 1], 'comm')
    )
    assert_matches(build_h(spin_system), expected)


def test_dispersive_is_a_bare_lz_number_product():
    """hamiltonian.m's dispersive term: xj*{'Lz','N'} on {ss,ms}, no 1/sqrt(2) -- N is not a quadrature."""

    dispersive = grid(2)
    dispersive[0][1] = 1e6
    spin_system = build(['1H', 'C3'], {'frqs': [None, 5e9], 'dispersive': dispersive})

    expected = 2 * np.pi * 5e9 * operator(spin_system, ['N'], [1], 'comm') + 2 * np.pi * 1e6 * operator(
        spin_system, ['Lz', 'N'], [0, 1], 'comm'
    )
    assert_matches(build_h(spin_system), expected)


# ---------------------------------------------------------------------------
# The 'offset' connectivity graph: hamiltonian.m, the "Decide mode energy reference frequencies" block
# ---------------------------------------------------------------------------


def test_carrier_disagreement_raises():
    """hamiltonian.m's carrier-agreement error, and its threshold is RELATIVE where the block's others are absolute."""

    exchange = grid(2)
    exchange[0][1] = 1e6
    spin_system = build(
        ['1H', 'C3'],
        {'frqs': [None, 5e6], 'carriers': [None, 1e9], 'exchange': exchange},
        magnet=14.1,
    )

    with pytest.raises(ValueError, match=r'bosonic mode 2 declares a carrier of 1000000000 Hz'):
        build_h(spin_system, 'cavity')


def spin_carrier_hz(isotopes, magnet):
    """The magnitude of the first spin's basefrqs, in Hz -- what modes.carriers has to declare.

    Read off create()'s own basefrqs rather than recomputed from a gamma table,
    because hamiltonian.m's carrier-agreement error compares the
    two to a RELATIVE liouv_zero and a transcribed gamma would drift into it.
    """

    probe = build(isotopes, {'frqs': [None, 1e6]}, magnet=magnet)
    return abs(probe['inter']['basefrqs'][0]) / (2 * np.pi)


def test_a_declared_carrier_is_not_subtracted_a_second_time():
    """hamiltonian.m's mode_refs assignment skips carrier-declared modes.

    create.m makes modes.frqs a DETUNING the moment modes.carriers is
    declared, so a mode declaring the connected spin's carrier with a 50 MHz
    detuning must give exactly the Hamiltonian of a mode declared at the full
    laboratory frequency with no carrier: the first keeps mode_refs zero and
    passes its detuning through, the second has omega_ref subtracted off it.

    Writing mode_refs for every mode in a spin-containing subgraph would take
    the reference off the first system twice and put its mode a whole carrier
    away. KEEP: 99c4d35c5618b878f2e4e1.
    """

    exchange = grid(2)
    exchange[0][1] = 1e6
    carrier = spin_carrier_hz(['1H', 'C3'], 14.1)

    declared = build(
        ['1H', 'C3'],
        {'frqs': [None, 5e7], 'carriers': [None, carrier], 'exchange': exchange},
        magnet=14.1,
    )
    at_lab_frq = build(['1H', 'C3'], {'frqs': [None, carrier + 5e7], 'exchange': exchange}, magnet=14.1)

    assert_matches(build_h(declared, 'cavity'), build_h(at_lab_frq, 'cavity'))


def test_a_carrier_declared_mode_on_resonance_reports_and_adds_nothing():
    """The energy block's report gate is (mode_refs(k)~=0)||(modes.carriers(k)>0).

    A mode sitting exactly on its own declared carrier has mode_refs zero
    AND omega zero, so the narrower gate `elseif mode_refs(k)~=0` would
    swallow the message and report nothing at all about the mode.

    The expectation is the exchange channel alone: the mode energy is exactly
    zero and the 1H Zeeman term is exactly zero under `cavity`, so anything the
    energy branch adds shows up here rather than hiding under a tolerance.
    """

    sink = io.StringIO()
    exchange = grid(2)
    exchange[0][1] = 1e6
    carrier = spin_carrier_hz(['1H', 'C3'], 14.1)

    declared = build(
        ['1H', 'C3'],
        {'frqs': [None, 0.0], 'carriers': [None, carrier], 'exchange': exchange},
        magnet=14.1,
    )

    built = build_h(declared, 'cavity', sink=sink)

    # basefrqs is negative for 1H, so hamiltonian.m's Jaynes-Cummings branch takes the
    # (L+Cr+L-An) branch and cavity's 'rwa' drops the counter-rotating half.
    coupling = 2 * np.pi * 1e6
    expected = coupling * (
        operator(declared, ['L+', 'C'], [0, 1], 'comm') + operator(declared, ['L-', 'A'], [0, 1], 'comm')
    )
    assert_matches(built, expected)
    assert 'bosonic mode 2 is on resonance with its carrier.' in lines(sink)
    assert not [line for line in lines(sink) if line.startswith('energy term for bosonic mode')]


def test_a_mode_with_no_connected_spin_stays_at_its_laboratory_frequency():
    """hamiltonian.m's stray-mode warning. mode_refs stays zero and the WARNING names the frequency in Hz."""

    sink = io.StringIO()
    spin_system = build(['1H', 'C3'], {'frqs': [None, 5e9]}, magnet=14.1)

    built = build_h(spin_system, 'cavity', sink=sink)

    assert_matches(built, 2 * np.pi * 5e9 * operator(spin_system, ['N'], [1], 'comm'))
    assert (
        'WARNING - bosonic mode 2 has no carrier reference, '
        'it stays at its laboratory frequency of 5000000000 Hz.' in lines(sink)
    )


def chain(second_channel):
    """A 1H-C3-C3 chain: exchange links the spin to mode 2, *second_channel* links mode 2 to mode 3.

    Mode 3 touches no spin directly, so it inherits the carrier reference only if
    the second channel is read into hamiltonian.m's connectivity graph.
    """

    exchange = grid(3)
    exchange[0][1] = 1e6
    modes = {'frqs': [None, 5e9, 7e9], 'exchange': exchange}

    if second_channel == 'kerr':
        cells = grid(3)
        cells[1][2] = 2e6
        modes['kerr'] = cells

    elif second_channel == 'longitudinal':
        cells = grid(3)
        cells[1][2] = 2e6
        modes['longitudinal'] = cells

    elif second_channel == 'coupling_mod':
        cells = grid(3)
        second_order = grid(3)
        second_order[0][0] = 1e-30 * np.eye(3)
        cells[1][2] = [None, second_order]
        modes['coupling_mod'] = cells

    elif second_channel == 'zeeman_mod':
        cells = grid(3)
        cells[1][2] = [None, [1e-30 * np.array([[1.0, 1.0, 1.0]]), None, None]]
        modes['zeeman_mod'] = cells

    elif second_channel is not None:
        raise ValueError('unknown channel ' + repr(second_channel))

    return build(['1H', 'C3', 'C3'], modes, magnet=14.1)


def offset_h(spin_system):
    """Assume labframe, then force the 'offset' reference frame on the mode energies.

    hamiltonian.m's reference-frequency block branches on mstr.frqs alone, and only 'cavity' writes
    'offset'. But 'cavity' REFUSES longitudinal and both modulation channels
    (assume.m's cavity branch), so three of the six channels in hamiltonian.m's chan_flds can
    never be populated on any system that reaches the graph through assume().
    Setting the strength by hand is the only way to exercise those three, and it
    is a legitimate state: hamiltonian.m tests the string, not its provenance.
    """

    assumed = assume(spin_system, 'labframe')
    assumed['inter']['modes']['strength'] = dict(assumed['inter']['modes']['strength'])
    assumed['inter']['modes']['strength']['frqs'] = 'offset'
    built, _ = hamiltonian(assumed, 'comm')
    return built


@pytest.mark.parametrize('channel', ['kerr', 'longitudinal', 'coupling_mod', 'zeeman_mod'])
def test_offset_graph_reads_the_mode_to_mode_channels(channel):
    """hamiltonian.m's connectivity graph unions SIX channels, not just exchange.

    A channel missing from chan_flds leaves mode 3 in a subgraph of its own, so
    its energy term keeps the full laboratory frequency instead of the detuning.
    The modulation blocks are 1e-30 so they clear the graph's emptiness test and
    fail the modulation block's norm test, leaving the reference shift as the only
    difference they make.
    """

    baseline = chain(None)
    reference = abs(baseline['inter']['basefrqs'][0])
    assert reference > 0, 'the proton carrier is zero, so no shift could be observed'

    spin_system = chain(channel)
    coupling = 2 * np.pi * 2e6
    number_op = dense(operator(spin_system, ['N'], [2], 'comm'))

    if channel == 'kerr':
        channel_term = coupling * dense(operator(spin_system, ['N', 'N'], [1, 2], 'comm'))
    elif channel == 'longitudinal':
        channel_term = (coupling / np.sqrt(2)) * (
            dense(operator(spin_system, ['N', 'C'], [1, 2], 'comm'))
            + dense(operator(spin_system, ['N', 'A'], [1, 2], 'comm'))
        )
    else:
        channel_term = np.zeros_like(number_op)

    # The two 'offset' Hamiltonians differ by the reference shift on mode 3 plus
    # whatever the channel itself contributes, so the tolerance is relative to
    # the shift being cancelled and not to the small remainder
    shift = reference * number_op
    scale = np.abs(shift).max()
    difference = dense(offset_h(spin_system)) - dense(offset_h(baseline))

    assert np.abs(difference + shift - channel_term).max() <= 1e-13 * scale

    # Without the channel in chan_flds mode 3 keeps its laboratory frequency and
    # the difference would be the channel term alone, under one percent of this
    assert np.abs(difference).max() > 0.5 * scale


def test_offset_graph_reads_a_dispersive_edge():
    """dispersive is the third channel a legal cavity system can populate, between one spin and one mode."""

    dispersive = grid(2)
    dispersive[0][1] = 1e6
    spin_system = build(['1H', 'C3'], {'frqs': [None, 5e9], 'dispersive': dispersive}, magnet=14.1)
    reference = abs(spin_system['inter']['basefrqs'][0])

    expected = (2 * np.pi * 5e9 - reference) * operator(spin_system, ['N'], [1], 'comm') + 2 * np.pi * 1e6 * operator(
        spin_system, ['Lz', 'N'], [0, 1], 'comm'
    )
    assert_matches(build_h(spin_system, 'cavity'), expected)


# ---------------------------------------------------------------------------
# The two factor expansions, against the extracted MATLAB subfunctions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('key', list(MATLAB_MODE_QUADS))
def test_mode_quads_against_matlab(key):
    """hamiltonian.m's mode_quads subfunction, element for element.

    The `order` argument is 1-BASED in `_mode_quads` too, converted once at
    the call site. A caller that fed it a 0-based loop index would silently take
    the Raman branch for a first derivative -- no error, a plausible answer.
    """

    expected_ops, expected_idx, expected_coeff = MATLAB_MODE_QUADS[key]
    ops, idx, coeff = _mode_quads(*key)

    assert [list(entry) for entry in ops] == expected_ops
    assert [list(entry) for entry in idx] == expected_idx
    assert np.allclose(np.asarray(coeff), np.asarray(expected_coeff), rtol=0, atol=1e-15)


def test_mode_quads_first_order_ignores_the_second_mode_index():
    """mode_quads uses k1 twice at first order; k2 is discarded because create.m forces k1==k2 there.

    Writing k2 there would pass every reachable test and still be wrong, so the
    discard is asserted directly on an off-diagonal call the .m never receives.
    """

    _, idx, _ = _mode_quads(1, 4, 9)
    assert [list(entry) for entry in idx] == [[4], [4]]


@pytest.mark.parametrize(
    ('dblock', 'ns', 'ps', 'expected'),
    [
        (np.array([[1.0, 2.0, 3.0]]), 2, 5, MATLAB_SPIN_FACTS_FIELD),
        (np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, -5.0]]), 2, 2, MATLAB_SPIN_FACTS_SAME),
        (np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]), 1, 3, MATLAB_SPIN_FACTS_BILINEAR),
    ],
    ids=['field_vector', 'same_spin', 'bilinear'],
)
def test_spin_facts_against_matlab(dblock, ns, ps, expected):
    """hamiltonian.m's spin_facts subfunction, element for element, all three branches.

    This single measurement settles three things a reading could get wrong: that
    the (1,3) branch is tested FIRST and so catches a zeeman_mod block before
    ns==ps can, that spin_facts' `wmat.'` is the NON-conjugating
    transpose, and that the bilinear flattening is row-major in (p,q).
    """

    expected_ops, expected_idx, expected_coeff = expected
    ops, idx, coeff = _spin_facts(dblock, ns, ps)

    assert [list(entry) for entry in ops] == expected_ops
    assert [list(entry) for entry in idx] == expected_idx
    assert np.allclose(np.asarray(coeff), np.asarray(expected_coeff), rtol=1e-14, atol=1e-13)


def test_spin_facts_refuses_a_tensor_with_a_trace():
    """spin_facts' traceless-symmetric check, against a hard-coded 1e-6 and not any tols field."""

    with pytest.raises(ValueError, match='same-spin modulation tensors must be traceless and symmetric'):
        _spin_facts(np.eye(3), 2, 2)


# ---------------------------------------------------------------------------
# Hamiltonian modulation: hamiltonian.m, the "Process spin Hamiltonian modulation terms" block
# ---------------------------------------------------------------------------


def test_zeeman_mod_first_derivative_assembles_the_full_cartesian_product():
    """The modulation block multiplies every spin factor by every mode factor.

    The whole channel has zero corpus users, so this is the only place the
    assembly is checked at all. The expectation is built from the two factor
    tables the .m defines -- sqrt(1/2)*(C+A) for a first derivative, and
    [(bx-i*by)/2, (bx+i*by)/2, bz] for a field vector -- multiplied out by hand.
    """

    field = np.array([[1e6, 2e6, 3e6]])
    zeeman_mod = grid(2)
    zeeman_mod[1][1] = [[field, None]]
    spin_system = build(['1H', 'C3'], {'frqs': [None, 5e9], 'zeeman_mod': zeeman_mod})

    bx, by, bz = 2 * np.pi * field.ravel()
    spin_coeffs = [(bx - 1j * by) / 2, (bx + 1j * by) / 2, bz]

    expected = dense(2 * np.pi * 5e9 * operator(spin_system, ['N'], [1], 'comm'))
    for spin_op, spin_coeff in zip(['L+', 'L-', 'Lz'], spin_coeffs):
        for mode_op in ['C', 'A']:
            expected = expected + spin_coeff * np.sqrt(1 / 2) * dense(
                operator(spin_system, [spin_op, mode_op], [0, 1], 'comm')
            )

    assert_matches(build_h(spin_system), expected)


def test_zeeman_mod_reports_the_repaired_spin_index_twice():
    """The modulation block's `if f==2, ns=ps; end` runs BEFORE its report, so a field block prints p,p.

    The order printed is 1-based and so is the mode pair.
    The norm is `norm(dblock(:),2)/(2*pi)` = sqrt(1+4+9)*1e6, which the report
    prints to eleven significant figures, the literal below; the assertion
    above it ties the literal to the analytic value so a formatting change
    cannot be mistaken for a numerical one.
    """

    zeeman_mod = grid(2)
    zeeman_mod[1][1] = [[np.array([[1e6, 2e6, 3e6]]), None]]
    sink = io.StringIO()
    build_h(build(['1H', 'C3'], {'frqs': [None, 5e9], 'zeeman_mod': zeeman_mod}), sink=sink)

    assert float('3741657.3868') == pytest.approx(np.sqrt(14) * 1e6, rel=1e-11)
    assert [line for line in lines(sink) if line.startswith('zeeman_mod term')] == [
        'zeeman_mod term, order 1, modes 2,2, spin block 1,1, norm 3741657.3868 Hz'
    ]


def test_spin_half_same_spin_modulation_is_skipped_before_spin_facts():
    """The spin-1/2 same-spin skip runs BEFORE spin_facts, which shields its traceless check from firing.

    A spin-1/2 quadratic form is identically zero, so the term is dropped with a
    report and the Hamiltonian is left as if the block were not declared.
    """

    coupling_mod = grid(2)
    first_order = grid(2)
    first_order[0][0] = np.array([[1e6, 0.0, 0.0], [0.0, 1e6, 0.0], [0.0, 0.0, -2e6]])
    coupling_mod[1][1] = [first_order]

    sink = io.StringIO()
    spin_system = build(['1H', 'C3'], {'frqs': [None, 5e9], 'coupling_mod': coupling_mod})
    built = build_h(spin_system, sink=sink)

    assert_matches(built, 2 * np.pi * 5e9 * operator(spin_system, ['N'], [1], 'comm'))
    assert 'same-spin modulation term is zero for spin-1/2 particle 1, skipped.' in lines(sink)


def test_ignored_modulation_reports_once_per_channel():
    """The modulation block gates the switch on isempty(xrows) OUTSIDE the pair loop.

    Every other channel puts its switch inside the loop and so reports once per
    declared pair; this one reports once per channel however many pairs there are.
    """

    zeeman_mod = grid(2)
    zeeman_mod[1][1] = [[np.array([[1e6, 2e6, 3e6]]), None]]
    spin_system = assume(build(['1H', 'C3'], {'frqs': [None, 5e9], 'zeeman_mod': zeeman_mod}), 'labframe')
    spin_system['inter']['modes']['strength']['zeeman_mod'] = 'ignore'
    sink = io.StringIO()
    spin_system['sys']['output'] = sink

    built, _ = hamiltonian(spin_system, 'comm')

    assert_matches(built, 2 * np.pi * 5e9 * operator(spin_system, ['N'], [1], 'comm'))
    assert [line for line in lines(sink) if 'zeeman_mod' in line] == ['zeeman_mod terms ignored.']


# ---------------------------------------------------------------------------
# The ham_cache key: hamiltonian.m, the ham_hash=md5_hash({...}) block under
# "Combine descriptor, operator type, isotopes, basis, giant terms, and modes"
# ---------------------------------------------------------------------------


def cache_system(tmp_path, frqs, isotopes=('C5',), magnet=0.0):
    """A system with ham_cache enabled and its scratch directory inside tmp_path."""

    sys_extra = {'enable': ['ham_cache'], 'scratch': str(tmp_path)}
    if frqs is None:
        spin_system = create(
            {'magnet': magnet, 'isotopes': list(isotopes), 'output': 'hush', **sys_extra},
            {},
        )
        return basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})

    return build(isotopes, {'frqs': frqs}, magnet=magnet, sys_extra=sys_extra)


def hash_arguments(
    monkeypatch, spin_system, assumptions, compute_aniso, operator_type='comm', retention=None, edit=None
):
    """Run hamiltonian() with md5_hash spied on, and return the list its first call was handed.

    The key is built by two hashes: the first is of what was built (this list),
    and the second is of that hash with the rounding and storage policy, which
    `policy_arguments` returns. The second call's first item must be the first
    call's hash, so two builds that differ in this list differ in the record's
    name too, whatever the policy.

    `compute_aniso` is REQUIRED rather than defaulted, because it is the last
    element of this list: a test that inherited the default would assert
    against whatever the default happened to be, and would break silently the
    day it moved.

    `operator_type` IS defaulted, because it is not a flag whose default moves:
    'comm' is the .m's own default, and it is the SECOND element of the key.

    `retention` is passed to assume() as its third argument, so that the
    Zeeman-only system crystal() and powder() build for `zeeman_op` can be
    keyed against the full one.

    `edit`, when given, is called on the assumed system before hamiltonian(),
    for a state that no assumption set produces on its own.
    """

    seen = hashed_payloads(monkeypatch, spin_system, assumptions, compute_aniso, operator_type, retention, edit)
    return seen[0]


def policy_arguments(
    monkeypatch, spin_system, assumptions, compute_aniso, operator_type='comm', retention=None, edit=None
):
    """Run hamiltonian() with md5_hash spied on, and return the list its second call was handed.

    The arguments are `hash_arguments`'s.
    """

    seen = hashed_payloads(monkeypatch, spin_system, assumptions, compute_aniso, operator_type, retention, edit)
    return seen[1]


def hashed_payloads(monkeypatch, spin_system, assumptions, compute_aniso, operator_type, retention, edit):
    """Both lists hamiltonian() hashes for its cache key, in the order it hashes them."""

    seen = []

    def spy(payload):
        seen.append(payload)
        return md5_hash(payload)

    monkeypatch.setattr('spintropy.kernel.hamiltonian.md5_hash', spy)
    assumed = assume(spin_system, assumptions, retention)
    if edit is not None:
        edit(assumed)
    hamiltonian(assumed, operator_type, compute_aniso=compute_aniso)

    assert len(seen) == 2, 'the cache key is two hashes per call: what was built, then that with the policy'
    assert seen[1][0] == md5_hash(seen[0]), 'the second hash does not start from the first'
    return seen


def test_cache_key_carries_the_modes_dict_and_basefrqs(tmp_path, monkeypatch):
    """hamiltonian.m, the modes branch of ham_hash: seven items, plus compute_aniso, an item of the Python key alone.

    `operator_type` is the SECOND item, so the modes dict and basefrqs each sit
    one place further right. Without inter.modes
    in the key a Jaynes-Cummings system rerun at a different cavity frequency
    serves the first system's Hamiltonian from cache -- right size, right
    sparsity, wrong vacuum Rabi splitting, and no diagnostic.

    `inter.giant` is FIFTH, between basis_hash and the modes dict, which moves
    the modes dict and basefrqs one more place right.
    """

    spin_system = cache_system(tmp_path, [5e9])

    # Both flags, because giant is in the key whether or not Q is built, in this branch too
    for flag in (True, False):
        payload = hash_arguments(monkeypatch, spin_system, 'labframe', compute_aniso=flag)

        assert len(payload) == 8
        assert payload[1] == 'comm'
        assert sorted(payload[4]) == ['coeff', 'strength']
        assert payload[5] is not None and sorted(payload[5]) == [
            'anharms',
            'carriers',
            'coupling_mod',
            'damp',
            'dephase',
            'dispersive',
            'exchange',
            'frqs',
            'kerr',
            'longitudinal',
            'strength',
            'zeeman_mod',
        ]
        assert isinstance(payload[6], np.ndarray)
        assert payload[7] is flag


def test_cache_key_includes_strength_so_two_frames_cannot_collide(tmp_path, monkeypatch):
    """The dict is hashed AS IT STANDS, which means with the strength assume() just wrote.

    Hand-picking a subset of the eleven mode fields would let the same system
    assumed under cavity and under labframe share a cache record whenever the
    spin-side descriptor happened not to differ.
    """

    labframe = md5_hash(hash_arguments(monkeypatch, cache_system(tmp_path, [5e9]), 'labframe', compute_aniso=True))
    cavity = md5_hash(hash_arguments(monkeypatch, cache_system(tmp_path, [5e9]), 'cavity', compute_aniso=True))

    assert labframe != cavity


def test_cache_key_changes_when_only_the_mode_frequency_changes(tmp_path, monkeypatch):
    """descr, iso_hash and basis_hash are all blind to frqs: C5 stays C5 at any frequency."""

    five = md5_hash(hash_arguments(monkeypatch, cache_system(tmp_path, [5e9]), 'labframe', compute_aniso=True))
    six = md5_hash(hash_arguments(monkeypatch, cache_system(tmp_path, [6e9]), 'labframe', compute_aniso=True))

    assert five != six


def test_cache_key_without_modes_is_five_items_plus_compute_aniso(tmp_path, monkeypatch):
    """hamiltonian.m, the no-modes branch of ham_hash: descr, operator_type, iso_hash, basis_hash, giant.

    `operator_type` second and `inter.giant` fifth each invalidate every record
    written without them, correctly: such a record carries no statement about
    which operator type, or which giant-spin terms and retention, produced it.
    """

    spin_system = cache_system(tmp_path, None, isotopes=('1H', '13C'), magnet=14.1)

    # Both flags, because compute_aniso is the key's last element: the two must
    # hash DIFFERENTLY or a cheap-path record could be served to a caller that
    # needs Q
    for flag in (True, False):
        payload = hash_arguments(monkeypatch, spin_system, 'nmr', compute_aniso=flag)
        assert len(payload) == 6
        assert sorted(payload[4]) == ['coeff', 'strength']
        assert payload[5] is flag
        assert md5_hash(payload) == md5_hash(
            [
                payload[0],
                'comm',
                spin_system['comp']['iso_hash'],
                spin_system['bas']['basis_hash'],
                payload[4],
                flag,
            ]
        )


def test_cache_key_separates_two_operator_types(tmp_path, monkeypatch):
    """hamiltonian.m, both branches of ham_hash: operator_type is in the key.

    descr is assembled from the interaction tables alone and never sees
    operator_type, which reaches the algorithm and the mode block by a separate
    argument. So without it a 'left' build following a 'comm' build in the
    same job would be served the commutation superoperator.
    """

    with_modes = cache_system(tmp_path, [5e9])
    without_modes = cache_system(tmp_path, None, isotopes=('1H', '13C'), magnet=14.1)

    for spin_system, assumptions in ((with_modes, 'labframe'), (without_modes, 'nmr')):
        comm = hash_arguments(monkeypatch, spin_system, assumptions, True, operator_type='comm')
        left = hash_arguments(monkeypatch, spin_system, assumptions, True, operator_type='left')
        assert comm[1] == 'comm' and left[1] == 'left'
        assert md5_hash(comm) != md5_hash(left)


# ---------------------------------------------------------------------------
# inter.giant is the fifth item of the ham_cache key
# ---------------------------------------------------------------------------


def giant_cache_system(scratch):
    """A lone E5 giant spin with ham_cache on, built as tests/kernel/test_giant_cache.m builds it.

    `scratch` is the `isolated_cache` directory, never `tmp_path`, which can
    resolve to `/tmp`.
    """

    # fmt: off
    inter = {'giant': {'coeff': [[np.array([0.0, 0.0, 0.0]), np.array([2e5, 3e5, 7e5, -3e5, 2e5]),
                                  np.zeros(7), np.array([4e4, 0, 2e4, 0, 8e4, 0, 2e4, 0, 4e4])]],
                       'euler': [[np.array([0.0, 0.0, 0.0]), np.array([0.31, 0.53, 0.17]),
                                  np.array([0.0, 0.0, 0.0]), np.array([0.19, 0.41, 0.37])]]}}
    # fmt: on
    sys_in = {'magnet': 0.73, 'isotopes': ['E5'], 'output': 'hush', 'enable': ['ham_cache'], 'scratch': str(scratch)}
    return basis(create(sys_in, inter), {'formalism': 'zeeman-hilb', 'approximation': 'none'})


def test_cache_key_separates_full_and_zeeman_only_giant_retention(isolated_cache, monkeypatch):
    """Full and Zeeman-only retention of a giant spin do not share a record.

    Giant-spin terms reach Q and never descr. 'zeeman' retention sets every
    giant strength to 'ignore' and leaves the Zeeman terms 'full'; it also sets
    every coupling strength to 'ignore', but a lone spin has no coupling to put
    into descr. So giant['strength'] is the only difference the key can see,
    and without it crystal()'s and powder()'s zeeman_op call would be served
    the full Hamiltonian whenever a record existed.
    """

    spin_system = giant_cache_system(isolated_cache)

    # Both flags, because giant is in the key whether or not Q is built
    for flag in (True, False):
        full = hash_arguments(monkeypatch, spin_system, 'labframe', flag)
        zeeman = hash_arguments(monkeypatch, spin_system, 'labframe', flag, retention='zeeman')

        # The precondition: descr, operator_type, iso_hash and basis_hash cannot tell them apart
        assert md5_hash(full[:4]) == md5_hash(zeeman[:4])

        assert full[4]['strength'] == ['strong']
        assert zeeman[4]['strength'] == ['ignore']
        assert md5_hash(full) != md5_hash(zeeman)


def test_cache_key_changes_when_only_the_giant_coefficients_change(isolated_cache, monkeypatch):
    """test_giant_cache.m's 'changed coefficients' case: rank-two coefficients scaled by 1.3.

    With the strength unchanged, only giant['coeff'] differs, so this is the
    half that a key hashing giant['strength'] alone would miss.
    """

    original = giant_cache_system(isolated_cache)
    changed = giant_cache_system(isolated_cache)
    changed['inter']['giant']['coeff'][0][1] = 1.3 * changed['inter']['giant']['coeff'][0][1]

    before = hash_arguments(monkeypatch, original, 'labframe', True)
    after = hash_arguments(monkeypatch, changed, 'labframe', True)

    # The precondition: the first four items are blind to the coefficients
    assert md5_hash(before[:4]) == md5_hash(after[:4])
    assert md5_hash(before) != md5_hash(after)


def giant_mode_cache_system(scratch):
    """An E5 giant spin beside a C3 mode with ham_cache on, which takes the MODES branch of the key.

    Spin 1 carries rank-one and rank-two giant coefficients and the mode slot
    carries none. `scratch` is the `isolated_cache` directory.
    """

    # fmt: off
    inter = {'giant': {'coeff': [[np.zeros(3), np.array([2e5, 3e5, 7e5, -3e5, 2e5])], None],
                       'euler': [[np.zeros(3), np.array([0.31, 0.53, 0.17])], None]},
             'modes': {'frqs': [None, 1000]}}
    # fmt: on
    sys_in = {
        'magnet': 0.73,
        'isotopes': ['E5', 'C3'],
        'output': 'hush',
        'enable': ['ham_cache'],
        'scratch': str(scratch),
    }
    return basis(create(sys_in, inter), {'formalism': 'zeeman-hilb', 'approximation': 'none'})


def test_cache_key_modes_branch_changes_when_only_the_giant_coefficients_change(isolated_cache, monkeypatch):
    """The modes branch: a giant spin and a mode share a system, and the key sees giant['coeff'].

    The no-modes coefficient test above cannot reach this branch, and the
    modes key test pins only the names in item 4, so a modes-branch key that
    hashed the giant dict with its coefficients blanked would pass both.
    """

    original = giant_mode_cache_system(isolated_cache)
    changed = giant_mode_cache_system(isolated_cache)
    changed['inter']['giant']['coeff'][0][1] = 1.3 * changed['inter']['giant']['coeff'][0][1]

    # Both flags, because giant is in the key whether or not Q is built
    for flag in (True, False):
        before = hash_arguments(monkeypatch, original, 'labframe', flag)
        after = hash_arguments(monkeypatch, changed, 'labframe', flag)

        # The modes branch, and the precondition: every item but giant is blind to the coefficients
        assert len(before) == len(after) == 8
        assert md5_hash(before[:4] + before[5:]) == md5_hash(after[:4] + after[5:])
        assert md5_hash(before) != md5_hash(after)


def test_cache_key_modes_branch_changes_when_only_the_giant_strength_changes(isolated_cache, monkeypatch):
    """The other half of the giant dict in the modes branch, set by hand because no assumption set reaches it alone.

    assume() refuses a retention on a spin-boson system ('retention options
    are undefined for spin-boson systems.'), and of its eleven assumption
    names only labframe, cavity and spin-phonon accept a mode; each pair of
    those three also differs outside the giant item. So the strength is edited
    between assume() and hamiltonian(), as test_ignored_energy_reports_and_adds_nothing
    edits a mode strength.
    """

    spin_system = giant_mode_cache_system(isolated_cache)

    def ignore_the_giant_terms(assumed):
        assumed['inter']['giant']['strength'] = ['ignore', 'strong']

    # Both flags, because giant is in the key whether or not Q is built
    for flag in (True, False):
        strong = hash_arguments(monkeypatch, spin_system, 'labframe', flag)
        ignored = hash_arguments(monkeypatch, spin_system, 'labframe', flag, edit=ignore_the_giant_terms)

        # The modes branch, and the precondition: every item but giant is blind to the strength
        assert len(strong) == len(ignored) == 8
        assert strong[4]['strength'] == ['strong', 'strong']
        assert ignored[4]['strength'] == ['ignore', 'strong']
        assert md5_hash(strong[:4] + strong[5:]) == md5_hash(ignored[:4] + ignored[5:])
        assert md5_hash(strong) != md5_hash(ignored)


def test_cache_key_reads_inter_giant_by_direct_indexing(isolated_cache):
    """The .m reads spin_system.inter.giant unconditionally, so a system without it is refused.

    create() always writes inter['giant'] and assume() always adds its
    strength, so no real system lacks it. This pins that the key does not
    quietly hash None in its place, which a `.get('giant')` would.

    Both branches of ham_hash read it, so both are pinned: the lone E5 giant
    spin takes the no-modes branch and the C5 spin with one mode the modes
    branch. compute_aniso=False keeps the giant block that builds Q out of the
    call, so the KeyError can only come from the key.
    """

    no_modes = giant_cache_system(isolated_cache)
    with_modes = cache_system(isolated_cache, [5e9])

    for spin_system in (no_modes, with_modes):
        assumed = assume(spin_system, 'labframe')
        del assumed['inter']['giant']

        with pytest.raises(KeyError, match='giant'):
            hamiltonian(assumed, 'comm', compute_aniso=False)


# ---------------------------------------------------------------------------
# The rounding and storage policy is in the ham_cache key
#
# hamiltonian.m, since upstream's 6dcedc06 (#641):
#
#     ham_hash=md5_hash({ham_hash,spin_system.tols.liouv_zero,...
#                       spin_system.tols.small_matrix,spin_system.tols.dense_matrix,...
#                       ismember('clean-up',spin_system.sys.disable)});
#
# Before it, a Hamiltonian built under one policy was served to a call under another: full where
# that call's own build is sparse, rounded where its own build is not.
# ---------------------------------------------------------------------------


class _TickingClock:
    """Stands in for the time module: each reading is a second after the last, so every build writes its record."""

    def __init__(self):
        self.now = 0.0

    def time(self):
        self.now += 1.0
        return self.now


@pytest.fixture
def every_build_is_recorded(monkeypatch):
    """hamiltonian() writes a record only for a build over 0.1 s (`BUG: 7afe63433fa091779c8bac`), and the .m
    writes every build; with this clock the port writes every build too."""

    monkeypatch.setattr('spintropy.kernel.hamiltonian.time', _TickingClock())


def policy_cache_system(scratch):
    """Two coupled protons in the spherical tensor basis under 'nmr', with ham_cache on: a 16 x 16 Hamiltonian."""

    sys_in = {
        'magnet': 14.1,
        'isotopes': ['1H', '1H'],
        'output': 'hush',
        'disable': ['hygiene'],
        'enable': ['ham_cache'],
        'scratch': str(scratch),
    }
    inter = {'zeeman': {'scalar': [1.0, 2.5]}, 'coupling': {'scalar': [[None, 7.0], [None, None]]}}
    spin_system = basis(create(sys_in, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    return assume(spin_system, 'nmr')


def ham_records(scratch) -> int:
    """How many Hamiltonian records the store holds."""

    return len(list(scratch.glob('spinach_ham_*.pkl')))


def isotropic(spin_system, cached=True):
    """The one-output call of the .m, with the cache on or off."""

    spin_system = copy.deepcopy(spin_system)
    if not cached:
        spin_system['sys']['enable'] = []
    h, _ = hamiltonian(spin_system, 'comm', compute_aniso=False)
    return h


def storage(matrix):
    """What tells two builds apart before their elements do: the class, and the count of stored elements."""

    return type(matrix).__name__, (matrix.nnz if sps.issparse(matrix) else matrix.size)


def set_small_and_dense(spin_system):
    spin_system['tols']['small_matrix'] = 1
    spin_system['tols']['dense_matrix'] = 1


def disable_clean_up(spin_system):
    spin_system['sys']['disable'] = spin_system['sys']['disable'] + ['clean-up']


def set_coarse_liouv_zero(spin_system):
    spin_system['tols']['liouv_zero'] = 1e-3


def changed(spin_system, change):
    """A copy of the system under another policy, as MATLAB's `other=spin_system; other.tols...` makes one."""

    other = copy.deepcopy(spin_system)
    change(other)
    return other


def test_the_cache_serves_each_policy_as_matlab_measured(isolated_cache, every_build_is_recorded):
    """Five calls on one store, with what MATLAB R2025b returned for each: issparse, and the store's key count.

    hamiltonian.m with the fix, on this system: the default policy gave a full 16 x 16 matrix with 36 nonzeros
    and one key; the same policy again gave the same matrix and one key; small_matrix=1 with dense_matrix=1
    gave a sparse matrix and a second key; clean-up disabled gave a sparse matrix and a third; liouv_zero=1e-3
    gave a full matrix that is not the first call's, and a fourth. Without the fix MATLAB returned a full matrix
    to all five under one key, the fifth equal to the first.
    """

    spin_system = policy_cache_system(isolated_cache)
    assert (spin_system['tols']['small_matrix'], spin_system['tols']['liouv_zero']) == (200, 1e-10)

    first = isotropic(spin_system)
    assert first.shape == (16, 16) and not sps.issparse(first) and np.count_nonzero(first) == 36
    assert ham_records(isolated_cache) == 1

    again = isotropic(spin_system)
    assert not sps.issparse(again) and np.array_equal(again, first)
    assert ham_records(isolated_cache) == 1

    assert sps.issparse(isotropic(changed(spin_system, set_small_and_dense)))
    assert ham_records(isolated_cache) == 2

    assert sps.issparse(isotropic(changed(spin_system, disable_clean_up)))
    assert ham_records(isolated_cache) == 3

    coarse = isotropic(changed(spin_system, set_coarse_liouv_zero))
    assert not sps.issparse(coarse) and not np.array_equal(coarse, first)
    assert ham_records(isolated_cache) == 4


@pytest.mark.parametrize('change', [set_small_and_dense, disable_clean_up, set_coarse_liouv_zero])
@pytest.mark.parametrize('changed_first', [False, True], ids=['default first', 'changed first'])
def test_a_policy_is_served_its_own_build_whichever_was_recorded_first(
    isolated_cache, every_build_is_recorded, change, changed_first
):
    """An identity that needs no MATLAB: with a record of the other policy in the store, each policy's cached
    answer is its own uncached build, in storage and element for element, on the miss and on the hit."""

    default = policy_cache_system(isolated_cache)
    other = changed(default, change)
    own_build = {id(default): isotropic(default, cached=False), id(other): isotropic(other, cached=False)}
    assert ham_records(isolated_cache) == 0

    # The precondition: the two policies build different things, so serving the wrong record would show
    differ_in_storage = storage(own_build[id(default)]) != storage(own_build[id(other)])
    assert differ_in_storage or not np.array_equal(dense(own_build[id(default)]), dense(own_build[id(other)]))

    order = [other, default] if changed_first else [default, other]
    for _ in range(2):
        for spin_system in order:
            served = isotropic(spin_system)
            assert storage(served) == storage(own_build[id(spin_system)])
            np.testing.assert_array_equal(dense(served), dense(own_build[id(spin_system)]))
    assert ham_records(isolated_cache) == 2


@pytest.mark.parametrize('with_modes', [False, True], ids=['no modes', 'modes'])
def test_cache_key_is_hashed_again_with_the_rounding_and_storage_policy(isolated_cache, monkeypatch, with_modes):
    """Both branches end in the same second hash: five items, in the .m's order.

    The first is the hash of what was built, then tols.liouv_zero, tols.small_matrix, tols.dense_matrix, and
    whether 'clean-up' is in sys.disable, as a logical.
    """

    if with_modes:
        spin_system, assumptions = cache_system(isolated_cache, [5e9]), 'labframe'
    else:
        spin_system, assumptions = cache_system(isolated_cache, None, isotopes=('1H', '13C'), magnet=14.1), 'nmr'
    spin_system['tols'].update({'liouv_zero': 3e-9, 'small_matrix': 17, 'dense_matrix': 0.21})

    for flag in (True, False):
        build_key = hash_arguments(monkeypatch, spin_system, assumptions, compute_aniso=flag)
        assert len(build_key) == (8 if with_modes else 6)

        payload = policy_arguments(monkeypatch, spin_system, assumptions, compute_aniso=flag)
        assert payload == [md5_hash(build_key), 3e-9, 17, 0.21, False]
        assert payload[4] is False

        unrounded = changed(spin_system, disable_clean_up)
        payload = policy_arguments(monkeypatch, unrounded, assumptions, compute_aniso=flag)
        assert payload == [md5_hash(build_key), 3e-9, 17, 0.21, True]
        assert payload[4] is True


def raise_small_matrix(spin_system):
    spin_system['tols']['small_matrix'] = 300


def raise_dense_matrix(spin_system):
    spin_system['tols']['dense_matrix'] = 0.5


def halve_liouv_zero(spin_system):
    spin_system['tols']['liouv_zero'] = 5e-11


@pytest.mark.parametrize('change', [halve_liouv_zero, raise_small_matrix, raise_dense_matrix, disable_clean_up])
def test_each_policy_item_alone_changes_the_record_name(isolated_cache, monkeypatch, change):
    """One item at a time, each by a change that leaves the build key as it was: only the second hash can tell."""

    spin_system = cache_system(isolated_cache, None, isotopes=('1H', '13C'), magnet=14.1)
    other = changed(spin_system, change)

    build_key = hash_arguments(monkeypatch, spin_system, 'nmr', compute_aniso=True)
    build_key_changed = hash_arguments(monkeypatch, other, 'nmr', compute_aniso=True)
    assert md5_hash(build_key) == md5_hash(build_key_changed)

    policy = policy_arguments(monkeypatch, spin_system, 'nmr', compute_aniso=True)
    policy_changed = policy_arguments(monkeypatch, other, 'nmr', compute_aniso=True)
    assert sum(a != b for a, b in zip(policy, policy_changed)) == 1
    assert md5_hash(policy) != md5_hash(policy_changed)


# ---------------------------------------------------------------------------
# Spin numbers: hamiltonian.m's "Process Zeeman interactions and NQI", "Loop
# over the pair list" and "Process giant spin Hamiltonian terms" blocks
#
# hamiltonian() prints each 0-based index plus one, as the .m prints its own 1-based spin
# numbers. Every expected line below is one that hamiltonian.m printed in MATLAB R2025b
# for the same system and the same strengths, in the same order.
# ---------------------------------------------------------------------------

# The labframe lines of the 1H-2H system that name a spin, as hamiltonian.m printed them
MATLAB_SPIN_LINES_ZEEMAN_FULL = [
    'complete isotropic Zeeman interaction for spin 1...',
    'complete anisotropic Zeeman interaction for spin 1...',
    'complete isotropic Zeeman interaction for spin 2...',
    'complete anisotropic Zeeman interaction for spin 2...',
    'complete quadratic coupling for spin 2...',
]

# Each strength edit, and the spin-number lines hamiltonian.m printed after it
MATLAB_SPIN_LINES = {
    'labframe': MATLAB_SPIN_LINES_ZEEMAN_FULL
    + ['complete isotropic coupling for spins 1,2...', 'complete anisotropic coupling for spins 1,2...'],
    'secular': [
        'offset isotropic Zeeman interaction for spin 1...',
        'Z part of the anisotropic Zeeman interaction for spin 1...',
        'offset isotropic Zeeman interaction for spin 2...',
        'Z part of the anisotropic Zeeman interaction for spin 2...',
        'secular part of the quadratic coupling for spin 2...',
        'complete isotropic coupling for spins 1,2...',
        'secular part of the anisotropic coupling for spins 1,2...',
    ],
    'ignore': [
        'isotropic Zeeman interaction ignored for spin 1.',
        'anisotropic Zeeman interaction ignored for spin 1.',
        'isotropic Zeeman interaction ignored for spin 2.',
        'anisotropic Zeeman interaction ignored for spin 2.',
        'quadratic coupling ignored for spin 2.',
        'isotropic coupling ignored for spins 1,2.',
        'anisotropic coupling ignored for spins 1,2.',
    ],
    'z*': MATLAB_SPIN_LINES_ZEEMAN_FULL
    + [
        '(z,z) part of the isotropic coupling for spins 1,2...',
        '(z,*) part of the anisotropic coupling for spins 1,2...',
    ],
    '*z': MATLAB_SPIN_LINES_ZEEMAN_FULL
    + [
        '(z,z) part of the isotropic coupling for spins 1,2...',
        '(*,z) part of the anisotropic coupling for spins 1,2...',
    ],
    'zz': MATLAB_SPIN_LINES_ZEEMAN_FULL
    + [
        '(z,z) part of the isotropic coupling for spins 1,2...',
        '(z,z) part of the anisotropic coupling for spins 1,2...',
    ],
    'z+': MATLAB_SPIN_LINES_ZEEMAN_FULL
    + ['isotropic coupling ignored for spins 1,2.', '(z,+) part of the anisotropic coupling for spins 1,2...'],
    '+z': MATLAB_SPIN_LINES_ZEEMAN_FULL
    + ['isotropic coupling ignored for spins 1,2.', '(+,z) part of the anisotropic coupling for spins 1,2...'],
    'T(L,+1)': MATLAB_SPIN_LINES_ZEEMAN_FULL
    + ['isotropic coupling ignored for spins 1,2.', 'T(L,+1) part of the anisotropic coupling for spins 1,2...'],
    'z-': MATLAB_SPIN_LINES_ZEEMAN_FULL
    + ['isotropic coupling ignored for spins 1,2.', '(z,-) part of the anisotropic coupling for spins 1,2...'],
    '-z': MATLAB_SPIN_LINES_ZEEMAN_FULL
    + ['isotropic coupling ignored for spins 1,2.', '(-,z) part of the anisotropic coupling for spins 1,2...'],
    'T(L,-1)': MATLAB_SPIN_LINES_ZEEMAN_FULL
    + ['isotropic coupling ignored for spins 1,2.', 'T(L,-1) part of the anisotropic coupling for spins 1,2...'],
}

# The giant-spin lines hamiltonian.m printed for the E5 at spin 2, by giant-spin strength
MATLAB_GIANT_LINES = {
    'strong': [
        'complete giant spin Hamiltonian of rank 1 for spin 2...',
        'complete giant spin Hamiltonian of rank 2 for spin 2...',
    ],
    'secular': [
        'secular giant spin Hamiltonian of rank 1 for spin 2...',
        'secular giant spin Hamiltonian of rank 2 for spin 2...',
    ],
    'ignore': [
        'giant spin Hamiltonian terms of rank 1 for spin 2 have been ignored.',
        'giant spin Hamiltonian terms of rank 2 for spin 2 have been ignored.',
    ],
}


def descriptor_system(coupling_tensor=None):
    """1H and 2H under labframe: a shift tensor on each, a bilinear coupling between them, an NQI on the 2H.

    `coupling_tensor` replaces the bilinear coupling, in Hz; the default has an
    isotropic part of 200 Hz and an axial anisotropy.
    """

    coupling = grid(2)
    coupling[0][1] = np.diag([100.0, 100.0, 400.0]) if coupling_tensor is None else coupling_tensor
    coupling[1][1] = np.diag([-1e4, -1e4, 2e4])
    inter = {
        'zeeman': {'matrix': [np.diag([1.0, 2.0, 6.0]), np.diag([2.0, 3.0, 7.0])]},
        'coupling': {'matrix': coupling},
    }
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H', '2H'], 'output': 'hush'}, inter)
    spin_system = basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})
    return assume(spin_system, 'labframe')


def giant_spin_system():
    """1H and E5 under labframe, the E5 carrying rank 1 and rank 2 giant-spin coefficients."""

    # fmt: off
    inter = {'zeeman': {'scalar': [1.0, 2.0023]},
             'giant': {'coeff': [None, [np.zeros(3), np.array([2e5, 3e5, 7e5, -3e5, 2e5])]],
                       'euler': [None, [np.zeros(3), np.array([0.31, 0.53, 0.17])]]}}
    # fmt: on
    spin_system = create({'magnet': 0.73, 'isotopes': ['1H', 'E5'], 'output': 'hush'}, inter)
    spin_system = basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})
    return assume(spin_system, 'labframe')


def set_strengths(spin_system, case):
    """The strength edit the MATLAB run made for `case`, applied in place."""

    strength = spin_system['inter']['coupling']['strength']
    if case in ('secular', 'ignore'):
        spin_system['inter']['zeeman']['strength'] = [case, case]
        strength[1][1] = case
        strength[0][1] = case
    elif case != 'labframe':
        strength[0][1] = case


def printed_spin_lines(spin_system, keep):
    """hamiltonian() with Q on a copy, and the report payloads for which `keep` is true."""

    spin_system = copy.deepcopy(spin_system)
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    hamiltonian(spin_system, 'comm', compute_aniso=True)
    return [line for line in lines(sink) if keep(line)]


@pytest.fixture(scope='module')
def spin_number_system():
    """One labframe 1H-2H system for every strength edit below; each test edits a copy."""

    return descriptor_system()


@pytest.mark.parametrize('case', list(MATLAB_SPIN_LINES))
def test_the_descriptor_reports_print_matlabs_spin_numbers(spin_number_system, case):
    """The nine Zeeman and NQI reports and the fifteen bilinear ones, against hamiltonian.m's own lines.

    Each case is one strength edit of the MATLAB run: the labframe strengths,
    all secular, all ignored, and each partial bilinear strength.
    """

    edited = copy.deepcopy(spin_number_system)
    set_strengths(edited, case)

    printed = printed_spin_lines(edited, lambda line: ' for spin ' in line or ' for spins ' in line)

    assert printed == MATLAB_SPIN_LINES[case]


@pytest.mark.parametrize('case', list(MATLAB_GIANT_LINES))
def test_the_giant_spin_reports_print_matlabs_spin_numbers(case):
    """The three giant-spin reports, against hamiltonian.m's own lines. The rank is printed as it was."""

    spin_system = giant_spin_system()
    spin_system['inter']['giant']['strength'][1] = case

    printed = printed_spin_lines(spin_system, lambda line: 'giant spin Hamiltonian' in line and ' for spin ' in line)

    assert printed == MATLAB_GIANT_LINES[case]


def set_unknown_zeeman(spin_system):
    """An unknown Zeeman strength on the 2H."""

    spin_system['inter']['zeeman']['strength'][1] = 'bogus'


def set_unknown_nqi(spin_system):
    """An unknown NQI strength on the 2H."""

    spin_system['inter']['coupling']['strength'][1][1] = 'bogus'


def set_unknown_bilinear(spin_system):
    """An unknown strength on the bilinear coupling between the two spins."""

    spin_system['inter']['coupling']['strength'][0][1] = 'bogus'


@pytest.mark.parametrize(
    ('edit', 'message'),
    [
        (set_unknown_nqi, 'unknown strength specification for the quadratic coupling of spin 2'),
        (set_unknown_bilinear, 'unknown strength specification for the bilinear coupling between spins 1 and 2'),
    ],
    ids=['nqi', 'bilinear'],
)
def test_an_unknown_strength_names_matlabs_spin_numbers(spin_number_system, edit, message):
    """Two of hamiltonian.m's `otherwise` errors, with the message MATLAB raised for the same edit."""

    edited = copy.deepcopy(spin_number_system)
    edit(edited)

    with pytest.raises(ValueError) as excinfo:
        hamiltonian(edited, 'comm', compute_aniso=True)

    assert str(excinfo.value) == message


def test_an_unknown_strength_on_a_traceless_coupling_names_matlabs_spin_numbers():
    """The anisotropic block's `otherwise`, reached only when the isotropic part is below the cutoff.

    With an isotropic part the isotropic block raises first, as above; a
    traceless coupling skips that block. MATLAB raised this message for the
    same system.
    """

    spin_system = descriptor_system(coupling_tensor=np.diag([-100.0, -100.0, 200.0]))
    set_unknown_bilinear(spin_system)

    with pytest.raises(ValueError) as excinfo:
        hamiltonian(spin_system, 'comm', compute_aniso=True)

    assert str(excinfo.value) == 'unknown strength spec for the bilinear coupling between spins 1 and 2'


def test_an_unknown_zeeman_strength_names_the_spin_as_the_other_messages_do(spin_number_system):
    """hamiltonian.m's isotropic `otherwise` passes the whole spin-number table to num2str, not the number.

    On this two-spin system MATLAB R2025b raised 'Dimensions of arrays being
    concatenated are not consistent.' from the concatenation itself, and on a
    one-spin system it printed the table row, 'unknown strength specification
    for the Zeeman interaction of spin 0  0  0  0  0  0  0  0'. Neither can be
    reproduced usefully, so `hamiltonian()` names the spin, numbered as every other
    message of the file numbers it.
    """

    edited = copy.deepcopy(spin_number_system)
    set_unknown_zeeman(edited)

    with pytest.raises(ValueError) as excinfo:
        hamiltonian(edited, 'comm', compute_aniso=True)

    assert str(excinfo.value) == 'unknown strength specification for the Zeeman interaction of spin 2'


# ---------------------------------------------------------------------------
# Spin numbers on a coupling stored below the diagonal, between spins 3 and 1
#
# The cases above number the two spins 1 and 2, and store their coupling above
# the diagonal, so the first number of a pair is always the smaller and always
# one less than the second. Here the 2H is the third spin and its coupling to
# the 1H is stored at row 3, column 1, which hamiltonian.m's find returns as
# L=3 and S=1; the 13C between them carries an isotropic shift and nothing
# else, so it prints one line and no anisotropic one. Every expected line is
# one that hamiltonian.m printed in MATLAB R2025b for the same system and the
# same strengths, in the same order.
# ---------------------------------------------------------------------------

# The Zeeman and NQI lines of the 1H-13C-2H system under labframe, as hamiltonian.m printed them
MATLAB_THREE_SPIN_ZEEMAN_FULL = [
    'complete isotropic Zeeman interaction for spin 1...',
    'complete anisotropic Zeeman interaction for spin 1...',
    'complete isotropic Zeeman interaction for spin 2...',
    'complete isotropic Zeeman interaction for spin 3...',
    'complete anisotropic Zeeman interaction for spin 3...',
    'complete quadratic coupling for spin 3...',
]

# Each strength edit on the 1H-13C-2H system, and the spin-number lines hamiltonian.m printed after it
MATLAB_THREE_SPIN_LINES = {
    'labframe': MATLAB_THREE_SPIN_ZEEMAN_FULL
    + ['complete isotropic coupling for spins 3,1...', 'complete anisotropic coupling for spins 3,1...'],
    'secular': [
        'offset isotropic Zeeman interaction for spin 1...',
        'Z part of the anisotropic Zeeman interaction for spin 1...',
        'offset isotropic Zeeman interaction for spin 2...',
        'offset isotropic Zeeman interaction for spin 3...',
        'Z part of the anisotropic Zeeman interaction for spin 3...',
        'secular part of the quadratic coupling for spin 3...',
        'complete isotropic coupling for spins 3,1...',
        'secular part of the anisotropic coupling for spins 3,1...',
    ],
    'z*': MATLAB_THREE_SPIN_ZEEMAN_FULL
    + [
        '(z,z) part of the isotropic coupling for spins 3,1...',
        '(z,*) part of the anisotropic coupling for spins 3,1...',
    ],
    '+z': MATLAB_THREE_SPIN_ZEEMAN_FULL
    + ['isotropic coupling ignored for spins 3,1.', '(+,z) part of the anisotropic coupling for spins 3,1...'],
    'T(L,-1)': MATLAB_THREE_SPIN_ZEEMAN_FULL
    + ['isotropic coupling ignored for spins 3,1.', 'T(L,-1) part of the anisotropic coupling for spins 3,1...'],
}

# The pair lines hamiltonian.m printed when a 50 Hz scalar coupling is added at row 1, column 2
MATLAB_TWO_PAIR_LINES = [
    'complete isotropic coupling for spins 3,1...',
    'complete anisotropic coupling for spins 3,1...',
    'complete isotropic coupling for spins 1,2...',
]


def three_spin_system(scalar_coupling_12=None):
    """1H, 13C and 2H under labframe: the 2H-1H coupling at row 3, column 1, and an NQI on the 2H.

    `scalar_coupling_12`, in Hz, adds an isotropic coupling at row 1, column 2.
    """

    coupling = grid(3)
    coupling[2][0] = np.diag([100.0, 100.0, 400.0])
    coupling[2][2] = np.diag([-1e4, -1e4, 2e4])
    if scalar_coupling_12 is not None:
        coupling[0][1] = scalar_coupling_12 * np.eye(3)
    inter = {
        'zeeman': {'matrix': [np.diag([1.0, 2.0, 6.0]), 3.0 * np.eye(3), np.diag([2.0, 3.0, 7.0])]},
        'coupling': {'matrix': coupling},
    }
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H', '13C', '2H'], 'output': 'hush'}, inter)
    spin_system = basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})
    return assume(spin_system, 'labframe')


def set_three_spin_strengths(spin_system, case):
    """The strength edit the MATLAB run made for `case` on the three-spin system, applied in place."""

    strength = spin_system['inter']['coupling']['strength']
    if case == 'secular':
        spin_system['inter']['zeeman']['strength'] = ['secular', 'secular', 'secular']
        strength[2][2] = 'secular'
        strength[2][0] = 'secular'
    elif case != 'labframe':
        strength[2][0] = case


@pytest.fixture(scope='module')
def three_spin_number_system():
    """One labframe 1H-13C-2H system for every strength edit below; each test edits a copy."""

    return three_spin_system()


@pytest.mark.parametrize('case', list(MATLAB_THREE_SPIN_LINES))
def test_a_coupling_below_the_diagonal_prints_matlabs_row_then_column(three_spin_number_system, case):
    """The 2H is spin 3 and its coupling to spin 1 sits at row 3, column 1, so MATLAB prints 'spins 3,1'.

    A bare 0-based index prints 'spins 2,0' and numbers the 2H as spin 2, the
    13C's number; swapping the pair, or sorting it, prints 'spins 1,3'.
    """

    edited = copy.deepcopy(three_spin_number_system)
    set_three_spin_strengths(edited, case)

    printed = printed_spin_lines(edited, lambda line: ' for spin ' in line or ' for spins ' in line)

    assert printed == MATLAB_THREE_SPIN_LINES[case]


@pytest.mark.parametrize(
    ('row', 'col', 'message'),
    [
        (2, 2, 'unknown strength specification for the quadratic coupling of spin 3'),
        (2, 0, 'unknown strength specification for the bilinear coupling between spins 3 and 1'),
    ],
    ids=['nqi', 'bilinear'],
)
def test_an_unknown_strength_on_the_third_spin_names_matlabs_spin_numbers(three_spin_number_system, row, col, message):
    """Two of hamiltonian.m's `otherwise` errors on the three-spin system, as MATLAB raised them."""

    edited = copy.deepcopy(three_spin_number_system)
    edited['inter']['coupling']['strength'][row][col] = 'bogus'

    with pytest.raises(ValueError) as excinfo:
        hamiltonian(edited, 'comm', compute_aniso=True)

    assert str(excinfo.value) == message


def test_two_couplings_print_the_spin_numbers_matlab_prints():
    """A second coupling, at row 1, column 2, is reported as 'spins 1,2' beside the 'spins 3,1' of the first.

    Compared as a multiset, because the spin numbers are what is pinned here,
    not the order in which the pairs are visited.
    """

    spin_system = three_spin_system(scalar_coupling_12=50.0)

    printed = printed_spin_lines(spin_system, lambda line: ' for spins ' in line)

    assert sorted(printed) == sorted(MATLAB_TWO_PAIR_LINES)


def test_every_printed_spin_number_names_a_spin_that_carries_the_interaction(three_spin_number_system):
    """An identity that holds whatever the system: read as MATLAB numbers them, from 1, each number names its spin.

    The labframe Zeeman block reports every spin's isotropic Zeeman interaction
    once, so its numbers are exactly 1 to nspins; the anisotropic Zeeman, NQI
    and pair reports name only spins whose tensors carry that part, which the
    input system says independently of hamiltonian().
    """

    spin_system = copy.deepcopy(three_spin_number_system)
    printed = printed_spin_lines(spin_system, lambda line: ' for spin ' in line or ' for spins ' in line)

    # The numbers each kind of report printed, in the order printed
    def numbers_after(prefix):
        return [line[len(prefix) :].rstrip('.') for line in printed if line.startswith(prefix)]

    # Every spin once in the isotropic Zeeman reports, numbered from 1
    assert numbers_after('complete isotropic Zeeman interaction for spin ') == ['1', '2', '3']

    # The 1H and the 2H carry an anisotropic shift tensor; the 13C's is isotropic
    assert numbers_after('complete anisotropic Zeeman interaction for spin ') == ['1', '3']

    # Only the 2H, the third spin, has a quadrupole
    assert numbers_after('complete quadratic coupling for spin ') == ['3']

    # The one bilinear coupling, at row 3, column 1 of the input
    assert numbers_after('complete isotropic coupling for spins ') == ['3,1']
    assert numbers_after('complete anisotropic coupling for spins ') == ['3,1']


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        (1e6 - 1e6j, '+1.00000e+06-1.00000e+06i'),
        (-3e5 + 4e4j, '-3.00000e+05+4.00000e+04i'),
        (1e6 - 1e-9j, '+1.00000e+06-1.00000e-09i'),
        (2.5e6, '+2.50000e+06'),
        (1e6 + 0j, '+1.00000e+06'),
    ],
)
def test_the_printed_coefficient_keeps_its_imaginary_part_as_num2str_prints_it(value, expected):
    """num2str(x,'%+0.5e') prints real then imaginary part and 'i' (MATLAB R2025b, measured)."""
    from spintropy.kernel.hamiltonian import _fmte

    assert _fmte(value) == expected


def test_a_real_quadrupole_prints_the_coefficients_matlab_prints():
    """The input and the five lines are one hamiltonian.m run on R2025b; T(2,+2) is (1-1i) times 2*pi*1e6 by hand."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['14N'], 'output': 'hush'}
    tensor = 2 * np.pi * 1e6 * np.array([[1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 0.0]])
    inter = {'coupling': {'matrix': [[tensor]]}}
    spin_system = basis(create(sys_spec, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    printed = printed_spin_lines(assume(spin_system, 'labframe'), lambda line: ' T(2,' in line)
    assert [line.strip() for line in printed] == [
        'T(2,+2) x +6.28319e+06-6.28319e+06i Hz',
        'T(2,+1) x +0.00000e+00 Hz',
        'T(2, 0) x +0.00000e+00 Hz',
        'T(2,-1) x +0.00000e+00 Hz',
        'T(2,-2) x +6.28319e+06+6.28319e+06i Hz',
    ]
