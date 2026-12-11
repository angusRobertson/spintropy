"""Keyhole-validation parity for kernel/optimcon/optimcon.py.

The keyhole block of optimcon.m validates every element of ``control.keyholes`` before
absorbing the schedule: non-empty elements must be function handles, and each
handle must be both IDEMPOTENT and LINEAR, probed with random vectors:

    a=randn(size(spin_system.control.rho_init{1}));
    b=randn(size(spin_system.control.rho_init{1}));
    if norm(keyhole(a)-keyhole(keyhole(a)),2)/norm(a,2)>1e-6
        error('keyhole functions must be idempotent.');
    if norm(keyhole(a)+keyhole(b)-keyhole(a+b),2)/norm(a+b,2)>1e-6
        error('keyhole functions must be linear.');

A non-linear keyhole must be refused, not absorbed: GRAPE's adjoint identity
assumes the keyhole is a linear projector, and the symptom of a missing check
is not a crash but a silently wrong gradient.

These checks sit in the function body, not in ``_grumble``, so they are
unconditional exactly as MATLAB's are.

`optimcon()` FREEZES the optimisation problem, and the classes below the
keyhole ones pin that:

*   `control.isotopes` and `control.channels` are MANDATORY, and the channel
    map is 1-based indices into the isotope list;
*   `control.bsiegert` has a branch that derives the channel carriers and
    builds the Bloch-Siegert response operators through `bss_ops()`;
*   `control.carrier_ops`, `control.carrier_frq` and `control.parallel` are
    not INPUTS, and the catch-unparsed block refuses them;
*   the tail builds the ensemble case catalog, records `frozen_fields`,
    snapshots the problem into `control.invariants` and then DELETES the six
    heavy fields from the structure it returns.

The Bloch-Siegert numbers are not the function's own. They come from a MATLAB
oracle, which ran `optimcon()` under MATLAB R2025b with `control.bsiegert=true`
on the two-spin `1H`/`13C` system rebuilt by `bsiegert_system()` below, and
dumped `carrier_frq`, `frozen_fields`, `ens_sizes`, the catalog, every nonzero
of `resp_ops{1}` at `%.17g` and the verbatim refusal strings.

The `control.traj_pen` and `control.fid_type` blocks are pinned: every refusal
verbatim and in the `.m`'s order, the defaults, the report lines, and a spy
showing both fields reach `grape_hilb` through `grape_xy` and `ensemble`.

In the tail, `optimcon()` sorts the catalog by drift and cuts it into
`max(poolsize, 1)` contiguous `worker_cases` blocks with MATLAB's
`round(linspace(...))` edges, records `pool_id`, publishes the snapshot
WITHOUT the drifts and ships them as one `drift_slices` entry per block. The block
edges are pinned against an exact rational reference over a 64 x 40 grid, the sort
against a stable reference on a 96-row budget-permuted catalog, and the no-pool arm
by pinning the width to zero.

The last check in `optimcon.m`'s grumble, and so the first validation after grumble's two
type checks, refuses a nonempty keyhole schedule with `newton` or `goodwin` in
`sphten-liouv`, `zeeman-liouv` or `zeeman-wavef`. The class at the end pins the
message, the three formalisms and two methods it covers, the combinations it
leaves alone, its position after the type checks, and its position ahead of every
block of the function body.

Coverage: SCOPE31-PARTIAL — this pins the specific behaviour described
above. It is not full coverage of src/spintropy/kernel/optimcon/optimcon.py.
"""

from __future__ import annotations

import io
import math
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, hamiltonian, operator, optimcon, state

DIM = 4


def _spin_system():
    """Smallest spin_system that reaches the keyhole block.

    ``comp.isotopes`` is needed here: the ``control.isotopes`` block of
    optimcon.m validates every entry of ``control.isotopes`` against it, and
    that block sits ahead of every other block these tests exercise.
    """
    return {
        'sys': {'output': 'hush'},
        'comp': {'isotopes': ['1H', '13C']},
        'bas': {'formalism': 'sphten-liouv'},
        'tols': {
            'liouv_zero': 1e-10,
            'prop_chop': 1e-10,
            'inter_cutoff': 1e-10,
            'small_matrix': 200,
            'dense_matrix': 0.5,
            'krylov_tol': 1e-9,
            'prop_norm': 2.0,
        },
    }


def _control(keyholes=None):
    control = {
        'isotopes': ['1H'],
        'channels': [1],
        'drifts': [[np.zeros((DIM, DIM))]],
        'operators': [np.eye(DIM)],
        'rho_init': [np.ones(DIM)],
        'rho_targ': [np.ones(DIM)],
        'pwr_levels': np.array([1.0]),
        'pulse_dt': 1e-4 * np.ones(3),
        'method': 'lbfgs',
    }
    if keyholes is not None:
        control['keyholes'] = keyholes
    return control


def _projector(v):
    """Idempotent and linear: keeps the first half of the state vector."""
    out = np.zeros_like(np.asarray(v, dtype=float))
    out[: DIM // 2] = np.asarray(v, dtype=float)[: DIM // 2]
    return out


class TestValidKeyholesAccepted:
    def test_projector_is_absorbed(self):
        keyholes = [None, _projector, None]
        spin_system = optimcon(_spin_system(), _control(keyholes))
        assert spin_system['control']['keyholes'][1] is _projector

    def test_all_empty_schedule_is_absorbed(self):
        spin_system = optimcon(_spin_system(), _control([None, None, None]))
        assert spin_system['control']['keyholes'] == [None, None, None]


class TestInvalidKeyholesRejected:
    def test_non_callable_element(self):
        with pytest.raises(ValueError, match='elements of control.keyholes'):
            optimcon(_spin_system(), _control([None, 42, None]))

    def test_non_idempotent_keyhole(self):
        """Linear but not idempotent: doubling.

        The schedule is padded to ``pulse_ntpts`` because optimcon.m
        refuses a keyhole count that does not match, before it ever probes
        an element.
        """
        with pytest.raises(ValueError, match='keyhole functions must be idempotent.'):
            optimcon(_spin_system(), _control([lambda v: 2.0 * np.asarray(v), None, None]))

    def test_non_linear_keyhole(self):
        """Element-wise absolute value: idempotent (abs(abs(a)) == abs(a)) but not
        linear, so it must be caught by the SECOND probe, not the first.

        The seed is not decoration. optimcon's probe draws `a` and `b` from
        an unseeded randn, mirroring the two randn draws of the keyhole probe
        in optimcon.m, and for this keyhole |a| + |b| - |a+b| is EXACTLY zero
        whenever a and b share signs element-wise. At DIM=4 that is 2^-4 of
        draws, so an unseeded test fails at random, for reasons having nothing
        to do with the code under test.

        Seeding the test rather than the probe keeps the probe as the `.m`
        has it: the randomness is MATLAB's, and it stays.
        """
        # Seed 0 gives a violation ratio of 0.184, far above the 1e-6 threshold
        np.random.seed(0)
        with pytest.raises(ValueError, match='keyhole functions must be linear.'):
            optimcon(_spin_system(), _control([lambda v: np.abs(v), None, None]))

    def test_container_type_guard_still_present(self):
        with pytest.raises(ValueError, match='control.keyholes must be a list.'):
            optimcon(_spin_system(), _control(keyholes=_projector))


def test_probe_does_not_mutate_the_caller_vector():
    """MATLAB has copy-on-write value semantics; NumPy does not.

    A keyhole that projects IN PLACE would, without defensive copies, leave
    the idempotency denominator computed from an already-projected vector —
    potentially zero, turning the comparison into ``nan > 1e-6`` == False and
    silently passing a broken keyhole.
    """

    def in_place_projector(v):
        v = np.asarray(v, dtype=float)
        v[DIM // 2 :] = 0.0
        return v

    spin_system = optimcon(_spin_system(), _control([in_place_projector, None, None]))
    assert spin_system['control']['keyholes'][0] is in_place_projector


def _nonhermitian(dim=DIM):
    """Upper-triangular matrix, so A != A' by a wide margin."""
    return np.triu(np.ones((dim, dim)))


class TestHermiticityGate:
    """optimcon.m's `herm_gens` predicate and its three call sites.

    The predicate is

        herm_gens=ismember(spin_system.bas.formalism,...
                           {'zeeman-hilb','zeeman-wavef'})||...
                  strcmp(spin_system.control.method,'goodwin');

    and it applies to control.operators, control.off_ops and control.drifts.
    """

    def test_zeeman_hilb_still_refuses_non_hermitian_controls(self):
        spin_system = _spin_system()
        spin_system['bas']['formalism'] = 'zeeman-hilb'
        control = _control()
        control['operators'] = [_nonhermitian()]
        with pytest.raises(ValueError, match='all control generators must be Hermitian in zeeman-hilb'):
            optimcon(spin_system, control)

    def test_zeeman_wavef_refuses_non_hermitian_controls(self):
        """The first limb beyond zeeman-hilb: zeeman-wavef."""
        spin_system = _spin_system()
        spin_system['bas']['formalism'] = 'zeeman-wavef'
        control = _control()
        control['operators'] = [_nonhermitian()]
        with pytest.raises(ValueError, match='all control generators must be Hermitian in zeeman-hilb'):
            optimcon(spin_system, control)

    def test_goodwin_refuses_non_hermitian_controls(self):
        """The second limb: Goodwin's Hessian assumes unitary propagation."""
        control = _control()
        control['method'] = 'goodwin'
        control['operators'] = [_nonhermitian()]
        with pytest.raises(ValueError, match="control.method='goodwin'"):
            optimcon(_spin_system(), control)

    def test_gate_closed_accepts_non_hermitian_controls(self):
        """Mutation test: with neither limb satisfied the check must not run.

        `sphten-liouv` plus `lbfgs` is exactly the fixture the other tests
        use, so a green test above proves the Hermiticity branch fired only
        if this one shows the same input sailing through.
        """
        control = _control()
        control['operators'] = [_nonhermitian()]
        spin_system = optimcon(_spin_system(), control)
        assert spin_system['control']['ncontrols'] == 1

    def test_offset_operators_are_now_checked(self):
        """The predicate covers control.off_ops: zeeman-wavef refuses a non-Hermitian offset operator."""
        spin_system = _spin_system()
        spin_system['bas']['formalism'] = 'zeeman-wavef'
        control = _control()
        control['offsets'] = [np.array([0.0])]
        control['off_ops'] = [_nonhermitian()]
        with pytest.raises(ValueError, match='all offset operators must be Hermitian'):
            optimcon(spin_system, control)

    def test_drift_generators_are_checked_under_goodwin(self):
        control = _control()
        control['method'] = 'goodwin'
        control['drifts'] = [[_nonhermitian()]]
        with pytest.raises(ValueError, match='all drift generators must be Hermitian'):
            optimcon(_spin_system(), control)


class TestUpstreamRefusals:
    """Eight input-validation refusals of optimcon.m."""

    def test_non_finite_power_level(self):
        control = _control()
        control['pwr_levels'] = np.array([np.inf])
        with pytest.raises(ValueError, match='row vector of finite positive real numbers'):
            optimcon(_spin_system(), control)

    @pytest.mark.filterwarnings('ignore::numpy.exceptions.ComplexWarning')
    @pytest.mark.parametrize(
        'pwr_levels',
        [
            np.array([2 * np.pi * 1e3 + 5j]),
            np.array([1.0 + 0j, 2.0 + 1j]),
            1 + 2j,
            [1 + 2j],
            np.True_,
            True,
            np.array([True, True]),
            '5',
            ['5'],
            None,
        ],
    )
    def test_a_non_numeric_or_complex_power_level_is_refused(self, pwr_levels):
        """isnumeric and isreal: R2025b refuses each kind, with this message."""
        control = _control()
        control['pwr_levels'] = pwr_levels
        with pytest.raises(
            ValueError, match='^control.pwr_levels must be a row vector of finite positive real numbers.$'
        ):
            optimcon(_spin_system(), control)

    @pytest.mark.parametrize(
        'pwr_levels, expected',
        [
            (np.array([1.0, 2.0]), [1.0, 2.0]),
            ([1.0, 2.0], [1.0, 2.0]),
            ([3, 4], [3.0, 4.0]),
            (5.0, [5.0]),
            (5, [5.0]),
            (np.int32(5), [5.0]),
            (np.array([5 + 0j]), [5.0]),
        ],
    )
    def test_a_working_power_level_is_stored_as_before(self, pwr_levels, expected):
        """Real numeric input keeps its value as float64; a zero imaginary part is MATLAB's narrowed 5+0i."""
        control = _control()
        control['pwr_levels'] = pwr_levels
        stored = optimcon(_spin_system(), control)['control']['pwr_levels']
        assert stored.dtype == np.float64
        assert stored.tolist() == expected

    @pytest.mark.parametrize('n_slices', [2, 4])
    def test_a_drift_of_neither_one_nor_n_slices_is_refused(self, n_slices):
        """The .m's first clause, with its message: the fixture has three time points."""
        control = _control()
        control['drifts'] = [[np.zeros((DIM, DIM))] * n_slices]
        with pytest.raises(ValueError) as refusal:
            optimcon(_spin_system(), control)
        assert str(refusal.value) == f'need either 1 or 3 elements in control.drift{{1}}, found {n_slices} elements.'

    def test_the_drift_count_refusal_numbers_the_member_from_one(self):
        """R2025b on {{H,H,H},{H,H}}: the second member is control.drift{2}."""
        control = _control()
        control['drifts'] = [[np.zeros((DIM, DIM))] * 3, [np.zeros((DIM, DIM))] * 2]
        with pytest.raises(ValueError) as refusal:
            optimcon(_spin_system(), control)
        assert str(refusal.value) == 'need either 1 or 3 elements in control.drift{2}, found 2 elements.'

    def test_the_drift_count_refusal_precedes_the_dimension_refusal_of_its_own_member(self):
        """The .m's order within one member: the count first, then the dimension."""
        control = _control()
        control['drifts'] = [[np.zeros((DIM, DIM - 1))] * 2]
        with pytest.raises(ValueError, match='need either 1 or 3 elements'):
            optimcon(_spin_system(), control)

    def test_a_structure_fault_in_a_later_member_waits_for_the_earlier_members_count(self):
        """The .m walks members in turn, so the first member's count fault is the one reported."""
        control = _control()
        control['drifts'] = [[np.zeros((DIM, DIM))] * 2, np.zeros((DIM, DIM))]
        with pytest.raises(ValueError, match=r'control\.drift\{1\}, found 2 elements'):
            optimcon(_spin_system(), control)

    def test_drifts_of_unequal_slice_counts_are_refused(self):
        """The .m's second clause: 1 and N are each allowed, but not side by side."""
        control = _control()
        control['drifts'] = [[np.zeros((DIM, DIM))], [np.zeros((DIM, DIM))] * 3]
        with pytest.raises(ValueError) as refusal:
            optimcon(_spin_system(), control)
        assert str(refusal.value) == 'all time-dependent drifts must have the same number of time slices.'

    @pytest.mark.parametrize('n_members, n_slices', [(1, 1), (1, 3), (2, 1), (2, 3)])
    def test_drift_ensembles_the_two_clauses_allow_are_absorbed(self, n_members, n_slices):
        """Equal members of 1 or N slices, which R2025b also accepts."""
        control = _control()
        control['drifts'] = [[np.zeros((DIM, DIM))] * n_slices for _ in range(n_members)]
        assert optimcon(_spin_system(), control)['control']['ndrifts'] == n_members

    def test_the_equal_slices_clause_waits_for_every_members_count(self):
        """The .m's second clause follows its loop, so the third member's count is reported, not the mismatch."""
        control = _control()
        control['drifts'] = [[np.zeros((DIM, DIM))], [np.zeros((DIM, DIM))] * 3, [np.zeros((DIM, DIM))] * 2]
        with pytest.raises(ValueError) as refusal:
            optimcon(_spin_system(), control)
        assert str(refusal.value) == 'need either 1 or 3 elements in control.drift{3}, found 2 elements.'

    def test_a_dimension_fault_in_a_later_member_waits_for_the_earlier_members_count(self):
        """The .m's clauses run member by member, not clause by clause over all members."""
        control = _control()
        control['drifts'] = [[np.zeros((DIM, DIM))] * 2, [np.zeros((DIM, DIM - 1))]]
        with pytest.raises(ValueError) as refusal:
            optimcon(_spin_system(), control)
        assert str(refusal.value) == 'need either 1 or 3 elements in control.drift{1}, found 2 elements.'

    def test_an_earlier_members_dimension_fault_comes_before_a_later_members_count(self):
        """The other order of the same two faults, with the same reading of the .m's loop."""
        control = _control()
        control['drifts'] = [[np.zeros((DIM, DIM - 1))], [np.zeros((DIM, DIM))] * 2]
        with pytest.raises(ValueError, match='^drift generators must have the same dimension'):
            optimcon(_spin_system(), control)

    def test_the_smallest_imaginary_part_is_still_complex_to_the_power_level_check(self):
        """isreal has no tolerance: any nonzero imaginary part keeps MATLAB's value complex."""
        control = _control()
        control['pwr_levels'] = np.array([1.0 + 0j, 2.0 + 1e-300j])
        with pytest.raises(ValueError, match='row vector of finite positive real numbers'):
            optimcon(_spin_system(), control)

    @pytest.mark.parametrize('pwr_levels', [5 + 0j, [5 + 0j]])
    def test_a_python_complex_of_zero_imaginary_part_is_matlabs_narrowed_real(self, pwr_levels):
        """MATLAB narrows 5+0i to the real 5 before the check sees it."""
        control = _control()
        control['pwr_levels'] = pwr_levels
        stored = optimcon(_spin_system(), control)['control']['pwr_levels']
        assert stored.dtype == np.float64
        assert stored.tolist() == [5.0]

    def test_offset_operator_dimension(self):
        control = _control()
        control['offsets'] = [np.array([0.0])]
        control['off_ops'] = [np.eye(DIM - 1)]
        with pytest.raises(ValueError, match='control.off_ops must have the same dimension'):
            optimcon(_spin_system(), control)

    def test_drift_generator_dimension(self):
        """upstream compares BOTH dimensions, so a non-square drift is caught."""
        control = _control()
        control['drifts'] = [[np.zeros((DIM, DIM - 1))]]
        with pytest.raises(ValueError, match='drift generators must have the same dimension'):
            optimcon(_spin_system(), control)

    def test_keyhole_count(self):
        with pytest.raises(ValueError, match='control.keyholes must have 3 elements.'):
            optimcon(_spin_system(), _control([None, None]))

    def test_penalty_weight_count(self):
        control = _control()
        control['penalties'] = ['SNS']
        control['p_weights'] = np.array([100.0, 1.0])
        with pytest.raises(ValueError, match='one weight per entry in control.penalties'):
            optimcon(_spin_system(), control)

    def test_nan_upper_bound(self):
        control = _control()
        control['u_bound'] = np.nan
        control['l_bound'] = -1.0
        with pytest.raises(ValueError, match='control.u_bound must be a real scalar or a real array, free of NaN.'):
            optimcon(_spin_system(), control)

    def test_nan_lower_bound(self):
        control = _control()
        control['u_bound'] = 1.0
        control['l_bound'] = np.nan
        with pytest.raises(ValueError, match='control.l_bound must be a real scalar or a real array, free of NaN.'):
            optimcon(_spin_system(), control)

    def test_nan_budget(self):
        control = _control()
        control['budget'] = np.nan
        with pytest.raises(ValueError, match='control.budget must be a positive real scalar.'):
            optimcon(_spin_system(), control)

    def test_fractional_budget_above_one(self):
        control = _control()
        control['budget'] = 2.5
        with pytest.raises(ValueError, match='a control.budget above one must be an integer member count.'):
            optimcon(_spin_system(), control)

    def test_fractional_budget_below_one_is_accepted(self):
        """The integer rule bites only above one: a fraction is a proportion."""
        control = _control()
        control['budget'] = 0.5
        spin_system = optimcon(_spin_system(), control)
        assert spin_system['control']['budget'] == 0.5


# ---------------------------------------------------------------------------
# Isotopes, channels, the Bloch-Siegert inputs and the freeze tail of optimcon.m
# ---------------------------------------------------------------------------


def _report_log(spin_system):
    """Swap the hush for a buffer so report() lines can be read back."""

    buffer = io.StringIO()
    spin_system['sys'] = dict(spin_system['sys'])
    spin_system['sys']['output'] = buffer
    return buffer


class TestIsotopeListIsMandatory:
    """The `control.isotopes` block of optimcon.m."""

    def test_absent_isotope_list_is_refused(self):
        control = _control()
        del control['isotopes']
        with pytest.raises(ValueError, match='active isotope list must be supplied in control.isotopes field.'):
            optimcon(_spin_system(), control)

    def test_isotope_list_must_be_a_list(self):
        control = _control()
        control['isotopes'] = '1H'
        with pytest.raises(ValueError, match='control.isotopes must be a list of character strings.'):
            optimcon(_spin_system(), control)

    def test_isotope_list_elements_must_be_strings(self):
        control = _control()
        control['isotopes'] = [1]
        with pytest.raises(ValueError, match='control.isotopes must be a list of character strings.'):
            optimcon(_spin_system(), control)

    def test_isotopes_must_be_present_in_the_system(self):
        control = _control()
        control['isotopes'] = ['15N']
        with pytest.raises(ValueError, match='control.isotopes refers to spins that are not present.'):
            optimcon(_spin_system(), control)

    def test_the_list_is_absorbed_and_consumed(self):
        """Absorbed onto spin_system.control, and gone from the raw structure.

        If it were not consumed the catch-unparsed block would refuse it, so a
        clean return is itself the proof that rmfield's counterpart ran.
        """
        spin_system = optimcon(_spin_system(), _control())
        assert spin_system['control']['isotopes'] == ['1H']


class TestChannelMapIsMandatory:
    """The `control.channels` block of optimcon.m and its one-element-per-control-operator check."""

    def test_absent_channel_map_is_refused(self):
        control = _control()
        del control['channels']
        with pytest.raises(ValueError, match='control channel map must be supplied in control.channels field.'):
            optimcon(_spin_system(), control)

    def test_a_non_numeric_channel_map_is_refused(self):
        """`isnumeric` first: without it np.mod would raise a TypeError instead."""

        control = _control()
        control['channels'] = ['1H']
        with pytest.raises(ValueError, match='control.channels must be a real numeric vector.'):
            optimcon(_spin_system(), control)

    def test_a_complex_channel_map_is_refused(self):
        control = _control()
        control['channels'] = np.array([1 + 1j])
        with pytest.raises(ValueError, match='control.channels must be a real numeric vector.'):
            optimcon(_spin_system(), control)

    def test_a_matrix_channel_map_is_refused(self):
        """MATLAB's isvector() gate; it is what makes the (:) flatten unambiguous."""

        control = _control()
        control['channels'] = np.ones((2, 2), dtype=int)
        with pytest.raises(ValueError, match='control.channels must be a real numeric vector.'):
            optimcon(_spin_system(), control)

    def test_an_empty_channel_map_is_refused(self):
        control = _control()
        control['channels'] = np.array([], dtype=int)
        with pytest.raises(ValueError, match='control.channels must be a real numeric vector.'):
            optimcon(_spin_system(), control)

    def test_a_fractional_channel_index_is_refused(self):
        control = _control()
        control['channels'] = np.array([1.5])
        with pytest.raises(ValueError, match='elements of control.channels must be positive integers.'):
            optimcon(_spin_system(), control)

    def test_a_zero_channel_index_is_refused(self):
        """One-based: zero is out of range, not the first element."""

        control = _control()
        control['channels'] = np.array([0])
        with pytest.raises(ValueError, match='elements of control.channels must be positive integers.'):
            optimcon(_spin_system(), control)

    def test_an_out_of_range_channel_index_is_refused(self):
        control = _control()
        control['channels'] = np.array([2])
        with pytest.raises(ValueError, match='elements of control.channels must not exceed isotope count.'):
            optimcon(_spin_system(), control)

    def test_the_channel_count_must_match_the_control_operator_count(self):
        control = _control()
        control['channels'] = np.array([1, 1])
        with pytest.raises(ValueError, match='control.channels must have one element per control operator.'):
            optimcon(_spin_system(), control)

    def test_the_map_is_stored_one_based(self):
        """optimcon.m subscripts control.isotopes with it directly, as `isotopes(channels)`."""

        spin_system = optimcon(_spin_system(), _control())
        assert np.array_equal(spin_system['control']['channels'], np.array([1]))
        assert spin_system['control']['isotopes'][spin_system['control']['channels'][0] - 1] == '1H'

    def test_a_scalar_channel_map_is_accepted(self):
        """MATLAB's isvector(1) is true, so a 1x1 channel map is legal."""

        control = _control()
        control['channels'] = 1
        spin_system = optimcon(_spin_system(), control)
        assert np.array_equal(spin_system['control']['channels'], np.array([1]))


class TestSteadyStatesRequireSphtenLiouv:
    """The stroboscopic steady-state formalism check of optimcon.m."""

    def test_steady_state_under_zeeman_hilb_is_refused(self):
        spin_system = _spin_system()
        spin_system['bas']['formalism'] = 'zeeman-hilb'
        control = _control()
        control['steady'] = True
        with pytest.raises(ValueError, match='stroboscopic steady states require sphten-liouv formalism.'):
            optimcon(spin_system, control)

    def test_steady_state_under_sphten_liouv_is_accepted(self):
        """Mutation guard: the refusal above must come from the formalism."""

        control = _control()
        control['steady'] = True
        spin_system = optimcon(_spin_system(), control)
        assert spin_system['control']['steady'] is True

    def test_a_false_switch_is_accepted_in_any_formalism(self):
        spin_system = _spin_system()
        spin_system['bas']['formalism'] = 'zeeman-hilb'
        control = _control()
        control['steady'] = False
        assert optimcon(spin_system, control)['control']['steady'] is False


class TestPulseDtMustBeFinite:
    """The `control.pulse_dt` finiteness clause of optimcon.m.

    `np.nan <= 0` and `np.inf <= 0` are both False, so a check written as
    `<= 0` alone absorbs both without a word.
    """

    def test_an_infinite_interval_is_refused(self):
        control = _control()
        control['pulse_dt'] = np.array([1e-4, np.inf, 1e-4])
        with pytest.raises(ValueError, match='control.pulse_dt must be a row vector of positive real numbers.'):
            optimcon(_spin_system(), control)

    def test_a_nan_interval_is_refused(self):
        control = _control()
        control['pulse_dt'] = np.array([1e-4, np.nan, 1e-4])
        with pytest.raises(ValueError, match='control.pulse_dt must be a row vector of positive real numbers.'):
            optimcon(_spin_system(), control)


class TestFreezeMaskAndWaveformBasis:
    """The `control.basis` exclusion in the freeze-mask block of optimcon.m."""

    def test_a_freeze_mask_cannot_be_combined_with_a_basis(self):
        control = _control()
        control['freeze'] = np.array([[True, False, False]])
        control['basis'] = np.eye(3)
        with pytest.raises(ValueError, match='control.freeze cannot be combined with control.basis.'):
            optimcon(_spin_system(), control)

    def test_a_freeze_mask_alone_is_accepted(self):
        control = _control()
        control['freeze'] = np.array([[True, False, False]])
        spin_system = optimcon(_spin_system(), control)
        assert spin_system['control']['freeze'].tolist() == [[True, False, False]]

    def test_a_basis_alone_is_accepted(self):
        control = _control()
        control['basis'] = np.eye(3)
        spin_system = optimcon(_spin_system(), control)
        assert spin_system['control']['basis'].shape == (3, 3)


class TestEnsembleCorrelationCrossChecks:
    """The `control.ens_corrs` block of optimcon.m (three), and the `rho_ens` check
    after `ens_catalog()` (the fourth, in the tail)."""

    def test_rho_ens_cannot_be_combined(self):
        control = _control()
        control['ens_corrs'] = ['rho_ens', 'rho_drift']
        with pytest.raises(ValueError, match='rho_ens cannot be combined with other ensemble correlations.'):
            optimcon(_spin_system(), control)

    def test_rho_drift_needs_one_state_pair_per_drift(self):
        control = _control()
        control['rho_init'] = [np.ones(DIM), np.ones(DIM)]
        control['rho_targ'] = [np.ones(DIM), np.ones(DIM)]
        control['ens_corrs'] = ['rho_drift']
        with pytest.raises(ValueError, match='rho_drift correlation needs one state pair per drift.'):
            optimcon(_spin_system(), control)

    def test_power_drift_needs_one_power_level_per_drift(self):
        control = _control()
        control['pwr_levels'] = np.array([1.0, 2.0])
        control['ens_corrs'] = ['power_drift']
        with pytest.raises(ValueError, match='power_drift correlation needs one power level per drift.'):
            optimcon(_spin_system(), control)

    def test_matched_correlations_are_accepted(self):
        """Mutation guard for all three: the counts, not the names, refuse."""

        control = _control()
        control['ens_corrs'] = ['rho_drift']
        spin_system = optimcon(_spin_system(), control)
        assert spin_system['control']['ens_corrs'] == ['rho_drift']

    def test_rho_ens_needs_one_state_pair_per_ensemble_member(self):
        """The fourth guard, and the only one that needs ens_sizes to exist.

        `prod(ens_sizes(2:end))` drops the STATE-PAIR dimension and keeps the
        other five, so it rebases to `ens_sizes[1:]`, not `ens_sizes[2:]`.
        """

        control = _control()
        control['rho_init'] = [np.ones(DIM), np.ones(DIM)]
        control['rho_targ'] = [np.ones(DIM), np.ones(DIM)]
        control['ens_corrs'] = ['rho_ens']
        with pytest.raises(ValueError, match='rho_ens correlation needs one state pair per ensemble member.'):
            optimcon(_spin_system(), control)

    def test_rho_ens_with_a_matching_count_is_accepted(self):
        control = _control()
        control['ens_corrs'] = ['rho_ens']
        spin_system = optimcon(_spin_system(), control)
        assert int(np.prod(spin_system['control']['ens_sizes'][1:])) == 1

    def test_the_rho_ens_guard_drops_only_the_state_pair_dimension(self):
        """`prod(ens_sizes(2:end))` rebases to `[1:]`, and NOT to `[2:]`.

        Every case above has all six grid dimensions at one, where the two
        slicings agree and the test cannot tell them apart. Here the drift
        dimension is two: `[1:]` products to 2 and two state pairs satisfy it,
        `[2:]` products to 1 and would refuse this structure outright.
        """

        control = _control()
        control['drifts'] = [[np.zeros((DIM, DIM))], [np.zeros((DIM, DIM))]]
        control['rho_init'] = [np.ones(DIM), np.ones(DIM)]
        control['rho_targ'] = [np.ones(DIM), np.ones(DIM)]
        control['ens_corrs'] = ['rho_ens']
        spin_system = optimcon(_spin_system(), control)
        assert spin_system['control']['ens_sizes'].tolist() == [2, 2, 1, 1, 1, 1]
        assert int(np.prod(spin_system['control']['ens_sizes'][1:])) == 2
        assert int(np.prod(spin_system['control']['ens_sizes'][2:])) == 1


class TestRetiredControlFields:
    """Three inputs that are not part of the control structure.

    Each falls through to the catch-unparsed block, which is the whole
    point -- Spinach reads none of them anywhere in its kernel.
    """

    @pytest.mark.parametrize(
        'field, value',
        [
            ('carrier_ops', [np.eye(DIM)]),
            ('carrier_frq', np.array([1.0])),
            ('parallel', 'ensemble'),
        ],
    )
    def test_a_retired_field_is_refused(self, field, value):
        control = _control()
        control[field] = value
        with pytest.raises(ValueError, match='there are problems with the control structure.'):
            optimcon(_spin_system(), control)

    def test_no_parallelisation_strategy_is_stored_or_reported(self):
        spin_system = _spin_system()
        log = _report_log(spin_system)
        spin_system = optimcon(spin_system, _control())
        assert 'parallel' not in spin_system['control']
        assert 'Parallelisation strategy' not in log.getvalue()

    def test_carrier_frq_is_derived_not_accepted(self):
        """It is absent unless the Bloch-Siegert branch put it there."""

        spin_system = optimcon(_spin_system(), _control())
        assert 'carrier_frq' not in spin_system['control']


class TestTheFreezeTail:
    """optimcon.m's tail -- everything after the catch-unparsed block."""

    def test_the_catalog_and_the_grid_sizes_are_published(self):
        """MATLAB dumped ens_sizes [1 1 1 1 1 1] and catalog [1 1 1 1 1 1]."""

        spin_system = optimcon(_spin_system(), _control())
        assert spin_system['control']['ens_sizes'].tolist() == [1, 1, 1, 1, 1, 1]
        assert spin_system['control']['catalog'].tolist() == [[1, 1, 1, 1, 1, 1]]

    def test_frozen_fields_is_the_filtered_list_in_declared_order(self):
        """`isfield` with a cell array keeps the DECLARED order, not the struct's."""

        spin_system = optimcon(_spin_system(), _control())
        assert spin_system['control']['frozen_fields'] == ['drifts', 'operators', 'off_ops']

    def test_the_trapezium_commutators_join_the_frozen_list(self):
        control = _control()
        control['integrator'] = 'trapezium'
        spin_system = optimcon(_spin_system(), control)
        assert spin_system['control']['frozen_fields'] == [
            'drifts',
            'operators',
            'off_ops',
            'cc_comm',
            'cc_comm_idx',
        ]

    def test_the_frozen_fields_are_gone_from_the_returned_structure(self):
        spin_system = optimcon(_spin_system(), _control())
        for name in spin_system['control']['frozen_fields']:
            assert name not in spin_system['control']

    def test_the_drift_generators_live_only_in_the_drift_slices(self):
        """`common.control=rmfield(common.control,'drifts')`: the snapshot does not carry them.

        No `_drift_store` is kept, `frozen_fields` names `drifts` (so the
        live structure loses it), and the one drift of this fixture reaches the
        one block that holds the one case, by value.
        """

        spin_system = optimcon(_spin_system(), _control())
        assert '_drift_store' not in spin_system['control']
        assert '_drift_store' not in spin_system['control']['invariants']['control']
        assert 'drifts' in spin_system['control']['frozen_fields']
        assert 'drifts' not in spin_system['control']
        assert 'drifts' not in spin_system['control']['invariants']['control']
        (block,) = [b for b, cases in enumerate(spin_system['control']['worker_cases']) if cases.size]
        drift_slice = spin_system['control']['drift_slices'][block]
        assert len(drift_slice) == 1
        assert np.array_equal(drift_slice[0][0], np.zeros((DIM, DIM)))

    def test_the_snapshot_is_a_plain_dict_and_carries_every_frozen_field_but_the_drifts(self):
        spin_system = optimcon(_spin_system(), _control())
        invariants = spin_system['control']['invariants']
        assert type(invariants) is dict
        for name in spin_system['control']['frozen_fields']:
            assert (name in invariants['control']) is (name != 'drifts')

    def test_the_snapshot_holds_no_self_reference_and_no_drift_slice(self):
        """The Constant is built from its right-hand side first, and before the slices exist."""

        spin_system = optimcon(_spin_system(), _control())
        assert 'invariants' not in spin_system['control']['invariants']['control']
        assert 'drift_slices' not in spin_system['control']['invariants']['control']

    def test_the_snapshot_survives_a_later_edit_of_the_live_control(self):
        """MATLAB's Constant is a value copy; a bare dict reference would not be."""

        spin_system = optimcon(_spin_system(), _control())
        spin_system['control']['operators'] = 'clobbered'
        assert spin_system['control']['invariants']['control']['operators'] != 'clobbered'

    def test_the_snapshot_is_a_two_level_shallow_copy(self):
        """`parallel.pool.Constant(common)` is a value snapshot, and the
        minimum that reproduces it is one dict copy at the top level plus one of
        `control` -- enough to survive the `del` loop on the next line.

        Deeper would defeat the purpose: a `deepcopy` would duplicate every
        heavy operator, which is exactly what the snapshot exists to avoid.
        So the top level is asserted SHARED and `control` asserted COPIED.
        """

        spin_system = optimcon(_spin_system(), _control())
        invariants = spin_system['control']['invariants']
        assert invariants['tols'] is spin_system['tols']
        assert invariants['bas'] is spin_system['bas']
        assert invariants['control'] is not spin_system['control']

    def test_the_control_copy_is_shallow_so_nothing_heavy_is_duplicated(self):
        """`dict(control)` and not `deepcopy(control)`.

        Every entry that survives the freeze is asserted to be the SAME object
        on both sides. A deepcopy would pass every other test in this class and
        would silently double the memory of every optimal control problem.
        """

        spin_system = optimcon(_spin_system(), _control())
        frozen = spin_system['control']['invariants']['control']
        for name in ('rho_init', 'rho_targ', 'pwr_levels', 'keyholes', 'penalties', 'worker_cases'):
            assert frozen[name] is spin_system['control'][name]

    def test_the_snapshot_carries_the_worker_cases_and_the_pool_id(self, monkeypatch):
        """The Constant is published after both are set, so `ens_block` reads its block from it."""

        _pin_width(monkeypatch, 3)
        spin_system = optimcon(_spin_system(), _drift_control(n_drifts=3, n_pairs=2, n_powers=2))
        frozen = spin_system['control']['invariants']['control']
        assert frozen['pool_id'] == 3
        assert len(frozen['worker_cases']) == 3
        assert frozen['frozen_fields'] == spin_system['control']['frozen_fields']

    def test_the_new_fields_are_created_in_matlab_order(self):
        """`frozen_fields`, `worker_cases`, `pool_id`, `invariants`, `drift_slices`, as the `.m` assigns them."""

        spin_system = optimcon(_spin_system(), _control())
        keys = list(spin_system['control'])
        positions = [
            keys.index(name) for name in ('frozen_fields', 'worker_cases', 'pool_id', 'invariants', 'drift_slices')
        ]
        assert positions == sorted(positions)
        assert keys[-5:] == ['frozen_fields', 'worker_cases', 'pool_id', 'invariants', 'drift_slices']

    def test_the_tail_reports_the_case_count_and_the_load_balance(self):
        spin_system = _spin_system()
        log = _report_log(spin_system)
        spin_system = optimcon(spin_system, _control())
        lines = log.getvalue()
        assert 'Ensemble cases per objective evaluation' in lines
        assert 'Parallel pool size, workers' in lines
        assert 'Ensemble parallel efficiency ceiling' in lines

    @pytest.mark.parametrize(
        'pwr_levels, n_cases, ceiling',
        [
            (np.array([1.0]), '1', '0.500'),
            (np.array([1.0, 2.0, 3.0]), '3', '0.750'),
        ],
    )
    def test_the_load_balance_ceiling_matches_matlab(self, monkeypatch, pwr_levels, n_cases, ceiling):
        """`n_cases/(nworkers*ceil(n_cases/nworkers))`, measured on both sides.

        MATLAB R2025b with a two-worker pool printed `0.500` for one case and
        `0.750` for three. `poolsize()` is the session pool's
        width, the CPUs unless a worker count was asked for, so it is pinned
        to two here, the width of that MATLAB pool.

        Three cases over two workers is the discriminating pair: a FLOOR in
        place of the ceiling gives 1.500, not 0.750.
        """

        _pin_width(monkeypatch, 2)
        control = _control()
        control['pwr_levels'] = pwr_levels
        spin_system = _spin_system()
        log = _report_log(spin_system)
        optimcon(spin_system, control)
        lines = log.getvalue()
        assert f'{"Ensemble cases per objective evaluation":60s}{n_cases}' in lines
        assert f'{"Parallel pool size, workers":60s}2' in lines
        assert f'{"Ensemble parallel efficiency ceiling":60s}{ceiling}' in lines

    def test_the_bfgs_history_label_lost_its_l(self):
        """The BFGS history block of optimcon.m covers lbfgs AND rbfgs, so its label has no L."""

        spin_system = _spin_system()
        log = _report_log(spin_system)
        optimcon(spin_system, _control())
        assert 'Number of gradients in BFGS history' in log.getvalue()
        assert 'LBFGS history' not in log.getvalue()


# ---------------------------------------------------------------------------
# Contiguous case blocks, pool identity, drift slices
# ---------------------------------------------------------------------------


def _pin_width(monkeypatch, width):
    """Pin the pool width `optimcon()` reads; `parfor()` bound its own `poolsize` at import and is unaffected."""

    import spintropy

    monkeypatch.setattr(spintropy, 'poolsize', lambda: width, raising=False)


def _drift_control(n_drifts, n_pairs, n_powers, budget=None):
    """`_control()` grown to a catalog of `n_pairs x n_drifts x n_powers` cases with DISTINCT drifts."""

    control = _control()
    control['drifts'] = [[(k + 1.0) * np.diag(np.arange(1.0, DIM + 1.0))] for k in range(n_drifts)]
    control['rho_init'] = [(p + 1.0) * np.ones(DIM) for p in range(n_pairs)]
    control['rho_targ'] = [(p + 2.0) * np.ones(DIM) for p in range(n_pairs)]
    control['pwr_levels'] = np.arange(1.0, n_powers + 1.0)
    if budget is not None:
        control['budget'] = budget
    return control


def _round_half_away(q):
    """MATLAB `round` of a NON-NEGATIVE exact rational: ties go up, and nothing is ever inexact."""

    return math.floor(q + Fraction(1, 2))


class TestTheWorkerCaseBlocks:
    """`[~,order]=sortrows(catalog,2); edges=round(linspace(0,n_cases,nblocks+1)); mat2cell(order',1,diff(edges))'`."""

    @pytest.mark.parametrize(
        'n_cases, nblocks, blocks',
        [
            (2, 4, [[0], [], [1], []]),
            (5, 2, [[0, 1, 2], [3, 4]]),
            (3, 1, [[0, 1, 2]]),
        ],
    )
    def test_the_hand_computed_tables(self, monkeypatch, n_cases, nblocks, blocks):
        """`2, 4` is the tie: `round([0 .5 1 1.5 2])` is `[0 1 1 2 2]` away from zero, `[0 0 1 2 2]` to even."""

        _pin_width(monkeypatch, nblocks)
        control = _control()
        control['pwr_levels'] = np.arange(1.0, n_cases + 1.0)
        spin_system = optimcon(_spin_system(), control)
        assert [block.tolist() for block in spin_system['control']['worker_cases']] == blocks

    def test_the_block_edges_equal_the_exact_rational_rounding_over_the_whole_grid(self, monkeypatch):
        """`n_cases` 1..64 by `nblocks` 1..40 against `round_half_away(Fraction(k*n_cases, nblocks))`.

        The rational reference is each edge `k*n_cases/nblocks` computed exactly and rounded
        half away from zero, the tie rule MATLAB's `round` documentation gives. MATLAB R2026a's
        `round(linspace(0,n,nb+1))` gave the same edges at every pair of `n` 0..64 and `nb`
        1..40, so the reference is MATLAB's answer on this grid. It separates `np.linspace`,
        `np.round` (half to even) and the `(d2-d1)/n1*k` spelling from the faithful one;
        `floor(x+0.5)` gives the same edges here, because each edge is an exact half or at
        least `1/(2*nblocks)` from one.
        The drift column is constant here, so `order` is the identity and the block
        contents are the edges themselves.
        """

        control = _control()
        mismatches = []
        for n_cases in range(1, 65):
            control['pwr_levels'] = np.arange(1.0, n_cases + 1.0)
            for nblocks in range(1, 41):
                _pin_width(monkeypatch, nblocks)
                worker_cases = optimcon(_spin_system(), control)['control']['worker_cases']
                edges = [_round_half_away(Fraction(k * n_cases, nblocks)) for k in range(nblocks + 1)]
                expected = [list(range(edges[b], edges[b + 1])) for b in range(nblocks)]
                if [block.tolist() for block in worker_cases] != expected:
                    mismatches.append((n_cases, nblocks))
        assert mismatches == []

    def test_the_drift_sort_is_stable_on_a_large_shuffled_catalog(self, monkeypatch):
        """96 budget-permuted rows with ties, against Python's stable `sorted`.

        numpy insertion-sorts partitions of 16 or fewer, which is stable by accident,
        so a small catalog cannot tell `kind='stable'` from the default. The first
        assertion keeps the fixture honest: on this catalog the default kind DOES
        give a different permutation, so the stable one is actually being tested.
        """

        _pin_width(monkeypatch, 3)
        spin_system = optimcon(_spin_system(), _drift_control(n_drifts=4, n_pairs=1, n_powers=30, budget=0.8))
        catalog = spin_system['control']['catalog']
        assert catalog.shape[0] == 96
        drift_column = catalog[:, 1]
        expected = sorted(range(catalog.shape[0]), key=lambda row: drift_column[row])
        assert np.argsort(drift_column).tolist() != expected
        assert np.concatenate(spin_system['control']['worker_cases']).tolist() == expected
        assert [len(block) for block in spin_system['control']['worker_cases']] == [32, 32, 32]

    def test_the_blocks_are_int64_vectors_even_when_empty_and_cover_every_case_once(self, monkeypatch):
        """A float empty block would raise `IndexError` the moment `catalog[block, 1]` meets it."""

        _pin_width(monkeypatch, 14)
        spin_system = optimcon(_spin_system(), _drift_control(n_drifts=3, n_pairs=2, n_powers=2))
        worker_cases = spin_system['control']['worker_cases']
        assert type(worker_cases) is list and len(worker_cases) == 14
        assert any(block.size == 0 for block in worker_cases)
        for block in worker_cases:
            assert isinstance(block, np.ndarray) and block.dtype == np.int64 and block.ndim == 1
        assert sorted(np.concatenate(worker_cases).tolist()) == list(range(12))

    def test_a_non_involutive_drift_order_is_what_the_blocks_hold(self, monkeypatch):
        """2 pairs x 3 drifts x 2 powers: drift column `[1 1 2 2 3 3 1 1 2 2 3 3]`, zero-based order below."""

        _pin_width(monkeypatch, 1)
        spin_system = optimcon(_spin_system(), _drift_control(n_drifts=3, n_pairs=2, n_powers=2))
        (order,) = spin_system['control']['worker_cases']
        assert order.tolist() == [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]
        assert not np.array_equal(order[order], np.arange(12))


class TestThePoolIdentity:
    """`pool_id` is the pool width `optimcon()` partitioned for, and 0 without a pool."""

    def test_the_pool_id_is_the_width_the_blocks_were_cut_for(self):
        from spintropy import poolsize

        spin_system = optimcon(_spin_system(), _control())
        assert spin_system['control']['pool_id'] == poolsize() > 0
        assert len(spin_system['control']['worker_cases']) == poolsize()

    def test_no_pool_records_zero_and_one_block(self, monkeypatch):
        _pin_width(monkeypatch, 0)
        spin_system = optimcon(_spin_system(), _drift_control(n_drifts=3, n_pairs=2, n_powers=2))
        assert spin_system['control']['pool_id'] == 0
        assert [block.tolist() for block in spin_system['control']['worker_cases']] == [
            [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]
        ]


class TestTheDriftSlices:
    """Each block's slice holds the drifts its cases use, at their own positions, and nothing else."""

    def test_a_slice_holds_exactly_the_drifts_its_block_needs(self, monkeypatch):
        """At width 2 the two blocks need drifts {1,2} and {2,3}, strict subsets both."""

        _pin_width(monkeypatch, 2)
        spin_system = optimcon(_spin_system(), _drift_control(n_drifts=3, n_pairs=2, n_powers=2))
        drift_slices = spin_system['control']['drift_slices']
        assert type(drift_slices) is list and len(drift_slices) == 2
        present = [[slot is not None for slot in drift_slice] for drift_slice in drift_slices]
        assert present == [[True, True, False], [False, True, True]]
        for drift_slice in drift_slices:
            for k, slot in enumerate(drift_slice):
                if slot is not None:
                    assert np.array_equal(slot[0], (k + 1.0) * np.diag(np.arange(1.0, DIM + 1.0)))

    def test_a_drift_two_blocks_need_is_shared_not_copied(self, monkeypatch):
        """`slice(needed)=drifts(needed)` stores the same generator list in both slices."""

        _pin_width(monkeypatch, 2)
        spin_system = optimcon(_spin_system(), _drift_control(n_drifts=3, n_pairs=2, n_powers=2))
        first, second = spin_system['control']['drift_slices']
        assert first is not second
        assert first[1] is second[1]

    def test_an_empty_block_gets_a_slice_of_nothing(self, monkeypatch):
        _pin_width(monkeypatch, 14)
        spin_system = optimcon(_spin_system(), _drift_control(n_drifts=3, n_pairs=2, n_powers=2))
        for block, drift_slice in zip(spin_system['control']['worker_cases'], spin_system['control']['drift_slices']):
            assert len(drift_slice) == 3
            if block.size == 0:
                assert drift_slice == [None, None, None]

    def test_without_a_pool_the_one_slice_is_the_whole_drift_list(self, monkeypatch):
        """The `nworkers==0` arm, `Constant(spin_system.control.drifts)`, reached by pinning the width to 0."""

        _pin_width(monkeypatch, 0)
        spin_system = optimcon(_spin_system(), _drift_control(n_drifts=3, n_pairs=1, n_powers=1))
        (drift_slice,) = spin_system['control']['drift_slices']
        assert len(drift_slice) == 3
        for k, slot in enumerate(drift_slice):
            assert np.array_equal(slot[0], (k + 1.0) * np.diag(np.arange(1.0, DIM + 1.0)))

    def test_without_a_pool_even_an_unused_drift_is_in_the_slice(self, monkeypatch):
        """`Constant(drifts)` is not filtered by `needed`; a budget that drops drift 2 still ships it."""

        _pin_width(monkeypatch, 0)
        control = _drift_control(n_drifts=3, n_pairs=1, n_powers=1)
        control['ens_corrs'] = ['power_drift']
        control['pwr_levels'] = np.array([1.0, 2.0, 3.0])
        control['budget'] = 2
        spin_system = optimcon(_spin_system(), control)
        used = set(spin_system['control']['catalog'][:, 1].tolist())
        assert len(used) == 2
        assert all(slot is not None for slot in spin_system['control']['drift_slices'][0])


# ---------------------------------------------------------------------------
# The Bloch-Siegert branch, against the MATLAB oracle
# ---------------------------------------------------------------------------

# The oracle's carrier_frq_1 and carrier_frq_2
ORACLE_CARRIER_FRQ = -3772062837.8280001

# The oracle's twelve nonzeros of resp_ops{1}, 1-BASED (row, col, value)
# fmt: off
ORACLE_RESP_OPS_1 = [
    ( 2,  2,  4.5014352320606024e-12), ( 4,  4, -4.5014352320606024e-12),
    ( 5,  5, -6.6276732585916588e-11), ( 6,  6, -6.1775297353855986e-11),
    ( 7,  7, -6.6276732585916588e-11), ( 8,  8, -7.0778167817977190e-11),
    (10, 10,  4.5014352320606024e-12), (12, 12, -4.5014352320606024e-12),
    (13, 13,  6.6276732585916588e-11), (14, 14,  7.0778167817977190e-11),
    (15, 15,  6.6276732585916588e-11), (16, 16,  6.1775297353855986e-11),
]
# fmt: on


@pytest.fixture(scope='module')
def bsiegert_system():
    """The MATLAB oracle's spin system, transcribed from its probe script."""

    sys_dict = {'magnet': 14.1, 'isotopes': ['1H', '13C'], 'output': 'hush'}
    inter = {
        'zeeman': {'scalar': [0.0, 0.0]},
        'coupling': {'scalar': [[None, None], [None, None]]},
    }
    spin_system = create(sys_dict, inter)
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    return assume(spin_system, 'nmr')


def _bsiegert_control(spin_system, operators=None, **overrides):
    """The MATLAB oracle's control structure, transcribed from its probe script."""

    drift = hamiltonian(spin_system)
    if isinstance(drift, tuple):
        drift = drift[0]
    if operators is None:
        operators = [operator(spin_system, 'Lx', '1H'), operator(spin_system, 'Ly', '1H')]
    control = {
        'isotopes': ['1H', '13C'],
        'channels': [1, 1],
        'operators': operators,
        'rho_init': [state(spin_system, 'Lz', '1H')],
        'rho_targ': [state(spin_system, 'Lx', '1H')],
        'pulse_dt': 0.5 * np.ones(4),
        'drifts': [[drift]],
        'pwr_levels': 2 * np.pi * 2e4,
        'method': 'lbfgs',
        'integrator': 'rectangle',
        'bsiegert': True,
    }
    control.update(overrides)
    return control


class TestTheBlochSiegertBranchIsReachable:
    """The branch runs end to end and lands on bss_ops(), against MATLAB."""

    def test_the_carrier_frequency_is_minus_gamma_times_the_field(self, bsiegert_system):
        """The carrier frequency in the Bloch-Siegert block of optimcon.m is
        -spin(iso)*magnet, and spin() returns (multiplicity, gamma, data)
        where MATLAB's returns [gamma, multiplicity, data].

        Taking element 0 would give -28.2 instead of -3.77e9: eight orders out,
        finite, and refused by nothing downstream. Two independent references
        agree on the right answer -- MATLAB's dumped value, and the system's own
        `inter.basefrqs`, which create.py builds from the same expression.
        """

        spin_system = optimcon(dict(bsiegert_system), _bsiegert_control(bsiegert_system))
        carrier_frq = spin_system['control']['carrier_frq']
        assert carrier_frq.shape == (2,)
        assert carrier_frq[0] == ORACLE_CARRIER_FRQ
        assert carrier_frq[1] == ORACLE_CARRIER_FRQ
        assert carrier_frq[0] == bsiegert_system['inter']['basefrqs'][0]

    def test_the_response_operators_reach_the_frozen_snapshot(self, bsiegert_system):
        spin_system = optimcon(dict(bsiegert_system), _bsiegert_control(bsiegert_system))
        assert 'resp_ops' not in spin_system['control']
        resp_ops = spin_system['control']['invariants']['control']['resp_ops']
        assert len(resp_ops) == 2

    def test_frozen_fields_matches_the_matlab_dump(self, bsiegert_system):
        """The MATLAB dump: drifts, operators, off_ops, resp_ops -- and NOT
        cc_comm/cc_comm_idx, because the integrator is 'rectangle'."""

        spin_system = optimcon(dict(bsiegert_system), _bsiegert_control(bsiegert_system))
        assert spin_system['control']['frozen_fields'] == ['drifts', 'operators', 'off_ops', 'resp_ops']

    def test_the_first_response_operator_equals_matlab_element_for_element(self, bsiegert_system):
        """Twelve nonzeros at %.17g, rebased to 0, compared with no tolerance."""

        spin_system = optimcon(dict(bsiegert_system), _bsiegert_control(bsiegert_system))
        produced = np.asarray(spin_system['control']['invariants']['control']['resp_ops'][0].todense())
        reference = np.zeros((16, 16), dtype=complex)
        for row, col, value in ORACLE_RESP_OPS_1:
            reference[row - 1, col - 1] = value
        assert produced.shape == (16, 16)
        assert np.array_equal(produced, reference)

    def test_the_catalog_matches_the_matlab_dump(self, bsiegert_system):
        spin_system = optimcon(dict(bsiegert_system), _bsiegert_control(bsiegert_system))
        assert spin_system['control']['ens_sizes'].tolist() == [1, 1, 1, 1, 1, 1]
        assert spin_system['control']['catalog'].tolist() == [[1, 1, 1, 1, 1, 1]]

    def test_the_console_says_enabled(self, bsiegert_system):
        spin_system = dict(bsiegert_system)
        log = _report_log(spin_system)
        optimcon(spin_system, _bsiegert_control(bsiegert_system))
        assert 'Bloch-Siegert shifts' in log.getvalue()
        assert 'enabled' in log.getvalue()

    def test_a_false_switch_says_disabled_and_derives_nothing(self, bsiegert_system):
        spin_system = dict(bsiegert_system)
        log = _report_log(spin_system)
        out = optimcon(spin_system, _bsiegert_control(bsiegert_system, bsiegert=False))
        assert 'disabled' in log.getvalue()
        assert out['control']['bsiegert'] is False
        assert 'carrier_frq' not in out['control']
        assert 'resp_ops' not in out['control']['invariants']['control']

    def test_an_absent_switch_prints_nothing_at_all(self, bsiegert_system):
        """MATLAB measured 0 report lines mentioning Bloch-Siegert in this case."""

        control = _bsiegert_control(bsiegert_system)
        del control['bsiegert']
        spin_system = dict(bsiegert_system)
        log = _report_log(spin_system)
        out = optimcon(spin_system, control)
        assert 'Bloch-Siegert' not in log.getvalue()
        assert out['control']['bsiegert'] is False


class TestTheBlochSiegertRefusals:
    """The MATLAB oracle's refusal strings, verbatim."""

    def test_a_numeric_switch_is_refused(self, bsiegert_system):
        with pytest.raises(ValueError, match='control.bsiegert must be a logical scalar.'):
            optimcon(dict(bsiegert_system), _bsiegert_control(bsiegert_system, bsiegert=1))

    @pytest.mark.parametrize('method', ['newton', 'goodwin'])
    def test_the_exact_hessian_methods_are_refused(self, bsiegert_system, method):
        with pytest.raises(ValueError, match='Bloch-Siegert corrections are only available with BFGS optimisers.'):
            optimcon(dict(bsiegert_system), _bsiegert_control(bsiegert_system, method=method))

    def test_rbfgs_is_accepted(self, bsiegert_system):
        """Mutation guard: MATLAB accepted rbfgs, so the refusal is about the
        exact-Hessian pair and not about 'anything that is not lbfgs'."""

        out = optimcon(dict(bsiegert_system), _bsiegert_control(bsiegert_system, method='rbfgs'))
        assert out['control']['bsiegert'] is True

    def test_the_trapezium_integrator_is_refused(self, bsiegert_system):
        with pytest.raises(ValueError, match='Bloch-Siegert corrections are not available for trapezium integrator.'):
            optimcon(dict(bsiegert_system), _bsiegert_control(bsiegert_system, integrator='trapezium'))

    def test_a_half_amplitude_control_operator_is_refused(self, bsiegert_system):
        """MATLAB: |qx^2+qy^2-1| = 0.74999999999048772, far above 1e-6, while the
        residual is 2.2e-16 -- so this case can only be caught by the UNIT
        clause, not by the Frobenius one."""

        lx_h = operator(bsiegert_system, 'Lx', '1H')
        ly_h = operator(bsiegert_system, 'Ly', '1H')
        with pytest.raises(ValueError, match='must be unit quadratures of Lx and Ly on their channel isotope.'):
            optimcon(dict(bsiegert_system), _bsiegert_control(bsiegert_system, operators=[0.5 * lx_h, ly_h]))

    def test_an_operator_on_the_wrong_isotope_is_refused(self, bsiegert_system):
        """MATLAB: residual 2.8284271248, threshold 2.83e-6 -- the Frobenius
        clause, this time, with the unit deviation at exactly 1."""

        lx_c = operator(bsiegert_system, 'Lx', '13C')
        ly_h = operator(bsiegert_system, 'Ly', '1H')
        with pytest.raises(ValueError, match='must be unit quadratures of Lx and Ly on their channel isotope.'):
            optimcon(dict(bsiegert_system), _bsiegert_control(bsiegert_system, operators=[lx_c, ly_h]))

    def test_a_purely_imaginary_control_operator_is_refused(self, bsiegert_system):
        """The quadrature check in the Bloch-Siegert block of optimcon.m squares a
        COMPLEX scalar: `abs(quad_x^2+quad_y^2-1)`, NOT `abs(quad_x)^2+abs(quad_y)^2-1`.

        Every operator above has a real quadrature, where the two expressions
        agree to 3.8e-11 -- five orders inside the tolerance -- so none of them
        can tell the two expressions apart.

        `1i*Lx` separates them, and MATLAB was asked rather than reasoned about
        (R2025b):

            quad_x                        : 0 +1.0000000000190246i
            norm(resid,'fro')             : 4.4408920985006262e-16
            COMPLEX  abs(qx^2+qy^2-1)     : 2.0000000000380491
            MODULUS  abs(|qx|^2+|qy|^2-1) : 3.8049119410743515e-11
            optimcon VERDICT              : REJECTED

        The residual clause is 4.4e-16 against a 2.8e-6 threshold, so it passes:
        only the complex square refuses this operator.
        """

        lx_h = operator(bsiegert_system, 'Lx', '1H')
        ly_h = operator(bsiegert_system, 'Ly', '1H')
        with pytest.raises(ValueError, match='must be unit quadratures of Lx and Ly on their channel isotope.'):
            optimcon(dict(bsiegert_system), _bsiegert_control(bsiegert_system, operators=[1j * lx_h, ly_h]))

    def test_a_rotated_quadrature_is_accepted(self, bsiegert_system):
        """MATLAB accepted cos(0.7)*Lx+sin(0.7)*Ly with unit deviation 6.16e-11.

        Without this the two refusals above would be satisfied by a gate that
        simply rejects everything that is not literally Lx.
        """

        lx_h = operator(bsiegert_system, 'Lx', '1H')
        ly_h = operator(bsiegert_system, 'Ly', '1H')
        rotated = np.cos(0.7) * lx_h + np.sin(0.7) * ly_h
        out = optimcon(dict(bsiegert_system), _bsiegert_control(bsiegert_system, operators=[rotated, ly_h]))
        assert out['control']['bsiegert'] is True


# ---------------------------------------------------------------------------
# Trajectory cost terms
# ---------------------------------------------------------------------------


def _hermitian_matrix(dim=DIM):
    """A real symmetric matrix, Hermitian by construction and not diagonal."""
    return np.diag(np.arange(1.0, dim + 1)) + 0.5 * (np.eye(dim, k=1) + np.eye(dim, k=-1))


def _hilb(formalism='zeeman-hilb'):
    """_spin_system() and _control() in a Hilbert-space formalism, square states for zeeman-hilb."""
    spin_system = _spin_system()
    spin_system['bas']['formalism'] = formalism
    control = _control()
    if formalism == 'zeeman-hilb':
        control['rho_init'] = [np.eye(DIM)]
        control['rho_targ'] = [np.eye(DIM)]
    return spin_system, control


def _pad60(label, value):
    """optimcon.m's pad(label,60) followed by the value, as report() receives it."""
    return f'{label:60s}{value}'


class TestTrajectoryPenaltyOperators:
    """optimcon.m's `control.traj_pen` block, verbatim messages in the .m's order.

    `cell array` reads `list` in three messages, by house rule.
    """

    def test_the_default_is_an_empty_list_and_is_reported(self):
        spin_system = _spin_system()
        log = _report_log(spin_system)
        out = optimcon(spin_system, _control())
        assert out['control']['traj_pen'] == []
        assert isinstance(out['control']['traj_pen'], list)
        assert _pad60('Trajectory penalty operators', 0) in log.getvalue()

    def test_a_supplied_list_is_absorbed_and_counted_without_touching_the_callers_structure(self):
        """rmfield acts on MATLAB's value copy; the caller's dict must keep its key."""

        spin_system = _spin_system()
        log = _report_log(spin_system)
        control = _control()
        control['traj_pen'] = [np.ones((DIM, 1)), 2 * np.ones((DIM, 1))]
        out = optimcon(spin_system, control)
        assert len(out['control']['traj_pen']) == 2
        assert np.array_equal(out['control']['traj_pen'][1], 2 * np.ones((DIM, 1)))
        assert _pad60('Trajectory penalty operators', 2) in log.getvalue()
        assert 'traj_pen' in control

    @pytest.mark.parametrize(
        'traj_pen',
        [
            np.ones(DIM),
            (np.ones(DIM),),
            [],
        ],
        ids=['an_array', 'a_tuple', 'an_empty_list'],
    )
    def test_anything_but_a_non_empty_list_is_refused(self, traj_pen):
        control = _control()
        control['traj_pen'] = traj_pen
        with pytest.raises(ValueError, match='^control.traj_pen must be a non-empty list.$'):
            optimcon(_spin_system(), control)

    @pytest.mark.parametrize(
        'element',
        [
            np.eye(DIM),
            np.ones((1, DIM)),
            np.ones(DIM + 1),
            np.ones(DIM, dtype=bool),
            'abcd',
        ],
        ids=['a_matrix', 'a_row', 'the_wrong_length', 'logical', 'a_string'],
    )
    def test_a_liouville_penalty_must_be_a_numeric_state_sized_column(self, element):
        control = _control()
        control['traj_pen'] = [element]
        with pytest.raises(ValueError, match='^control.traj_pen must be a list of state-sized column vectors.$'):
            optimcon(_spin_system(), control)

    def test_liouville_penalties_of_mixed_forms_are_refused_here_rather_than_broadcast_later(self):
        """A 1-D and a (dim, 1) penalty add to a (dim, dim) array, so the engine could not use the sum."""
        control = _control()
        control['traj_pen'] = [np.ones(DIM), np.ones((DIM, 1))]
        assert (control['traj_pen'][0] + control['traj_pen'][1]).shape == (DIM, DIM)
        with pytest.raises(ValueError, match='^control.traj_pen must be a list of state-sized column vectors.$'):
            optimcon(_spin_system(), control)

    @pytest.mark.parametrize('shape', [(DIM,), (DIM, 1)])
    def test_liouville_penalties_of_one_form_are_absorbed(self, shape):
        """Either form on its own still works, with no change in what is stored."""
        control = _control()
        control['traj_pen'] = [np.ones(shape), np.ones(shape)]
        stored = optimcon(_spin_system(), control)['control']['traj_pen']
        assert [element.shape for element in stored] == [shape, shape]

    @pytest.mark.parametrize('traj_opts', [[1], ['average', 2], [None]])
    def test_a_trajectory_option_that_is_not_a_string_is_refused(self, traj_opts):
        """cellfun(@ischar,...), R2025b's refusal of {1}, in the list wording."""
        control = _control()
        control['traj_opts'] = traj_opts
        with pytest.raises(ValueError, match='^control.traj_opts must be a list of character strings.$'):
            optimcon(_spin_system(), control)

    @pytest.mark.parametrize('traj_opts', [['nonsense'], ['average', 'nonsense']])
    def test_an_unknown_trajectory_option_is_refused(self, traj_opts):
        """ismember(...,{'average'}), with the .m's words."""
        control = _control()
        control['traj_opts'] = traj_opts
        with pytest.raises(ValueError) as refusal:
            optimcon(_spin_system(), control)
        assert str(refusal.value) == 'unrecognised element encountered in control.traj_opts'

    @pytest.mark.parametrize('traj_opts', [[], ['average'], ['average', 'average']])
    def test_known_trajectory_options_are_absorbed_as_given(self, traj_opts):
        """Nothing that works today changes."""
        control = _control()
        control['traj_opts'] = traj_opts
        assert optimcon(_spin_system(), control)['control']['traj_opts'] == traj_opts

    @pytest.mark.parametrize(
        'element',
        [
            np.ones(DIM),
            np.ones((DIM, 1)),
            sps.csc_matrix(np.array([[1.0], [0.0], [0.0], [0.0]])),
            (1 + 1j) * np.ones(DIM),
        ],
        ids=['one_dimensional', 'a_column', 'a_sparse_column_with_zeros', 'complex'],
    )
    def test_a_liouville_penalty_column_is_accepted_and_not_hermiticity_checked(self, element):
        """numel is the element count: scipy's `.size` is the stored-value count, 1 for the sparse case."""

        control = _control()
        control['traj_pen'] = [element]
        out = optimcon(_spin_system(), control)
        assert out['control']['traj_pen'][0] is not None

    def test_the_first_bad_element_is_reported_even_after_a_good_one(self):
        control = _control()
        control['traj_pen'] = [np.ones(DIM), np.eye(DIM)]
        with pytest.raises(ValueError, match='state-sized column vectors'):
            optimcon(_spin_system(), control)

    @pytest.mark.parametrize('formalism', ['zeeman-hilb', 'zeeman-wavef'])
    @pytest.mark.parametrize(
        'element',
        [np.ones(DIM), np.ones((DIM, DIM + 1)), np.eye(DIM + 1), np.eye(DIM, dtype=bool)],
        ids=['a_vector', 'non_square', 'the_wrong_dimension', 'logical'],
    )
    def test_a_hilbert_space_penalty_must_be_a_square_matrix_of_the_drift_dimension(self, formalism, element):
        spin_system, control = _hilb(formalism)
        control['traj_pen'] = [element]
        with pytest.raises(
            ValueError, match='^control.traj_pen must be a list of square matrices of the drift dimension.$'
        ):
            optimcon(spin_system, control)

    @pytest.mark.parametrize('formalism', ['zeeman-hilb', 'zeeman-wavef'])
    def test_a_hilbert_space_penalty_must_be_hermitian(self, formalism):
        spin_system, control = _hilb(formalism)
        control['traj_pen'] = [_hermitian_matrix(), _nonhermitian()]
        with pytest.raises(ValueError, match='^all trajectory penalty operators must be Hermitian in zeeman-hilb'):
            optimcon(spin_system, control)

    @pytest.mark.parametrize('formalism', ['zeeman-hilb', 'zeeman-wavef'])
    @pytest.mark.parametrize('sparse', [False, True], ids=['dense', 'sparse'])
    def test_a_hermitian_hilbert_space_penalty_is_accepted(self, formalism, sparse):
        spin_system, control = _hilb(formalism)
        operator_matrix = _hermitian_matrix() + 0.25j * (np.eye(DIM, k=1) - np.eye(DIM, k=-1))
        control['traj_pen'] = [sps.csc_matrix(operator_matrix) if sparse else operator_matrix]
        out = optimcon(spin_system, control)
        assert len(out['control']['traj_pen']) == 1

    def test_an_unrecognised_formalism_is_refused_only_when_a_penalty_is_supplied(self):
        spin_system = _spin_system()
        spin_system['bas']['formalism'] = 'sphten-hilb'
        control = _control()
        control['traj_pen'] = [np.ones(DIM)]
        with pytest.raises(ValueError, match='^unrecognised formalism specification.$'):
            optimcon(spin_system, control)

    @pytest.mark.parametrize('method', ['newton', 'goodwin'])
    def test_hessian_based_methods_are_refused(self, method):
        control = _control()
        control['method'] = method
        control['traj_pen'] = [np.ones(DIM)]
        with pytest.raises(ValueError, match='^trajectory penalties are not available with Hessian-based methods.$'):
            optimcon(_spin_system(), control)

    def test_a_complex_liouville_penalty_under_goodwin_gets_the_method_message_not_a_hermiticity_one(self):
        """The Hermiticity gate is the formalism alone; the method refusal follows it unconditionally."""

        control = _control()
        control['method'] = 'goodwin'
        control['traj_pen'] = [(1 + 1j) * np.ones(DIM)]
        with pytest.raises(ValueError, match='^trajectory penalties are not available with Hessian-based methods.$'):
            optimcon(_spin_system(), control)

    def test_hermiticity_is_checked_before_the_method(self):
        spin_system, control = _hilb('zeeman-hilb')
        control['method'] = 'newton'
        control['traj_pen'] = [_nonhermitian()]
        with pytest.raises(ValueError, match='^all trajectory penalty operators must be Hermitian'):
            optimcon(spin_system, control)

    def test_a_stroboscopic_steady_state_is_refused(self):
        control = _control()
        control['steady'] = True
        control['traj_pen'] = [np.ones(DIM)]
        with pytest.raises(
            ValueError, match='^trajectory penalties are not available with stroboscopic steady states.$'
        ):
            optimcon(_spin_system(), control)

    @staticmethod
    def _phase_cycled_control():
        control = _control()
        control['operators'] = [np.eye(DIM), np.eye(DIM)]
        control['channels'] = [1, 1]
        control['phase_cycle'] = np.zeros((1, 3))
        control['traj_pen'] = [np.ones(DIM)]
        return control

    def test_a_phase_cycle_is_refused(self):
        with pytest.raises(ValueError, match='^trajectory penalties are not available with phase cycles.$'):
            optimcon(_spin_system(), self._phase_cycled_control())

    def test_the_steady_state_refusal_comes_before_the_phase_cycle_one(self):
        control = self._phase_cycled_control()
        control['steady'] = True
        with pytest.raises(ValueError, match='stroboscopic steady states'):
            optimcon(_spin_system(), control)

    def test_the_penalty_block_runs_before_the_fidelity_timing_block(self):
        control = _control()
        control['traj_pen'] = []
        control['fid_type'] = 'final'
        with pytest.raises(ValueError, match='^control.traj_pen must be a non-empty list.$'):
            optimcon(_spin_system(), control)


class TestFidelityTiming:
    """optimcon.m's `control.fid_type` block, with its report strings."""

    def test_the_default_is_terminal_and_reports_endpoint(self):
        spin_system = _spin_system()
        log = _report_log(spin_system)
        out = optimcon(spin_system, _control())
        assert out['control']['fid_type'] == 'terminal'
        assert _pad60('Fidelity timing', 'endpoint') in log.getvalue()

    def test_an_average_is_absorbed_and_reported(self):
        spin_system = _spin_system()
        log = _report_log(spin_system)
        control = _control()
        control['fid_type'] = 'average'
        out = optimcon(spin_system, control)
        assert out['control']['fid_type'] == 'average'
        assert _pad60('Fidelity timing', 'average') in log.getvalue()

    def test_the_e747f0a3_report_strings_are_gone(self):
        """The report says neither 'Fidelity time weighting', 'last pulse node' nor 'average over pulse nodes'."""

        spin_system = _spin_system()
        log = _report_log(spin_system)
        control = _control()
        control['fid_type'] = 'average'
        optimcon(spin_system, control)
        assert 'Fidelity time weighting' not in log.getvalue()
        assert 'last pulse node' not in log.getvalue()
        assert 'average over pulse nodes' not in log.getvalue()

    @pytest.mark.parametrize('fid_type', [1, 'final', 'Terminal', ['average']], ids=['int', 'final', 'case', 'list'])
    def test_anything_but_terminal_or_average_is_refused(self, fid_type):
        control = _control()
        control['fid_type'] = fid_type
        with pytest.raises(ValueError, match="^control.fid_type can be 'terminal' or 'average'.$"):
            optimcon(_spin_system(), control)

    @pytest.mark.parametrize('method', ['newton', 'goodwin'])
    def test_an_average_is_refused_with_hessian_based_methods(self, method):
        control = _control()
        control['method'] = method
        control['fid_type'] = 'average'
        with pytest.raises(ValueError, match='^time-averaged fidelity is not available with Hessian-based methods.$'):
            optimcon(_spin_system(), control)

    def test_an_average_is_refused_with_a_stroboscopic_steady_state(self):
        control = _control()
        control['steady'] = True
        control['fid_type'] = 'average'
        with pytest.raises(
            ValueError, match='^time-averaged fidelity is not available with stroboscopic steady states.$'
        ):
            optimcon(_spin_system(), control)

    @pytest.mark.parametrize('switch', [{'method': 'newton'}, {'steady': True}], ids=['newton', 'steady'])
    def test_terminal_is_accepted_where_average_is_refused(self, switch):
        control = _control()
        control.update(switch)
        control['fid_type'] = 'terminal'
        assert optimcon(_spin_system(), control)['control']['fid_type'] == 'terminal'


class TestTrajectoryFieldsReachTheEngine:
    """fid_type and traj_pen are live fields: ensemble() grafts them onto every worker's control."""

    def test_both_fields_are_live_and_not_frozen(self):
        control = _control()
        control['traj_pen'] = [np.ones(DIM)]
        control['fid_type'] = 'average'
        out = optimcon(_spin_system(), control)
        assert 'traj_pen' not in out['control']['frozen_fields']
        assert 'fid_type' not in out['control']['frozen_fields']
        assert out['control']['invariants']['control']['fid_type'] == 'average'

    def test_grape_xy_hands_both_fields_to_grape_hilb(self, monkeypatch):
        """A spy on the defining module records what the engine is called with, and the answer moves."""

        from spintropy import GrapeOutputs, grape_xy, pauli
        from spintropy.kernel.optimcon import grape_hilb as grape_hilb_module

        # Keep the ensemble in this process so the spy is the function it calls
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        real_engine = grape_hilb_module.grape_hilb
        seen = []

        def spy(spin_system, *args, **kwargs):
            seen.append((spin_system['control']['fid_type'], spin_system['control']['traj_pen']))
            return real_engine(spin_system, *args, **kwargs)

        monkeypatch.setattr(grape_hilb_module, 'grape_hilb', spy)

        # A one-spin Hilbert-space problem, built through optimcon with and without the terms
        def build(**terms):
            ops = pauli(2)
            system = {
                'sys': {'output': 'hush', 'enable': [], 'disable': []},
                'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14},
                'bas': {'formalism': 'zeeman-hilb'},
                'comp': {'isotopes': ['E']},
            }
            control = {
                'isotopes': ['E'],
                'channels': np.array([1, 1]),
                'operators': [ops['x'], ops['y']],
                'rho_init': [ops['x']],
                'rho_targ': [ops['z']],
                'pwr_levels': 1,
                'pulse_dt': np.array([0.02, 0.03, 0.04]),
                'drifts': [[0.3 * ops['z']]],
                'method': 'lbfgs',
                'penalties': ['none'],
                'p_weights': 0,
                'plotting': [],
                **terms,
            }
            return optimcon(system, control), ops

        waveform = np.array([[1.0, -2.0, 0.5], [0.3, 0.7, -1.1]])
        plain, ops = build()
        _, fid_plain, grad_plain, _ = grape_xy(waveform, plain, GrapeOutputs.GRADIENT)
        terms, _ = build(fid_type='average', traj_pen=[ops['x']])
        _, fid_terms, grad_terms, _ = grape_xy(waveform, terms, GrapeOutputs.GRADIENT)

        # The engine saw the defaults, then the supplied terms, by identity
        assert seen[0] == ('terminal', [])
        assert seen[1][0] == 'average'
        assert len(seen[1][1]) == 1 and seen[1][1][0] is terms['control']['traj_pen'][0]

        # And the answer the wrapper reports moved with them
        assert abs(fid_terms[0] - fid_plain[0]) > 1e-3
        assert np.max(np.abs(grad_terms[:, :, 0] - grad_plain[:, :, 0])) > 1e-3


# ---------------------------------------------------------------------------
# Newton and Goodwin keyholes in state-vector formalisms
# ---------------------------------------------------------------------------

KEYHOLE_METHOD_MESSAGE = '^Liouville and wavefunction keyholes with Newton/Goodwin Hessians are not implemented.$'


def _formalism_system(formalism):
    """_spin_system() in the requested formalism."""
    spin_system = _spin_system()
    spin_system['bas']['formalism'] = formalism
    return spin_system


def _method_control(method, keyholes):
    """_control() with the requested method and keyhole schedule."""
    control = _control(keyholes)
    control['method'] = method
    return control


class TestNewtonKeyholesAreRefusedInStateVectorFormalisms:
    """optimcon.m's grumble, last check:

    if isfield(control,'method')&&ismember(control.method,{'newton','goodwin'})&&...
       isfield(control,'keyholes')&&iscell(control.keyholes)&&...
       ismember(spin_system.bas.formalism,{'sphten-liouv','zeeman-liouv','zeeman-wavef'})&&...
       any(~cellfun(@isempty,control.keyholes(:)))
        error('Liouville and wavefunction keyholes with Newton/Goodwin Hessians are not implemented.');
    """

    @pytest.mark.parametrize('method', ['newton', 'goodwin'])
    @pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv', 'zeeman-wavef'])
    def test_the_combination_is_refused(self, formalism, method):
        with pytest.raises(ValueError, match=KEYHOLE_METHOD_MESSAGE):
            optimcon(_formalism_system(formalism), _method_control(method, [None, _projector, None]))

    @pytest.mark.parametrize(
        'formalism, control',
        [
            ('zeeman-hilb', _method_control('newton', [None, _projector, None])),
            ('sphten-liouv', _method_control('lbfgs', [None, _projector, None])),
            ('sphten-liouv', _method_control('rbfgs', [None, _projector, None])),
            ('sphten-liouv', _method_control('newton', [None, None, None])),
            ('sphten-liouv', _method_control('goodwin', _projector)),
            ('sphten-liouv', _method_control('newton', None)),
            ('sphten-liouv', {'keyholes': [None, _projector, None]}),
        ],
        ids=['hilbert', 'lbfgs', 'rbfgs', 'empty-schedule', 'not-a-list', 'no-keyholes', 'no-method'],
    )
    def test_the_guard_leaves_every_other_combination_alone(self, formalism, control):
        """Each conjunct of the .m's condition, falsified one at a time, on the grumble itself.

        A schedule that is not a list is refused later, by the keyhole block, with its own
        message; iterating it here would raise a TypeError instead, which is what the
        `isinstance` conjunct (the .m's `iscell`) prevents.
        """
        from spintropy.kernel.optimcon.optimcon import _grumble

        _grumble(_formalism_system(formalism), control)

    def test_an_empty_newton_schedule_passes_setup_end_to_end(self):
        """Reachability twin: the empty schedule optimcon itself defaults to is not refused."""
        spin_system = optimcon(_spin_system(), _method_control('newton', [None, None, None]))
        assert spin_system['control']['method'] == 'newton'
        assert spin_system['control']['keyholes'] == [None, None, None]

    def test_the_guard_precedes_the_keyhole_element_validation(self):
        """A non-callable element is nonempty to cellfun(@isempty,...), so grumble answers first."""
        with pytest.raises(ValueError, match=KEYHOLE_METHOD_MESSAGE):
            optimcon(_spin_system(), _method_control('newton', [None, 42, None]))

    def test_the_guard_follows_the_type_checks(self):
        """The guard is grumble's last check in the .m, so a spin system that is not a dict is answered first."""
        control = _method_control('newton', [None, _projector, None])
        with pytest.raises(ValueError, match='^spin_system must be a Spinach data structure.$'):
            optimcon('not a dict', control)

        # Reachability: with a spin system the guard answers for the same control
        with pytest.raises(ValueError, match=KEYHOLE_METHOD_MESSAGE):
            optimcon(_spin_system(), control)

    def test_a_control_that_is_not_a_dict_takes_the_m_files_words(self):
        """grumble's second check, in the .m's words, and after the first: `control must be a structure.`"""
        with pytest.raises(ValueError, match='^control must be a structure.$'):
            optimcon(_spin_system(), 'not a dict')

        # The spin system is answered first when neither is a dict
        with pytest.raises(ValueError, match='^spin_system must be a Spinach data structure.$'):
            optimcon('not a dict', 'not a dict')

    def test_the_guard_precedes_the_method_block(self):
        """grumble runs before the method block, whose trapezium refusal would otherwise answer."""
        control = _method_control('newton', [None, _projector, None])
        control['integrator'] = 'trapezium'
        with pytest.raises(ValueError, match=KEYHOLE_METHOD_MESSAGE):
            optimcon(_spin_system(), control)

        # Reachability: without the keyhole the method block does answer
        control['keyholes'] = [None, None, None]
        with pytest.raises(ValueError, match='^Newton optimiser is not available for trapezium integrator.$'):
            optimcon(_spin_system(), control)


def test_a_video_file_is_refused_rather_than_ignored():
    """The .m writes an AVI per iteration. No writer ships here, so asking for one stops before any work."""
    control = _control()
    control['plotting'] = ['xy_controls']
    control['video_file'] = 'movie.avi'
    with pytest.raises(ValueError, match='^control.video_file is not available: this port has no AVI writer.$'):
        optimcon(_spin_system(), control)


# ---------------------------------------------------------------------------
# optimcon.m: nworkers=poolsize -- the pool size, the ceiling and the blocks follow sys['parallel']
# ---------------------------------------------------------------------------


class TestThePoolBlockFollowsTheWorkerCountAskedFor:
    """Three workers asked for on eight CPUs: optimcon.m reads nworkers=poolsize, so the report, the efficiency
    ceiling, the ensemble blocks and the pool identity are all three wide, not eight, and ensemble.m's check
    against the pool reads the same width. The CPUs are modelled, and poolsize() is not patched."""

    @staticmethod
    def _create_asking_for(monkeypatch, parallel_spec):
        """Eight CPUs, no pool, and a create() given sys['parallel'] = parallel_spec, or none if that is None."""
        import os

        from spintropy.kernel.utilities import parallel

        monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
        monkeypatch.delenv('SPINTROPY_WORKER', raising=False)
        monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(8)))
        parallel._shutdown_pool()
        sys_spec = {'magnet': 5.9, 'isotopes': ['1H', '1H'], 'output': 'hush'}
        if parallel_spec is not None:
            sys_spec['parallel'] = parallel_spec
        create(sys_spec, {'zeeman': {'scalar': [1.0, 2.0]}, 'coupling': {'scalar': [[None, 10.0], [None, None]]}})

    @staticmethod
    def _six_case_optimcon():
        """optimcon() on six ensemble cases, two to each of three workers; the problem and its report."""
        control = _control()
        control['pwr_levels'] = np.arange(1.0, 7.0)
        spin_system = _spin_system()
        log = _report_log(spin_system)
        spin_system = optimcon(spin_system, control)
        return spin_system, log.getvalue()

    def test_three_workers_asked_for_on_eight_cpus(self, monkeypatch):
        self._create_asking_for(monkeypatch, ['processes', 3])
        spin_system, lines = self._six_case_optimcon()

        assert f'{"Ensemble cases per objective evaluation":60s}6' in lines
        assert f'{"Parallel pool size, workers":60s}3' in lines
        assert f'{"Ensemble parallel efficiency ceiling":60s}1.000' in lines
        assert [len(cases) for cases in spin_system['control']['worker_cases']] == [2, 2, 2]
        assert spin_system['control']['pool_id'] == 3

    def test_ensemble_checks_the_same_width_and_refuses_a_session_widened_since(self, monkeypatch):
        """ensemble.m runs spmd (poolsize) over the blocks optimcon.m cut: three workers pass the check, and a later
        create() with no worker count, before any loop has started a pool, widens the session to eight."""
        import importlib

        from spintropy import GrapeOutputs

        ensemble_module = importlib.import_module('spintropy.kernel.optimcon.ensemble')
        self._create_asking_for(monkeypatch, ['processes', 3])
        spin_system, _ = self._six_case_optimcon()
        waveform = np.zeros((1, 3))

        # The width optimcon() cut the blocks for is the width ensemble() checks
        ensemble_module._grumble(spin_system, waveform, GrapeOutputs.FIDELITY)

        # Widened to the eight CPUs, the session no longer has the pool the blocks were cut for
        self._create_asking_for(monkeypatch, None)
        with pytest.raises(ValueError, match='on the pool that was open when optimcon'):
            ensemble_module._grumble(spin_system, waveform, GrapeOutputs.FIDELITY)
