"""Tests for examples/fundamentals/mas_fplanck_slices.py.

The example propagates a single-crystal 13C spin with CSA and RF, then a 27Al central
transition with its third-order rotating-frame correction, for one rotor period by two
routes, Fokker-Planck through singlerot and an explicit midpoint rotor stack, checks that
each converges and that the two agree, and checks that the third-order correction changes
the rotor-stack generator. The whole run takes about a minute, which is the example
corpus's job; here the parts are run on their own, and the main run records what the real
create() and basis() are handed.

What each check fails on:

- **The spin systems are the .m's**: create() is handed one 13C spin at 9.4 T with the
  .m's CSA eigenvalues and Euler angles, then one 27Al spin at MATLAB's field for 400 MHz
  1H with MATLAB's quadrupolar tensor and the .m's CSA, each with one worker process and no
  pool properties, and basis() the Zeeman-Liouville basis with no approximation, twice.
- **_check_limit passes only inside the tolerance.** It prints the .m's line, and raises
  the .m's message when the last Fokker-Planck or slice step reaches half the tolerance,
  when the gap between the routes reaches the tolerance, or when a value is not finite.
- **_compare_routes gives MATLAB's signals for the 13C system** at rotor rank 4 and 33
  slices (MATLAB R2025b on the Spinach version ported, 2026-11-27), prints the .m's lines, and
  leaves the caller's parameters as they were, as a structure passed by value is left. The
  33 slices reach the real rotor stack as the rank 16.0, a whole-number float.
- **The slices run through the stack in the order 1, N, N-1, ..., 2**: on a stand-in stack
  of non-commuting generators, against the .m's index formula written out one-based, and
  the stack is asked for the rank (N-1)/2 as the .m divides it out, a whole-number float.
- **Each half gets the .m's parameters**: L+ in and Lz out for 13C, normalised by
  |L+|*|Lz| = 1/sqrt(2) for a spin-1/2; for 27Al the central-transition coherence, element
  21 of 36, in and out, no RF, a third-order rotating frame, and a field at which 1H
  resonates at 400 MHz.
- **The third-order correction norm is MATLAB's**, from the real rotor stacks.
- **One capture** of the four signal arrays and the norm, after the success line.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.linalg import expm

from spintropy import basis, create, operator, spin, state
from spintropy.examples.fundamentals import mas_fplanck_slices as module
from spintropy.examples.fundamentals.fp_signal import fp_signal

# What MATLAB R2025b gave on the Spinach version ported (2026-11-27): the 13C signals at rotor
# rank 4 and at 33 slices, and the third-order correction norm in rad/s
MATLAB_FP_RANK_4 = 0.24533547658552946 + 0.63788011635342456j
MATLAB_SLICES_33 = 0.25175261963324375 + 0.63431339753140636j
MATLAB_Q3_NORM = 716.45764461314036

# What MATLAB R2025b gave on the Spinach version ported (2026-11-27) for the 27Al half: the field at which 1H resonates
# at 400 MHz, in tesla, and eeqq2nqi(3.2e6,0.16,5/2,[0 0 0]) row by row
MATLAB_AL_MAGNET = 9.3946380683567874
MATLAB_AL_NQI = [[-67200.0, 0.0, 0.0], [0.0, -92799.999999999985, 0.0], [0.0, 0.0, 160000.0]]


def carbon_parameters(spin_system):
    """The 13C half's parameters, as the .m sets them."""
    rho0 = state(spin_system, 'L+', '13C')
    coil = state(spin_system, 'Lz', '13C')
    return {
        'rate': 10000,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'grid': 'single_crystal',
        'spins': ['13C'],
        'offset': 0,
        'rframes': [['13C', 1]],
        'rho0': rho0,
        'coil': coil,
        'ref_norm': np.sqrt((rho0.conj().T @ rho0)[0, 0].real) * np.sqrt((coil.conj().T @ coil)[0, 0].real),
        'rf_op': operator(spin_system, 'Lx', '13C'),
        'rf_amp': 2 * np.pi * 3500,
        'duration': 1e-4,
        'serial': True,
        'verbose': 0,
    }


@pytest.fixture
def carbon():
    """The .m's 13C system, quiet, with the .m's one worker, which a test-scoped fixture keeps for its test."""
    sys = {'magnet': 9.4, 'isotopes': ['13C'], 'parallel': ['processes', 1], 'output': 'hush'}
    inter = {'zeeman': {'eigs': [[-120, -25, 145]], 'euler': [[0.4, 0.7, 0.2]]}}
    bas = {'formalism': 'zeeman-liouv', 'approximation': 'none'}
    return basis(create(sys, inter), bas)


@pytest.mark.parametrize(
    ('fp_sig', 'sl_sig', 'passes'),
    [
        ([0.5, 0.5 + 4e-4], [0.5 + 1e-4, 0.5 + 2e-4], True),
        ([0.5, 0.5 + 6e-4], [0.5 + 4e-4, 0.5 + 5e-4], False),
        ([0.5, 0.5], [0.5, 0.5 + 6e-4], False),
        ([0.5, 0.5], [0.5 + 1.5e-3, 0.5 + 1.5e-3], False),
        ([0.5, np.nan], [0.5, 0.5], False),
    ],
)
def test_check_limit_passes_only_inside_the_tolerance(capsys, fp_sig, sl_sig, passes):
    """Steps below half the tolerance and a gap below the tolerance, all finite."""
    fp_sig = np.array(fp_sig, dtype=complex)
    sl_sig = np.array(sl_sig, dtype=complex)
    if passes:
        module._check_limit('label', fp_sig, sl_sig, 1e-3)
    else:
        with pytest.raises(RuntimeError, match=r'^label MAS routes have not converged to the same signal\.$'):
            module._check_limit('label', fp_sig, sl_sig, 1e-3)
    fp_step, sl_step, gap = abs(fp_sig[-1] - fp_sig[-2]), abs(sl_sig[-1] - sl_sig[-2]), abs(fp_sig[-1] - sl_sig[-1])
    expected = 'label: FP step %.6g, slice step %.6g, gap %.6g\n' % (fp_step, sl_step, gap)
    assert capsys.readouterr().out == expected


def test_compare_routes_gives_matlabs_13c_signals_and_writes_nothing_back(carbon, capsys):
    """Rank 4 and 33 slices, against MATLAB, and the caller's dict unchanged."""
    parameters = carbon_parameters(carbon)
    before = dict(parameters)

    fp_sig, sl_sig = module._compare_routes(carbon, parameters, np.array([4]), np.array([33]))

    assert fp_sig[0] == pytest.approx(MATLAB_FP_RANK_4, rel=1e-12)
    assert sl_sig[0] == pytest.approx(MATLAB_SLICES_33, rel=1e-12)
    assert capsys.readouterr().out.splitlines() == [
        'FP rank 4: %.9g%+.9gi' % (fp_sig[0].real, fp_sig[0].imag),
        'Slices 33: %.9g%+.9gi' % (sl_sig[0].real, sl_sig[0].imag),
    ]
    assert parameters.keys() == before.keys()
    assert all(parameters[key] is before[key] for key in before)


def test_the_slices_run_through_the_stack_from_one_backwards():
    """Stack entries 1, N, N-1, ..., 2 (one-based), on non-commuting stand-ins."""
    sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
    sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
    stack = [1e4 * ((k + 1) * sigma_x + (k % 2) * sigma_z) for k in range(5)]
    record: dict = {}

    def fake_rotor_stack(spin_system, parameters, assumptions):
        record['parameters'] = dict(parameters)
        record['assumptions'] = assumptions
        return stack, None

    parameters = {
        'rho0': np.array([[1.0], [0.0]]),
        'coil': np.array([[0.6], [0.8j]]),
        'ref_norm': 1.3,
        'rf_amp': 0,
        'rf_op': np.zeros((2, 2)),
        'duration': 1e-4,
    }
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'rotor_stack', fake_rotor_stack)
        patcher.setattr(module, 'singlerot', lambda *args: 0)
        _, sl_sig = module._compare_routes(None, parameters, np.array([1]), np.array([5]))

    rho = parameters['rho0']
    for step_idx in range(1, 6):
        rotor_idx = np.mod(1 - step_idx, 5) + 1
        rho = expm(-1j * stack[rotor_idx - 1] * (1e-4 / 5)) @ rho
    assert sl_sig[0] == pytest.approx((parameters['coil'].conj().T @ rho)[0, 0] / 1.3, rel=1e-13)
    assert record['parameters']['max_rank'] == 2 and isinstance(record['parameters']['max_rank'], float)
    np.testing.assert_allclose(record['parameters']['orientation'], [0, 0, -np.pi / 5], rtol=1e-15)
    assert record['parameters']['masframe'] == 'rotor' and record['assumptions'] == 'labframe'


@pytest.fixture(scope='module')
def main_run():
    """The whole example with both route comparisons replaced by a stand-in; what create() and basis() are handed."""
    record: dict = {'create': [], 'basis': [], 'routes': [], 'captures': []}
    real_create = module.create
    real_basis = module.basis

    def recording_create(sys, inter):
        # Copied before the call, which takes the pool fields out of sys
        record['create'].append((copy.deepcopy(sys), copy.deepcopy(inter)))
        return real_create(sys, inter)

    def recording_basis(spin_system, bas):
        record['basis'].append(copy.deepcopy(bas))
        return real_basis(spin_system, bas)

    def fake_compare_routes(spin_system, parameters, rotor_ranks, slice_counts):
        record['routes'].append(
            {
                'spin_system': spin_system,
                'parameters': dict(parameters),
                'rotor_ranks': list(rotor_ranks),
                'slice_counts': list(slice_counts),
            }
        )
        fp_sig = 0.6 - 0.8j + np.zeros(len(rotor_ranks), dtype=complex)
        sl_sig = 0.6 - 0.8j + np.zeros(len(slice_counts), dtype=complex)
        return fp_sig, sl_sig

    def recorder(**outputs):
        record['captures'].append(dict(outputs))

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'create', recording_create)
        patcher.setattr(module, 'basis', recording_basis)
        patcher.setattr(module, '_compare_routes', fake_compare_routes)
        patcher.setattr(module, 'spinach_capture', recorder)
        module.mas_fplanck_slices()
    return record


def test_the_spin_systems_are_the_ms(main_run):
    """13C at 9.4 T with the .m's CSA, then 27Al at MATLAB's 400 MHz field with MATLAB's quadrupolar tensor."""
    (carbon_sys, carbon_inter), (aluminium_sys, aluminium_inter) = main_run['create']
    for sys in (carbon_sys, aluminium_sys):
        assert set(sys) == {'magnet', 'isotopes', 'parallel', 'parprops'}
        assert sys['parallel'] == ['processes', 1] and sys['parprops'] == []

    # The 13C half
    assert carbon_sys['magnet'] == 9.4 and carbon_sys['isotopes'] == ['13C']
    assert set(carbon_inter) == {'zeeman'} and set(carbon_inter['zeeman']) == {'eigs', 'euler'}
    np.testing.assert_array_equal(carbon_inter['zeeman']['eigs'], [[-120, -25, 145]])
    np.testing.assert_array_equal(carbon_inter['zeeman']['euler'], [[0.4, 0.7, 0.2]])

    # The 27Al half
    assert aluminium_sys['magnet'] == pytest.approx(MATLAB_AL_MAGNET, rel=1e-15)
    assert aluminium_sys['isotopes'] == ['27Al']
    assert set(aluminium_inter) == {'coupling', 'zeeman'} and set(aluminium_inter['coupling']) == {'matrix'}
    ((nqi,),) = aluminium_inter['coupling']['matrix']
    np.testing.assert_allclose(nqi, MATLAB_AL_NQI, rtol=1e-15, atol=0)
    np.testing.assert_array_equal(aluminium_inter['zeeman']['eigs'], [[-5, -5, 10]])
    np.testing.assert_array_equal(aluminium_inter['zeeman']['euler'], [[0, 0, 0]])
    assert main_run['basis'] == [{'formalism': 'zeeman-liouv', 'approximation': 'none'}] * 2


def test_the_carbon_half_gets_the_ms_parameters(main_run):
    """Ranks 4 to 10 and 33 to 129 slices; L+ in, Lz out, normalised by 1/sqrt(2)."""
    call = main_run['routes'][0]
    assert call['rotor_ranks'] == [4, 6, 8, 10] and call['slice_counts'] == [33, 65, 129]
    parameters = call['parameters']
    assert parameters['grid'] == 'single_crystal' and parameters['rframes'] == [['13C', 1]]
    assert parameters['ref_norm'] == pytest.approx(1 / np.sqrt(2), rel=1e-15)
    assert parameters['rf_amp'] == pytest.approx(2 * np.pi * 3500, rel=1e-15)
    assert call['spin_system']['comp']['isotopes'] == ['13C']


def test_the_aluminium_half_gets_the_ms_parameters(main_run):
    """Ranks 3 to 9 and 17 to 129 slices; the central transition in and out; no RF; Q3 frame; 400 MHz 1H."""
    call = main_run['routes'][1]
    assert call['rotor_ranks'] == [3, 5, 7, 9] and call['slice_counts'] == [17, 33, 65, 129]
    parameters = call['parameters']
    assert parameters['spins'] == ['27Al'] and parameters['rframes'] == [['27Al', 3]]
    rho0 = sps.csc_matrix(parameters['rho0'])
    assert rho0.shape == (36, 1) and rho0.nnz == 1 and rho0[20, 0] == 1
    assert parameters['coil'] is parameters['rho0']
    assert parameters['ref_norm'] == pytest.approx(1.0, rel=1e-15)
    assert parameters['rf_amp'] == 0
    spin_system = call['spin_system']
    assert spin_system['inter']['magnet'] * spin('1H')[1] / (2 * np.pi) == pytest.approx(400e6, rel=1e-15)
    assert spin_system['comp']['isotopes'] == ['27Al']


def test_the_third_order_norm_is_matlabs_and_the_run_ends_with_one_capture(main_run):
    """q3_norm from the real rotor stacks, then the capture of the five results."""
    (capture,) = main_run['captures']
    assert set(capture) == {'fp_csa', 'sl_csa', 'fp_nqi', 'sl_nqi', 'q3_norm'}
    assert capture['q3_norm'] == pytest.approx(MATLAB_Q3_NORM, rel=1e-12)


def test_the_fokker_planck_route_is_the_callback_module():
    """The example hands singlerot the module-level fp_signal, which pickles by name."""
    assert module.fp_signal is fp_signal
