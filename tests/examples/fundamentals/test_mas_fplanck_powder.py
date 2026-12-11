"""Tests for examples/fundamentals/mas_fplanck_powder.py.

The example propagates a 13C spin with CSA and transverse RF for one rotor period under
10 kHz MAS by two routes, Fokker-Planck through singlerot and an explicit midpoint rotor
stack, powder-averages both over the same Lebedev grid, and refuses to finish unless the
refinements and the two routes agree. The whole run takes minutes, which is the example
corpus's job; here singlerot and the sliced route are stand-ins in the main run, create()
and basis() are the real ones behind a recorder, and the sliced route is run on its own,
with a stand-in grid and rotor stack and with the real ones.

What each check fails on:

- **The spin system is the .m's**: create() is handed one 13C spin at 9.4 T with the .m's
  CSA eigenvalues and Euler angles, one worker process and no pool properties, basis() the
  Zeeman-Liouville basis with no approximation, and both routes get the system silenced.
- **The Fokker-Planck route is called as the .m calls it**: the callback, labframe, rotor
  ranks 6 and 8 on the rank-5 grid, then rank 8 on the rank-11 grid. The rank of that last
  call is 8 only if the sliced route leaves the caller's parameters alone.
- **The sliced route is called for 33 and 65 slices by 7 and 13 rotor phases, in that
  order**, with the parameters the .m sets: the L+ state as both the initial state and
  the coil, whose self-product, the normalisation, is 1 for a spin-1/2.
- **The printed lines are the .m's**, and the success line comes only when every step is
  within its tolerance; otherwise the .m's error message.
- **One capture**, of the two signal arrays and the fine-grid signal.
- **The sliced route follows the .m's arithmetic**: each crystallite's rotor phases
  2*pi*(p-1)/P shift the first Euler angle back by pi/N, the slices run through the stack
  in the order 1, N, N-1, ..., 2, each phase counts 1/P, and each crystallite its weight
  over the normalisation, checked against the .m's formula written out with its own
  one-based indices on a stand-in stack of non-commuting generators.
- **The sliced route hands the rotor stack the rank (N-1)/2 as the .m divides it out, a
  whole-number float, the rotor frame and the single crystal, and leaves the caller's
  parameters as they were.**
- **The sliced route gives MATLAB's signal on the example's own spin system and
  parameters** at 5 slices and 2 rotor phases on the rank-5 grid (MATLAB R2025b on the
  Spinach version ported, 2026-11-27), through the real rotor stack, which takes that
  whole-number float rank.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.linalg import expm

from spintropy.examples.fundamentals import mas_fplanck_powder as module
from spintropy.examples.fundamentals.fp_powder_signal import fp_powder_signal

# Stand-in signals of the Fokker-Planck route: rank 6, rank 8, and rank 8 on the finer grid
FP_VALUES = [0.3739 - 0.0038j, 0.3739 - 0.0038j + 2e-6, 0.3739 - 0.0038j + 1e-4]

# What MATLAB R2025b gave on the Spinach version ported (2026-11-27): the .m's sliced route at 5 slices and 2 rotor
# phases on the rank-5 grid, on the example's own spin system and parameters
MATLAB_SLICED_5_2 = 0.34858053105236853 - 0.0068871823536766474j

# Stand-in signals of the sliced route, slices by phases, close to the Fokker-Planck value
SL_VALUES = {
    (33, 7): 0.3735 - 0.0037j,
    (33, 13): 0.3735 - 0.0037j + 1e-6,
    (65, 7): 0.3738 - 0.0038j,
    (65, 13): 0.3738 - 0.0038j + 1e-6,
}


def run_main(fp_values, capsys):
    """One run of the example with both routes replaced by stand-ins, and what create() and basis() are handed."""
    record: dict = {'create': [], 'basis': [], 'singlerot': [], 'sliced': [], 'captures': []}
    real_create = module.create
    real_basis = module.basis

    def recording_create(sys, inter):
        # Copied before the call, which takes the pool fields out of sys
        record['create'].append((copy.deepcopy(sys), copy.deepcopy(inter)))
        return real_create(sys, inter)

    def recording_basis(spin_system, bas):
        record['basis'].append(copy.deepcopy(bas))
        return real_basis(spin_system, bas)

    def fake_singlerot(spin_system, sequence, parameters, assumptions):
        record['singlerot'].append(
            {
                'spin_system': spin_system,
                'sequence': sequence,
                'assumptions': assumptions,
                'parameters': dict(parameters),
            }
        )
        return fp_values[len(record['singlerot']) - 1]

    def fake_sliced(spin_system, parameters, slice_count, phase_count):
        record['sliced'].append(
            {
                'spin_system': spin_system,
                'counts': (int(slice_count), int(phase_count)),
                'parameters': dict(parameters),
            }
        )
        return SL_VALUES[(int(slice_count), int(phase_count))]

    def recorder(**outputs):
        record['captures'].append(dict(outputs))

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'create', recording_create)
        patcher.setattr(module, 'basis', recording_basis)
        patcher.setattr(module, 'singlerot', fake_singlerot)
        patcher.setattr(module, '_sliced_powder_signal', fake_sliced)
        patcher.setattr(module, 'spinach_capture', recorder)
        try:
            module.mas_fplanck_powder()
        except RuntimeError as error:
            record['error'] = str(error)
    # The example's own lines: create() and basis() report before the .m silences the spin system
    record['printed'] = '\n'.join(
        line
        for line in capsys.readouterr().out.splitlines()
        if not line.startswith('[') and line != 'Running startup checks...'
    )
    return record


def test_the_spin_system_is_the_ms(capsys):
    """One 13C spin at 9.4 T, the .m's CSA eigenvalues and Euler angles, one worker; Zeeman-Liouville; silenced."""
    record = run_main(FP_VALUES, capsys)

    ((sys, inter),) = record['create']
    assert set(sys) == {'magnet', 'isotopes', 'parallel', 'parprops'}
    assert sys['magnet'] == 9.4
    assert sys['isotopes'] == ['13C']
    assert sys['parallel'] == ['processes', 1]
    assert sys['parprops'] == []
    assert set(inter) == {'zeeman'} and set(inter['zeeman']) == {'eigs', 'euler'}
    np.testing.assert_array_equal(inter['zeeman']['eigs'], [[-120, -25, 145]])
    np.testing.assert_array_equal(inter['zeeman']['euler'], [[0.4, 0.7, 0.2]])
    assert record['basis'] == [{'formalism': 'zeeman-liouv', 'approximation': 'none'}]
    calls = record['singlerot'] + record['sliced']
    assert len(calls) == 3 + 4
    assert all(call['spin_system']['sys']['output'] == 'hush' for call in calls)


def test_the_fokker_planck_route_is_called_as_the_m_calls_it(capsys):
    """fp_powder_signal in labframe: ranks 6 and 8 on the rank-5 grid, then 8 on the rank-11 grid."""
    record = run_main(FP_VALUES, capsys)

    calls = [(c['parameters']['grid'], c['parameters']['max_rank']) for c in record['singlerot']]
    assert calls == [('leb_2ang_rank_5', 6), ('leb_2ang_rank_5', 8), ('leb_2ang_rank_11', 8)]
    assert all(c['sequence'] is fp_powder_signal and c['assumptions'] == 'labframe' for c in record['singlerot'])


def test_the_sliced_route_is_called_with_the_ms_parameters(capsys):
    """33 and 65 slices by 7 and 13 phases; L+ in, L+ out, normalised by its self-product."""
    record = run_main(FP_VALUES, capsys)

    assert [c['counts'] for c in record['sliced']] == [(33, 7), (33, 13), (65, 7), (65, 13)]
    parameters = record['sliced'][0]['parameters']
    assert parameters['rate'] == 10000 and parameters['duration'] == pytest.approx(1e-4, rel=1e-15)
    np.testing.assert_allclose(parameters['axis'], [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)], rtol=1e-15)
    assert parameters['spins'] == ['13C'] and parameters['offset'] == 0
    assert parameters['rframes'] == [['13C', 1]]
    assert parameters['rf_amp'] == pytest.approx(2 * np.pi * 3500, rel=1e-15)
    assert parameters['serial'] is True and parameters['verbose'] == 0
    assert parameters['coil'] is parameters['rho0']
    assert parameters['ref_norm'] == pytest.approx(1.0, rel=1e-15)


def test_the_printed_lines_are_the_ms(capsys):
    """Six signal lines, the step summary, and the success line."""
    record = run_main(FP_VALUES, capsys)

    fp, sl = FP_VALUES, SL_VALUES
    expected = [
        'Powder FP rank 6: %.9g%+.9gi' % (fp[0].real, fp[0].imag),
        'Powder FP rank 8: %.9g%+.9gi' % (fp[1].real, fp[1].imag),
    ]
    for counts in [(33, 7), (33, 13), (65, 7), (65, 13)]:
        expected.append('Powder slices %d phases %d: %.9g%+.9gi' % (*counts, sl[counts].real, sl[counts].imag))
    steps = (
        abs(fp[1] - fp[0]),
        abs(sl[(65, 13)] - sl[(33, 13)]),
        abs(sl[(65, 13)] - sl[(65, 7)]),
        abs(fp[2] - fp[1]),
        abs(fp[1] - sl[(65, 13)]),
    )
    expected.append('Powder CSA: FP step %.6g, slice step %.6g, phase step %.6g, grid step %.6g, gap %.6g' % steps)
    expected.append('MAS_FPLANCK_POWDER_SUCCESS')
    assert record['printed'].splitlines() == expected
    assert 'error' not in record


def test_a_step_outside_its_tolerance_raises_the_ms_error(capsys):
    """A fine-grid signal 0.01 away fails the grid-step limit of 0.002."""
    record = run_main([FP_VALUES[0], FP_VALUES[1], FP_VALUES[1] + 0.01], capsys)

    assert record['error'] == 'Powder-averaged MAS routes did not converge.'
    assert 'MAS_FPLANCK_POWDER_SUCCESS' not in record['printed']
    assert record['captures'] == []


def test_one_capture_of_the_signals(capsys):
    """fp_sig, sl_sig (slices by phases) and fp_fine."""
    record = run_main(FP_VALUES, capsys)

    (capture,) = record['captures']
    assert set(capture) == {'fp_sig', 'sl_sig', 'fp_fine'}
    np.testing.assert_array_equal(capture['fp_sig'], FP_VALUES[:2])
    np.testing.assert_array_equal(
        capture['sl_sig'], [[SL_VALUES[(33, 7)], SL_VALUES[(33, 13)]], [SL_VALUES[(65, 7)], SL_VALUES[(65, 13)]]]
    )
    assert capture['fp_fine'] == FP_VALUES[2]


# A stand-in powder grid of two crystallites, as columns, as the grid files hold them
GRID = {
    'alphas': np.array([[0.3], [1.1]]),
    'betas': np.array([[0.7], [2.0]]),
    'gammas': np.array([[0.0], [0.0]]),
    'weights': np.array([[0.25], [0.75]]),
}

# Pauli matrices, from which the stand-in rotor stack is built
SIGMA_X = np.array([[0, 1], [1, 0]], dtype=complex)
SIGMA_Y = np.array([[0, -1j], [1j, 0]])
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=complex)


def stand_in_stack(slice_count, orientation):
    """Non-commuting generators that depend on the rotor index and on the orientation."""
    return [
        sps.csc_matrix(
            1e4 * ((k + 1) * SIGMA_X + orientation[0] * SIGMA_Z + orientation[1] * SIGMA_Y + (k % 3) * SIGMA_Z)
        )
        for k in range(slice_count)
    ]


def sliced_parameters():
    """The fields the sliced route reads, on a two-level stand-in system."""
    return {
        'grid': 'leb_2ang_rank_5',
        'max_rank': 8,
        'rho0': sps.csc_matrix(np.array([[1.0], [0.0]])),
        'coil': sps.csc_matrix(np.array([[0.6], [0.8j]])),
        'ref_norm': 1.7,
        'rf_amp': 2 * np.pi * 3500,
        'rf_op': sps.csc_matrix(0.5 * SIGMA_X),
        'duration': 1e-4,
    }


def run_sliced(slice_count, phase_count):
    """The sliced route with a stand-in grid and rotor stack, recording what the stack receives."""
    record: dict = {'stack': []}

    def fake_matload(path):
        record['path'] = path
        return {key: value.copy() for key, value in GRID.items()}

    def fake_rotor_stack(spin_system, parameters, assumptions):
        # The rank is a whole number, which may come as a float, as the real rotor_stack takes it
        record['stack'].append({'parameters': dict(parameters), 'assumptions': assumptions})
        return stand_in_stack(int(2 * parameters['max_rank'] + 1), parameters['orientation']), None

    parameters = sliced_parameters()
    before = dict(parameters)
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'matload', fake_matload)
        patcher.setattr(module, 'rotor_stack', fake_rotor_stack)
        record['signal'] = module._sliced_powder_signal(
            {'sys': {'root_dir': 'root'}}, parameters, np.int64(slice_count), np.int64(phase_count)
        )
    record['parameters'] = parameters
    record['before'] = before
    return record


def signal_as_the_m_writes_it(slice_count, phase_count):
    """The .m's sliced_powder_signal on the stand-ins, with its own one-based indices."""
    parameters = sliced_parameters()
    signal = 0
    for crystal_idx in range(1, 3):
        crystal_signal = 0
        for phase_idx in range(1, phase_count + 1):
            rotor_phase = 2 * np.pi * (phase_idx - 1) / phase_count
            orientation = [
                GRID['alphas'][crystal_idx - 1, 0] + rotor_phase - np.pi / slice_count,
                GRID['betas'][crystal_idx - 1, 0],
                GRID['gammas'][crystal_idx - 1, 0],
            ]
            stack = stand_in_stack(slice_count, orientation)
            rho = parameters['rho0'].toarray()
            for slice_idx in range(1, slice_count + 1):
                rotor_idx = np.mod(1 - slice_idx, slice_count) + 1
                generator = (stack[rotor_idx - 1] + parameters['rf_amp'] * parameters['rf_op']).toarray()
                rho = expm(-1j * generator * (parameters['duration'] / slice_count)) @ rho
            crystal_signal = crystal_signal + (parameters['coil'].conj().T @ rho)[0, 0] / phase_count
        signal = signal + GRID['weights'][crystal_idx - 1, 0] * crystal_signal / parameters['ref_norm']
    return signal


@pytest.mark.parametrize(('slice_count', 'phase_count'), [(5, 1), (5, 3), (7, 2)])
def test_the_sliced_route_follows_the_ms_arithmetic(slice_count, phase_count):
    """The .m's formula, one-based, on the same stand-ins."""
    record = run_sliced(slice_count, phase_count)

    expected = signal_as_the_m_writes_it(slice_count, phase_count)
    assert record['signal'] == pytest.approx(expected, rel=1e-13, abs=1e-15)


def test_the_sliced_route_gives_matlabs_signal_on_the_examples_own_system(capsys):
    """5 slices by 2 phases on the rank-5 grid, through the real rotor stack and the rank 2.0, against MATLAB."""
    record = run_main(FP_VALUES, capsys)
    call = record['sliced'][0]

    signal = module._sliced_powder_signal(call['spin_system'], call['parameters'], np.int64(5), np.int64(2))

    assert signal == pytest.approx(MATLAB_SLICED_5_2, rel=1e-12)


def test_the_sliced_route_hands_the_stack_what_the_m_does_and_writes_nothing_back():
    """The rank (N-1)/2 as a whole-number float, rotor frame, single crystal, labframe; the caller's dict unchanged."""
    record = run_sliced(7, 2)

    assert record['path'].endswith('leb_2ang_rank_5') and 'grids' in record['path']
    assert len(record['stack']) == 2 * 2
    for call in record['stack']:
        assert call['assumptions'] == 'labframe'
        assert call['parameters']['max_rank'] == 3 and isinstance(call['parameters']['max_rank'], float)
        assert call['parameters']['masframe'] == 'rotor'
        assert call['parameters']['grid'] == 'single_crystal'
    assert record['parameters'].keys() == record['before'].keys()
    assert all(record['parameters'][key] is record['before'][key] for key in record['before'])
