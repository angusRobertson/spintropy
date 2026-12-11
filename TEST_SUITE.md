<!-- GENERATED from the validation tables of the development repository -- do not edit by hand. -->

# Test suite: the Python unit tests

See also: [EXPERIMENTS_PARITY.md](EXPERIMENTS_PARITY.md) · [PHYSICS_PARITY.md](PHYSICS_PARITY.md)

Beside the two comparisons with MATLAB, Spintropy carries its own pytest suite under `tests/`, which checks the contract of each translated function: its arguments, its return values, its error handling, and — where a reference was generated from MATLAB Spinach — its numbers. The test tree mirrors the source tree one file for one file; a *stub* slot is a test file still waiting for its tests.

**25311 test results** from 1662 files, run on 2026-12-10 (1367 s of test time): 25150 passed, 0 failed, 0 errors, 160 skipped, 1 expected failures. 783 of the 1662 files are stub slots.

Counts are test results as pytest reports them: a test that also errors while tearing down counts twice, and a test marked to fail that unexpectedly passes counts as passed.

The 135 tests translated from MATLAB Spinach's own suite (`src/spintropy/tests/`) run in the same pytest session and are reported against MATLAB in [PHYSICS_PARITY.md](PHYSICS_PARITY.md).

A further 2541 tests need MATLAB Spinach's own source or the development tooling, so they run in development only and are counted nowhere on this page.

## By subpackage

| Subpackage | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| [(top level)](#top-level) | 5 | 57 | 57 | 0 | 0 | 0 | 0 | 5 · 0 · 0 | 0 |
| [crosscutting](#crosscutting) | 18 | 396 | 376 | 0 | 0 | 20 | 0 | — | 0 |
| [etc](#etc) | 48 | 613 | 613 | 0 | 0 | 0 | 0 | 20 · 2 · 26 | 2 |
| [examples](#examples) | 829 | 3415 | 3393 | 0 | 0 | 22 | 0 | 156 · 131 · 542 | 0 |
| [experiments](#experiments) | 162 | 2749 | 2690 | 0 | 0 | 59 | 0 | 52 · 54 · 56 | 3 |
| [interfaces](#interfaces) | 40 | 2187 | 2184 | 0 | 0 | 3 | 0 | 25 · 5 · 10 | 1 |
| [kernel](#kernel) | 546 | 14881 | 14824 | 0 | 0 | 56 | 1 | 301 · 96 · 149 | 7 |
| [matlab](#matlab) | 13 | 990 | 990 | 0 | 0 | 0 | 0 | 10 · 3 · 0 | 1 |
| [tests](#tests) | 1 | 23 | 23 | 0 | 0 | 0 | 0 | — | 0 |
| **Total** | **1662** | **25311** | **25150** | **0** | **0** | **160** | **1** | **569 · 291 · 783** | **14** |

## Tests that did not pass

| Test file | Tests |
|---|---|
| tests/kernel/plotting/test_ft_axis.py | test_a_single_precision_sweep_gives_matlabs_single_precision_axis[xfailed] |

## (top level)

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/ | 5 | 57 | 57 | 0 | 0 | 0 | 0 | 5 · 0 · 0 | 0 |
| **Total** | **5** | **57** | **57** | **0** | **0** | **0** | **0** | **5 · 0 · 0** | **0** |

## crosscutting

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/crosscutting/ | 18 | 396 | 376 | 0 | 0 | 20 | 0 | — | 0 |
| **Total** | **18** | **396** | **376** | **0** | **0** | **20** | **0** | — | **0** |

## etc

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/etc/ | 3 | 281 | 281 | 0 | 0 | 0 | 0 | 1 · 0 · 2 | 1 |
| tests/etc/data_processing/ | 3 | 24 | 24 | 0 | 0 | 0 | 0 | 2 · 1 · 0 | 1 |
| tests/etc/diamond_defects/ | 15 | 63 | 63 | 0 | 0 | 0 | 0 | 6 · 0 · 9 | 0 |
| tests/etc/estimators/ | 3 | 88 | 88 | 0 | 0 | 0 | 0 | 2 · 0 · 1 | 0 |
| tests/etc/hebrew/ | 1 | 4 | 4 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/etc/mex/ | 1 | 4 | 4 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/etc/molecules/ | 8 | 52 | 52 | 0 | 0 | 0 | 0 | 2 · 1 · 5 | 0 |
| tests/etc/phantoms/ | 1 | 13 | 13 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/etc/textbook/ | 13 | 84 | 84 | 0 | 0 | 0 | 0 | 4 · 0 · 9 | 0 |
| **Total** | **48** | **613** | **613** | **0** | **0** | **0** | **0** | **20 · 2 · 26** | **2** |

## examples

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/examples/ | 1 | 7 | 7 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/examples/benchmarks/ | 7 | 27 | 9 | 0 | 0 | 18 | 0 | 1 · 2 · 4 | 0 |
| tests/examples/dnp_liq/ | 32 | 265 | 265 | 0 | 0 | 0 | 0 | 13 · 1 · 18 | 0 |
| tests/examples/dnp_mas/ | 8 | 3 | 3 | 0 | 0 | 0 | 0 | 2 · 0 · 6 | 0 |
| tests/examples/dnp_sol/ | 81 | 320 | 320 | 0 | 0 | 0 | 0 | 4 · 15 · 62 | 0 |
| tests/examples/esr_liq_pulsed/ | 17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 17 | 0 |
| tests/examples/esr_sol_pulsed/ | 33 | 96 | 96 | 0 | 0 | 0 | 0 | 3 · 5 · 25 | 0 |
| tests/examples/esr_sol_swept/ | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 5 | 0 |
| tests/examples/extremes/ | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 7 | 0 |
| tests/examples/fitting/ | 13 | 37 | 37 | 0 | 0 | 0 | 0 | 0 · 3 · 10 | 0 |
| tests/examples/fundamentals/ | 96 | 629 | 629 | 0 | 0 | 0 | 0 | 34 · 11 · 51 | 0 |
| tests/examples/giant_spin/ | 21 | 164 | 164 | 0 | 0 | 0 | 0 | 3 · 7 · 11 | 0 |
| tests/examples/imaging/ | 21 | 13 | 13 | 0 | 0 | 0 | 0 | 3 · 0 · 18 | 0 |
| tests/examples/karplus_curves/ | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 2 | 0 |
| tests/examples/kinetics/ | 16 | 108 | 106 | 0 | 0 | 2 | 0 | 4 · 5 · 7 | 0 |
| tests/examples/liquid_crystals/ | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 2 | 0 |
| tests/examples/microfluidics/ | 10 | 102 | 100 | 0 | 0 | 2 | 0 | 2 · 6 · 2 | 0 |
| tests/examples/nmr_diffusion/ | 10 | 85 | 85 | 0 | 0 | 0 | 0 | 4 · 0 · 6 | 0 |
| tests/examples/nmr_liquids/ | 73 | 299 | 299 | 0 | 0 | 0 | 0 | 10 · 26 · 37 | 0 |
| tests/examples/nmr_metabol/ | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 3 | 0 |
| tests/examples/nmr_nucleic/ | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 3 | 0 |
| tests/examples/nmr_overtone/ | 19 | 89 | 89 | 0 | 0 | 0 | 0 | 2 · 4 · 13 | 0 |
| tests/examples/nmr_paramag/ | 30 | 88 | 88 | 0 | 0 | 0 | 0 | 9 · 0 · 21 | 0 |
| tests/examples/nmr_proteins/ | 23 | 26 | 26 | 0 | 0 | 0 | 0 | 1 · 5 · 17 | 0 |
| tests/examples/nmr_solids/ | 70 | 211 | 211 | 0 | 0 | 0 | 0 | 8 · 4 · 58 | 0 |
| tests/examples/nmr_spen/ | 17 | 59 | 59 | 0 | 0 | 0 | 0 | 3 · 0 · 14 | 0 |
| tests/examples/nmr_stochastic/ | 2 | 9 | 9 | 0 | 0 | 0 | 0 | 0 · 2 · 0 | 0 |
| tests/examples/nmr_zerofield/ | 7 | 13 | 13 | 0 | 0 | 0 | 0 | 1 · 0 · 6 | 0 |
| tests/examples/nqr/ | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 3 | 0 |
| tests/examples/optimal_control/ | 65 | 493 | 493 | 0 | 0 | 0 | 0 | 25 · 16 · 24 | 0 |
| tests/examples/parahydrogen/ | 9 | 40 | 40 | 0 | 0 | 0 | 0 | 2 · 1 · 6 | 0 |
| tests/examples/quantum_tech/ | 41 | 61 | 61 | 0 | 0 | 0 | 0 | 1 · 12 · 28 | 0 |
| tests/examples/relaxation_theory/ | 41 | 97 | 97 | 0 | 0 | 0 | 0 | 7 · 4 · 30 | 0 |
| tests/examples/shaped_pulses/ | 9 | 28 | 28 | 0 | 0 | 0 | 0 | 2 · 1 · 6 | 0 |
| tests/examples/singlet_states/ | 12 | 17 | 17 | 0 | 0 | 0 | 0 | 7 · 0 · 5 | 0 |
| tests/examples/spin_chemistry/ | 15 | 24 | 24 | 0 | 0 | 0 | 0 | 4 · 0 · 11 | 0 |
| tests/examples/visualisation/ | 5 | 5 | 5 | 0 | 0 | 0 | 0 | 0 · 1 · 4 | 0 |
| **Total** | **829** | **3415** | **3393** | **0** | **0** | **22** | **0** | **156 · 131 · 542** | **0** |

## experiments

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/experiments/ | 21 | 680 | 652 | 0 | 0 | 28 | 0 | 12 · 5 · 4 | 0 |
| tests/experiments/bruker/ | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 5 | 0 |
| tests/experiments/esr_dipolar/ | 13 | 68 | 68 | 0 | 0 | 0 | 0 | 2 · 7 · 4 | 0 |
| tests/experiments/esr_hyperfine/ | 6 | 39 | 29 | 0 | 0 | 10 | 0 | 2 · 0 · 4 | 0 |
| tests/experiments/hyperpol/ | 12 | 270 | 257 | 0 | 0 | 13 | 0 | 6 · 3 · 3 | 0 |
| tests/experiments/imaging/ | 20 | 243 | 243 | 0 | 0 | 0 | 0 | 6 · 13 · 1 | 1 |
| tests/experiments/microfluidics/ | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 1 | 0 |
| tests/experiments/nmr_liquids/ | 27 | 151 | 149 | 0 | 0 | 2 | 0 | 3 · 5 · 19 | 0 |
| tests/experiments/nmr_protein/ | 6 | 13 | 13 | 0 | 0 | 0 | 0 | 0 · 3 · 3 | 0 |
| tests/experiments/nmr_solids/ | 8 | 53 | 53 | 0 | 0 | 0 | 0 | 2 · 2 · 4 | 0 |
| tests/experiments/nqr/ | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 · 1 · 0 | 0 |
| tests/experiments/overtone/ | 4 | 7 | 7 | 0 | 0 | 0 | 0 | 0 · 4 · 0 | 0 |
| tests/experiments/pseudocon/ | 21 | 683 | 679 | 0 | 0 | 4 | 0 | 12 · 3 · 6 | 1 |
| tests/experiments/rdc/ | 2 | 20 | 20 | 0 | 0 | 0 | 0 | 1 · 0 · 1 | 0 |
| tests/experiments/singlets/ | 2 | 86 | 86 | 0 | 0 | 0 | 0 | 0 · 2 · 0 | 0 |
| tests/experiments/spen/ | 9 | 377 | 375 | 0 | 0 | 2 | 0 | 5 · 4 · 0 | 0 |
| tests/experiments/spin_chem/ | 2 | 51 | 51 | 0 | 0 | 0 | 0 | 1 · 1 · 0 | 1 |
| tests/experiments/zulf/ | 2 | 7 | 7 | 0 | 0 | 0 | 0 | 0 · 1 · 1 | 0 |
| **Total** | **162** | **2749** | **2690** | **0** | **0** | **59** | **0** | **52 · 54 · 56** | **3** |

## interfaces

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/interfaces/ | 5 | 151 | 151 | 0 | 0 | 0 | 0 | 3 · 0 · 2 | 1 |
| tests/interfaces/castep/ | 1 | 57 | 57 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/interfaces/comsol/ | 10 | 57 | 57 | 0 | 0 | 0 | 0 | 4 · 1 · 5 | 0 |
| tests/interfaces/gaussian/ | 4 | 80 | 77 | 0 | 0 | 3 | 0 | 4 · 0 · 0 | 0 |
| tests/interfaces/gissmo/ | 1 | 67 | 67 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/interfaces/hiper/ | 1 | 2 | 2 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/interfaces/jcamp/ | 5 | 646 | 646 | 0 | 0 | 0 | 0 | 5 · 0 · 0 | 0 |
| tests/interfaces/nmrpipe/ | 2 | 70 | 70 | 0 | 0 | 0 | 0 | 1 · 0 · 1 | 0 |
| tests/interfaces/orca/ | 2 | 95 | 95 | 0 | 0 | 0 | 0 | 0 · 1 · 1 | 0 |
| tests/interfaces/pdb_bmrb/ | 5 | 817 | 817 | 0 | 0 | 0 | 0 | 3 · 2 · 0 | 0 |
| tests/interfaces/spinjet/ | 2 | 21 | 21 | 0 | 0 | 0 | 0 | 1 · 0 · 1 | 0 |
| tests/interfaces/spinxml/ | 2 | 124 | 124 | 0 | 0 | 0 | 0 | 1 · 1 · 0 | 0 |
| **Total** | **40** | **2187** | **2184** | **0** | **0** | **3** | **0** | **25 · 5 · 10** | **1** |

## kernel

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/kernel/ | 31 | 2250 | 2242 | 0 | 0 | 8 | 0 | 15 · 13 · 3 | 1 |
| tests/kernel/backend/ | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 2 | 0 |
| tests/kernel/cache/ | 6 | 71 | 71 | 0 | 0 | 0 | 0 | 2 · 3 · 1 | 0 |
| tests/kernel/contexts/ | 10 | 352 | 352 | 0 | 0 | 0 | 0 | 4 · 5 · 1 | 0 |
| tests/kernel/conventions/ | 48 | 903 | 903 | 0 | 0 | 0 | 0 | 44 · 0 · 4 | 0 |
| tests/kernel/derivatives/ | 12 | 285 | 285 | 0 | 0 | 0 | 0 | 6 · 2 · 4 | 0 |
| tests/kernel/eigenfields/ | 4 | 120 | 120 | 0 | 0 | 0 | 0 | 4 · 0 · 0 | 0 |
| tests/kernel/grids/ | 18 | 271 | 261 | 0 | 0 | 10 | 0 | 11 · 5 · 2 | 2 |
| tests/kernel/includes/ | 7 | 55 | 55 | 0 | 0 | 0 | 0 | 5 · 0 · 2 | 0 |
| tests/kernel/indexing/ | 9 | 73 | 73 | 0 | 0 | 0 | 0 | 4 · 1 · 4 | 0 |
| tests/kernel/integrity/ | 6 | 89 | 89 | 0 | 0 | 0 | 0 | 6 · 0 · 0 | 0 |
| tests/kernel/kinetics/ | 4 | 27 | 27 | 0 | 0 | 0 | 0 | 2 · 1 · 1 | 0 |
| tests/kernel/line_shapes/ | 5 | 124 | 124 | 0 | 0 | 0 | 0 | 4 · 0 · 1 | 0 |
| tests/kernel/operators/ | 20 | 495 | 495 | 0 | 0 | 0 | 0 | 5 · 7 · 8 | 0 |
| tests/kernel/optimcon/ | 40 | 1849 | 1846 | 0 | 0 | 3 | 0 | 24 · 8 · 8 | 1 |
| tests/kernel/overloads/ | 92 | 1299 | 1297 | 0 | 0 | 2 | 0 | 46 · 5 · 41 | 0 |
| tests/kernel/plotting/ | 41 | 1066 | 1065 | 0 | 0 | 0 | 1 | 14 · 21 · 6 | 0 |
| tests/kernel/pulses/ | 28 | 1073 | 1064 | 0 | 0 | 9 | 0 | 12 · 12 · 4 | 1 |
| tests/kernel/states/ | 10 | 128 | 128 | 0 | 0 | 0 | 0 | 5 · 1 · 4 | 0 |
| tests/kernel/summaries/ | 15 | 200 | 200 | 0 | 0 | 0 | 0 | 11 · 1 · 3 | 0 |
| tests/kernel/utilities/ | 138 | 4151 | 4127 | 0 | 0 | 24 | 0 | 77 · 11 · 50 | 2 |
| **Total** | **546** | **14881** | **14824** | **0** | **0** | **56** | **1** | **301 · 96 · 149** | **7** |

## matlab

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/matlab/ | 13 | 990 | 990 | 0 | 0 | 0 | 0 | 10 · 3 · 0 | 1 |
| **Total** | **13** | **990** | **990** | **0** | **0** | **0** | **0** | **10 · 3 · 0** | **1** |

## tests

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/tests/lib/ | 1 | 23 | 23 | 0 | 0 | 0 | 0 | — | 0 |
| **Total** | **1** | **23** | **23** | **0** | **0** | **0** | **0** | — | **0** |
