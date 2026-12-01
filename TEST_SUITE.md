<!-- GENERATED from the validation tables of the development repository -- do not edit by hand. -->

# Test suite: the Python unit tests

See also: [EXPERIMENTS_PARITY.md](EXPERIMENTS_PARITY.md) · [PHYSICS_PARITY.md](PHYSICS_PARITY.md)

Beside the two comparisons with MATLAB, Spintropy carries its own pytest suite under `tests/`, which checks the contract of each translated function: its arguments, its return values, its error handling, and — where a reference was generated from MATLAB Spinach — its numbers. The test tree mirrors the source tree one file for one file; a *stub* slot is a test file still waiting for its tests.

**19843 test results** from 1641 files, run on 2026-11-11 (943 s of test time): 19685 passed, 0 failed, 0 errors, 157 skipped, 1 expected failures. 851 of the 1641 files are stub slots.

Counts are test results as pytest reports them: a test that also errors while tearing down counts twice, and a test marked to fail that unexpectedly passes counts as passed.

The 122 tests translated from MATLAB Spinach's own suite (`src/spintropy/tests/`) run in the same pytest session and are reported against MATLAB in [PHYSICS_PARITY.md](PHYSICS_PARITY.md).

A further 1713 tests need MATLAB Spinach's own source or the development tooling, so they run in development only and are counted nowhere on this page.

## By subpackage

| Subpackage | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| [(top level)](#top-level) | 5 | 57 | 57 | 0 | 0 | 0 | 0 | 5 · 0 · 0 | 0 |
| [crosscutting](#crosscutting) | 17 | 388 | 368 | 0 | 0 | 20 | 0 | — | 0 |
| [etc](#etc) | 47 | 329 | 329 | 0 | 0 | 0 | 0 | 19 · 2 · 26 | 1 |
| [examples](#examples) | 819 | 2990 | 2968 | 0 | 0 | 22 | 0 | 137 · 99 · 583 | 0 |
| [experiments](#experiments) | 162 | 2105 | 2047 | 0 | 0 | 58 | 0 | 51 · 54 · 57 | 3 |
| [interfaces](#interfaces) | 44 | 1645 | 1642 | 0 | 0 | 3 | 0 | 26 · 5 · 13 | 2 |
| [kernel](#kernel) | 538 | 11600 | 11545 | 0 | 0 | 54 | 1 | 271 · 95 · 172 | 5 |
| [matlab](#matlab) | 8 | 706 | 706 | 0 | 0 | 0 | 0 | 6 · 2 · 0 | 0 |
| [tests](#tests) | 1 | 23 | 23 | 0 | 0 | 0 | 0 | — | 0 |
| **Total** | **1641** | **19843** | **19685** | **0** | **0** | **157** | **1** | **515 · 257 · 851** | **11** |

## Tests that did not pass

| Test file | Tests |
|---|---|
| tests/kernel/utilities/test_symmetry.py | test_one_dimensional_irrep_columns_are_divided_by_their_norms_as_matlab_divides[xfailed] |

## (top level)

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/ | 5 | 57 | 57 | 0 | 0 | 0 | 0 | 5 · 0 · 0 | 0 |
| **Total** | **5** | **57** | **57** | **0** | **0** | **0** | **0** | **5 · 0 · 0** | **0** |

## crosscutting

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/crosscutting/ | 17 | 388 | 368 | 0 | 0 | 20 | 0 | — | 0 |
| **Total** | **17** | **388** | **368** | **0** | **0** | **20** | **0** | — | **0** |

## etc

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/etc/ | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 2 | 0 |
| tests/etc/data_processing/ | 3 | 24 | 24 | 0 | 0 | 0 | 0 | 2 · 1 · 0 | 1 |
| tests/etc/diamond_defects/ | 15 | 63 | 63 | 0 | 0 | 0 | 0 | 6 · 0 · 9 | 0 |
| tests/etc/estimators/ | 3 | 88 | 88 | 0 | 0 | 0 | 0 | 2 · 0 · 1 | 0 |
| tests/etc/hebrew/ | 1 | 4 | 4 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/etc/mex/ | 1 | 4 | 4 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/etc/molecules/ | 8 | 49 | 49 | 0 | 0 | 0 | 0 | 2 · 1 · 5 | 0 |
| tests/etc/phantoms/ | 1 | 13 | 13 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/etc/textbook/ | 13 | 84 | 84 | 0 | 0 | 0 | 0 | 4 · 0 · 9 | 0 |
| **Total** | **47** | **329** | **329** | **0** | **0** | **0** | **0** | **19 · 2 · 26** | **1** |

## examples

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/examples/ | 1 | 7 | 7 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/examples/benchmarks/ | 7 | 27 | 9 | 0 | 0 | 18 | 0 | 1 · 2 · 4 | 0 |
| tests/examples/dnp_liq/ | 32 | 265 | 265 | 0 | 0 | 0 | 0 | 13 · 1 · 18 | 0 |
| tests/examples/dnp_mas/ | 8 | 3 | 3 | 0 | 0 | 0 | 0 | 2 · 0 · 6 | 0 |
| tests/examples/dnp_sol/ | 81 | 320 | 320 | 0 | 0 | 0 | 0 | 4 · 15 · 62 | 0 |
| tests/examples/esr_liq_pulsed/ | 17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 17 | 0 |
| tests/examples/esr_sol_pulsed/ | 33 | 95 | 95 | 0 | 0 | 0 | 0 | 3 · 5 · 25 | 0 |
| tests/examples/esr_sol_swept/ | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 5 | 0 |
| tests/examples/extremes/ | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 7 | 0 |
| tests/examples/fitting/ | 13 | 37 | 37 | 0 | 0 | 0 | 0 | 0 · 3 · 10 | 0 |
| tests/examples/fundamentals/ | 92 | 592 | 592 | 0 | 0 | 0 | 0 | 30 · 11 · 51 | 0 |
| tests/examples/giant_spin/ | 21 | 164 | 164 | 0 | 0 | 0 | 0 | 3 · 7 · 11 | 0 |
| tests/examples/imaging/ | 21 | 3 | 3 | 0 | 0 | 0 | 0 | 1 · 0 · 20 | 0 |
| tests/examples/karplus_curves/ | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 2 | 0 |
| tests/examples/kinetics/ | 15 | 83 | 81 | 0 | 0 | 2 | 0 | 3 · 5 · 7 | 0 |
| tests/examples/liquid_crystals/ | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 2 | 0 |
| tests/examples/microfluidics/ | 10 | 94 | 92 | 0 | 0 | 2 | 0 | 2 · 6 · 2 | 0 |
| tests/examples/nmr_diffusion/ | 10 | 85 | 85 | 0 | 0 | 0 | 0 | 4 · 0 · 6 | 0 |
| tests/examples/nmr_liquids/ | 73 | 195 | 195 | 0 | 0 | 0 | 0 | 10 · 3 · 60 | 0 |
| tests/examples/nmr_metabol/ | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 3 | 0 |
| tests/examples/nmr_nucleic/ | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 3 | 0 |
| tests/examples/nmr_overtone/ | 19 | 89 | 89 | 0 | 0 | 0 | 0 | 2 · 4 · 13 | 0 |
| tests/examples/nmr_paramag/ | 30 | 88 | 88 | 0 | 0 | 0 | 0 | 9 · 0 · 21 | 0 |
| tests/examples/nmr_proteins/ | 23 | 5 | 5 | 0 | 0 | 0 | 0 | 1 · 1 · 21 | 0 |
| tests/examples/nmr_solids/ | 70 | 197 | 197 | 0 | 0 | 0 | 0 | 8 · 2 · 60 | 0 |
| tests/examples/nmr_spen/ | 17 | 50 | 50 | 0 | 0 | 0 | 0 | 2 · 0 · 15 | 0 |
| tests/examples/nmr_stochastic/ | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 0 · 1 · 1 | 0 |
| tests/examples/nmr_zerofield/ | 7 | 13 | 13 | 0 | 0 | 0 | 0 | 1 · 0 · 6 | 0 |
| tests/examples/nqr/ | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 3 | 0 |
| tests/examples/optimal_control/ | 62 | 354 | 354 | 0 | 0 | 0 | 0 | 17 · 15 · 30 | 0 |
| tests/examples/parahydrogen/ | 9 | 40 | 40 | 0 | 0 | 0 | 0 | 2 · 1 · 6 | 0 |
| tests/examples/quantum_tech/ | 41 | 61 | 61 | 0 | 0 | 0 | 0 | 1 · 12 · 28 | 0 |
| tests/examples/relaxation_theory/ | 41 | 78 | 78 | 0 | 0 | 0 | 0 | 6 · 4 · 31 | 0 |
| tests/examples/shaped_pulses/ | 7 | 2 | 2 | 0 | 0 | 0 | 0 | 0 · 1 · 6 | 0 |
| tests/examples/singlet_states/ | 12 | 17 | 17 | 0 | 0 | 0 | 0 | 7 · 0 · 5 | 0 |
| tests/examples/spin_chemistry/ | 15 | 24 | 24 | 0 | 0 | 0 | 0 | 4 · 0 · 11 | 0 |
| tests/examples/visualisation/ | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 5 | 0 |
| **Total** | **819** | **2990** | **2968** | **0** | **0** | **22** | **0** | **137 · 99 · 583** | **0** |

## experiments

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/experiments/ | 21 | 503 | 475 | 0 | 0 | 28 | 0 | 12 · 5 · 4 | 0 |
| tests/experiments/bruker/ | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 5 | 0 |
| tests/experiments/esr_dipolar/ | 13 | 62 | 62 | 0 | 0 | 0 | 0 | 2 · 7 · 4 | 0 |
| tests/experiments/esr_hyperfine/ | 6 | 36 | 26 | 0 | 0 | 10 | 0 | 2 · 0 · 4 | 0 |
| tests/experiments/hyperpol/ | 12 | 158 | 145 | 0 | 0 | 13 | 0 | 6 · 3 · 3 | 0 |
| tests/experiments/imaging/ | 20 | 240 | 240 | 0 | 0 | 0 | 0 | 6 · 13 · 1 | 1 |
| tests/experiments/microfluidics/ | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 1 | 0 |
| tests/experiments/nmr_liquids/ | 27 | 151 | 149 | 0 | 0 | 2 | 0 | 3 · 5 · 19 | 0 |
| tests/experiments/nmr_protein/ | 6 | 13 | 13 | 0 | 0 | 0 | 0 | 0 · 3 · 3 | 0 |
| tests/experiments/nmr_solids/ | 8 | 53 | 53 | 0 | 0 | 0 | 0 | 2 · 2 · 4 | 0 |
| tests/experiments/nqr/ | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 · 1 · 0 | 0 |
| tests/experiments/overtone/ | 4 | 7 | 7 | 0 | 0 | 0 | 0 | 0 · 4 · 0 | 0 |
| tests/experiments/pseudocon/ | 21 | 340 | 337 | 0 | 0 | 3 | 0 | 11 · 3 · 7 | 1 |
| tests/experiments/rdc/ | 2 | 20 | 20 | 0 | 0 | 0 | 0 | 1 · 0 · 1 | 0 |
| tests/experiments/singlets/ | 2 | 86 | 86 | 0 | 0 | 0 | 0 | 0 · 2 · 0 | 0 |
| tests/experiments/spen/ | 9 | 377 | 375 | 0 | 0 | 2 | 0 | 5 · 4 · 0 | 0 |
| tests/experiments/spin_chem/ | 2 | 51 | 51 | 0 | 0 | 0 | 0 | 1 · 1 · 0 | 1 |
| tests/experiments/zulf/ | 2 | 7 | 7 | 0 | 0 | 0 | 0 | 0 · 1 · 1 | 0 |
| **Total** | **162** | **2105** | **2047** | **0** | **0** | **58** | **0** | **51 · 54 · 57** | **3** |

## interfaces

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/interfaces/ | 5 | 146 | 146 | 0 | 0 | 0 | 0 | 3 · 0 · 2 | 0 |
| tests/interfaces/castep/ | 1 | 57 | 57 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/interfaces/comsol/ | 10 | 50 | 50 | 0 | 0 | 0 | 0 | 4 · 1 · 5 | 0 |
| tests/interfaces/gaussian/ | 4 | 77 | 74 | 0 | 0 | 3 | 0 | 4 · 0 · 0 | 0 |
| tests/interfaces/gissmo/ | 1 | 67 | 67 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/interfaces/hiper/ | 1 | 2 | 2 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 0 |
| tests/interfaces/jsonlab_1_5/ | 8 | 615 | 615 | 0 | 0 | 0 | 0 | 5 · 0 · 3 | 1 |
| tests/interfaces/mestrenova/ | 1 | 19 | 19 | 0 | 0 | 0 | 0 | 1 · 0 · 0 | 1 |
| tests/interfaces/nmrpipe/ | 2 | 70 | 70 | 0 | 0 | 0 | 0 | 1 · 0 · 1 | 0 |
| tests/interfaces/orca/ | 2 | 95 | 95 | 0 | 0 | 0 | 0 | 0 · 1 · 1 | 0 |
| tests/interfaces/pdb_bmrb/ | 5 | 302 | 302 | 0 | 0 | 0 | 0 | 3 · 2 · 0 | 0 |
| tests/interfaces/spinjet/ | 2 | 21 | 21 | 0 | 0 | 0 | 0 | 1 · 0 · 1 | 0 |
| tests/interfaces/spinxml/ | 2 | 124 | 124 | 0 | 0 | 0 | 0 | 1 · 1 · 0 | 0 |
| **Total** | **44** | **1645** | **1642** | **0** | **0** | **3** | **0** | **26 · 5 · 13** | **2** |

## kernel

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/kernel/ | 31 | 1960 | 1954 | 0 | 0 | 6 | 0 | 14 · 12 · 5 | 0 |
| tests/kernel/backend/ | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 · 0 · 2 | 0 |
| tests/kernel/cache/ | 6 | 71 | 71 | 0 | 0 | 0 | 0 | 2 · 3 · 1 | 0 |
| tests/kernel/contexts/ | 10 | 263 | 263 | 0 | 0 | 0 | 0 | 4 · 5 · 1 | 0 |
| tests/kernel/conventions/ | 48 | 903 | 903 | 0 | 0 | 0 | 0 | 44 · 0 · 4 | 0 |
| tests/kernel/derivatives/ | 11 | 106 | 106 | 0 | 0 | 0 | 0 | 3 · 3 · 5 | 0 |
| tests/kernel/eigenfields/ | 4 | 116 | 116 | 0 | 0 | 0 | 0 | 4 · 0 · 0 | 0 |
| tests/kernel/grids/ | 18 | 253 | 243 | 0 | 0 | 10 | 0 | 10 · 5 · 3 | 2 |
| tests/kernel/includes/ | 7 | 55 | 55 | 0 | 0 | 0 | 0 | 5 · 0 · 2 | 0 |
| tests/kernel/indexing/ | 9 | 73 | 73 | 0 | 0 | 0 | 0 | 4 · 1 · 4 | 0 |
| tests/kernel/integrity/ | 6 | 89 | 89 | 0 | 0 | 0 | 0 | 6 · 0 · 0 | 0 |
| tests/kernel/kinetics/ | 4 | 27 | 27 | 0 | 0 | 0 | 0 | 2 · 1 · 1 | 0 |
| tests/kernel/line_shapes/ | 5 | 124 | 124 | 0 | 0 | 0 | 0 | 4 · 0 · 1 | 0 |
| tests/kernel/operators/ | 20 | 455 | 455 | 0 | 0 | 0 | 0 | 4 · 7 · 9 | 0 |
| tests/kernel/optimcon/ | 40 | 1835 | 1832 | 0 | 0 | 3 | 0 | 24 · 8 · 8 | 1 |
| tests/kernel/overloads/ | 92 | 941 | 939 | 0 | 0 | 2 | 0 | 41 · 5 · 46 | 0 |
| tests/kernel/plotting/ | 41 | 537 | 537 | 0 | 0 | 0 | 0 | 5 · 20 · 16 | 0 |
| tests/kernel/pulses/ | 27 | 706 | 697 | 0 | 0 | 9 | 0 | 11 · 12 · 4 | 1 |
| tests/kernel/states/ | 10 | 128 | 128 | 0 | 0 | 0 | 0 | 5 · 1 · 4 | 0 |
| tests/kernel/summaries/ | 15 | 200 | 200 | 0 | 0 | 0 | 0 | 11 · 1 · 3 | 0 |
| tests/kernel/utilities/ | 132 | 2758 | 2733 | 0 | 0 | 24 | 1 | 68 · 11 · 53 | 1 |
| **Total** | **538** | **11600** | **11545** | **0** | **0** | **54** | **1** | **271 · 95 · 172** | **5** |

## matlab

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/matlab/ | 8 | 706 | 706 | 0 | 0 | 0 | 0 | 6 · 2 · 0 | 0 |
| **Total** | **8** | **706** | **706** | **0** | **0** | **0** | **0** | **6 · 2 · 0** | **0** |

## tests

| Directory | Test files | Test results | ✅ Passed | ❌ Failed | 💥 Errors | ⏭️ Skipped | ✖️ Expected failures | Mirror slots (written · partial · stub) | Files using MATLAB reference data |
|---|---|---|---|---|---|---|---|---|---|
| tests/tests/lib/ | 1 | 23 | 23 | 0 | 0 | 0 | 0 | — | 0 |
| **Total** | **1** | **23** | **23** | **0** | **0** | **0** | **0** | — | **0** |
