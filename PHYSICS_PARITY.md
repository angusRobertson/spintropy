<!-- GENERATED from the validation tables of the development repository -- do not edit by hand. -->

# Physics parity: upstream tests, in both languages

See also: [EXPERIMENTS_PARITY.md](EXPERIMENTS_PARITY.md) · [TEST_SUITE.md](TEST_SUITE.md)

MATLAB Spinach carries its own test suite. Most of its tests check the library against an analytic reference — a textbook identity, a conservation law, a closed-form result — rather than against another implementation's output; a few check behaviour such as caching and plotting, or compare against stored MATLAB values. The translated tests and the originals are run side by side: this page reports whether each test passes in each language, and how closely the two agree on every check.

**135 tests** · 135 translated · 134 pass in both languages · 4057 checks compared · 134 tests agree and 0 disagree · 1 neither (both fail, both skip, or no checks ran).

## At a glance

| Outcome | MATLAB | Python |
|---|---|---|
| ✅ passes | 134 | 134 |
| ❌ fails | 1 | 0 |
| ❌ xfail (marked as an expected failure) | 0 | 1 |

| Cross-language verdict | Tests |
|---|---|
| 🟢 IDENTICAL | 45 |
| 🟢 TIGHT | 15 |
| 🟢 CLOSE | 42 |
| 🟡 LOOSE | 26 |
| ⚪ NO_NUMERIC | 6 |
| 🔴 BOTH_FAIL | 1 |
| **Total** | **135** |

## How to read the tables

- **Passes (MATLAB / Python)** — ✅ passes · ❌ fails · ❌ xfail: marked in the Python suite as an expected failure, with a recorded reason · ⚠️ xpass: marked to fail, but passed · ⏭️ skipped.
- **Checks compared** — the checks, matched by label, that both languages ran.
- **Agree** — both languages pass, and on every shared check their errors differ by no more than that check's tolerance (🟢 or 🟡), or the checks carry no number to compare (⚪). **Disagree** — one language passes and the other does not, the two ran different checks, a result is missing, or the errors differ by more than the tolerance.
- **Numeric equivalence** — each check measures its own error against its reference. The divergence is `|error_matlab − error_python| / tolerance`, in units of that check's tolerance, and the worst check decides the band. At or below 1, the two languages differ by no more than the test itself tolerates:

  | Band | Divergence |
  |---|---|
  | 🟢 IDENTICAL | exactly 0 |
  | 🟢 TIGHT | > 0 and ≤ 1e-6 × tolerance |
  | 🟢 CLOSE | > 1e-6 and ≤ 1e-3 × tolerance |
  | 🟡 LOOSE | > 1e-3 and ≤ 1 × tolerance |
  | 🔴 DIFFER | > 1 × tolerance |

- ⚪ **NO_NUMERIC** — both pass, and the checks carry no number to compare (a type or a structure). 🔴 **STATUS_MISMATCH** — one language passes and the other does not. 🟠 **CHECK_MISMATCH** — the two ran different sets of checks. 🔴 **BOTH_FAIL** — both languages fail.

## By directory

| Directory | Tests | Translated | Pass: MATLAB | Pass: Python | Checks compared | Agree | Disagree |
|---|---|---|---|---|---|---|---|
| [interfaces](#interfaces) | 6 | 6 | 6 | 6 | 188 | 6 | 0 |
| [kernel](#kernel) | 129 | 129 | 128 | 128 | 3869 | 128 | 0 |
| **Total** | **135** | **135** | **134** | **134** | **4057** | **134** | **0** |

## Where the two languages disagree

None.

## Failing in both languages

| Test | Verdict | MATLAB | Python | Reason recorded |
|---|---|---|---|---|
| test_slowpass_fft_parity | 🔴 BOTH_FAIL | FAIL | XFAIL | upstream defect: with zero-track elimination off, the unit state makes slowpass's solve singular at zero frequency; MATLAB returns NaN there and fails the amplitude check, and the port raises numpy.li |

## interfaces

| Path | File (MATLAB / Python) | Translated | Passes (MATLAB / Python) | Checks compared | Numeric equivalence | Max divergence (worst check) |
|---|---|---|---|---|---|---|
| interfaces/ | test_c2spinach.m / test_c2spinach.py | ✅ | ✅ / ✅ | 8 | 🟢 IDENTICAL | 0.000e+00 (glued record value) |
| interfaces/ | test_hfc_isotopes.m / test_hfc_isotopes.py | ✅ | ✅ / ✅ | 59 | 🟢 IDENTICAL | 0.000e+00 (same isotope) |
| interfaces/ | test_jcamp_export.m / test_jcamp_export.py | ✅ | ✅ / ✅ | 54 | ⚪ NO_NUMERIC | — |
| interfaces/ | test_jcamp_spinach.m / test_jcamp_spinach.py | ✅ | ✅ / ✅ | 24 | ⚪ NO_NUMERIC | — |
| interfaces/ | test_orca_parser.m / test_orca_parser.py | ✅ | ✅ / ✅ | 5 | 🟢 IDENTICAL | 0.000e+00 (methyl radical g-tensor) |
| interfaces/ | test_protein_csa.m / test_protein_csa.py | ✅ | ✅ / ✅ | 38 | 🟢 IDENTICAL | 0.000e+00 (BMRB and missing shifts) |
| **Total** | **6 tests** | **6 / 6** | **6 / 6** | **188** | **agree 6 · disagree 0** | **worst 0.000e+00** |

## kernel

| Path | File (MATLAB / Python) | Translated | Passes (MATLAB / Python) | Checks compared | Numeric equivalence | Max divergence (worst check) |
|---|---|---|---|---|---|---|
| kernel/ | test_apodisation_exp_window.m / test_apodisation_exp_window.py | ✅ | ✅ / ✅ | 1 | 🟢 IDENTICAL | 0.000e+00 (exp window and first-point half) |
| kernel/ | test_cache_temp_scratch.m / test_cache_temp_scratch.py | ✅ | ✅ / ✅ | 12 | ⚪ NO_NUMERIC | — |
| kernel/ | test_chemical_exchange_conservation.m / test_chemical_exchange_conservation.py | ✅ | ✅ / ✅ | 1 | 🟢 IDENTICAL | 0.000e+00 (zero column sums) |
| kernel/ | test_commutator_utility.m / test_commutator_utility.py | ✅ | ✅ / ✅ | 2 | 🟢 IDENTICAL | 0.000e+00 (non-commuting pair) |
| kernel/ | test_coop_gradient.m / test_coop_gradient.py | ✅ | ✅ / ✅ | 247 | 🟡 LOOSE | 6.963e-02 (fixture 3 zeeman-liouv square h=6.1e-06) |
| kernel/ | test_ctx_doublerot_acquire.m / test_ctx_doublerot_acquire.py | ✅ | ✅ / ✅ | 16 | 🟢 TIGHT | 3.464e-07 (zeeman-liouv/single_crystal/-800) |
| kernel/ | test_ctx_floquet_acquire.m / test_ctx_floquet_acquire.py | ✅ | ✅ / ✅ | 3 | 🟢 TIGHT | 2.194e-08 (floquet zero-time signal) |
| kernel/ | test_ctx_gridfree_acquire.m / test_ctx_gridfree_acquire.py | ✅ | ✅ / ✅ | 3 | 🟢 IDENTICAL | 0.000e+00 (gridfree FID length) |
| kernel/ | test_ctx_liquid_acquire.m / test_ctx_liquid_acquire.py | ✅ | ✅ / ✅ | 1 | 🟢 IDENTICAL | 0.000e+00 (liquid context FID) |
| kernel/ | test_ctx_powder_average.m / test_ctx_powder_average.py | ✅ | ✅ / ✅ | 1 | 🟢 IDENTICAL | 0.000e+00 (weighted powder sum) |
| kernel/ | test_ctx_powder_crystal.m / test_ctx_powder_crystal.py | ✅ | ✅ / ✅ | 1 | 🟢 IDENTICAL | 0.000e+00 (single orientation powder) |
| kernel/ | test_ctx_singlerot_acquire.m / test_ctx_singlerot_acquire.py | ✅ | ✅ / ✅ | 3 | 🟢 IDENTICAL | 0.000e+00 (singlerot FID length) |
| kernel/ | test_diagonal_guard.m / test_diagonal_guard.py | ✅ | ✅ / ✅ | 20 | 🟢 CLOSE | 5.553e-05 (coherent trace) |
| kernel/ | test_dnp_fft.m / test_dnp_fft.py | ✅ | ✅ / ✅ | 19 | 🟡 LOOSE | 1.046e-03 (larger carrier frequency) |
| kernel/ | test_dynamic_chem_geometry_suite.m / test_dynamic_chem_geometry_suite.py | ✅ | ✅ / ✅ | 16 | 🟢 CLOSE | 4.261e-06 (chemshifts ppm) |
| kernel/ | test_dynamic_cubic_mex_suite.m / test_dynamic_cubic_mex_suite.py | ✅ | ✅ / ✅ | 10 | 🟢 CLOSE | 5.241e-05 (cubic_roots three endpoint roots) |
| kernel/ | test_dynamic_equilibrium_frontends.m / test_dynamic_equilibrium_frontends.py | ✅ | ✅ / ✅ | 8 | 🟢 TIGHT | 4.084e-08 (steady squaring solver) |
| kernel/ | test_dynamic_examples_smoke.m / test_dynamic_examples_smoke.py | ✅ | ✅ / ✅ | 12 | 🟢 CLOSE | 4.019e-06 (CT-COSY FID norm) |
| kernel/ | test_dynamic_filter_frontends.m / test_dynamic_filter_frontends.py | ✅ | ✅ / ✅ | 10 | 🟢 CLOSE | 7.744e-04 (spinlock Y projection) |
| kernel/ | test_dynamic_fp_contexts.m / test_dynamic_fp_contexts.py | ✅ | ✅ / ✅ | 29 | 🟢 TIGHT | 7.978e-11 (imaging flow conservation) |
| kernel/ | test_dynamic_frame_frontends.m / test_dynamic_frame_frontends.py | ✅ | ✅ / ✅ | 15 | 🟢 TIGHT | 1.183e-08 (rotframe zeroth-order perturbation) |
| kernel/ | test_dynamic_grid_plot.m / test_dynamic_grid_plot.py | ✅ | ✅ / ✅ | 6 | 🟢 IDENTICAL | 0.000e+00 (grid_plot supplied patch count) |
| kernel/ | test_dynamic_integrity_includes_mex_suite.m / test_dynamic_integrity_includes_mex_suite.py | ✅ | ✅ / ✅ | 37 | 🟢 IDENTICAL | 0.000e+00 (serial Redfield include integral) |
| kernel/ | test_dynamic_iserstep_highorder.m / test_dynamic_iserstep_highorder.py | ✅ | ✅ / ✅ | 28 | 🟡 LOOSE | 9.160e-02 (LG4A nonlinear reference refinement) |
| kernel/ | test_dynamic_metadata_partition_suite.m / test_dynamic_metadata_partition_suite.py | ✅ | ✅ / ✅ | 12 | 🟡 LOOSE | 2.280e-03 (transfermat exact recovery) |
| kernel/ | test_dynamic_optimcon_remaining.m / test_dynamic_optimcon_remaining.py | ✅ | ✅ / ✅ | 63 | 🟡 LOOSE | 1.201e-02 (amp_root waveform) |
| kernel/ | test_dynamic_overload_cell_struct_suite.m / test_dynamic_overload_cell_struct_suite.py | ✅ | ✅ / ✅ | 28 | 🟢 IDENTICAL | 0.000e+00 (cell plus first element) |
| kernel/ | test_dynamic_overload_sparse_polyadic_suite.m / test_dynamic_overload_sparse_polyadic_suite.py | ✅ | ✅ / ✅ | 58 | 🟢 IDENTICAL | 0.000e+00 (rcv sparse conversion) |
| kernel/ | test_dynamic_overload_ttclass_suite.m / test_dynamic_overload_ttclass_suite.py | ✅ | ✅ / ✅ | 56 | 🟢 CLOSE | 1.016e-04 (ttclass tensor mtimes) |
| kernel/ | test_dynamic_parse_text_reporting_suite.m / test_dynamic_parse_text_reporting_suite.py | ✅ | ✅ / ✅ | 11 | 🟢 IDENTICAL | 0.000e+00 (human2opspec Lx coefficients) |
| kernel/ | test_dynamic_physics_formulae_suite.m / test_dynamic_physics_formulae_suite.py | ✅ | ✅ / ✅ | 15 | 🟢 CLOSE | 2.230e-05 (oscillator hermiticity) |
| kernel/ | test_dynamic_propagation_frontends.m / test_dynamic_propagation_frontends.py | ✅ | ✅ / ✅ | 21 | 🟢 CLOSE | 1.877e-05 (step Hilbert commutator branch) |
| kernel/ | test_dynamic_pulse_utilities_deep.m / test_dynamic_pulse_utilities_deep.py | ✅ | ✅ / ✅ | 31 | 🟡 LOOSE | 1.044e-03 (rseq_compiler composite y pulse) |
| kernel/ | test_dynamic_relaxation_models_suite.m / test_dynamic_relaxation_models_suite.py | ✅ | ✅ / ✅ | 18 | 🟢 CLOSE | 2.148e-06 (scalar Redfield zero-H0 integral) |
| kernel/ | test_dynamic_remaining_core_suite.m / test_dynamic_remaining_core_suite.py | ✅ | ✅ / ✅ | 33 | 🟡 LOOSE | 1.221e-02 (adelim induced relaxation) |
| kernel/ | test_dynamic_remaining_parallel_suite.m / test_dynamic_remaining_parallel_suite.py | ✅ | ✅ / ✅ | 3 | 🟢 IDENTICAL | 0.000e+00 (ngce zero stochastic Hamiltonian) |
| kernel/ | test_dynamic_remaining_regularisation_suite.m / test_dynamic_remaining_regularisation_suite.py | ✅ | ✅ / ✅ | 6 | 🟢 IDENTICAL | 0.000e+00 (tikhonov scalar solution) |
| kernel/ | test_dynamic_remaining_spectral_suite.m / test_dynamic_remaining_spectral_suite.py | ✅ | ✅ / ✅ | 20 | 🟢 CLOSE | 6.234e-06 (eigenfields two-root Jacobians) |
| kernel/ | test_dynamic_rlx_split_suite.m / test_dynamic_rlx_split_suite.py | ✅ | ✅ / ✅ | 4 | 🟢 IDENTICAL | 0.000e+00 (longitudinal block) |
| kernel/ | test_dynamic_shaped_pulses_deep.m / test_dynamic_shaped_pulses_deep.py | ✅ | ✅ / ✅ | 24 | 🟢 CLOSE | 1.663e-04 (shaped_pulse_af expm propagator) |
| kernel/ | test_dynamic_spin_edit_suite.m / test_dynamic_spin_edit_suite.py | ✅ | ✅ / ✅ | 26 | ⚪ NO_NUMERIC | — |
| kernel/ | test_dynamic_state_equilibrium_suite.m / test_dynamic_state_equilibrium_suite.py | ✅ | ✅ / ✅ | 5 | 🟢 TIGHT | 1.335e-07 (Zeeman-Liouville Boltzmann state) |
| kernel/ | test_dynamic_state_projection_suite.m / test_dynamic_state_projection_suite.py | ✅ | ✅ / ✅ | 19 | 🟢 CLOSE | 8.837e-05 (isotropic zftrip projection) |
| kernel/ | test_dynamic_superop.m / test_dynamic_superop.py | ✅ | ✅ / ✅ | 6 | 🟢 IDENTICAL | 0.000e+00 (superop unit shortcut) |
| kernel/ | test_dynamic_trajectory_frontends.m / test_dynamic_trajectory_frontends.py | ✅ | ✅ / ✅ | 10 | 🟢 IDENTICAL | 0.000e+00 (trajan explicit time axis) |
| kernel/ | test_dynamic_voitlander.m / test_dynamic_voitlander.py | ✅ | ✅ / ✅ | 10 | 🟢 CLOSE | 2.409e-04 (voitlander missing vertex conservation) |
| kernel/ | test_echo_sweep_liouv.m / test_echo_sweep_liouv.py | ✅ | ✅ / ✅ | 4 | 🟢 TIGHT | 3.757e-07 (static Hilbert/Liouville agreement) |
| kernel/ | test_euler_rotation_matrix.m / test_euler_rotation_matrix.py | ✅ | ✅ / ✅ | 4 | 🟢 CLOSE | 1.608e-06 (active Z rotation) |
| kernel/ | test_exponential_krylov_suite.m / test_exponential_krylov_suite.py | ✅ | ✅ / ✅ | 10 | 🟡 LOOSE | 1.851e-02 (arnoldi orthonormal basis) |
| kernel/ | test_fft_echo.m / test_fft_echo.py | ✅ | ✅ / ✅ | 8 | 🟢 CLOSE | 2.193e-05 (P1 ESR echo) |
| kernel/ | test_fft_polyadic.m / test_fft_polyadic.py | ✅ | ✅ / ✅ | 68 | 🟢 CLOSE | 1.042e-04 (cleanup preserves action) |
| kernel/ | test_finite_difference_suite.m / test_finite_difference_suite.py | ✅ | ✅ / ✅ | 24 | 🟡 LOOSE | 1.264e-03 (fourdif second derivative) |
| kernel/ | test_fourier_poly.m / test_fourier_poly.py | ✅ | ✅ / ✅ | 86 | 🟢 CLOSE | 9.415e-05 (transpose 32/3) |
| kernel/ | test_fourlap_poly.m / test_fourlap_poly.py | ✅ | ✅ / ✅ | 6 | 🟢 CLOSE | 1.237e-05 (diffusion propagation) |
| kernel/ | test_freeze_map.m / test_freeze_map.py | ✅ | ✅ / ✅ | 297 | 🟡 LOOSE | 1.464e-03 (curv f2 r2 v2 gradient) |
| kernel/ | test_giant_cache.m / test_giant_cache.py | ✅ | ✅ / ✅ | 9 | 🟢 IDENTICAL | 0.000e+00 (order 1 retention 1) |
| kernel/ | test_giant_ham_descr.m / test_giant_ham_descr.py | ✅ | ✅ / ✅ | 4 | 🟢 CLOSE | 3.690e-05 (giant spin Hamiltonian strong) |
| kernel/ | test_graph_geometry_suite.m / test_graph_geometry_suite.py | ✅ | ✅ / ✅ | 16 | 🟢 IDENTICAL | 0.000e+00 (cubic_lattice coordinates) |
| kernel/ | test_grid_geometry_suite.m / test_grid_geometry_suite.py | ✅ | ✅ / ✅ | 42 | 🟡 LOOSE | 7.039e-02 (sphtrsubd unit norms) |
| kernel/ | test_hilb_pulse_prop.m / test_hilb_pulse_prop.py | ✅ | ✅ / ✅ | 696 | 🟢 CLOSE | 2.462e-05 (expm-pwl cutoff=0 fixture=1 state) |
| kernel/ | test_hilbert_operator.m / test_hilbert_operator.py | ✅ | ✅ / ✅ | 5 | 🟢 CLOSE | 2.230e-05 (L- operator) |
| kernel/ | test_hilbert_state.m / test_hilbert_state.py | ✅ | ✅ / ✅ | 3 | 🟢 CLOSE | 1.115e-05 (Lx state) |
| kernel/ | test_homodec_adapt.m / test_homodec_adapt.py | ✅ | ✅ / ✅ | 8 | 🟢 TIGHT | 2.053e-10 (Hilbert/native FID) |
| kernel/ | test_hydro_fft.m / test_hydro_fft.py | ✅ | ✅ / ✅ | 23 | 🟢 CLOSE | 5.273e-05 (constant 2/2) |
| kernel/ | test_indexing_inverse_suite.m / test_indexing_inverse_suite.py | ✅ | ✅ / ✅ | 15 | 🟢 IDENTICAL | 0.000e+00 (serpentine base one) |
| kernel/ | test_indexing_roundtrip_suite.m / test_indexing_roundtrip_suite.py | ✅ | ✅ / ✅ | 9 | 🟢 IDENTICAL | 0.000e+00 (lin2lm/lm2lin inverse) |
| kernel/ | test_keyhole_guard.m / test_keyhole_guard.py | ✅ | ✅ / ✅ | 66 | 🟡 LOOSE | 1.246e-02 (zeeman-wavef lbfgs gradient) |
| kernel/ | test_kinetics_generator_suite.m / test_kinetics_generator_suite.py | ✅ | ✅ / ✅ | 7 | 🟡 LOOSE | 6.592e-03 (equilibrate two-state detailed balance) |
| kernel/ | test_kinetics_invariants_suite.m / test_kinetics_invariants_suite.py | ✅ | ✅ / ✅ | 6 | 🟡 LOOSE | 1.322e-03 (equilibrate two-site detailed balance) |
| kernel/ | test_linear_perturbation_suite.m / test_linear_perturbation_suite.py | ✅ | ✅ / ✅ | 16 | 🟢 CLOSE | 7.773e-04 (transfermat exact recovery) |
| kernel/ | test_liouville_commutator.m / test_liouville_commutator.py | ✅ | ✅ / ✅ | 1 | 🟢 IDENTICAL | 0.000e+00 (comm=left-right) |
| kernel/ | test_liquid_single_spin_fid.m / test_liquid_single_spin_fid.py | ✅ | ✅ / ✅ | 1 | 🟢 IDENTICAL | 0.000e+00 (constant zero-offset FID) |
| kernel/ | test_lowlevel_utilities_suite.m / test_lowlevel_utilities_suite.py | ✅ | ✅ / ✅ | 23 | 🟢 TIGHT | 2.022e-08 (spden unit scaled frequency) |
| kernel/ | test_matrix_utility_suite.m / test_matrix_utility_suite.py | ✅ | ✅ / ✅ | 21 | 🟢 IDENTICAL | 0.000e+00 (acomm) |
| kernel/ | test_mode_removal.m / test_mode_removal.py | ✅ | ✅ / ✅ | 235 | 🟢 TIGHT | 8.216e-07 (Hermitian Hamiltonian) |
| kernel/ | test_multiprop_adaptive.m / test_multiprop_adaptive.py | ✅ | ✅ / ✅ | 10 | 🟡 LOOSE | 1.128e-02 (sparse diagonal vector propagation) |
| kernel/ | test_nmr_liquids_alignment_suite.m / test_nmr_liquids_alignment_suite.py | ✅ | ✅ / ✅ | 15 | 🟢 IDENTICAL | 0.000e+00 (gCOSY P finite) |
| kernel/ | test_oia_pulse.m / test_oia_pulse.py | ✅ | ✅ / ✅ | 19 | 🟢 CLOSE | 1.268e-05 (square chirp coincidence) |
| kernel/ | test_operator_basis_suite.m / test_operator_basis_suite.py | ✅ | ✅ / ✅ | 33 | 🟡 LOOSE | 2.220e-03 (oper2bm reconstruction) |
| kernel/ | test_operator_conversion_suite.m / test_operator_conversion_suite.py | ✅ | ✅ / ✅ | 8 | 🟢 TIGHT | 4.796e-09 (lindbladian rate calibration) |
| kernel/ | test_operator_elementary_suite.m / test_operator_elementary_suite.py | ✅ | ✅ / ✅ | 23 | 🟢 CLOSE | 2.699e-04 (boson_ortho off-diagonal Gram) |
| kernel/ | test_operator_expansion_suite.m / test_operator_expansion_suite.py | ✅ | ✅ / ✅ | 18 | 🟢 CLOSE | 7.179e-05 (oper2ist reconstruction) |
| kernel/ | test_optimcon_grape_one_spin.m / test_optimcon_grape_one_spin.py | ✅ | ✅ / ✅ | 9 | 🟢 CLOSE | 1.134e-04 (grape_hilb gradient) |
| kernel/ | test_optimcon_support_paths.m / test_optimcon_support_paths.py | ✅ | ✅ / ✅ | 40 | 🟢 CLOSE | 9.376e-04 (penalty SNSA gradient) |
| kernel/ | test_orientation_average_suite.m / test_orientation_average_suite.py | ✅ | ✅ / ✅ | 2 | 🟢 IDENTICAL | 0.000e+00 (zero Euler orientation) |
| kernel/ | test_overload_arithmetic_suite.m / test_overload_arithmetic_suite.py | ✅ | ✅ / ✅ | 40 | 🟢 IDENTICAL | 0.000e+00 (cell plus first element) |
| kernel/ | test_pauli_spin_half_algebra.m / test_pauli_spin_half_algebra.py | ✅ | ✅ / ✅ | 9 | 🟢 IDENTICAL | 0.000e+00 (Sx textbook matrix) |
| kernel/ | test_pauli_spin_one_algebra.m / test_pauli_spin_one_algebra.py | ✅ | ✅ / ✅ | 6 | 🟢 CLOSE | 7.660e-06 ([Sx,Sy]=iSz) |
| kernel/ | test_perm_group_suite.m / test_perm_group_suite.py | ✅ | ✅ / ✅ | 37 | 🟢 IDENTICAL | 0.000e+00 (perm_group S6A elements) |
| kernel/ | test_pi_pulse_rotation.m / test_pi_pulse_rotation.py | ✅ | ✅ / ✅ | 1 | 🟡 LOOSE | 1.178e-02 (Lz inverted by X pi pulse) |
| kernel/ | test_plotting_helpers_offscreen.m / test_plotting_helpers_offscreen.py | ✅ | ✅ / ✅ | 36 | 🟢 IDENTICAL | 0.000e+00 (scale_figure width) |
| kernel/ | test_plotting_remaining_suite.m / test_plotting_remaining_suite.py | ✅ | ✅ / ✅ | 51 | 🟡 LOOSE | 1.231e-02 (slice_2d F1) |
| kernel/ | test_polyadic_kron.m / test_polyadic_kron.py | ✅ | ✅ / ✅ | 83 | 🟢 CLOSE | 4.270e-04 (trial 3 shape 3 order 2 action) |
| kernel/ | test_ppm_hz_roundtrip.m / test_ppm_hz_roundtrip.py | ✅ | ✅ / ✅ | 4 | 🟢 TIGHT | 8.146e-09 (1H inverse conversion) |
| kernel/ | test_prop_cache.m / test_prop_cache.py | ✅ | ✅ / ✅ | 9 | 🟢 IDENTICAL | 0.000e+00 (cleanup policy hit) |
| kernel/ | test_prop_unrounded.m / test_prop_unrounded.py | ✅ | ✅ / ✅ | 6 | 🟢 CLOSE | 5.524e-05 (complex or signed timestep) |
| kernel/ | test_pulses_propagation_suite.m / test_pulses_propagation_suite.py | ✅ | ✅ / ✅ | 27 | 🟢 CLOSE | 2.499e-04 (polar-cartesian phase Hessian round-trip) |
| kernel/ | test_pulses_waveform_suite.m / test_pulses_waveform_suite.py | ✅ | ✅ / ✅ | 27 | 🟢 CLOSE | 2.122e-06 (pulse_shape sinc3 nodes) |
| kernel/ | test_relaxation_t2_rate.m / test_relaxation_t2_rate.py | ✅ | ✅ / ✅ | 1 | 🟢 IDENTICAL | 0.000e+00 (R2 eigenvalue on L+) |
| kernel/ | test_remtrace_tensor.m / test_remtrace_tensor.py | ✅ | ✅ / ✅ | 3 | 🟢 IDENTICAL | 0.000e+00 (explicit isotropic subtraction) |
| kernel/ | test_rf_cartesian_polar.m / test_rf_cartesian_polar.py | ✅ | ✅ / ✅ | 6 | 🟡 LOOSE | 1.839e-01 (RF x coordinate) |
| kernel/ | test_rotor_assume.m / test_rotor_assume.py | ✅ | ✅ / ✅ | 59 | 🟡 LOOSE | 8.598e-03 (fresh numerical frames) |
| kernel/ | test_scalar_coupling_hamiltonian.m / test_scalar_coupling_hamiltonian.py | ✅ | ✅ / ✅ | 1 | 🟢 TIGHT | 4.228e-07 (isotropic J Hamiltonian) |
| kernel/ | test_shaped_pulse_rotation.m / test_shaped_pulse_rotation.py | ✅ | ✅ / ✅ | 1 | 🟡 LOOSE | 1.178e-02 (rectangular X pi pulse) |
| kernel/ | test_sim2liouv_cache.m / test_sim2liouv_cache.py | ✅ | ✅ / ✅ | 8 | 🟢 IDENTICAL | 0.000e+00 (canonical converted hash) |
| kernel/ | test_slowpass_fft_parity.m / test_slowpass_fft_parity.py | ✅ | ❌ / ❌ xfail | 0 | 🔴 BOTH_FAIL | — |
| kernel/ | test_slr_pulse.m / test_slr_pulse.py | ✅ | ✅ / ✅ | 19 | 🟢 CLOSE | 1.577e-04 (SLR duration sum) |
| kernel/ | test_sparse_tensor_graph_suite.m / test_sparse_tensor_graph_suite.py | ✅ | ✅ / ✅ | 11 | 🟢 IDENTICAL | 0.000e+00 (sparse2csr row pointer) |
| kernel/ | test_sparse_tensor_utility_suite.m / test_sparse_tensor_utility_suite.py | ✅ | ✅ / ✅ | 9 | 🟢 IDENTICAL | 0.000e+00 (kronm vector product) |
| kernel/ | test_spin_table.m / test_spin_table.py | ✅ | ✅ / ✅ | 28 | 🟢 IDENTICAL | 0.000e+00 (free muon half-life) |
| kernel/ | test_spsortrows_mex_suite.m / test_spsortrows_mex_suite.py | ✅ | ✅ / ✅ | 6 | ⚪ NO_NUMERIC | — |
| kernel/ | test_spunicols_mex_suite.m / test_spunicols_mex_suite.py | ✅ | ✅ / ✅ | 8 | ⚪ NO_NUMERIC | — |
| kernel/ | test_srsk_form.m / test_srsk_form.py | ✅ | ✅ / ✅ | 13 | 🟢 CLOSE | 5.608e-05 (Zeeman transverse decay) |
| kernel/ | test_srsk_thermal.m / test_srsk_thermal.py | ✅ | ✅ / ✅ | 166 | 🟡 LOOSE | 4.643e-03 (equilibrium labframe, J=0) |
| kernel/ | test_state_constructor_suite.m / test_state_constructor_suite.py | ✅ | ✅ / ✅ | 20 | 🟢 CLOSE | 2.775e-04 (zftrip trace) |
| kernel/ | test_states_composite_suite.m / test_states_composite_suite.py | ✅ | ✅ / ✅ | 12 | 🟢 CLOSE | 2.400e-06 (triplet-up projector) |
| kernel/ | test_step_matches_expm.m / test_step_matches_expm.py | ✅ | ✅ / ✅ | 1 | 🟢 IDENTICAL | 0.000e+00 (step versus expm) |
| kernel/ | test_step_sparse_gpu.m / test_step_sparse_gpu.py | ✅ | ✅ / ✅ | 18 | 🟢 CLOSE | 1.095e-05 (fixture=2 route=1 cell=1 state 2) |
| kernel/ | test_step_zero_time.m / test_step_zero_time.py | ✅ | ✅ / ✅ | 1 | 🟢 IDENTICAL | 0.000e+00 (rho(t=0)=rho(0)) |
| kernel/ | test_tensor_vector_suite.m / test_tensor_vector_suite.py | ✅ | ✅ / ✅ | 13 | 🟢 TIGHT | 3.597e-07 (offsetof isotropic shift) |
| kernel/ | test_transform_rotation_suite.m / test_transform_rotation_suite.py | ✅ | ✅ / ✅ | 30 | 🟡 LOOSE | 5.769e-02 (anax2dcm axis normalisation) |
| kernel/ | test_transform_roundtrip_suite.m / test_transform_roundtrip_suite.py | ✅ | ✅ / ✅ | 14 | 🟡 LOOSE | 1.497e-02 (anax2qter/qter2anax rotation) |
| kernel/ | test_transform_tensor_suite.m / test_transform_tensor_suite.py | ✅ | ✅ / ✅ | 28 | 🟢 CLOSE | 6.218e-05 (axis_tsymm z-axis average) |
| kernel/ | test_transform_units_coordinates_suite.m / test_transform_units_coordinates_suite.py | ✅ | ✅ / ✅ | 18 | 🟢 TIGHT | 2.145e-07 (cgsppm2ang inverse) |
| kernel/ | test_tt_phase.m / test_tt_phase.py | ✅ | ✅ / ✅ | 147 | 🟡 LOOSE | 2.801e-03 (2 cores, rank 3, scale 0.2, phase 2.00+3.00i) |
| kernel/ | test_unit_conversion_suite.m / test_unit_conversion_suite.py | ✅ | ✅ / ✅ | 7 | 🟢 IDENTICAL | 0.000e+00 (hartree2joule) |
| kernel/ | test_wave_basis_orthonormality.m / test_wave_basis_orthonormality.py | ✅ | ✅ / ✅ | 3 | 🟢 CLOSE | 1.860e-04 (legendre Gram matrix) |
| kernel/ | test_wigner_angular_suite.m / test_wigner_angular_suite.py | ✅ | ✅ / ✅ | 11 | 🟡 LOOSE | 1.496e-03 (spher_harmon Y10) |
| kernel/ | test_zeeman_hamiltonian.m / test_zeeman_hamiltonian.py | ✅ | ✅ / ✅ | 1 | 🟢 CLOSE | 4.378e-05 (one-spin Zeeman Hamiltonian) |
| **Total** | **129 tests** | **129 / 129** | **128 / 128** | **3869** | **agree 128 · disagree 0** | **worst 1.839e-01** |
