<!-- GENERATED from the validation tables of the development repository -- do not edit by hand. -->

# Example parity: Spintropy against MATLAB Spinach

See also: [PHYSICS_PARITY.md](PHYSICS_PARITY.md) · [TEST_SUITE.md](TEST_SUITE.md)

MATLAB Spinach ships a corpus of example simulations. This page reports, example by example, how far their translation has been validated: whether the Python and the MATLAB versions have each run to completion, whether both have recorded their outputs, and how closely those outputs agree.

**772 examples** · 771 translated · 1 whose MATLAB file upstream has since withdrawn · 661 compared on both sides: 626 agree to ≤ 1e-6, 19 loose (≤ 1e-3) and 16 differ. 27 of the 661 verdicts carry a [note](#notes-on-individual-verdicts).

Run statuses are the latest results merged into the runtime tables, between 2026-10-18 and 2026-11-23 for Python and between 2026-10-18 and 2026-11-19 for MATLAB. Numeric verdicts come from the recorded outputs the comparison table was built from.

## At a glance

| Run outcome | MATLAB | Python |
|---|---|---|
| ✅ runs to completion | 745 (96.5%) | 742 (96.1%) |
| ❌ raises an error | 2 (0.3%) | 5 (0.6%) |
| ⏱️ exceeds its time cap | 14 (1.8%) | 15 (1.9%) |
| 💾 killed at its memory ceiling | 2 (0.3%) | 2 (0.3%) |
| no .m (no MATLAB file to run) | 1 (0.1%) | 0 (0.0%) |
| — not yet run | 8 (1.0%) | 8 (1.0%) |

| Numeric equivalence | Examples |
|---|---|
| 🟢 IDENTICAL | 38 |
| 🟢 TIGHT | 383 |
| 🟢 CLOSE | 205 |
| 🟡 LOOSE | 19 |
| 🔴 DIFFER | 16 |
| n/a · flagged random | 82 |
| n/a · no .m | 1 |
| not instrumented | 3 |
| blocked · a run did not finish | 19 |
| pending | 6 |
| **Total** | **772** |

## By directory

| Directory | Examples | Translated | Runs: MATLAB | Runs: Python | Captured | 🟢 Agree | 🟡 Loose | 🔴 Differ | n/a |
|---|---|---|---|---|---|---|---|---|---|
| [benchmarks](#benchmarks) | 6 | 6 | 6 | 3 | 0 | 0 | 0 | 0 | 6 |
| [dnp_liq](#dnp_liq) | 25 | 25 | 25 | 25 | 24 | 22 | 2 | 0 | 0 |
| [dnp_mas](#dnp_mas) | 8 | 8 | 8 | 8 | 8 | 8 | 0 | 0 | 0 |
| [dnp_sol](#dnp_sol) | 79 | 79 | 79 | 79 | 79 | 79 | 0 | 0 | 0 |
| [esr_liq_pulsed](#esr_liq_pulsed) | 17 | 17 | 16 | 16 | 16 | 16 | 0 | 0 | 0 |
| [esr_sol_pulsed](#esr_sol_pulsed) | 33 | 33 | 32 | 32 | 32 | 31 | 1 | 0 | 0 |
| [esr_sol_swept](#esr_sol_swept) | 5 | 5 | 5 | 5 | 5 | 4 | 0 | 1 | 0 |
| [extremes](#extremes) | 7 | 7 | 5 | 5 | 5 | 5 | 0 | 0 | 0 |
| [fitting](#fitting) | 13 | 13 | 12 | 13 | 12 | 6 | 6 | 0 | 0 |
| [fundamentals](#fundamentals) | 83 | 83 | 81 | 81 | 41 | 41 | 0 | 0 | 40 |
| [giant_spin](#giant_spin) | 18 | 18 | 18 | 18 | 18 | 16 | 1 | 1 | 0 |
| [imaging](#imaging) | 21 | 21 | 21 | 21 | 21 | 20 | 0 | 1 | 0 |
| [karplus_curves](#karplus_curves) | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 0 | 0 |
| [kinetics](#kinetics) | 15 | 15 | 13 | 14 | 13 | 13 | 0 | 0 | 0 |
| [liquid_crystals](#liquid_crystals) | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 0 | 0 |
| [microfluidics](#microfluidics) | 8 | 8 | 7 | 7 | 7 | 7 | 0 | 0 | 0 |
| [nmr_diffusion](#nmr_diffusion) | 10 | 10 | 10 | 10 | 10 | 10 | 0 | 0 | 0 |
| [nmr_liquids](#nmr_liquids) | 66 | 66 | 66 | 66 | 66 | 66 | 0 | 0 | 0 |
| [nmr_metabol](#nmr_metabol) | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 0 |
| [nmr_nucleic](#nmr_nucleic) | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 0 |
| [nmr_overtone](#nmr_overtone) | 18 | 18 | 18 | 18 | 18 | 18 | 0 | 0 | 0 |
| [nmr_paramag](#nmr_paramag) | 29 | 29 | 26 | 24 | 21 | 14 | 4 | 3 | 1 |
| [nmr_proteins](#nmr_proteins) | 23 | 23 | 22 | 21 | 21 | 21 | 0 | 0 | 0 |
| [nmr_solids](#nmr_solids) | 68 | 68 | 66 | 66 | 66 | 65 | 0 | 1 | 0 |
| [nmr_spen](#nmr_spen) | 16 | 16 | 15 | 14 | 14 | 14 | 0 | 0 | 0 |
| [nmr_stochastic](#nmr_stochastic) | 2 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 2 |
| [nmr_zerofield](#nmr_zerofield) | 7 | 7 | 7 | 7 | 7 | 7 | 0 | 0 | 0 |
| [nqr](#nqr) | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 0 |
| [optimal_control](#optimal_control) | 52 | 52 | 46 | 46 | 20 | 12 | 3 | 5 | 30 |
| [parahydrogen](#parahydrogen) | 9 | 9 | 9 | 9 | 9 | 9 | 0 | 0 | 0 |
| [quantum_tech](#quantum_tech) | 41 | 40 | 40 | 41 | 38 | 35 | 0 | 3 | 3 |
| [relaxation_theory](#relaxation_theory) | 40 | 40 | 40 | 40 | 39 | 38 | 0 | 1 | 1 |
| [shaped_pulses](#shaped_pulses) | 8 | 8 | 7 | 7 | 7 | 7 | 0 | 0 | 0 |
| [singlet_states](#singlet_states) | 12 | 12 | 12 | 12 | 11 | 10 | 1 | 0 | 0 |
| [spin_chemistry](#spin_chemistry) | 15 | 15 | 15 | 15 | 15 | 14 | 1 | 0 | 0 |
| [visualisation](#visualisation) | 5 | 5 | 5 | 5 | 5 | 5 | 0 | 0 | 0 |
| **Total** | **772** | **771** | **745** | **742** | **661** | **626** | **19** | **16** | **83** |

## How to read the tables

- **Translated** — ✅ the example has a Python translation of its MATLAB file · ⚠️ .m withdrawn upstream: translated, but upstream Spinach has since deleted the MATLAB file, so it can never be compared.
- **Runs (MATLAB / Python)** — ✅ ran to completion · ❌ raised an error · ⏱️ exceeded its time cap · 💾 killed at its memory ceiling · no .m: no MATLAB file to run · — not yet run. A time-out says the run took longer than its cap, not that it hung.
- **Output captured** — ✅ both implementations recorded the outputs the example declares, by name (a spectrum, a trajectory, a set of energies), so they can be compared array by array · MATLAB only / Python only: just one side has · — neither has.
- **Numeric equivalence** — for each declared output, the scale-relative difference `max|python − matlab| / max(max|python|, max|matlab|)`; the worst output decides the band, and is named beside the number. Bit-identical output is not achievable between the two (different BLAS, matrix exponentials and summation order), so agreement is reported in bands:

  | Band | Scale-relative difference |
  |---|---|
  | 🟢 IDENTICAL | exactly 0 |
  | 🟢 TIGHT | > 0 and ≤ 1e-12 |
  | 🟢 CLOSE | > 1e-12 and ≤ 1e-6 |
  | 🟡 LOOSE | > 1e-6 and ≤ 1e-3 |
  | 🔴 DIFFER | > 1e-3 |

- **Why an example has no verdict**, most fundamental reason first:
  - **n/a · flagged random** — a scan of the source found random-number calls, so the two languages are not given the same problem. The scan is textual and also matches words such as "permutation", so it over-reports.
  - **n/a · no .m** — there is no MATLAB file to compare against.
  - **not instrumented** — one side or both does not yet declare outputs to record.
  - **blocked · a run did not finish** — instrumented on both sides, but a run failed, timed out or was killed.
  - **pending** — instrumented on both sides, and no comparison is on record yet.
- **Compute speed-up** — MATLAB time ÷ Python time for the body of the example, so above 1× means Python is faster. It excludes interpreter start-up, which costs MATLAB about 15 s per example, is a single measurement, and is shown only when both sides ran to completion in the same run mode.
- **Least-squares fits** — where an example fits parameters to experimental data, the fitted parameters record where each optimiser stopped, so the comparison uses the root-mean-square residual of each side's prediction against the experiment instead; its output is named `rmsd(...)`.

## Notes on individual verdicts

| Example | Verdict | Note |
|---|---|---|
| benchmarks/comm_gpu.py | n/a · flagged random | A GPU benchmark, and the final capture (2026-11-04 to 2026-11-08) ran on nodes without a GPU and with no CuPy in its Python environment. The translation exits with an error when it cannot use a GPU ('CuPy not installed - cannot run GPU benchmark'), so its side reads as failed. MATLAB's `comm_gpu.m` loops over the available GPUs, here none, and returned having measured nothing, which reads as completed. Its outputs are the machine's transfer and memory bandwidths, so the two languages are never compared numerically, and this capture tested neither side's GPU code. Run on an NVIDIA A100 on 2026-11-09, outside the capture, the translation completed. |
| benchmarks/fft_gpu.py | n/a · flagged random | A GPU benchmark, and the final capture (2026-11-04 to 2026-11-08) ran on nodes without a GPU and with no CuPy in its Python environment. The translation exits with an error when it cannot use a GPU ('CuPy not installed - cannot run GPU benchmark'), so its side reads as failed. MATLAB's `fft_gpu.m` printed 'no CUDA GPUs detected' and returned, which reads as completed. Its outputs are the machine's FFT timings, so the two languages are never compared numerically, and this capture tested neither side's GPU code. Run on an NVIDIA A100 on 2026-11-09, outside the capture, the translation completed. |
| benchmarks/mult_gpu.py | n/a · flagged random | A GPU benchmark, and the final capture (2026-11-04 to 2026-11-08) ran on nodes without a GPU and with no CuPy in its Python environment. The translation timed the CPU half on its 1 CPU, then exited with an error because the GPU half could not run ('CuPy not installed - GPU benchmark will be skipped'), so that a CPU-only run is not recorded as completed. MATLAB's `mult_gpu.m` printed 'no CUDA GPUs detected', timed the CPU half and reported NaN for the GPU, which reads as completed. Its outputs are the machine's matrix-multiplication rates, so the two languages are never compared numerically, and this capture tested neither side's GPU code. Run on an NVIDIA A100 on 2026-11-09, outside the capture, the translation completed both halves. |
| esr_liq_pulsed/relaxation_parafluorotoluene.py | blocked · a run did not finish | Not run in the final capture of 2026-11-04 to 2026-11-08: by a project decision of 2026-10-22 it is held out on both sides, on the measurements below. Since upstream's change of 2026-09-14 it is a full-system, full-basis calculation (a state space of 65,536, the whole space), whose header, upstream's own, says it needs at least 16 GB of RAM per CPU core and takes hours. The statuses shown are from the sweep of 2026-10-15 to 2026-10-19, on the code of that date. MATLAB reached its memory ceiling at 8, 16 and 32 CPUs; at 48, with 47 workers on its parallel Redfield path, two of its processes were killed for want of memory after 356.4 s, at a peak of 244,729.6 MiB. Python reached its memory ceiling at 8, 16 and 32 CPUs, and at 48 ran its full 12 hours with 0.02 of the CPUs busy, its log showing at least the sixth Redfield integral begun: the port always takes the serial path, one integral at a time, which MATLAB takes only inside a worker or when its parallel path is switched off. That is a known gap in the port's parallelism; the serial path itself is a port of MATLAB's own. Neither side has a capture of the current example, so there is no verdict. The smaller calculation it replaced passed on both sides in July 2026 and agreed TIGHT, 6.455e-15; that agreement does not carry over. |
| esr_sol_pulsed/endor_davies_nox_powder.py | 🟢 CLOSE ⚠️ see note | In the final capture (2026-11-04 to 2026-11-08) the MATLAB side was stopped at the 24-hour top time cap on 8 CPUs (6.95 busy), with 11,402 of its 12,800 powder orientations done at 0.132 a second; at that rate it needed about 2.9 hours more, 26.9 hours in all (a linear estimate). The Python side completed in 11.13 hours on the same 8 CPUs (7.94 busy), at 0.32 orientations a second, 2.4 times MATLAB's rate. The comparison is missing because MATLAB's run is longer than the capture's longest cap; a MATLAB run on more CPUs, or with a longer cap, has not been made. |
| esr_sol_pulsed/mas_diamond_p1.py | pending | Not run in either corpus run, the sweep of 2026-10-15 to 2026-10-19 or the final capture of 2026-11-04 to 2026-11-08: by a project decision of 2026-10-12 it is held out on both sides, as out of reach of one 48-CPU node within the 12-hour cap of that time. Upstream rewrote it on 2026-09-21, after Figure 1a of Khamrui et al. (J. Phys. Chem. Lett. 2026), and prices it at hours on a 256-core node; from per-step costs measured at its full rotor rank (2,700) and 100 rotor phases, scaled to its 400 orientations, 601 carrier frequencies and four rates (static, 10, 25 and 37 kHz), Python would need about 770 to 940 CPU-hours, an estimate, which on 48 CPUs scaling ideally is 16 to 20 hours, inside the final capture's 24-hour top cap; MATLAB's side has no estimate beyond upstream's. It is instrumented on both sides, so it reads pending: once both sides finish a run, it can be compared. The rewritten example has been compared only at reduced size, on 2026-09-22 (rotor rank 60, 100 orientations, 21 carrier frequencies, 4 rotor phases), where the two sides' complex spectra agree to 1.2e-7 static, 2.6e-7 at +37 kHz and 4.2e-7 at -25 kHz, CLOSE. Its one recorded defect, the direction of its figure's frequency axis, was cosmetic, moved no number, and was fixed on 2026-11-06. The passes of 2026-09-18 on both sides (MATLAB 224.1 s, Python 44.1 s) were of the example before the rewrite. |
| esr_sol_pulsed/ridme_cu_nitroxide.py | 🟡 LOOSE ⚠️ see note | This verdict is set by `answer_ridme_trace_imag`, the `imag` quadrature component of the RIDME trace, which the example forms by adding that component over the four phase-cycle instances `ridme` returns. Each of the four is about 7.2e-5 in size, and they cancel to a sum of about 1.0e-11, two billionths of the example's largest output. In the final capture, of 2026-11-04, the two languages agree on that sum to 8.3e-17 in absolute terms, closer than on any other output but the time axis; on the sum's own size that is a relative difference of 8.3e-6, the LOOSE of the build of 2026-11-08. Every other output, the four instances included, agrees to 8.1e-12 of its own size or better. In the captures of 2026-10-15 those figures were 1.9e-16, 1.9e-5 and 5e-7; MATLAB's capture has not changed since, and the port's has. The verdict reflects how far the sum cancels, not a disagreement in the translation. |
| esr_sol_swept/fieldsweep_porphyrin.py | 🔴 DIFFER ⚠️ see note | The powder integrator matches each transition across a triangle's three corners by its level-pair label, the numbers of its two levels in the eigenfield solver's energy ordering. The four equivalent 14N nuclei make 89% of the transitions degenerate, and levels that agree to the last digits are ordered by each side's rounding, so MATLAB and the port number some of the same states differently: at 350 of the 375 orientations compared, on 2.5% of the degenerate transitions and none of the others (measured before upstream's #657). Upstream's #657, which both sides carry, keeps a transition that a corner cannot match by quadrature at the vertices rather than dropping it, which, with the port's stable energy sort, narrowed the gap from 2.5e-02 to 7.8e-03 at 4 CPUs a side. The final capture, at 2 CPUs a side, reads DIFFER 7.973e-03 in the build of 2026-11-08: the port's spectrum is the same to the bit at 2 CPUs as at 4, and MATLAB's moved by 2.3e-03 of its peak between them. Before #657, the port's integrator given MATLAB's eigensets reproduced MATLAB's direct integral to 1.1e-11, MATLAB's labels on the port's eigensets brought the port's integral to 0.99948 of MATLAB's, closing 1.38 of the gap's 1.43 percentage points, and the two sides' refinement trees were identical. The residual has not been decomposed again since #657, which changed the mechanism; before it the gap was the numbering of degenerate states, and whether the present verdict still measures only that, and not the translation, is not measured. |
| extremes/ph_enc_3d_highres.py | blocked · a run did not finish | Not run in the final capture of 2026-11-04 to 2026-11-08: by a project decision of 2026-10-22 it is held out on both sides on upstream's own price, a machine with eight H200 GPUs and 4 TB of RAM (its file leaves the GPU switched off, so both sides run on CPUs). The statuses shown are from the sweep of 2026-10-15 to 2026-10-19, on the code of that date. MATLAB reached its memory ceiling at 1, 2 and 4 CPUs, then at 8 ran to the 3-hour cap of an example with no measured tier, 0.41 of the CPUs busy, at step 13 of 50 of a Krylov propagation. Python's ❌ was a defect of the port, fixed on 2026-10-27: the input check of `phase_enc_3d` refused the polyadic operators that `imaging` passes it ('H, R, K, F arguments must be matrices.'), after 73 to 76 s at 1, 2 and 8 CPUs. A re-run on 2026-11-04 at 8 CPUs went past that point and reached `shaped_pulse_af` at a Fokker-Planck problem dimension of 139,968,000 before its 31-minute limit stopped it, so the fixed port has not yet run this example to the end. Neither side has a capture, so there is no verdict. |
| extremes/phosphorus_cluster.py | blocked · a run did not finish | Not run in the final capture of 2026-11-04 to 2026-11-08: by a project decision of 2026-10-22 it is held out on both sides on upstream's own warning that it needs 32 or more CPU cores, 128 GB or more of RAM and a strong FP64-capable GPU, and then hours. The statuses shown are from the sweep of 2026-10-15 to 2026-10-19, on the code of that date, where an example with no measured tier had a 3-hour cap. MATLAB reached its memory ceiling at 1, 2, 4, 8 and 16 CPUs, and at 32 ran to the cap with 0.10 of the CPUs busy, at step 1,680 of the 16,535 of its Krylov propagation. Python reached its memory ceiling at 4 CPUs and ran to the cap at 16 and at 32, with 0.03 of 32 busy; its log ends inside the basis construction, keeping only longitudinal states on spin 31 of 34, which is a lower bound on how far it got, since that sweep did not unbuffer Python's output. Where Python's time went has not been traced. Neither side has a capture, so there is no verdict. |
| giant_spin/case_studies/ho_twelfth_rank/ho_pzdo4_powder.py | 🟢 CLOSE ⚠️ see note | This is the powder average, over 194 orientations, of the field sweep in the first panel of `ho_pzdo4_profiles`. There, the sweep was measured to amplify an input difference in the port's crystal-field operators. Here the averaged magnetisation differs by up to 2.4e-6 of its largest value, first exceeding 1e-6 of it at 2.9 T, with near-equal peaks at 6.1 and 8.3 T, and the equilibrium curve agrees to 1e-10 of its largest value. Porting MATLAB's CODATA 2022 free-electron g-factor on 2026-10-29 moved the largest difference only from 2.39e-6 to 2.35e-6. The same mechanism is expected to set this verdict; it was measured on `ho_pzdo4_profiles`, not on this example. The final build of 2026-11-08 reads the same LOOSE 2.354e-06. |
| giant_spin/case_studies/ho_twelfth_rank/ho_pzdo4_profiles.py | 🟢 CLOSE ⚠️ see note | The field sweeps, of 100,000 steps each, amplify small differences in the Hamiltonian. In the first two swept panels the two languages agree to better than 1e-5 until about 6.1 T, and in the third until about 7.8 T; after that they differ by up to 3.2e-5 of the largest magnetisation. One input difference feeds it: the port's crystal-field operators at ranks 4 to 10 differ from MATLAB's by 1e-12 to 4e-11 relative. A second, the free-electron g-factor, was CODATA 2018 in the port and CODATA 2022 in MATLAB, 8.2e-13 apart relative, until the port took MATLAB's constants on 2026-10-29. That lowered the three swept panels' differences, as the norm of the difference relative to MATLAB's, from 2.2e-5, 1.1e-5 and 8.7e-6 to 1.9e-5, 8.9e-6 and 7.9e-6. With MATLAB's Hamiltonian and Zeeman operator supplied to it, the port's sweep of the first panel agreed with MATLAB R2026a's to 4.8e-9, so the verdict is expected to measure the crystal-field difference, amplified, not the sweep. The final build of 2026-11-08 reads LOOSE 3.215e-05, from captures identical on both sides to the pair those figures were measured on. |
| giant_spin/case_studies/ho_twelfth_rank/mn3_trimer_magn.py | 🟡 LOOSE ⚠️ see note | Upstream builds the spin-phonon coupling `phonon_x` as a fixed 0/1 matrix in the basis of the eigenvectors `eig` returns, while the Hamiltonian and the observable are projected through the same basis. The sign of each eigenvector, and the mixing of an exactly degenerate pair, are the eigensolver's free choice, so the sweeps depend on the LAPACK build: re-running the port under other valid choices moved them by up to 2.7e-5 Bohr magnetons. In the final capture they differ by 1.9e-5 Bohr magnetons at most (LOOSE 3.697e-06 in the build of 2026-11-08), and MATLAB's own sweeps moved by up to 4.4e-6 Bohr magnetons between its captures of 2026-10-15, at 4 CPUs, and 2026-11-05, at 2. Against MATLAB R2026a, supplying MATLAB's eigenvectors to the port removed about three quarters of one sweep's difference and nearly three fifths of the other's, on a measure inferred to be the norm of the difference; the rest has not been traced, and the test was not repeated on this build. The verdict is expected to measure mostly that dependence in the upstream example. |
| giant_spin/triple_dy_magn.py | 🔴 DIFFER ⚠️ see note | The verdict is the largest difference between the two sides' `z_magn`, the magnetisation along the 5,000-point field sweep from 0 to 1 T, relative to the larger of their largest values: DIFFER 3.361e-03 in the final build of 2026-11-08, both sides at 1 CPU. It follows the orthonormality of MATLAB's basis, not the translation. `fieldscan_magn` projects the Hamiltonians, the density matrix and the magnetic moment onto the 64 lowest eigenvectors of the Hamiltonian at the mean field, which MATLAB takes from `eigs(...,'sr')` and the port from SciPy's `eigsh`, and both use them as returned. The projection assumes an orthonormal basis. MATLAB's Hamiltonian is not Hermitian to the last bit, `eigs` returns complex eigenvalues for it, and its vectors for two levels 5.75e6 rad/s apart overlap by 1.0e-08 in one run and 3.3e-08 in another; the port's basis is orthonormal to 9.5e-11, and the two span the same subspace to 2.9e-12 rad. The Hamiltonian is not shifted and its kept levels lie near -1e14 rad/s, so the overlap enters the projected Hamiltonian as a spurious coupling between those two levels. Measured on 2026-11-12: with MATLAB's own basis, the port's matrices and loop reproduce MATLAB's sweep to 8.2e-09; in MATLAB itself, orthonormalising the basis with `qr` before the projection moves its sweep by 3.3e-02 in that run, and `eigs` of the Hermitian part of the same matrix gives the orthonormalised sweep to 6.1e-09; MATLAB's orthonormalised sweep lies 1.5e-06 from the port's capture of 2026-11-06 and 6.5e-09 from the sweep on the 64 lowest eigenvectors of a dense `eigh`. Four MATLAB sweeps lie 4.1e-03 (the capture of 2026-10-15), 3.4e-03 (the capture of 2026-11-06), 4.4e-03 and 3.2e-02 (two runs of 2026-11-12 at 8 CPUs that repeat the example's code) from that reference, and 2.9e-04 to 2.9e-02 from one another, which is why the verdict moved from 4.134e-03 to 3.361e-03 with no change on the port's side; the port's two sweeps lie 1.5e-06 and 5.5e-06 from it. The bases of the two kept MATLAB captures were not measured: their sweeps part from the reference along the sweep as the measured runs' do. Ruled out on the way: the physical constants (2026-10-29); the propagator (MATLAB's sweep under Spinach's `propagator`, which is `expm` for a matrix this small, and under an eigendecomposition propagator agree to 1.4e-08); the edge of the 64-state subspace (level 65 is 8.6e10 rad/s above level 64); and the Hamiltonians, which did differ by 5.6e-13 of the coupling Hamiltonian's norm until the port built its spherical tensors in MATLAB's order of multiplication, and now agree to 7.2e-16. With the basis held at MATLAB's, that change moved the port's distance from MATLAB's sweep only from 9.2e-09 to 8.2e-09; the port's own sweep moved by 7.0e-06, because `eigsh` returned another basis for the changed Hamiltonian, and its re-run of 2026-11-12 reads DIFFER 3.355e-03 against MATLAB's capture of 2026-11-06. |
| imaging/press_3d_example.py | 🟢 TIGHT ⚠️ see note | In the final capture (2026-11-04 to 2026-11-08) the Python side was stopped at its 12-hour time cap on 8 CPUs, with 1.25 of them busy on average, having finished the first of the sequence's three slice-selective shaped pulses (a Fokker-Planck problem of dimension 86,313,600) and begun the second. MATLAB went through all three and the rest of the sequence and completed in 9.72 hours on 8 CPUs, 4.36 busy. The 12-hour cap is what the capture's sizing rule gave the Python side, whose earlier run had failed after 11 seconds and so measured nothing: the cap of the example's hours tier, which the earlier MATLAB run, stopped at 3 hours on 4 CPUs, had set. A Python run at the 24-hour top cap has not been made. On 2026-11-11 a 31-minute run of the Python side on 16 CPUs kept 3.05 of them busy on average, and the example was not captured again: a run at the top cap would have held 16 CPUs for up to 24 hours with about three in use. Neither side's sequence has a parallel loop, the Python run has not been profiled, and whether the two answers would agree is not known. |
| imaging/spiral_2d.py | 🔴 DIFFER ⚠️ see note | MATLAB regrids the spiral's k-space samples onto a square k-space grid with `griddata(...,'cubic')`, then apodises the grid and Fourier-transforms it into the image; the port uses SciPy's cubic `griddata`, a Clough-Tocher interpolant. The two are different interpolants: MATLAB's `griddata` documentation describes 'cubic' only as triangulation-based cubic interpolation and names no scheme, and fed the same samples of a well-spread scatter, SciPy's and MATLAB R2025b's differ by at most 0.5% of the largest regridded magnitude, and by 0.11% at the median. The trajectory also takes two samples at the k-space origin. MATLAB R2025b's `griddata`, whose documentation requires the sample points to be unique, was measured on 2026-11-05, on a trajectory built with the sequence's own gradient settings, to average such a pair, and the port now averages coinciding samples before SciPy's `griddata` too; on this example that moved the verdict only from 1.898212e-02 to 1.898154e-02. The trajectory and the recorded signal have not been compared between the languages, so how much of the image's difference, 1.9% of its largest magnitude, the two interpolants account for is not measured. The final build of 2026-11-08 read the same DIFFER 1.898e-02 from captures identical to those of 2026-10-15, and the re-capture of 2026-11-09, with the origin pair averaged, reads DIFFER 1.898e-02 again. |
| kinetics/nonlinear/diels_alder_spec.py | blocked · a run did not finish | Neither side finished in the final capture (2026-11-04 to 2026-11-08). MATLAB stopped after 298.5 s on 16 CPUs, in its acquisition loop, at its first `gpuArray` call ('Unable to find a supported GPU device.'): upstream's header says the GPU is hard-coded, and the capture's nodes have none. The translation runs on the CPU: it ran its nine acquisitions in parallel, with 8.89 of its 16 CPUs busy on average, close to one for each, and was stopped at its 12-hour time cap with each acquisition at step 2,020 to 2,120 of 4,096, about half done; at that pace the whole would take about 23 to 24 hours (a linear estimate). Up to MATLAB's stop, both sides printed the same relaxation superoperator density, 0.50453%, with 27,434,790 non-zeros. MATLAB cannot give an answer without a GPU, so a longer Python run would have nothing to compare with. |
| microfluidics/reacting_flow_nmr.py | blocked · a run did not finish | In the final capture (2026-11-04 to 2026-11-08) both sides ran out of memory on the largest allocation the capture makes, a whole 48-CPU node with 243,696 MiB, as the parallel loop over the example's 21 acquisitions began. MATLAB, with 47 pool workers, had started all 21 when, after 1,352 s and at a peak of 239,833 MiB, the node ran out of memory, one of its processes was killed and its pool shut down; a job that holds its whole node counts that as its own memory ceiling. Python had started 15 of the 21 when, after 610 s, it reached its ceiling (peak 243,685 MiB) and was killed. Upstream prices the example at days, much faster on a GPU, which its file leaves switched off. How much memory either side needs is not measured, and a MATLAB run with fewer pool workers than CPUs, which the project decided to try once on this example, has not been made. |
| nmr_paramag/calbindin/tm_1igv_distr_fit.py | blocked · a run did not finish | In the final capture (2026-11-04 to 2026-11-08) the MATLAB side was stopped at the 24-hour top time cap on 32 CPUs (14.78 busy), in the fourth and last grid stage of its fit (384 x 384 x 384, 6,561 points in the density), at iteration 448; its first three stages had each stopped on `fmincon`'s step-size test, after 34, 76 and 86 iterations. The Python side completed in 1.27 hours on the same 32 CPUs (1.70 busy): with SciPy's `trust-constr` in place of `fmincon`, its four stages stopped after 68, 46, 78 and 84 iterations on the translation's function- and step-tolerance tests. Why MATLAB's last stage runs so much longer has not been investigated, and with no MATLAB answer there is no verdict. In the sweep of 2026-10-15 to 2026-10-19 its MATLAB side timed out at 12 hours on 16 CPUs as well. |
| nmr_paramag/calbindin/tm_1igv_mult_fit.py | 🔴 DIFFER ⚠️ see note | The verdict compares how well each side's fit reproduces the experimental pseudocontact shifts (the root-mean-square residual), because two optimisers fitting the same data stop at different parameters. MATLAB's fit is the better one, and of the ten declared fits this is the only one where it is by a material margin: residual 0.783003 against the port's 1.091438, DIFFER 2.826e-01 (2026-10-29, and again in the final build of 2026-11-08). The port takes `fminunc`'s options but SciPy's line search and initial Hessian. Its fitted centre comes within 0.531 angstrom of MATLAB's, and there SciPy's line search fails (precision loss) after 422 iterations, with the gradient's infinity norm at 995.5, short of where `fminunc` ended; no stopping test decides it. Whether `fminunc` would stall on the port's own path has not been measured. The verdict measures where the two line searches stop, not the forward model: the other nine declared fits keep their bands. SciPy's own settings alone move this fit: over nine runs varying its line-search parameters and starting Hessian, the residual ranges from 0.7633 to 1.1029, and three runs converge with a small gradient, at 0.7633, 0.8501 and 1.1029, so the fit has several minima and an optimiser's settings decide which one it reaches. The capture of 2026-10-15, before the port took `fminunc`'s options, read DIFFER 2.191e-01, with the port's residual at 1.002708. |
| nmr_paramag/carb_anh/s166c_kuprov.py | blocked · a run did not finish | In the final capture (2026-11-04 to 2026-11-08) the Python side was stopped at the 24-hour top time cap on 8 CPUs, with about one of them busy (1.05 on average), inside the third and last grid stage of its fit (256 x 256 x 256, 26,290 points in the density); the solves of its first two stages had reported 8.0 s and 160 s. MATLAB completed in 10.49 hours on 8 CPUs, 5.31 busy. The translation fits with SciPy's `trust-constr` in place of MATLAB's `fmincon`, and above 10,000 points it gives the solver the Hessian as a matrix-free product; when that product was still used at every size, it took 97% of the time in profiles of two smaller L-curve solves, of 3,633 and 257 points. This run was not profiled, and with no Python answer, whether the two fits agree is not known. |
| nmr_paramag/carb_anh/s166c_lcurve.py | blocked · a run did not finish | MATLAB's side reached the 12-hour cap on 4 CPUs in the CPU capture, so this row has no MATLAB capture to compare with. In the GPU capture both sides finished and S is identical, 0.21346630333242445; the port's CPU run gives the same S to the last digit. Until 2026-11-21 the port's S was three grid steps of `lcurve` above that value, because its optimiser stopped short of each solve's minimum; `ipcs` now continues each convex solve to its minimum with Newton steps. |
| nmr_paramag/carb_anh/s166c_mult.py | 🔴 DIFFER ⚠️ see note | The verdict compares how well each side's fit reproduces the experimental pseudocontact shifts (the root-mean-square residual), because two optimisers fitting the same data stop at different parameters. The port's fit is the better one: residual 4.3427e-2 ppm against MATLAB's 4.4926e-2 ppm, smaller by 3.3% (DIFFER 3.337e-02 in the final build of 2026-11-08). The verdict measures where the two optimisers stop: both run BFGS with central differences and no iteration cap, each with its own line search and initial Hessian. |
| nmr_paramag/carb_anh/s217c_kuprov.py | blocked · a run did not finish | In the final capture (2026-11-04 to 2026-11-08) the Python side was stopped at the 24-hour top time cap on 4 CPUs, with about one of them busy (1.06 on average), inside the third and last grid stage of its fit (256 x 256 x 256, 47,789 points in the density); the solves of its first two stages had reported 14 s and 1,400 s. MATLAB completed in 8.37 hours on 4 CPUs, 3.06 busy. The translation fits with SciPy's `trust-constr` in place of MATLAB's `fmincon`, and above 10,000 points it gives the solver the Hessian as a matrix-free product; when that product was still used at every size, it took 97% of the time in profiles of two smaller L-curve solves, of 3,633 and 257 points. This run was not profiled, and with no Python answer, whether the two fits agree is not known. |
| nmr_paramag/carb_anh/s217c_lcurve.py | blocked · a run did not finish | Both sides fail at the same check in `lcurve`, after all 30 fits of the regularisation sweep: 'L-curve corner is outside the regularisation parameter range, widen it.' In the final capture (2026-11-04 to 2026-11-08) Python failed so after 3.91 hours and MATLAB after 21.48 hours, each on 8 CPUs. The check is upstream's, added on 2026-08-01, and the sweep upstream ships beside the example fails it in MATLAB R2025b as well: the corner falls at point 26 of 1,000, below the check's lower bound of 50, and the translation's `lcurve` stops at the same point. On the three sibling examples' shipped sweeps the two languages' `lcurve` gives the same smoothing parameter to 8 digits; their own sweeps in this capture give values 0.9% to 2.7% apart. So the failure comes from the example's parameter range against upstream's check, which MATLAB fails too, not from the translation; the capture kept neither side's sweep, so whether the two sides' 30 fits agree is not known. |
| nmr_paramag/carb_anh/s217c_point.py | 🟡 LOOSE ⚠️ see note | The verdict compares how well each side's fit reproduces the experimental pseudocontact shifts (the root-mean-square residual), because two optimisers fitting the same data stop at different parameters. The port's fit is the better one: residual 1.338205e-1 ppm against MATLAB's 1.338253e-1 ppm, smaller by a relative 3.5e-5 (LOOSE 3.530e-05 in the final build of 2026-11-08). The verdict measures where the two optimisers stop: both run BFGS with central differences and no iteration cap, each with its own line search and initial Hessian. |
| nmr_paramag/carb_anh/s220c_kuprov.py | blocked · a run did not finish | `chi` is the effective susceptibility tensor that `chi_eff` fits by least squares to the measured shifts, through the unpaired-electron density that `ipcs` reconstructs in three stages, on 64^3, 128^3 and 256^3 grids, the second and third each starting from the answer before (lam 0.17, with a contrast term that is not convex). The two sides' tensors differ by at most 1.9e-2 of the larger of their largest elements. The two density optimisers stop at different points at every stage. Both start the first from the same uniform density, where the two objectives agree to the 6 digits MATLAB prints; MATLAB's `fmincon` ends it at 1.06284, the port's SciPy `trust-constr` at 1.06291, and SciPy's L-BFGS-B, continuing from the port's answer, takes the port's own objective to 1.06282, below MATLAB's end, so the port stopped short. Where that stage ends also depends on the method and on rounding: L-BFGS-B from the uniform start stops at 1.06293, and the port on 4 BLAS threads in place of the capture's 8 at 1.06328. At 128^3 the port ends at 0.91200 against MATLAB's 0.908447, 3.9e-3 of MATLAB's value above it, and L-BFGS-B continues it only to 6.6e-4 of that value above; at 256^3 it ends at 0.76783 against 0.738181, 4.0e-2 of MATLAB's value above it. On the port's 128^3 density its chi fit returned the exact least-squares tensor, to 1.8e-9 (the fit on the 256^3 density, whose chi is the captured one, was not checked), and chi follows the density: in the verdict's measure it moves by 4.3e-3 when the port's 128^3 density is continued, by 1.2e-4 when its 64^3 density is continued, and by 2.0e-2 from the port's 128^3 density to its 256^3 one. The port's optimiser ends above MATLAB's at every stage, and at 64^3 short of a lower point, which is a measured behaviour of the port; whether that is what the 1.9e-2 in chi measures is not established. How much of the 1.9e-2 a converged port would remove is not known: the 256^3 stage could not be continued, the 6.6e-4 left at 128^3 may be a separate minimum, and the objectives could be compared only at the uniform start, the one density both sides have, so a difference between them elsewhere is not excluded. |
| nmr_paramag/carb_anh/s220c_mult.py | 🟡 LOOSE ⚠️ see note | The verdict compares how well each side's fit reproduces the experimental pseudocontact shifts (the root-mean-square residual), because two optimisers fitting the same data stop at different parameters. The port's fit is the better one: residual 3.722431e-2 ppm against MATLAB's 3.722866e-2 ppm, smaller by a relative 1.2e-4 (LOOSE 1.170e-04 in the final build of 2026-11-08). The verdict measures where the two optimisers stop: both run BFGS with central differences and no iteration cap, each with its own line search and initial Hessian. |
| nmr_paramag/carb_anh/s50c_kuprov.py | blocked · a run did not finish | In the final capture (2026-11-04 to 2026-11-08) the Python side was stopped at the 24-hour top time cap on 8 CPUs, with about one of them busy (1.08 on average), inside the third and last grid stage of its fit (256 x 256 x 256, 47,212 points in the density); the solves of its first two stages had reported 18 s and 240 s. MATLAB completed in 9.97 hours on 8 CPUs, 5.35 busy. The translation fits with SciPy's `trust-constr` in place of MATLAB's `fmincon`, and above 10,000 points it gives the solver the Hessian as a matrix-free product; when that product was still used at every size, it took 97% of the time in profiles of two smaller L-curve solves, of 3,633 and 257 points. This run was not profiled, and with no Python answer, whether the two fits agree is not known. |
| nmr_paramag/carb_anh/s50c_mult.py | 🔴 DIFFER ⚠️ see note | The verdict compares how well each side's fit reproduces the experimental pseudocontact shifts (the root-mean-square residual), because two optimisers fitting the same data stop at different parameters. The port's fit is the better one: residual 4.9747e-2 ppm against MATLAB's 5.1085e-2 ppm, smaller by 2.6% (DIFFER 2.621e-02 in the final build of 2026-11-08). The verdict measures where the two optimisers stop: both run BFGS with central differences and no iteration cap, each with its own line search and initial Hessian. |
| nmr_paramag/combi_fit_1.py | 🟡 LOOSE ⚠️ see note | `pcs_theo` is computed from the susceptibility tensor that MATLAB's `fminunc` and the port's BFGS fit to the same shifts, each stopping after at most 100 iterations at slightly different points. Both choose the same shift assignment (`pcs_expt` is identical), and the two fits reproduce it equally well: their residuals agree to a relative 4e-10. The verdict measures where the optimisers stop, not the translation. The final build of 2026-11-08 reads the same LOOSE 1.064e-06, from captures identical to those of 2026-10-15. |
| nmr_paramag/combi_fit_2.py | 🟡 LOOSE ⚠️ see note | `pcs_theo` is computed from the susceptibility tensor that MATLAB's `fminunc` and the port's BFGS fit to the same shifts, each stopping after at most 100 iterations at slightly different points. Both choose the same shift assignment (`pcs_expt` is identical), and the two fits reproduce it equally well: their residuals agree to a relative 1.6e-8. The verdict measures where the optimisers stop, not the translation. The final build of 2026-11-08 reads the same LOOSE 3.304e-05, from captures identical to those of 2026-10-15. |
| nmr_proteins/noesyhsqc_ubiquitin_deut.py | blocked · a run did not finish | Not run in the final capture of 2026-11-04 to 2026-11-08: by a project decision of 2026-10-22 it is held out on both sides on upstream's own price, a week on 32 cores with 512 GB of RAM, about twice what a 48-CPU node can give one job. The statuses shown are from the sweep of 2026-10-15 to 2026-10-19, on the code of that date. MATLAB reached its memory ceiling at 1, 2, 4 and 8 CPUs and ran to its 12-hour cap at 16 and at 32; Python reached its memory ceiling at 2 and 16 CPUs and ran to the cap at 4 and at 32. At 32 CPUs both sides had built the 1,368 operators of the Hamiltonian and were building the 73,916 of the relaxation superoperator's lab-frame Hamiltonian: MATLAB had 19,304 of them, Python at least 3,158. The port's operator construction has been made faster since (2026-10-28), and this example has not been re-timed. Neither side has a capture, so there is no verdict. |
| nmr_proteins/noesyhsqc_ubiquitin_prot.py | blocked · a run did not finish | In the final capture (2026-11-04 to 2026-11-08) the Python side ran out of memory at every size it was given, 8, 16, 32 and 48 CPUs, each time at its ceiling (243,684 MiB of 243,696 MiB at 48). At 16 CPUs and above it was killed at the same kind of step, as it split the state space into 510 subspaces for a propagation, after finishing at least one earlier propagation of that size; at 8 it had just built its relaxation superoperator. MATLAB ran out of memory at 8 and 16 CPUs too, then completed at 32 (7.14 hours, peak 131,040 MiB) and at 48 (5.77 hours, peak 164,190 MiB). So at 48 CPUs the translation needs at least 1.48 times MATLAB's memory. Why has not been investigated, and whether the two answers would agree is not known. |
| nmr_solids/case_studies/cp_square_vs_ramp/cp_adiabatic_vs_optimcon.py | 🔴 DIFFER ⚠️ see note | `irr_powers_b`, `fid_b`, `irr_powers_c` and `fid_c` come from two L-BFGS optimisations over the powder, both of which stop at their cap of 30 iterations on waveforms that depend on the order of the floating-point sums. From the same guess, at 1 CPU on each side, the two languages agree on both waveforms to 7.8e-16 after 2 iterations, 1.4e-15 after 5 and 1.7e-12 after 10, on `irr_powers_c` to 7.3e-16, 1.5e-15 and 1.7e-12, and on `fid_c` to 7.7e-16, 1.5e-15 and 2.6e-11. At the cap of 30, MATLAB alone at 1 and at 8 CPUs gives `irr_powers_b` 5.7e-03 apart, `fid_b` 6.7e-03, `irr_powers_c` 1.6e-03 and `fid_c` 1.5e-03; MATLAB at 8 CPUs and Python at 7 differ by 8.8e-03, 1.4e-02, 1.5e-03 and 1.4e-03, and their waveforms drift apart along the same curve as MATLAB's own two runs (2026-10-29). In the final capture, at 1 CPU on each side, each side repeats a 1-CPU run of 2026-10-29 exactly, and the build of 2026-11-08 reads DIFFER 4.8e-03 on `fid_b`, with `irr_powers_c` 2.8e-03, `irr_powers_b` 2.4e-03 and `fid_c` 1.8e-03: `fid_b` and `irr_powers_b` lie within MATLAB's own spread between 1 and 8 CPUs; `irr_powers_c` and `fid_c` exceed it (1.6e-03 and 1.5e-03) but lie within the distances of 2026-10-29 between MATLAB at 1 or 8 CPUs and Python at 7, whose waveforms drifted apart along MATLAB's own curve (1.5e-03 to 3.1e-03, and 1.4e-03 to 2.1e-03); the 1-CPU pair at the cap of 30 was not traced. A disagreement of this size in `fid_b` and `irr_powers_b` does not measure the translation; for `irr_powers_c` and `fid_c` that rests on the cross-language distances of 2026-10-29, not on either side's own spread; `fid_a` and `irr_powers_a`, which no optimiser sets, agree to 7.5e-16 and 7.3e-16. |
| nmr_solids/mas_powder_suc_gridfree.py | blocked · a run did not finish | Not run in the final capture of 2026-11-04 to 2026-11-08: by a project decision of 2026-10-22 it is held out on both sides on upstream's own price, hours on a Tesla V100 GPU and much longer on CPU. The statuses shown are from the sweep of 2026-10-15 to 2026-10-19, on the code of that date. MATLAB reached its memory ceiling at 1 CPU and ran to its 12-hour cap at 2, at step 61 of the 255 of its Krylov propagation. Python ran to the cap at 2 CPUs with 0.99 of a CPU busy on average; its log stops where it begins to build the 234 operators of its Hamiltonian (a state space of 1,465), and since that sweep did not unbuffer Python's output, how far it really got is not known. Neither side has a capture, so there is no verdict. |
| nmr_solids/mas_powder_trp_gridfree.py | blocked · a run did not finish | Not run in the final capture of 2026-11-04 to 2026-11-08: by a project decision of 2026-10-22 it is held out on both sides on upstream's own price, hours on a Tesla V100 GPU and much longer on CPU. The statuses shown are from the sweep of 2026-10-15 to 2026-10-19, on the code of that date, at 1 CPU: both sides ran to their 12-hour cap inside the first of the two Krylov propagations it makes, one for each molecule of the unit cell, MATLAB at step 629 of 2,047 and Python at step 315 or later (that sweep did not unbuffer Python's output). Neither side has a capture, so there is no verdict. |
| nmr_spen/ufmq_6spin.py | blocked · a run did not finish | Not run in the final capture of 2026-11-04 to 2026-11-08: by a project decision of 2026-10-22 it is held out on both sides on upstream's own price, hours on an NVidia Tesla A100 and much longer on CPU. Its Liouville space is 16 times that of its four-spin sibling `ufmq_4spin`, which took 9,637.6 s in MATLAB and 13,308.2 s in Python at 1 CPU in the final capture. The statuses shown are from the sweep of 2026-10-15 to 2026-10-19, on the code of that date: at 2 CPUs both sides ran to their 12-hour cap, MATLAB in readout loop 4 of 50, after both of its 500-slice chirp pulses, and Python at slice 468 of the second chirp pulse or later (that sweep did not unbuffer Python's output). Neither side has a capture, so there is no verdict. |
| nmr_stochastic/snmr_gb1.py | n/a · flagged random | Not run in the final capture of 2026-11-04 to 2026-11-08: by a project decision of 2026-10-22 it is held out on both sides on upstream's own price, a terabyte of RAM and an NVidia A100 GPU. Its MATLAB code moves the propagation onto a GPU with no CPU alternative, and the CPU nodes the corpus runs on have none; the port runs it on CPUs. Even with both sides finished there would be no verdict: the example draws random noise, which the two languages generate differently, so it is flagged random and not compared. The statuses shown are from the sweep of 2026-10-15 to 2026-10-19, on the code of that date. MATLAB reached its memory ceiling at 1, 2, 4 and 8 CPUs, and at 16 ran to its 12-hour cap, having built the Hamiltonian's 4,324 operators in 4,335 s and 33,969 of the relaxation superoperator's 123,379. Python reached its memory ceiling at 2 CPUs and ran to the cap at 8 and at 16, having built at least 1,123 of the Hamiltonian's 4,324 operators. The port's operator construction has been made faster since (2026-10-28), and this example has not been re-timed. |
| nmr_stochastic/snmr_strychnine.py | n/a · flagged random | The MATLAB side needs a GPU: its file moves its operators and its trajectory to the GPU unconditionally (its header asks for an NVIDIA Titan V at a minimum), and the final capture (2026-11-04 to 2026-11-08) ran on nodes without one, so it stopped after 138.3 s on 1 CPU at its first `gpuArray` call: 'Unable to find a supported GPU device.' The translation moves them only when the spin system enables 'gpu', which this example does not, so it ran on the CPU and completed in 75.7 s on 1 CPU. No numeric comparison would be made in any case: the example drives the spins with a random control sequence, so the two languages are not given the same problem. |
| optimal_control/case_studies/Smelko_ChemRxiv_2026/ct_selective.py | n/a · flagged random | Not run in the final capture of 2026-11-04 to 2026-11-08: by a project decision of 2026-10-22 it is held out on both sides until a dedicated 48-CPU run of both, which has not been made. Upstream prices it at about an hour on 128 cores: 500 L-BFGS iterations over a powder ensemble of 16,000 members (200 crystallite orientations at 80 rotor phases each). Even with both sides finished there would be no verdict: its initial guess is random, so it is flagged random and not compared. The statuses shown are from the sweep of 2026-10-15 to 2026-10-19, on the code of that date: at 4 CPUs both sides ran to their 12-hour cap, MATLAB with 3 pool workers after 123 of its 500 iterations, and Python after at least 16 (that sweep did not unbuffer Python's output). |
| optimal_control/case_studies/Smelko_ChemRxiv_2026/mq_conversion.py | n/a · flagged random | Not run at its written size on either side, ever: by a project decision of 2026-10-12 it is held out on both sides, so neither the sweep of 2026-10-15 to 2026-10-19 nor the final capture of 2026-11-04 to 2026-11-08 ran it, and both sides read not yet run. Upstream prices it at hours on 128 cores: 500 L-BFGS iterations over a powder ensemble of 16,000 members (200 crystallite orientations at 80 rotor phases each) for a pulse of three rotor periods in 480 slices, so at least 2.67 times longer on a 48-CPU node by linear scaling, an estimate. Even with both sides finished there would be no verdict: its initial guess is random, so it is flagged random and not compared. The same optimisation code ran, on other settings, in `ct_selective`, whose note gives how far each side got. |
| optimal_control/case_studies/Smelko_ChemRxiv_2026/mq_excitation.py | n/a · flagged random | Not run at its written size on either side, ever: by a project decision of 2026-10-12 it is held out on both sides, so neither the sweep of 2026-10-15 to 2026-10-19 nor the final capture of 2026-11-04 to 2026-11-08 ran it, and both sides read not yet run. Upstream prices it at hours on 128 cores: 500 L-BFGS iterations over a powder ensemble of 16,000 members (200 crystallite orientations at 80 rotor phases each) for a pulse of three rotor periods in 480 slices, so at least 2.67 times longer on a 48-CPU node by linear scaling, an estimate. Even with both sides finished there would be no verdict: its initial guess is random, so it is flagged random and not compared. The same optimisation code ran, on other settings, in `ct_selective`, whose note gives how far each side got. |
| optimal_control/distortions/distortions_figure_3.py | 🟡 LOOSE ⚠️ see note | `spectrum` is set by the second of two L-BFGS optimisations (the one with the RLC distortion in the loop), and both stop at their cap of 200 iterations on waveforms that depend on the order of the floating-point sums. From the same guess, at 1 CPU on each side, the two languages agree on both waveforms to 1.0e-15 after 5 iterations, 7.0e-14 after 20 and 3.5e-09 after 50, and on `spectrum` to 3.4e-14, 4.7e-14 and 3.0e-11; the waveforms then drift apart smoothly. MATLAB alone at 1 and at 8 CPUs drifts apart along the same curve and gives spectra 8.1e-04 apart; across the languages they are 9.8e-04 apart at 1 CPU each, the value of the 2026-10-15 captures, which each side repeated exactly, and 4.8e-04 apart with MATLAB at 8 CPUs (2026-10-29). In the final capture, at 2 CPUs on each side, the build of 2026-11-08 reads LOOSE 6.9e-04, less than MATLAB's own distance from its runs at other core counts: its 2-CPU spectrum lies 7.9e-04 from its 1-CPU one and 8.1e-04 from its 8-CPU one; Python's 2-CPU spectrum lies 5.8e-04 from its 1-CPU one. A disagreement of this size in `spectrum` does not measure the translation. |
| optimal_control/distortions/scope_readout/pulse_heterodyne.py | not instrumented | The Python side cannot run as distributed: its input, upstream's 96,516,390-byte `scope_readout.mat`, is not shipped with the package, by a project decision, so the example stops on its first line of work with FileNotFoundError, as it did in the final capture (2026-11-04 to 2026-11-08) after 4.6 s on 4 CPUs. The message's closing remark, that this is a wrong file name rather than a missing package, is mistaken: the name is right and the file is left out on purpose. MATLAB reads the file beside its example and ran to completion in 60.9 s on 4 CPUs. Neither side records outputs for comparison, so there would be no verdict even with the file present, and the example has never run past that load in Python. |
| optimal_control/features_ampl.py | 🔴 DIFFER ⚠️ see note | `spectrum` comes from a phase profile that an L-BFGS optimisation, capped at 1000 iterations, stops on at a point that depends on the order of the floating-point sums. From the same guess, at 1 CPU on each side, the two languages agree on the phase profile to 4.0e-14 after 5 iterations, 1.4e-12 after 20 and 6.5e-10 after 50, and on `spectrum` to 1.7e-13, 4.1e-12 and 4.4e-09; the waveforms then drift apart smoothly, from 1.9e-15 at the 5th evaluation to 1.4e-10 at the 50th and 1.0e-02 at the 200th. MATLAB alone at 1 and at 8 CPUs, which changes the order in which the power levels' gradients are summed, drifts apart along the same curve, stops after 813 and after 805 iterations, and gives spectra 5.6e-04 apart; Python stopped after 854 iterations at 1 CPU and after 815 at 6. Across the languages `spectrum` differs by 1.8e-03 to 2.5e-03 over the core counts measured (2026-10-29). In the final capture, at 4 CPUs on each side, the build of 2026-11-08 reads LOOSE 8.4e-04, less than each side's own distance from its runs at other core counts: MATLAB's 4-CPU spectrum lies 3.0e-03 from its 1- and 8-CPU ones, and Python's 3.2e-03 and 3.6e-03 from its 1- and 6-CPU runs, which ran on an earlier version of the port. A disagreement of this size in `spectrum` does not measure the translation. |
| optimal_control/features_bss.py | 🔴 DIFFER ⚠️ see note | `fid_off` comes from the second of two L-BFGS optimisations, both of which stop at their cap of 100 iterations on waveforms that depend on the order of the floating-point sums. From the same guess, at 1 CPU on each side, the two languages agree on `pulse` and `pulse_off` to 3.4e-16 after 5 iterations, 3.4e-13 after 20 and 1.6e-09 after 50, and on `fid_off` exactly, to 1.7e-15 and to 6.6e-12. At 4 CPUs each side repeats its 2026-10-17 capture exactly, so the 7.2e-04 between them is reproducible; MATLAB alone at 1 and at 4 CPUs gives `fid_off` 1.3e-03 apart, and Python alone 9.1e-04, each side's two runs drifting apart along the same curve as the two languages do (2026-10-29). In the final capture, at 2 CPUs on each side, MATLAB's `fid_off` repeats its 1-CPU value exactly, and Python's lies 1.6e-04 from its 1-CPU value and 7.6e-04 from its 4-CPU one; the build of 2026-11-08 reads DIFFER 1.319e-03, above each side's own spread between 1 and 4 CPUs (1.284e-03 for MATLAB, 9.115e-04 for Python; by 3% and by 45%), while Python's 2-CPU value lies 3.6e-05 from MATLAB's 4-CPU one, so the two languages' stopping points interleave. Python's runs at 1 and 4 CPUs used an earlier version of the port than the final capture, which changed files on the optimisation's path in between, among them the Liouville-space GRAPE gradient and the propagator, and the agreement from the same guess has not been re-measured on the final capture's version, so whether a disagreement of this size in `fid_off` measures the translation is not settled. |
| optimal_control/features_diss_drift.py | n/a · flagged random | Not run in the final capture of 2026-11-04 to 2026-11-08: by a project decision of 2026-10-22 it is held out on both sides on its measured progress. It runs 500 L-BFGS iterations over a 135-member ensemble (5 pulse powers by 27 offset combinations), which upstream prices at hours. Even with both sides finished there would be no verdict: its initial guess is random, so it is flagged random and not compared. The statuses shown are from the sweep of 2026-10-15 to 2026-10-19, on the code of that date. MATLAB reached its memory ceiling at 1 and 2 CPUs and at 4, with 3 pool workers, ran to its 12-hour cap after 22 of its 500 iterations, a rate at which even 48 CPUs, scaling ideally, would need about 18 hours, an estimate. Python ran to the cap at 1 and at 4 CPUs; the log kept, of the 4-CPU run, shows no iteration, and since that sweep did not unbuffer Python's output, whether it completed any is not known. The port's Liouville-space GRAPE gradient, which this example uses, has been made faster since (2026-11-04), and this example has not been re-timed. |
| optimal_control/pattern_pulse_1.py | 🔴 DIFFER ⚠️ see note | `X` and `Z`, the magnetisation the optimised pulse leaves along x and along z at each of 128 nutation frequencies, come from an L-BFGS optimisation of the pulse's phase profile that stops at its cap of 200 iterations on a profile that depends on the order of the floating-point sums. Run again from the same guess on 2026-11-08 at 1 CPU on each side, and stopped after 2, 5, 10 and 20 iterations (by when the fidelity has risen from 0.017 to 0.959), the two languages agree on the phase profile to 1.4e-15, 3.1e-15, 1.2e-14 and 1.8e-14, and on the worse of `X` and `Z` to 4.3e-14, 4.4e-14, 3.7e-13 and 3.4e-13. In the full runs the profiles they evaluate then drift apart, from 3.1e-13 at the 50th evaluation to 1.2e-09 at the 100th and 5.9e-07 at the 150th, and the runs end at fidelities of 0.986526 in MATLAB and 0.986524 in Python; each repeats its side's 2026-11-04 capture bit for bit, so the capture's 4.569e-03 is reproducible. At 4 CPUs each side sums the 128 cases' gradients in several blocks instead of one (three in MATLAB, four in Python): at the guess this leaves each side's fidelity unchanged and moves its gradient by 3.0e-16, and at the cap the 4-CPU run's `X` differs from the 1-CPU run's by 7.9e-04 in MATLAB and 7.5e-03 in Python, while at 4 CPUs each the two languages differ on `X` by 7.1e-03. From the 30th evaluation to the 180th the languages' gap follows the same course as each side's own: all three grow tenfold every 16 to 17 evaluations on average and rise and fall together, the languages' gap a median 6.7 times MATLAB's own and 0.83 times Python's. A disagreement of this size in `X` and `Z` does not measure the translation. |
| optimal_control/pattern_pulse_2.py | 🔴 DIFFER ⚠️ see note | `X` and `Z`, the magnetisation the optimised pulse leaves along x and along z at each of 128 transmitter offsets, come from an L-BFGS optimisation of the pulse's phase profile that stops at its cap of 200 iterations on a profile that depends on the order of the floating-point sums. Run again from the same guess on 2026-11-08 at 1 CPU on each side, and stopped after 2, 5, 10 and 20 iterations (by when the fidelity has risen from 0.282 to 0.862), the two languages agree on the phase profile to 6.1e-16, 1.1e-15, 1.0e-14 and 1.5e-14, and on the worse of `X` and `Z` to 1.4e-14, 1.3e-14, 5.9e-14 and 6.2e-14. In the full runs the profiles they evaluate then drift apart, from 4.7e-12 at the 50th evaluation to 5.8e-09 at the 100th and 3.0e-06 at the 150th, and the runs end at fidelities of 0.979320 in MATLAB and 0.979311 in Python; each repeats its side's 2026-11-04 capture bit for bit, so the capture's 7.499e-03 is reproducible. At 4 CPUs each side sums the 128 cases' gradients in several blocks instead of one (three in MATLAB, four in Python): at the guess this leaves each side's fidelity unchanged and moves its gradient by 5.1e-16 in MATLAB and 3.8e-16 in Python, and at the cap the 4-CPU run's `X` differs from the 1-CPU run's by 7.0e-03 in MATLAB and 5.6e-03 in Python, while at 4 CPUs each the two languages differ on `X` by 5.7e-03. From the 30th evaluation to the 180th the languages' gap follows the same course as each side's own: all three grow tenfold every 14 evaluations on average and rise and fall together, the languages' gap a median 0.94 times MATLAB's own and 0.81 times Python's. A disagreement of this size in `X` and `Z` does not measure the translation. |
| optimal_control/state_transfer_m2s.py | 🔴 DIFFER ⚠️ see note | In the final capture (2026-11-04 to 2026-11-08) the MATLAB side was stopped at the 24-hour top time cap on 8 CPUs (6.56 busy), at iteration 2,719 of its 3,000, 31.8 s an iteration on average, so about 26.5 hours for all 3,000 (a linear estimate). The Python side completed all 3,000 in 20.86 hours on the same 8 CPUs (6.24 busy), 25.0 s an iteration. The two optimisers' printed iteration rows agree to every digit through iteration 101 and then slowly part: at iteration 2,719 the fidelities read 0.179964 (MATLAB) and 0.179995 (Python). Why they part at iteration 102 has not been investigated, and with no MATLAB end point there is no verdict. |
| optimal_control/state_transfer_pro.py | n/a · flagged random | No comparison is made: each side starts its optimisation from a random guess of its own, so the two languages are not given the same problem. In the final capture (2026-11-04 to 2026-11-08) both sides were also stopped at the 24-hour top time cap on 8 CPUs, short of their 500 iterations: MATLAB at iteration 135, 640 s an iteration on average (6.73 CPUs busy), and Python at iteration 275, 314 s an iteration (7.57 busy). At those paces 500 iterations would take about 89 and 44 hours (linear estimates). |
| quantum_tech/circuit_qed/cavity_fock_grape_a.py | 🔴 DIFFER ⚠️ see note | `fids` holds three fidelities: the pulse optimised with three cavity levels scored with three, the four-level pulse scored with four, and the three-level pulse re-scored with four. The third, and the two optimised waveforms, are not stable numbers in either language. Both optimisers stop at their iteration ceiling on a flat optimum, where the fidelity agrees to seven or eight digits while the pulse does not: stopped after 50 iterations the two languages agreed on both waveforms to better than 1e-10, and at the example's ceiling of 300 the waveforms differed by 13% and 46% of their largest amplitude (2026-08-17). Re-scoring the three-level pulse with four levels exposes that difference: MATLAB alone gives between 0.069 and 0.142 at iteration ceilings of 5 to 300, not monotonically, and at 300 MATLAB gave 0.0822 and Python 0.0708 (2026-08-17); in the captures of 2026-10-15 MATLAB gives 0.0761 and Python 0.0916, and in the final capture of 2026-11-06 MATLAB repeats its 0.0761 exactly while Python gives 0.0577, 0.034 from its own value of 2026-10-15; between the two captures the port's library changed and the example did not. The first two fidelities, which the example's own check uses, agree to 2.5e-8 and 8.3e-8 in the captures of 2026-10-15, and to 7.0e-8 and 8.3e-8 in the final ones, which the build of 2026-11-08 reads as DIFFER 1.833e-02. With the port as it stood on 2026-08-17, a disagreement in the third fidelity or in either waveform did not measure the translation; that was not re-measured on the port the final capture ran. It was re-measured on 2026-11-16 on the port at 52bb41e89, whose numbers here are bit-identical with plotting on or off: the problem data agree to 1.6e-16 or better; the two languages take the same optimiser decisions for 85 iterations with three levels and 90 with four, and part where a line search takes a different number of calls; at 300 iterations their waveforms differ by 0.124 and 0.424 of the largest amplitude. Python alone, with one guess element one double up, parts at iterations 85 and 94 and ends 0.225 and 0.224 apart. The port, evaluated at each of MATLAB's 374 and 358 recorded waveforms, matches MATLAB's fidelity to 1.9e-15 and its gradient to 1.3e-15 absolute. So on that port too, a disagreement in the third fidelity or in either waveform does not measure the translation. |
| quantum_tech/circuit_qed/cavity_fock_grape_b.py | 🔴 DIFFER ⚠️ see note | `coeffs` and `pulse` are where an L-BFGS optimisation capped at 300 iterations stops on a degenerate optimum. From the same literal guess the two languages agree to 1.3e-15 or better on everything the optimiser starts from, the cost and gradient at the guess included, and to 2.2e-11 after 40 iterations; they then stop on different members of the same near-unit-fidelity family, MATLAB at iteration 267 and Python at 165, with `coeffs` and `pulse` 1.8e-1 apart in relative Frobenius norm while `fid` agrees to 4.6e-8 (2026-08-17); in the captures of 2026-10-15, and again in the final capture of 2026-11-05, which the builds of 2026-11-08 and 2026-11-11 read as DIFFER 3.837e-02, they are 3.9e-2 apart and `fid` agrees to 1.7e-8, and neither run reaches the cap: each stops on its step-size test, MATLAB after 242 iterations and Python after 203. With the port as it stood on 2026-08-17, a disagreement in `coeffs` or `pulse` did not measure the translation; that has not been re-measured on the port the final capture ran. |
| quantum_tech/circuit_qed/transmon_two_photon.py | 🔴 DIFFER ⚠️ see note | `pulse` is where an L-BFGS optimisation capped at 200 iterations stops on a degenerate optimum, and `pops` is the population trajectory that pulse drives. Up to the optimiser the two languages agree to 3.3e-15 or better, the cost, the gradient and the population trajectory at the guess included; after it they land on different waveforms, after 258 function evaluations in MATLAB and 255 in Python, with `pulse` 1.3e-1 and `pops` 2.3e-2 apart in relative Frobenius norm, while the final population the example checks agreed to 3.3e-7 (2026-08-17); in the captures of 2026-10-15, `pulse` and `pops` are 8.1e-2 and 1.8e-2 apart, and all four final populations agree to 1.3e-7. In the final capture of 2026-11-05, where MATLAB repeats its result exactly and Python's `pulse` lies 7.1e-2 from its capture of 2026-10-15 (between the two the port's library changed, and the example only in a plotting call), they are 5.6e-2 and 2.7e-2 apart, all four final populations again agree to 1.3e-7, and the build of 2026-11-08 reads DIFFER 6.233e-02 on `pulse`. With the port as it stood on 2026-08-17, a disagreement in `pulse` or `pops` did not measure the translation; that has not been re-measured on the port the final capture ran. |
| quantum_tech/two_transmons_RL.py | n/a · no .m | No comparison is possible: upstream Spinach deleted `two_transmons_RL.m` on 2026-08-06, so there is no MATLAB file to run. The translation was kept by a project decision of 2026-08-17 for optimal-control findings of its own that would otherwise be lost; it follows upstream's last version of the file, with its limit of 5 optimiser iterations, and records no outputs for comparison. In the final capture (2026-11-04 to 2026-11-08) the Python side ran to completion in 3,009 s on 2 CPUs, stopping at that limit. |
| relaxation_theory/sle_solid_limit.py | 🔴 DIFFER ⚠️ see note | MATLAB's reference holds two corrupt points. Upstream's `slowpass.m` adds GMRES's iterate whatever its flag, and beside the ILU shift MATLAB R2025b's `gmres` stagnates (flag 3) at indices 119 and 120 of the 240 (probed at 120; at 119 inferred from the capture), so MATLAB's \|spectrum\| there is 83.90 and 81.65, against the neighbours' 1.37 and 1.19. The port's GMRES converges at 120 (1.225, probed), and gives 1.284 at 119. With those two points left out of both sides, the two languages differ by 2.2e-5, largest at index 65. The final capture of 2026-11-04 gives the same figures, and the build of 2026-11-08 reads DIFFER 1.011e+00. |

## benchmarks

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| benchmarks/ | comm_gpu.m / comm_gpu.py | ✅ | ✅ / ❌ | — | n/a · flagged random | — | — |
| benchmarks/ | fft_gpu.m / fft_gpu.py | ✅ | ✅ / ❌ | — | n/a · flagged random | — | — |
| benchmarks/ | mult_gpu.m / mult_gpu.py | ✅ | ✅ / ❌ | — | n/a · flagged random | — | — |
| benchmarks/ | parallelization_1.m / parallelization_1.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 14.57× |
| benchmarks/ | parallelization_2.m / parallelization_2.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 12.24× |
| benchmarks/ | polyadic_bench.m / polyadic_bench.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.78× |
| **Total** | **6 examples** | **6 / 6** | **6 / 3** | **0** | **🟢 0 · 🟡 0 · 🔴 0** | — | **median 12.24× (n=3)** |

## dnp_liq

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| dnp_liq/ccdnp/ | freq_scan_main_text.m / freq_scan_main_text.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.215e-10 (answer) | 1.70× |
| dnp_liq/ccdnp/ | freq_scan_si_sys_a.m / freq_scan_si_sys_a.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.703e-09 (answer) | 1.71× |
| dnp_liq/ccdnp/ | freq_scan_si_sys_b.m / freq_scan_si_sys_b.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.911e-10 (answer) | 1.94× |
| dnp_liq/ccdnp/ | rates_main_text.m / rates_main_text.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.570e-16 (E1_a) | 19.01× |
| dnp_liq/ccdnp/ | rates_si_sys_a.m / rates_si_sys_a.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.570e-16 (E1_a) | 18.75× |
| dnp_liq/ccdnp/ | rates_si_sys_b.m / rates_si_sys_b.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.570e-16 (E1_a) | 18.99× |
| dnp_liq/ccdnp/ | states_vs_tauc_main_text.m / states_vs_tauc_main_text.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.085e-11 (answer) | 3.33× |
| dnp_liq/ccdnp/ | states_vs_tauc_si_sys_a.m / states_vs_tauc_si_sys_a.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 8.352e-10 (answer) | 3.38× |
| dnp_liq/ccdnp/ | states_vs_tauc_si_sys_b.m / states_vs_tauc_si_sys_b.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.317e-12 (answer) | 3.39× |
| dnp_liq/ccdnp/ | tau_scan_main_text.m / tau_scan_main_text.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.500e-09 (answer) | 1.89× |
| dnp_liq/ccdnp/ | tau_scan_si_sys_a.m / tau_scan_si_sys_a.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.584e-09 (answer) | 1.94× |
| dnp_liq/ccdnp/ | tau_scan_si_sys_b.m / tau_scan_si_sys_b.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.646e-09 (answer) | 1.92× |
| dnp_liq/jdnp/ | energy_levels.m / energy_levels.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.621e-16 (energies) | 18.29× |
| dnp_liq/jdnp/ | fig_1_exch_and_field_scan.m / fig_1_exch_and_field_scan.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.613e-07 (dnp) | 1.13× |
| dnp_liq/jdnp/ | fig_2_tau_and_field_traject.m / fig_2_tau_and_field_traject.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE | 1.062e-06 (answer) | 8.52× |
| dnp_liq/jdnp/ | fig_3_time_dep_bot_row.m / fig_3_time_dep_bot_row.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.496e-07 (answer) | 15.69× |
| dnp_liq/jdnp/ | fig_3_time_dep_top_row.m / fig_3_time_dep_top_row.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 8.412e-10 (answer) | 17.75× |
| dnp_liq/jdnp/ | fig_4_state_amplitudes.m / fig_4_state_amplitudes.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.358e-07 (answer) | 22.06× |
| dnp_liq/jdnp/ | fig_5_spatial_distribution.m / fig_5_spatial_distribution.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE | 1.803e-06 (xz_dnp) | 0.83× |
| dnp_liq/jdnp/ | fig_6_microwave_free.m / fig_6_microwave_free.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.244e-07 (answer) | 3.32× |
| dnp_liq/jdnp/ | system_specification.m / system_specification.py | ✅ | ✅ / ✅ | — | not instrumented | — | 0.82× |
| dnp_liq/ | odnp_liquid_1.m / odnp_liquid_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.840e-13 (answer) | 22.49× |
| dnp_liq/ | odnp_liquid_2.m / odnp_liquid_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.800e-15 (answer) | 22.64× |
| dnp_liq/ | odnp_liquid_3.m / odnp_liquid_3.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.443e-12 (answer) | 6.75× |
| dnp_liq/sdnp/ | scalar_dnp.m / scalar_dnp.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.961e-17 (b_vector) | 15.09× |
| **Total** | **25 examples** | **25 / 25** | **25 / 25** | **24** | **🟢 22 · 🟡 2 · 🔴 0** | **worst 1.803e-06** | **median 3.39× (n=25)** |

## dnp_mas

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| dnp_mas/ | cross_effect_mas_dynam.m / cross_effect_mas_dynam.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.243e-12 (rho) | 3.79× |
| dnp_mas/ | cross_effect_mas_enlev.m / cross_effect_mas_enlev.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.301e-15 (energies) | 43.22× |
| dnp_mas/ | cross_effect_mas_powder.m / cross_effect_mas_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 9.144e-09 (answer) | 0.83× |
| dnp_mas/ | cross_effect_mas_steady.m / cross_effect_mas_steady.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.626e-08 (enh_factor) | 3.52× |
| dnp_mas/ | solid_effect_mas_dynam.m / solid_effect_mas_dynam.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.117e-13 (rho) | 5.15× |
| dnp_mas/ | solid_effect_mas_enlev.m / solid_effect_mas_enlev.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.327e-15 (energies) | 42.45× |
| dnp_mas/ | solid_effect_mas_powder.m / solid_effect_mas_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.041e-09 (answer) | 0.23× |
| dnp_mas/ | solid_effect_mas_steady.m / solid_effect_mas_steady.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.770e-08 (enh_factor) | 5.20× |
| **Total** | **8 examples** | **8 / 8** | **8 / 8** | **8** | **🟢 8 · 🟡 0 · 🔴 0** | **worst 1.770e-08** | **median 4.47× (n=8)** |

## dnp_sol

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| dnp_sol/beam_dnp/ | beam_contact_curve.m / beam_contact_curve.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.021e-12 (contact_curve) | 13.15× |
| dnp_sol/beam_dnp/ | beam_field_profile.m / beam_field_profile.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 7.030e-12 (field_prof) | 0.38× |
| dnp_sol/beam_dnp/ | beam_parameter_scan.m / beam_parameter_scan.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 9.864e-12 (dnp_surf) | 0.29× |
| dnp_sol/ | cross_effect_field_scan_1.m / cross_effect_field_scan_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.011e-12 (answer) | 0.92× |
| dnp_sol/ | cross_effect_freq_scan_1.m / cross_effect_freq_scan_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.426e-11 (answer) | 7.93× |
| dnp_sol/ | cross_effect_freq_scan_2.m / cross_effect_freq_scan_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.349e-11 (answer) | 8.20× |
| dnp_sol/ | cross_effect_freq_scan_3.m / cross_effect_freq_scan_3.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.898e-11 (answer) | 28.05× |
| dnp_sol/ | crosspol_powder_static_1.m / crosspol_powder_static_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.053e-16 (fid) | 0.22× |
| dnp_sol/novel_dnp/ | novel_contact_curve.m / novel_contact_curve.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.758e-13 (contact_curve) | 7.09× |
| dnp_sol/novel_dnp/ | novel_field_profile.m / novel_field_profile.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.552e-13 (field_prof) | 2.11× |
| dnp_sol/novel_dnp/ | novel_parameter_scan.m / novel_parameter_scan.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.009e-12 (dnp_surf) | 0.38× |
| dnp_sol/ | solid_effect_field_scan_1.m / solid_effect_field_scan_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.503e-13 (spec) | 0.76× |
| dnp_sol/ | solid_effect_freq_scan_1.m / solid_effect_freq_scan_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 8.755e-11 (answer) | 1.90× |
| dnp_sol/ | solid_effect_freq_scan_2.m / solid_effect_freq_scan_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.474e-11 (answer) | 0.94× |
| dnp_sol/ | solid_effect_timedep_1.m / solid_effect_timedep_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.400e-16 (answer) | 40.64× |
| dnp_sol/ | solid_effect_timedep_2.m / solid_effect_timedep_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.651e-15 (answer) | 1.07× |
| dnp_sol/steady_state/ | novel_x_rep_time_ensemble_b1.m / novel_x_rep_time_ensemble_b1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.236e-11 (dnp_noflip) | 0.93× |
| dnp_sol/steady_state/ | novel_x_rep_time_ensemble_b1_r.m / novel_x_rep_time_ensemble_b1_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.576e-10 (dnp_flip) | 1.14× |
| dnp_sol/steady_state/ | novel_x_rep_time_ensemble_r.m / novel_x_rep_time_ensemble_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.145e-09 (dnp_flip) | 0.94× |
| dnp_sol/steady_state/ | novel_x_rep_time_single.m / novel_x_rep_time_single.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.022e-12 (dnp_flip) | 0.79× |
| dnp_sol/steady_state/ | top_q_con_time_ensemble_b1.m / top_q_con_time_ensemble_b1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 8.352e-11 (dnp_b) | 1.04× |
| dnp_sol/steady_state/ | top_q_con_time_ensemble_b1_r.m / top_q_con_time_ensemble_b1_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.367e-08 (dnp_a) | 0.83× |
| dnp_sol/steady_state/ | top_q_con_time_ensemble_r.m / top_q_con_time_ensemble_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.919e-08 (dnp_a) | 1.26× |
| dnp_sol/steady_state/ | top_q_con_time_single.m / top_q_con_time_single.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.304e-10 (dnp_a) | 0.92× |
| dnp_sol/steady_state/ | top_q_nutation_ensemble_b1_r.m / top_q_nutation_ensemble_b1_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.153e-08 (dnp) | 0.85× |
| dnp_sol/steady_state/ | top_q_rep_time_ensemble_b1.m / top_q_rep_time_ensemble_b1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.415e-11 (dnp) | 0.93× |
| dnp_sol/steady_state/ | top_q_rep_time_ensemble_b1_r.m / top_q_rep_time_ensemble_b1_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.188e-08 (dnp) | 0.89× |
| dnp_sol/steady_state/ | top_q_rep_time_ensemble_r.m / top_q_rep_time_ensemble_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.722e-08 (dnp) | 0.85× |
| dnp_sol/steady_state/ | top_q_rep_time_single.m / top_q_rep_time_single.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.082e-10 (dnp) | 0.88× |
| dnp_sol/steady_state/ | tppm_q_con_time_ensemble_b1.m / tppm_q_con_time_ensemble_b1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.209e-11 (dnp) | 1.21× |
| dnp_sol/steady_state/ | tppm_q_con_time_ensemble_b1_r.m / tppm_q_con_time_ensemble_b1_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 8.559e-09 (dnp) | 0.81× |
| dnp_sol/steady_state/ | tppm_q_con_time_ensemble_r.m / tppm_q_con_time_ensemble_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 7.329e-09 (dnp) | 0.76× |
| dnp_sol/steady_state/ | tppm_q_con_time_single.m / tppm_q_con_time_single.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.477e-11 (dnp) | 0.94× |
| dnp_sol/steady_state/ | tppm_q_rep_time_ensemble_b1.m / tppm_q_rep_time_ensemble_b1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.273e-11 (dnp) | 0.90× |
| dnp_sol/steady_state/ | tppm_q_rep_time_ensemble_b1_r.m / tppm_q_rep_time_ensemble_b1_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.648e-09 (dnp) | 0.77× |
| dnp_sol/steady_state/ | tppm_q_rep_time_ensemble_r.m / tppm_q_rep_time_ensemble_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.070e-09 (dnp) | 0.92× |
| dnp_sol/steady_state/ | tppm_q_rep_time_single.m / tppm_q_rep_time_single.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.449e-11 (dnp) | 1.00× |
| dnp_sol/steady_state/ | xix_q_con_time_ensemble_b1.m / xix_q_con_time_ensemble_b1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.830e-11 (dnp) | 0.81× |
| dnp_sol/steady_state/ | xix_q_con_time_ensemble_b1_r.m / xix_q_con_time_ensemble_b1_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 7.057e-09 (dnp) | 1.20× |
| dnp_sol/steady_state/ | xix_q_con_time_ensemble_r.m / xix_q_con_time_ensemble_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.631e-08 (dnp) | 0.82× |
| dnp_sol/steady_state/ | xix_q_con_time_ensemble_r_T1e.m / xix_q_con_time_ensemble_r_T1e.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.243e-08 (dnp) | 1.24× |
| dnp_sol/steady_state/ | xix_q_con_time_ensemble_r_T1n.m / xix_q_con_time_ensemble_r_T1n.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.296e-10 (dnp) | 1.20× |
| dnp_sol/steady_state/ | xix_q_con_time_ensemble_r_T2e.m / xix_q_con_time_ensemble_r_T2e.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.535e-09 (dnp) | 1.21× |
| dnp_sol/steady_state/ | xix_q_con_time_ensemble_r_T2n.m / xix_q_con_time_ensemble_r_T2n.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.351e-08 (dnp) | 0.92× |
| dnp_sol/steady_state/ | xix_q_con_time_single.m / xix_q_con_time_single.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.072e-10 (dnp) | 0.90× |
| dnp_sol/steady_state/ | xix_q_field_profile_ensemble_b1.m / xix_q_field_profile_ensemble_b1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.491e-11 (dnp) | 0.48× |
| dnp_sol/steady_state/ | xix_q_field_profile_ensemble_b1_r.m / xix_q_field_profile_ensemble_b1_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.686e-08 (dnp) | 0.50× |
| dnp_sol/steady_state/ | xix_q_field_profile_ensemble_r.m / xix_q_field_profile_ensemble_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.430e-08 (dnp) | 0.52× |
| dnp_sol/steady_state/ | xix_q_field_profile_ensemble_r_T1e.m / xix_q_field_profile_ensemble_r_T1e.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 7.755e-09 (dnp) | 0.46× |
| dnp_sol/steady_state/ | xix_q_field_profile_ensemble_r_T1n.m / xix_q_field_profile_ensemble_r_T1n.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.403e-11 (dnp) | 0.45× |
| dnp_sol/steady_state/ | xix_q_field_profile_ensemble_r_T2e.m / xix_q_field_profile_ensemble_r_T2e.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.238e-08 (dnp) | 0.46× |
| dnp_sol/steady_state/ | xix_q_field_profile_ensemble_r_T2n.m / xix_q_field_profile_ensemble_r_T2n.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.741e-08 (dnp) | 0.46× |
| dnp_sol/steady_state/ | xix_q_field_profile_single.m / xix_q_field_profile_single.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.457e-11 (dnp) | 1.36× |
| dnp_sol/steady_state/ | xix_q_nutation_ensemble_b1_r.m / xix_q_nutation_ensemble_b1_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.389e-09 (dnp) | 0.72× |
| dnp_sol/steady_state/ | xix_q_rep_time_ensemble_b1.m / xix_q_rep_time_ensemble_b1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 9.674e-11 (dnp) | 0.81× |
| dnp_sol/steady_state/ | xix_q_rep_time_ensemble_b1_r.m / xix_q_rep_time_ensemble_b1_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.697e-08 (dnp) | 0.89× |
| dnp_sol/steady_state/ | xix_q_rep_time_ensemble_r.m / xix_q_rep_time_ensemble_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.905e-08 (dnp) | 0.79× |
| dnp_sol/steady_state/ | xix_q_rep_time_ensemble_r_T1e.m / xix_q_rep_time_ensemble_r_T1e.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.395e-08 (dnp) | 1.01× |
| dnp_sol/steady_state/ | xix_q_rep_time_ensemble_r_T1n.m / xix_q_rep_time_ensemble_r_T1n.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.698e-10 (dnp) | 1.00× |
| dnp_sol/steady_state/ | xix_q_rep_time_ensemble_r_T2e.m / xix_q_rep_time_ensemble_r_T2e.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.702e-08 (dnp) | 1.03× |
| dnp_sol/steady_state/ | xix_q_rep_time_ensemble_r_T2n.m / xix_q_rep_time_ensemble_r_T2n.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 9.235e-09 (dnp) | 0.83× |
| dnp_sol/steady_state/ | xix_q_rep_time_single.m / xix_q_rep_time_single.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 8.586e-11 (dnp) | 1.02× |
| dnp_sol/steady_state/ | xix_w_field_profile_ensemble_b1.m / xix_w_field_profile_ensemble_b1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.461e-09 (dnp) | 0.57× |
| dnp_sol/steady_state/ | xix_w_field_profile_ensemble_b1_r.m / xix_w_field_profile_ensemble_b1_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.518e-07 (dnp) | 0.49× |
| dnp_sol/steady_state/ | xix_w_field_profile_ensemble_r.m / xix_w_field_profile_ensemble_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.349e-07 (dnp) | 0.64× |
| dnp_sol/steady_state/ | xix_w_field_profile_single.m / xix_w_field_profile_single.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.490e-09 (dnp) | 1.25× |
| dnp_sol/steady_state/ | xix_w_pulse_dur_ensemble_b1.m / xix_w_pulse_dur_ensemble_b1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.103e-09 (dnp) | 0.52× |
| dnp_sol/steady_state/ | xix_w_pulse_dur_ensemble_b1_r.m / xix_w_pulse_dur_ensemble_b1_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.107e-07 (dnp) | 0.50× |
| dnp_sol/steady_state/ | xix_w_pulse_dur_ensemble_r.m / xix_w_pulse_dur_ensemble_r.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.749e-07 (dnp) | 0.57× |
| dnp_sol/steady_state/ | xix_w_pulse_dur_single.m / xix_w_pulse_dur_single.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.020e-09 (dnp) | 0.50× |
| dnp_sol/top_dnp/ | top_contact_curve.m / top_contact_curve.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 7.187e-12 (contact_curve) | 5.47× |
| dnp_sol/top_dnp/ | top_field_profile.m / top_field_profile.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.413e-11 (field_prof) | 0.41× |
| dnp_sol/top_dnp/ | top_parameter_scan.m / top_parameter_scan.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.129e-11 (dnp_surf) | 0.31× |
| dnp_sol/tppm_dnp/ | tppm_contact_curve.m / tppm_contact_curve.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.825e-13 (contact_curve) | 26.07× |
| dnp_sol/tppm_dnp/ | tppm_field_profile.m / tppm_field_profile.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.976e-11 (field_prof) | 0.41× |
| dnp_sol/tppm_dnp/ | tppm_parameter_scan.m / tppm_parameter_scan.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.432e-11 (dnp_surf) | 0.30× |
| dnp_sol/xix_dnp/ | xix_contact_curve.m / xix_contact_curve.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.538e-13 (contact_curve) | 16.23× |
| dnp_sol/xix_dnp/ | xix_field_profile.m / xix_field_profile.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.751e-11 (field_prof) | 0.38× |
| dnp_sol/xix_dnp/ | xix_parameter_scan.m / xix_parameter_scan.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.808e-11 (dnp_surf) | 0.29× |
| **Total** | **79 examples** | **79 / 79** | **79 / 79** | **79** | **🟢 79 · 🟡 0 · 🔴 0** | **worst 2.107e-07** | **median 0.89× (n=79)** |

## esr_liq_pulsed

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| esr_liq_pulsed/data_import/ | gaussian_import_example.m / gaussian_import_example.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.816e-15 (spectrum) | 13.71× |
| esr_liq_pulsed/data_import/ | orca_import_example.m / orca_import_example.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.913e-15 (spectrum) | 13.09× |
| esr_liq_pulsed/ | endor_benzoquinone.m / endor_benzoquinone.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.071e-13 (spectrum) | 16.35× |
| esr_liq_pulsed/ | endor_methyl.m / endor_methyl.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.061e-14 (spectrum) | 16.01× |
| esr_liq_pulsed/ | endor_nitroxide.m / endor_nitroxide.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.559e-14 (spectrum) | 16.48× |
| esr_liq_pulsed/ | endor_phenyl.m / endor_phenyl.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.566e-15 (spectrum) | 6.23× |
| esr_liq_pulsed/ | pulse_acquire_benzoquinone.m / pulse_acquire_benzoquinone.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.784e-15 (spectrum) | 16.47× |
| esr_liq_pulsed/ | pulse_acquire_biaryl.m / pulse_acquire_biaryl.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.816e-15 (spectrum) | 9.11× |
| esr_liq_pulsed/ | pulse_acquire_chrysene.m / pulse_acquire_chrysene.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.062e-15 (spectrum) | 14.73× |
| esr_liq_pulsed/ | pulse_acquire_methyl.m / pulse_acquire_methyl.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.234e-15 (spectrum) | 16.55× |
| esr_liq_pulsed/ | pulse_acquire_phenyl.m / pulse_acquire_phenyl.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.516e-15 (spectrum) | 16.48× |
| esr_liq_pulsed/ | rapidscan_nitroxide.m / rapidscan_nitroxide.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.974e-14 (spectrum) | 50.00× |
| esr_liq_pulsed/ | relaxation_bisnitroxide.m / relaxation_bisnitroxide.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.073e-15 (spectrum) | 4.51× |
| esr_liq_pulsed/ | relaxation_fremysalt.m / relaxation_fremysalt.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.570e-15 (spectrum) | 16.37× |
| esr_liq_pulsed/ | relaxation_nitroxide.m / relaxation_nitroxide.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.144e-15 (spectrum) | 16.03× |
| esr_liq_pulsed/ | relaxation_parafluoronitrobenzene.m / relaxation_parafluoronitrobenzene.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.835e-14 (spectrum) | 1.89× |
| esr_liq_pulsed/ | relaxation_parafluorotoluene.m / relaxation_parafluorotoluene.py | ✅ | 💾 / ⏱️ | — | blocked · a run did not finish | — | — |
| **Total** | **17 examples** | **17 / 17** | **16 / 16** | **16** | **🟢 16 · 🟡 0 · 🔴 0** | **worst 3.071e-13** | **median 16.02× (n=16)** |

## esr_sol_pulsed

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| esr_sol_pulsed/ | endor_davies_nox_crystal.m / endor_davies_nox_crystal.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.035e-15 (spectrum) | 3.31× |
| esr_sol_pulsed/ | endor_davies_nox_powder.m / endor_davies_nox_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE ⚠️ see note | 3.673e-10 (answer) | 2.03× |
| esr_sol_pulsed/ | endor_mims_bdpa.m / endor_mims_bdpa.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.637e-11 (answer) | 0.99× |
| esr_sol_pulsed/ | endor_mims_echo_bdpa.m / endor_mims_echo_bdpa.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.502e-14 (answer) | 7.33× |
| esr_sol_pulsed/ | endor_mims_nox_powder.m / endor_mims_nox_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.668e-15 (spectrum) | 1.71× |
| esr_sol_pulsed/ | eseem_methyl_crystal.m / eseem_methyl_crystal.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.366e-14 (spectrum) | 14.62× |
| esr_sol_pulsed/ | eseem_nitroxide_crystal.m / eseem_nitroxide_crystal.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.656e-12 (spectrum) | 15.09× |
| esr_sol_pulsed/ | eseem_nitroxide_powder.m / eseem_nitroxide_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.558e-14 (spectrum) | 4.94× |
| esr_sol_pulsed/ | eseem_phenyl_crystal.m / eseem_phenyl_crystal.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.000e-14 (spectrum) | 3.89× |
| esr_sol_pulsed/ | hard_3_pulse_deer_cu.m / hard_3_pulse_deer_cu.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.626e-15 (deer_num_deer_trace) | 10.91× |
| esr_sol_pulsed/ | hard_3_pulse_deer_exchange.m / hard_3_pulse_deer_exchange.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.268e-14 (answer) | 2.91× |
| esr_sol_pulsed/ | hard_3_pulse_deer_gd_1.m / hard_3_pulse_deer_gd_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.504e-14 (deer_deer_trace) | 0.92× |
| esr_sol_pulsed/ | hard_3_pulse_deer_gd_2.m / hard_3_pulse_deer_gd_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.611e-12 (deer_deer_trace) | 0.89× |
| esr_sol_pulsed/ | hard_3_pulse_deer_no.m / hard_3_pulse_deer_no.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.713e-14 (deer_deer_trace) | 1.52× |
| esr_sol_pulsed/ | hard_3_pulse_echo_cu.m / hard_3_pulse_echo_cu.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.628e-14 (echo) | 9.55× |
| esr_sol_pulsed/ | hard_3_pulse_echo_gd.m / hard_3_pulse_echo_gd.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.407e-13 (echo) | 1.87× |
| esr_sol_pulsed/ | hard_3_pulse_echo_no.m / hard_3_pulse_echo_no.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.537e-13 (echo) | 6.74× |
| esr_sol_pulsed/ | holeburn_gd_dota_powder.m / holeburn_gd_dota_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.650e-13 (spectrum_a) | 1.24× |
| esr_sol_pulsed/ | holeburn_nitroxide_powder.m / holeburn_nitroxide_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.269e-15 (spectrum_a) | 0.49× |
| esr_sol_pulsed/ | hpa_gd_dota_powder.m / hpa_gd_dota_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.362e-15 (spectrum) | 1.06× |
| esr_sol_pulsed/ | hpa_nitroxide_powder.m / hpa_nitroxide_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.525e-16 (spectrum) | 4.39× |
| esr_sol_pulsed/ | hpa_triplet.m / hpa_triplet.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.122e-15 (spectrum) | 1.32× |
| esr_sol_pulsed/ | hyscore_nitroxide_powder.m / hyscore_nitroxide_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.194e-14 (spectrum) | 5.95× |
| esr_sol_pulsed/ | mas_diamond_p1.m / mas_diamond_p1.py | ✅ | — / — | — | pending | — | — |
| esr_sol_pulsed/ | oop_eseem_photosystem_1.m / oop_eseem_photosystem_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.617e-16 (fid) | 7.68× |
| esr_sol_pulsed/ | ridme_cu_nitroxide.m / ridme_cu_nitroxide.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE ⚠️ see note | 8.310e-06 (answer_ridme_trace_imag) | 3.67× |
| esr_sol_pulsed/ | sifter_nitroxide_powder.m / sifter_nitroxide_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.536e-16 (fid) | 1.92× |
| esr_sol_pulsed/ | soft_3_pulse_deer_2e.m / soft_3_pulse_deer_2e.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.111e-12 (deer_echoes_1) | 2.80× |
| esr_sol_pulsed/ | soft_3_pulse_deer_3e.m / soft_3_pulse_deer_3e.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.365e-11 (deer_echoes_1) | 1.27× |
| esr_sol_pulsed/ | soft_4_pulse_deer_2e.m / soft_4_pulse_deer_2e.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.327e-12 (deer_echoes_1) | 2.75× |
| esr_sol_pulsed/ | soft_4_pulse_deer_3e.m / soft_4_pulse_deer_3e.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.545e-11 (deer_echoes_1) | 1.28× |
| esr_sol_pulsed/ | spa_gd_dota_powder.m / spa_gd_dota_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.230e-11 (spectrum) | 1.02× |
| esr_sol_pulsed/ | spa_nitroxide_powder.m / spa_nitroxide_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.251e-15 (spectrum) | 5.17× |
| **Total** | **33 examples** | **33 / 33** | **32 / 32** | **32** | **🟢 31 · 🟡 1 · 🔴 0** | **worst 8.310e-06** | **median 2.77× (n=32)** |

## esr_sol_swept

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| esr_sol_swept/ | fieldsweep_gd_dota.m / fieldsweep_gd_dota.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.098e-09 (spec) | 0.36× |
| esr_sol_swept/ | fieldsweep_nitroxide.m / fieldsweep_nitroxide.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.274e-11 (spec) | 0.75× |
| esr_sol_swept/ | fieldsweep_porphyrin.m / fieldsweep_porphyrin.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 8.337e-03 (spec) | 0.35× |
| esr_sol_swept/ | fieldsweep_triplet.m / fieldsweep_triplet.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.983e-10 (spec) | 0.38× |
| esr_sol_swept/ | temperature_gd_dota.m / temperature_gd_dota.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.570e-10 (spec) | 0.24× |
| **Total** | **5 examples** | **5 / 5** | **5 / 5** | **5** | **🟢 4 · 🟡 0 · 🔴 1** | **worst 8.337e-03** | **median 0.36× (n=5)** |

## extremes

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| extremes/ | difluoroheptane.m / difluoroheptane.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.537e-14 (spectrum) | 0.76× |
| extremes/ | fluoroisooctane.m / fluoroisooctane.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.829e-08 (spectrum) | 1.21× |
| extremes/ | high_symmetry_1.m / high_symmetry_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.140e-13 (spectrum) | 1.63× |
| extremes/ | high_symmetry_2.m / high_symmetry_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.091e-13 (spectrum) | 1.04× |
| extremes/ | perfluoropyrene.m / perfluoropyrene.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.127e-15 (spectrum) | 2.13× |
| extremes/ | ph_enc_3d_highres.m / ph_enc_3d_highres.py | ✅ | ⏱️ / ❌ | — | blocked · a run did not finish | — | — |
| extremes/ | phosphorus_cluster.m / phosphorus_cluster.py | ✅ | ⏱️ / ⏱️ | — | blocked · a run did not finish | — | — |
| **Total** | **7 examples** | **7 / 7** | **5 / 5** | **5** | **🟢 5 · 🟡 0 · 🔴 0** | **worst 2.829e-08** | **median 1.21× (n=5)** |

## fitting

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| fitting/fluoroalkanes/ | anti_difluorobutane.m / anti_difluorobutane.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE | 4.083e-05 (answer) | 2.03× |
| fitting/fluoroalkanes/ | anti_difluoroheptane.m / anti_difluoroheptane.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE | 2.274e-05 (answer) | 3.08× |
| fitting/fluoroalkanes/ | anti_difluoropentane.m / anti_difluoropentane.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE | 6.037e-06 (answer) | 2.68× |
| fitting/fluoroalkanes/ | difluoropropane.m / difluoropropane.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.919e-07 (answer) | 0.51× |
| fitting/fluoroalkanes/ | fluorobutane.m / fluorobutane.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE | 3.254e-05 (answer) | 2.28× |
| fitting/fluoroalkanes/ | syn_difluorobutane.m / syn_difluorobutane.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE | 2.243e-05 (answer) | 1.97× |
| fitting/fluoroalkanes/ | syn_difluoroheptane.m / syn_difluoroheptane.py | ✅ | ⏱️ / ✅ | Python only | blocked · a run did not finish | — | — |
| fitting/fluoroalkanes/ | syn_difluoropentane.m / syn_difluoropentane.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE | 2.784e-06 (answer) | 3.13× |
| fitting/ | fumarate_global.m / fumarate_global.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (answer) | 2.41× |
| fitting/ | maleate_global.m / maleate_global.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (answer) | 2.63× |
| fitting/nmr_kinetics/ | glucose_exsy_a.m / glucose_exsy_a.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (answer) | 3.25× |
| fitting/nmr_kinetics/ | glucose_exsy_b.m / glucose_exsy_b.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (answer) | 5.58× |
| fitting/nmr_rdc/ | saupe_example.m / saupe_example.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.455e-15 (rdc_theo) | 11.63× |
| **Total** | **13 examples** | **13 / 13** | **12 / 13** | **12** | **🟢 6 · 🟡 6 · 🔴 0** | **worst 4.083e-05** | **median 2.66× (n=12)** |

## fundamentals

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| fundamentals/clebsch_gordan/ | cg_test_large.m / cg_test_large.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (difference) | 5.62× |
| fundamentals/clebsch_gordan/ | cg_test_small.m / cg_test_small.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (difference) | 6.88× |
| fundamentals/convention_tests/ | blinv_test.m / blinv_test.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.31× |
| fundamentals/convention_tests/ | euler_sup_test.m / euler_sup_test.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.33× |
| fundamentals/convention_tests/ | invariants.m / invariants.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 6.84× |
| fundamentals/convention_tests/ | nqi_test.m / nqi_test.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 110.04× |
| fundamentals/convention_tests/ | rotations_1.m / rotations_1.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.58× |
| fundamentals/convention_tests/ | rotations_2.m / rotations_2.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 100.08× |
| fundamentals/convention_tests/ | spsk_test.m / spsk_test.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.58× |
| fundamentals/convention_tests/ | stevens_test.m / stevens_test.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.262e-13 (O_6_0_Spinach) | 0.42× |
| fundamentals/convention_tests/ | tensors.m / tensors.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.47× |
| fundamentals/ | correlation_function_1.m / correlation_function_1.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.42× |
| fundamentals/ | correlation_function_2.m / correlation_function_2.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.54× |
| fundamentals/ | correlation_function_3.m / correlation_function_3.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.55× |
| fundamentals/ | correlation_function_4.m / correlation_function_4.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.30× |
| fundamentals/ | correlation_function_5.m / correlation_function_5.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.50× |
| fundamentals/derivative_tests/ | auxmat_test.m / auxmat_test.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.90× |
| fundamentals/derivative_tests/ | difdiff_bs_rect.m / difdiff_bs_rect.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 9.27× |
| fundamentals/derivative_tests/ | dirdiff_1.m / dirdiff_1.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 26.16× |
| fundamentals/derivative_tests/ | dirdiff_2.m / dirdiff_2.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 25.92× |
| fundamentals/derivative_tests/ | dirdiff_3_rect.m / dirdiff_3_rect.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 14.05× |
| fundamentals/derivative_tests/ | dirdiff_3_trap.m / dirdiff_3_trap.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 10.84× |
| fundamentals/derivative_tests/ | dirdiff_4_rect.m / dirdiff_4_rect.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 12.79× |
| fundamentals/derivative_tests/ | dirdiff_4_trap.m / dirdiff_4_trap.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 8.44× |
| fundamentals/derivative_tests/ | dirdiff_5_rect.m / dirdiff_5_rect.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 5.75× |
| fundamentals/derivative_tests/ | dirdiff_6_rect.m / dirdiff_6_rect.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 7.55× |
| fundamentals/derivative_tests/ | dirdiff_7_rect.m / dirdiff_7_rect.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 11.00× |
| fundamentals/derivative_tests/ | dirdiff_8_rect.m / dirdiff_8_rect.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 4.41× |
| fundamentals/exchange_coupling/ | yamaguchi.m / yamaguchi.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (J) | 2.61× |
| fundamentals/ | high_spin_system_1.m / high_spin_system_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.367e-14 (spectrum) | 20.19× |
| fundamentals/ | mas_fplanck_powder.m / mas_fplanck_powder.py | ✅ | — / — | — | pending | — | — |
| fundamentals/ | mas_fplanck_slices.m / mas_fplanck_slices.py | ✅ | — / — | — | pending | — | — |
| fundamentals/nuclear_structure/ | woods_saxon.m / woods_saxon.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.199e-14 (E) | 0.41× |
| fundamentals/ | nutation_dist_test.m / nutation_dist_test.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 24.84× |
| fundamentals/operator_tests/ | commutation_1.m / commutation_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (Lm) | 89.29× |
| fundamentals/operator_tests/ | commutation_2.m / commutation_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.208e-14 (Lp) | 80.12× |
| fundamentals/operator_tests/ | commutation_3.m / commutation_3.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.208e-14 (Up) | 75.60× |
| fundamentals/operator_tests/ | commutation_4.m / commutation_4.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.956e-15 (CTm) | 56.67× |
| fundamentals/operator_tests/ | commutation_5.m / commutation_5.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.48× |
| fundamentals/operator_tests/ | commutation_6.m / commutation_6.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.220e-16 (C_rec) | 0.47× |
| fundamentals/operator_tests/ | commutation_7.m / commutation_7.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.324e-16 (P_rec) | 61.06× |
| fundamentals/operator_tests/ | commutation_8.m / commutation_8.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (O_10) | 0.53× |
| fundamentals/operator_tests/ | expansions.m / expansions.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.42× |
| fundamentals/ | paramag_test.m / paramag_test.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 1.71× |
| fundamentals/ | perturb_theory.m / perturb_theory.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 1.12× |
| fundamentals/ | pfg_test_1.m / pfg_test_1.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 54.00× |
| fundamentals/ | pfg_test_2.m / pfg_test_2.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 6.46× |
| fundamentals/quadratures/ | aht_benchmark.m / aht_benchmark.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.742e-13 (error) | 16.04× |
| fundamentals/quadratures/ | expmint2_test.m / expmint2_test.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 31.98× |
| fundamentals/quadratures/ | grid_diagrams.m / grid_diagrams.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (betas) | 1.40× |
| fundamentals/quadratures/ | grid_leb_vs_etc.m / grid_leb_vs_etc.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.717e-15 (perf_igl) | 1.19× |
| fundamentals/quadratures/ | grid_quality.m / grid_quality.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.182e-15 (grid_profile) | 0.33× |
| fundamentals/quadratures/ | mas_benchmark.m / mas_benchmark.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.469e-12 (error) | 33.44× |
| fundamentals/quadratures/ | product_quadratures_1.m / product_quadratures_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.532e-14 (bench) | 3.61× |
| fundamentals/quadratures/ | product_quadratures_2.m / product_quadratures_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.156e-14 (bench) | 2.58× |
| fundamentals/ | ramsey_shifts.m / ramsey_shifts.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.901e-16 (ph_n) | 26.78× |
| fundamentals/ | roof_effect.m / roof_effect.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.193e-15 (spectrum) | 42.79× |
| fundamentals/ | spin_lock.m / spin_lock.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.772e-15 (answer) | 160.63× |
| fundamentals/ | state_spaces_1.m / state_spaces_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.576e-11 (traj) | 2.92× |
| fundamentals/ | state_spaces_2.m / state_spaces_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.638e-14 (traj) | 1.73× |
| fundamentals/ | state_spaces_3.m / state_spaces_3.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 3.28× |
| fundamentals/ | state_spaces_4.m / state_spaces_4.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.880e-16 (traj) | 1.36× |
| fundamentals/state_tests/ | normalization_1.m / normalization_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.814e-16 (Uz) | 157.46× |
| fundamentals/state_tests/ | normalization_2.m / normalization_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.692e-16 (norms) | 157.63× |
| fundamentals/state_tests/ | state_consistency_1.m / state_consistency_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (U) | 0.55× |
| fundamentals/state_tests/ | state_consistency_2.m / state_consistency_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.772e-16 (Op_3) | 8.59× |
| fundamentals/state_tests/ | state_consistency_3.m / state_consistency_3.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.665e-16 (Q_2) | 65.83× |
| fundamentals/state_tests/ | thermal_equilibrium_1.m / thermal_equilibrium_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.546e-16 (eq_mags_spinach) | 59.33× |
| fundamentals/state_tests/ | thermal_equilibrium_2.m / thermal_equilibrium_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.185e-15 (rho_2) | 0.66× |
| fundamentals/state_tests/ | thermal_equilibrium_3.m / thermal_equilibrium_3.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.942e-14 (expt_a_textbook) | 123.38× |
| fundamentals/state_tests/ | thermal_equilibrium_4.m / thermal_equilibrium_4.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.218e-16 (rho_eq) | 83.95× |
| fundamentals/state_tests/ | thermal_equilibrium_5.m / thermal_equilibrium_5.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.924e-11 (traj_4) | 36.33× |
| fundamentals/ | strong_coupling.m / strong_coupling.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.723e-15 (spectrum) | 27.41× |
| fundamentals/ | symmetry_1.m / symmetry_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.586e-17 (H) | 50.12× |
| fundamentals/ | symmetry_2.m / symmetry_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.538e-14 (spectrum) | 2.74× |
| fundamentals/ | symmetry_3.m / symmetry_3.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.952e-14 (spectrum) | 14.22× |
| fundamentals/ | symmetry_4.m / symmetry_4.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (H) | 88.55× |
| fundamentals/tensor_structures/ | amensolve_test_1.m / amensolve_test_1.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.95× |
| fundamentals/tensor_structures/ | amensum_test_1.m / amensum_test_1.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 1.52× |
| fundamentals/tensor_structures/ | kronm_test_1.m / kronm_test_1.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.34× |
| fundamentals/tensor_structures/ | polyadic_test_1.m / polyadic_test_1.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 38.46× |
| fundamentals/tensor_structures/ | polyadic_test_2.m / polyadic_test_2.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.42× |
| fundamentals/tensor_structures/ | ttrain_test_1.m / ttrain_test_1.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.65× |
| **Total** | **83 examples** | **83 / 83** | **81 / 81** | **41** | **🟢 41 · 🟡 0 · 🔴 0** | **worst 6.924e-11** | **median 6.46× (n=81)** |

## giant_spin

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| giant_spin/case_studies/ho_twelfth_rank/ | dimer_exchange_types.m / dimer_exchange_types.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.717e-12 (answers_4_obs) | 4.34× |
| giant_spin/case_studies/ho_twelfth_rank/ | ho_pzdo4_powder.m / ho_pzdo4_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE ⚠️ see note | 2.436e-10 (m_avg) | 0.31× |
| giant_spin/case_studies/ho_twelfth_rank/ | ho_pzdo4_profiles.m / ho_pzdo4_profiles.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE ⚠️ see note | 7.878e-09 (answers_1_obs) | 1.37× |
| giant_spin/case_studies/ho_twelfth_rank/ | mn3_trimer_levels.m / mn3_trimer_levels.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.193e-14 (levels_2) | 23.39× |
| giant_spin/case_studies/ho_twelfth_rank/ | mn3_trimer_magn.m / mn3_trimer_magn.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE ⚠️ see note | 3.384e-06 (answers_2_obs) | 5.17× |
| giant_spin/ | dy_lft_single_1.m / dy_lft_single_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.756e-14 (D) | 37.37× |
| giant_spin/ | dy_lft_single_2.m / dy_lft_single_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.679e-15 (level_energies) | 52.24× |
| giant_spin/ | lanthanide_powder.m / lanthanide_powder.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.264e-10 (spec) | 0.35× |
| giant_spin/ | lanthanide_redfield.m / lanthanide_redfield.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.254e-16 (T2) | 30.04× |
| giant_spin/ | nuclear_relaxation_1.m / nuclear_relaxation_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.134e-16 (R_rlx) | 0.38× |
| giant_spin/ | quartet_levels.m / quartet_levels.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.308e-16 (level_energies) | 55.59× |
| giant_spin/ | quartet_magn.m / quartet_magn.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.318e-15 (z_magn) | 49.66× |
| giant_spin/ | triple_dy_eqmag_field.m / triple_dy_eqmag_field.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.737e-12 (Mz) | 1.02× |
| giant_spin/ | triple_dy_eqmag_temp.m / triple_dy_eqmag_temp.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.595e-14 (chi_theo) | 0.92× |
| giant_spin/ | triple_dy_levels.m / triple_dy_levels.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.628e-14 (level_energies) | 17.14× |
| giant_spin/ | triple_dy_magn.m / triple_dy_magn.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 1.377e-02 (z_magn) | 1.67× |
| giant_spin/ | triple_tb_eqmag_field.m / triple_tb_eqmag_field.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.329e-13 (Mz) | 1.07× |
| giant_spin/ | triple_tb_eqmag_temp.m / triple_tb_eqmag_temp.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.416e-11 (chi_theo) | 1.02× |
| **Total** | **18 examples** | **18 / 18** | **18 / 18** | **18** | **🟢 16 · 🟡 1 · 🔴 1** | **worst 1.377e-02** | **median 3.00× (n=18)** |

## imaging

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| imaging/ | bright_fat_effect_cpmg.m / bright_fat_effect_cpmg.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.473e-15 (mri) | 1.05× |
| imaging/ | bright_fat_effect_udd.m / bright_fat_effect_udd.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.332e-15 (mri) | 0.87× |
| imaging/ | diffusion_weighted_2d.m / diffusion_weighted_2d.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.965e-13 (mri) | 2.08× |
| imaging/ | diffusion_weighted_epi_2d.m / diffusion_weighted_epi_2d.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.581e-14 (mri) | 5.34× |
| imaging/ | diffusion_weighted_epi_3d.m / diffusion_weighted_epi_3d.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.148e-10 (mri) | 0.92× |
| imaging/ | dpfgse_signal_select.m / dpfgse_signal_select.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.763e-15 (spectrum) | 3.11× |
| imaging/ | dpfgse_signal_suppress.m / dpfgse_signal_suppress.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.625e-15 (spectrum) | 2.26× |
| imaging/ | echo_planar_2d.m / echo_planar_2d.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.479e-15 (mri) | 11.10× |
| imaging/ | echo_planar_3d.m / echo_planar_3d.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.309e-14 (mri) | 1.13× |
| imaging/ | fast_echo_2d.m / fast_echo_2d.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.500e-14 (mri) | 3.02× |
| imaging/ | gradient_echo_1d.m / gradient_echo_1d.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.191e-15 (echo) | 50.79× |
| imaging/ | gradient_image_1d.m / gradient_image_1d.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.799e-14 (mri) | 14.96× |
| imaging/ | phase_encoding_2d.m / phase_encoding_2d.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.275e-14 (mri) | 8.37× |
| imaging/ | phase_encoding_3d.m / phase_encoding_3d.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.894e-12 (mri) | 1.14× |
| imaging/ | press_1d_example.m / press_1d_example.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.038e-15 (phan) | 11.39× |
| imaging/ | press_2d_example.m / press_2d_example.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.050e-14 (spec) | 1.85× |
| imaging/ | press_3d_example.m / press_3d_example.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT ⚠️ see note | 2.799e-15 (phan) | 0.53× |
| imaging/ | slice_select_1d_shaped.m / slice_select_1d_shaped.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.216e-15 (mri) | 13.19× |
| imaging/ | slice_select_1d_square.m / slice_select_1d_square.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.296e-14 (mri) | 14.29× |
| imaging/ | spin_echo_1d.m / spin_echo_1d.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.815e-15 (echo) | 50.29× |
| imaging/ | spiral_2d.m / spiral_2d.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 1.898e-02 (mri) | 6.04× |
| **Total** | **21 examples** | **21 / 21** | **21 / 21** | **21** | **🟢 20 · 🟡 0 · 🔴 1** | **worst 1.898e-02** | **median 3.11× (n=21)** |

## karplus_curves

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| karplus_curves/ | leu_chi_fit.m / leu_chi_fit.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.295e-14 (C) | 44.63× |
| karplus_curves/ | tyr_chi_fit.m / tyr_chi_fit.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.300e-15 (C) | 43.29× |
| **Total** | **2 examples** | **2 / 2** | **2 / 2** | **2** | **🟢 2 · 🟡 0 · 🔴 0** | **worst 1.295e-14** | **median 43.96× (n=2)** |

## kinetics

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| kinetics/ | aziridine_exsy_1.m / aziridine_exsy_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.293e-12 (spectrum) | 1.31× |
| kinetics/ | aziridine_exsy_2.m / aziridine_exsy_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.478e-09 (spectrum) | 0.58× |
| kinetics/ | exchange_asymmetric.m / exchange_asymmetric.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.135e-16 (spectrum) | 15.06× |
| kinetics/ | exchange_symmetric.m / exchange_symmetric.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.477e-16 (spectrum) | 15.05× |
| kinetics/ | flux_asymmetric.m / flux_asymmetric.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.135e-16 (spectrum) | 15.07× |
| kinetics/ | flux_symmetric.m / flux_symmetric.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.477e-16 (spectrum) | 15.06× |
| kinetics/ | frydman_pump_a.m / frydman_pump_a.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.064e-14 (Hz) | 29.71× |
| kinetics/ | frydman_pump_b.m / frydman_pump_b.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.855e-12 (Nx) | 7.09× |
| kinetics/ | glucose_exsy_a.m / glucose_exsy_a.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.894e-15 (expt_spec) | 7.26× |
| kinetics/ | glucose_exsy_b.m / glucose_exsy_b.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.528e-14 (spectrum) | 15.01× |
| kinetics/ | mas_exchange_1.m / mas_exchange_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.101e-16 (spectrum) | 8.24× |
| kinetics/nonlinear/ | diels_alder_spec.m / diels_alder_spec.py | ✅ | ❌ / ✅ | Python only | blocked · a run did not finish | — | — |
| kinetics/nonlinear/ | diels_alder_zmag.m / diels_alder_zmag.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.102e-15 (traj) | 5.15× |
| kinetics/ | relayed_hyperpol.m / relayed_hyperpol.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.076e-12 (result) | 6.44× |
| kinetics/ | uf6_collisions.m / uf6_collisions.py | ✅ | — / — | — | pending | — | — |
| **Total** | **15 examples** | **15 / 15** | **13 / 14** | **13** | **🟢 13 · 🟡 0 · 🔴 0** | **worst 1.478e-09** | **median 8.24× (n=13)** |

## liquid_crystals

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| liquid_crystals/ | rdc_fourspin.m / rdc_fourspin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.230e-15 (spectrum) | 51.40× |
| liquid_crystals/ | rdc_twospin.m / rdc_twospin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.038e-15 (spectrum) | 73.91× |
| **Total** | **2 examples** | **2 / 2** | **2 / 2** | **2** | **🟢 2 · 🟡 0 · 🔴 0** | **worst 9.230e-15** | **median 62.66× (n=2)** |

## microfluidics

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| microfluidics/ | plain_diff.m / plain_diff.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.426e-07 (conc) | 8.87× |
| microfluidics/ | plain_flow.m / plain_flow.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.934e-07 (conc) | 7.88× |
| microfluidics/ | plain_nmr.m / plain_nmr.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.263e-14 (spectrum) | 1.20× |
| microfluidics/ | plain_reaction.m / plain_reaction.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.776e-16 (time_axis) | 97.52× |
| microfluidics/ | reacting_flow.m / reacting_flow.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.162e-07 (conc) | 7.71× |
| microfluidics/ | reacting_flow_nmr.m / reacting_flow_nmr.py | ✅ | 💾 / 💾 | — | blocked · a run did not finish | — | — |
| microfluidics/ | reacting_nmr.m / reacting_nmr.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.197e-12 (specs) | 1.01× |
| microfluidics/ | show_mesh.m / show_mesh.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.406e-07 (mesh_vor_weights) | 20.71× |
| **Total** | **8 examples** | **8 / 8** | **7 / 7** | **7** | **🟢 7 · 🟡 0 · 🔴 0** | **worst 4.426e-07** | **median 7.88× (n=7)** |

## nmr_diffusion

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| nmr_diffusion/ | diffusion_test_1.m / diffusion_test_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.849e-14 (traj) | 14.86× |
| nmr_diffusion/ | diffusion_test_2a.m / diffusion_test_2a.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.885e-15 (traj) | 1.69× |
| nmr_diffusion/ | diffusion_test_2b.m / diffusion_test_2b.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (traj) | 3.89× |
| nmr_diffusion/ | diffusion_test_2c.m / diffusion_test_2c.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.364e-14 (traj) | 1.41× |
| nmr_diffusion/ | flow_test_1a.m / flow_test_1a.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.025e-15 (traj) | 15.21× |
| nmr_diffusion/ | flow_test_1b.m / flow_test_1b.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.165e-15 (traj) | 15.57× |
| nmr_diffusion/ | flow_test_2.m / flow_test_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.551e-15 (traj) | 1.76× |
| nmr_diffusion/ | flow_test_3.m / flow_test_3.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.663e-15 (traj) | 0.25× |
| nmr_diffusion/ | slosh_test_1.m / slosh_test_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.617e-14 (psi) | 3.09× |
| nmr_diffusion/ | slosh_test_2.m / slosh_test_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.484e-13 (psi) | 2.93× |
| **Total** | **10 examples** | **10 / 10** | **10 / 10** | **10** | **🟢 10 · 🟡 0 · 🔴 0** | **worst 1.484e-13** | **median 3.01× (n=10)** |

## nmr_liquids

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| nmr_liquids/ | clip_hsqc_camphor.m / clip_hsqc_camphor.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.401e-15 (spectrum) | 6.56× |
| nmr_liquids/ | clip_hsqc_sucrose.m / clip_hsqc_sucrose.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.289e-15 (spectrum) | 6.12× |
| nmr_liquids/ | coloc_test.m / coloc_test.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.219e-14 (spec) | 28.97× |
| nmr_liquids/ | cosy45_rotenone.m / cosy45_rotenone.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.924e-16 (spectrum) | 15.94× |
| nmr_liquids/ | cosy90_derome.m / cosy90_derome.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.916e-13 (spectrum) | 22.35× |
| nmr_liquids/ | cosy90_rotenone.m / cosy90_rotenone.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.003e-16 (spectrum) | 13.11× |
| nmr_liquids/ | cosy90_strychnine.m / cosy90_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.515e-14 (spectrum) | 1.63× |
| nmr_liquids/ | cosy90_sucrose.m / cosy90_sucrose.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.578e-16 (spectrum) | 12.30× |
| nmr_liquids/ | crazed_test.m / crazed_test.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.620e-14 (spectrum) | 27.11× |
| nmr_liquids/ | ct_cosy_2spins.m / ct_cosy_2spins.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.943e-14 (spectrum) | 16.48× |
| nmr_liquids/ | ct_cosy_rotenone.m / ct_cosy_rotenone.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.978e-14 (spectrum) | 5.06× |
| nmr_liquids/ | ct_cosy_three_spin.m / ct_cosy_three_spin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.047e-14 (spectrum) | 27.32× |
| nmr_liquids/ | ct_hsqc_2spins.m / ct_hsqc_2spins.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.508e-15 (spectrum) | 39.41× |
| nmr_liquids/ | ct_hsqc_strychnine.m / ct_hsqc_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.459e-10 (spectrum) | 1.08× |
| nmr_liquids/ | ct_hsqc_sucrose.m / ct_hsqc_sucrose.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.498e-09 (spectrum) | 2.41× |
| nmr_liquids/ | dept_strychnine.m / dept_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.149e-13 (spectrum) | 1.10× |
| nmr_liquids/ | deptq_strychnine.m / deptq_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.951e-14 (spectrum) | 1.14× |
| nmr_liquids/ | dqf_cosy_strychnine.m / dqf_cosy_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.486e-14 (spectrum) | 1.20× |
| nmr_liquids/ | dqf_cosy_sucrose.m / dqf_cosy_sucrose.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.154e-16 (spectrum) | 9.86× |
| nmr_liquids/ | ecosy_strychnine.m / ecosy_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.569e-14 (spectrum) | 1.08× |
| nmr_liquids/ | gcosy90_strychnine.m / gcosy90_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.816e-14 (spectrum) | 0.82× |
| nmr_liquids/ | hetcor_strychnine.m / hetcor_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.881e-14 (spectrum) | 1.47× |
| nmr_liquids/ | hetcor_sucrose.m / hetcor_sucrose.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.934e-14 (spectrum) | 6.24× |
| nmr_liquids/ | hmbc_camphor.m / hmbc_camphor.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.340e-14 (spectrum) | 9.08× |
| nmr_liquids/ | hmbc_cyprinol.m / hmbc_cyprinol.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.267e-14 (spectrum) | 4.60× |
| nmr_liquids/ | hmbc_sucrose.m / hmbc_sucrose.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.004e-14 (spectrum) | 7.90× |
| nmr_liquids/ | hmqc_cyprinol.m / hmqc_cyprinol.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.821e-14 (spectrum) | 6.25× |
| nmr_liquids/ | hmqc_strychnine.m / hmqc_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.968e-14 (spectrum) | 1.48× |
| nmr_liquids/ | hmqc_sucrose.m / hmqc_sucrose.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.426e-14 (spectrum) | 6.10× |
| nmr_liquids/ | hoesy_camphor.m / hoesy_camphor.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.547e-16 (spectrum) | 0.77× |
| nmr_liquids/ | hoesy_ftyr_a.m / hoesy_ftyr_a.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.359e-14 (spectrum) | 7.15× |
| nmr_liquids/ | hoesy_ftyr_b.m / hoesy_ftyr_b.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.182e-13 (spectrum) | 6.94× |
| nmr_liquids/ | hoesy_strychnine.m / hoesy_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.379e-15 (spectrum) | 0.64× |
| nmr_liquids/ | hsqc_cyprinol.m / hsqc_cyprinol.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.065e-14 (spectrum) | 4.67× |
| nmr_liquids/ | hsqc_strychnine.m / hsqc_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.304e-14 (spectrum) | 2.15× |
| nmr_liquids/ | hsqc_sucrose.m / hsqc_sucrose.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.043e-15 (spectrum) | 5.77× |
| nmr_liquids/ | inad_cyprinol.m / inad_cyprinol.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.922e-13 (spectrum) | 4.45× |
| nmr_liquids/ | inad_sucrose.m / inad_sucrose.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.391e-13 (spectrum) | 24.56× |
| nmr_liquids/ | inad_three_spin.m / inad_three_spin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.518e-13 (spectrum) | 60.41× |
| nmr_liquids/ | inad_three_spin_2d.m / inad_three_spin_2d.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.126e-13 (spectrum) | 21.31× |
| nmr_liquids/ | inept_strychnine.m / inept_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.669e-12 (spectrum) | 1.20× |
| nmr_liquids/ | inv_rec_strychnine.m / inv_rec_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.475e-13 (spectra) | 1.83× |
| nmr_liquids/ | mqs_propanol.m / mqs_propanol.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.820e-12 (spectrum) | 1.90× |
| nmr_liquids/ | mqs_six_spin.m / mqs_six_spin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.656e-15 (spectrum_conv) | 2.82× |
| nmr_liquids/ | noe_four_spin.m / noe_four_spin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.577e-13 (spectrum) | 41.58× |
| nmr_liquids/ | noe_strychnine.m / noe_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.868e-15 (spectrum) | 0.80× |
| nmr_liquids/ | noe_two_spin_het.m / noe_two_spin_het.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.542e-15 (answer) | 71.50× |
| nmr_liquids/ | noe_two_spin_hom.m / noe_two_spin_hom.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.205e-14 (answer) | 61.27× |
| nmr_liquids/ | noe_zq_beats.m / noe_zq_beats.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.402e-14 (answer) | 61.31× |
| nmr_liquids/ | noesy_methanol.m / noesy_methanol.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.578e-15 (spectrum) | 28.44× |
| nmr_liquids/ | noesy_strychnine.m / noesy_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.340e-12 (spectrum) | 0.94× |
| nmr_liquids/ | noesy_sucrose.m / noesy_sucrose.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.770e-13 (spectrum) | 1.57× |
| nmr_liquids/ | pa_difluoroheptane_anti.m / pa_difluoroheptane_anti.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.500e-15 (spectrum) | 0.75× |
| nmr_liquids/ | pa_difluoroheptane_syn.m / pa_difluoroheptane_syn.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.892e-15 (spectrum) | 1.20× |
| nmr_liquids/ | pa_menthol.m / pa_menthol.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.239e-14 (spectrum) | 2.74× |
| nmr_liquids/ | pa_naphtopyranone.m / pa_naphtopyranone.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.299e-14 (spectrum) | 52.23× |
| nmr_liquids/ | pa_rotenone.m / pa_rotenone.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.160e-15 (spectrum) | 10.13× |
| nmr_liquids/ | pa_strychnine.m / pa_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.616e-12 (spectrum) | 3.15× |
| nmr_liquids/ | pa_styrene.m / pa_styrene.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.740e-15 (spectrum) | 1.91× |
| nmr_liquids/ | pa_sucrose.m / pa_sucrose.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.838e-14 (spectrum) | 7.68× |
| nmr_liquids/ | pansy_dual_ch.m / pansy_dual_ch.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.279e-14 (spec_b) | 9.64× |
| nmr_liquids/ | pansy_triple_ch.m / pansy_triple_ch.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.514e-14 (spec_c) | 17.17× |
| nmr_liquids/ | roesy_strychnine.m / roesy_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.524e-13 (spectrum) | 1.33× |
| nmr_liquids/ | roesy_sucrose.m / roesy_sucrose.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.674e-11 (spectrum) | 1.37× |
| nmr_liquids/ | sat_rec_strychnine.m / sat_rec_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.496e-14 (spectra) | 1.98× |
| nmr_liquids/ | tocsy_sucrose.m / tocsy_sucrose.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.397e-12 (spectrum) | 5.40× |
| **Total** | **66 examples** | **66 / 66** | **66 / 66** | **66** | **🟢 66 · 🟡 0 · 🔴 0** | **worst 4.498e-09** | **median 5.58× (n=66)** |

## nmr_metabol

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| nmr_metabol/ | molecule_a.m / molecule_a.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.805e-14 (spectrum) | 41.54× |
| nmr_metabol/ | molecule_b.m / molecule_b.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.496e-13 (spectrum) | 36.93× |
| nmr_metabol/ | molecule_c.m / molecule_c.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.780e-14 (spectrum) | 20.06× |
| **Total** | **3 examples** | **3 / 3** | **3 / 3** | **3** | **🟢 3 · 🟡 0 · 🔴 0** | **worst 1.496e-13** | **median 36.93× (n=3)** |

## nmr_nucleic

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| nmr_nucleic/expt_data/ | rna_noesy_expt.m / rna_noesy_expt.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (spec_expt) | 3.86× |
| nmr_nucleic/ | rna_hsqc_theo.m / rna_hsqc_theo.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.119e-14 (spectrum) | 1.39× |
| nmr_nucleic/ | rna_noesy_theo.m / rna_noesy_theo.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.678e-12 (spec) | 0.60× |
| **Total** | **3 examples** | **3 / 3** | **3 / 3** | **3** | **🟢 3 · 🟡 0 · 🔴 0** | **worst 1.678e-12** | **median 1.39× (n=3)** |

## nmr_overtone

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| nmr_overtone/ | cpmas_glycine_accum.m / cpmas_glycine_accum.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.083e-10 (spectrum) | 0.96× |
| nmr_overtone/ | cpmas_glycine_match_1.m / cpmas_glycine_match_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.310e-10 (spectrum) | 0.93× |
| nmr_overtone/ | cpmas_glycine_match_2.m / cpmas_glycine_match_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.776e-10 (intensities) | 1.25× |
| nmr_overtone/ | cpmas_glycine_simple.m / cpmas_glycine_simple.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.588e-10 (spectrum) | 0.94× |
| nmr_overtone/ | cpmas_valine_accum.m / cpmas_valine_accum.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.783e-10 (spectrum) | 1.06× |
| nmr_overtone/ | cpmas_valine_match_1.m / cpmas_valine_match_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.720e-10 (spectrum) | 0.95× |
| nmr_overtone/ | cpmas_valine_match_2.m / cpmas_valine_match_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 7.022e-11 (intensities) | 1.09× |
| nmr_overtone/ | cpmas_valine_simple.m / cpmas_valine_simple.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.890e-11 (spectrum) | 1.02× |
| nmr_overtone/ | dante_glycine.m / dante_glycine.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.614e-10 (spectrum) | 1.61× |
| nmr_overtone/ | dor_glycine.m / dor_glycine.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 8.841e-10 (spectrum) | 0.69× |
| nmr_overtone/ | mas_boron_1.m / mas_boron_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.385e-09 (spectrum) | 0.47× |
| nmr_overtone/ | mas_boron_2.m / mas_boron_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.344e-09 (spectrum) | 0.80× |
| nmr_overtone/ | mas_boron_3.m / mas_boron_3.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 9.694e-12 (spectrum) | 0.59× |
| nmr_overtone/ | mas_glycine_1.m / mas_glycine_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.436e-10 (spectrum) | 1.59× |
| nmr_overtone/ | mas_valine_1.m / mas_valine_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.558e-11 (spectrum) | 1.57× |
| nmr_overtone/ | mas_valine_2.m / mas_valine_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.465e-11 (spectrum) | 1.56× |
| nmr_overtone/ | powder_glycine_1.m / powder_glycine_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.525e-10 (spectrum) | 0.71× |
| nmr_overtone/ | powder_glycine_2.m / powder_glycine_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.373e-10 (spectrum) | 0.94× |
| **Total** | **18 examples** | **18 / 18** | **18 / 18** | **18** | **🟢 18 · 🟡 0 · 🔴 0** | **worst 6.344e-09** | **median 0.95× (n=18)** |

## nmr_paramag

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| nmr_paramag/calbindin/ | tm_1igv_distr_fit.m / tm_1igv_distr_fit.py | ✅ | ⏱️ / ✅ | Python only | blocked · a run did not finish | — | — |
| nmr_paramag/calbindin/ | tm_1igv_lcurve.m / tm_1igv_lcurve.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.561e-16 (S) | 2.36× |
| nmr_paramag/calbindin/ | tm_1igv_mult_fit.m / tm_1igv_mult_fit.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 2.826e-01 (rmsd(pred_pcs)) | 1.39× |
| nmr_paramag/calbindin/ | tm_1igv_point_fit.m / tm_1igv_point_fit.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.210e-12 (rmsd(pred_pcs)) | 44.99× |
| nmr_paramag/carb_anh/ | s166c_kuprov.m / s166c_kuprov.py | ✅ | ✅ / ⏱️ | MATLAB only | blocked · a run did not finish | — | — |
| nmr_paramag/carb_anh/ | s166c_lcurve.m / s166c_lcurve.py | ✅ | ⏱️ / ✅ | Python only | blocked · a run did not finish | — | — |
| nmr_paramag/carb_anh/ | s166c_mult.m / s166c_mult.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 3.337e-02 (rmsd(pred_pcs)) | 2.97× |
| nmr_paramag/carb_anh/ | s166c_point.m / s166c_point.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 7.679e-09 (rmsd(pred_pcs)) | 57.08× |
| nmr_paramag/carb_anh/ | s217c_kuprov.m / s217c_kuprov.py | ✅ | ✅ / ⏱️ | MATLAB only | blocked · a run did not finish | — | — |
| nmr_paramag/carb_anh/ | s217c_lcurve.m / s217c_lcurve.py | ✅ | ⏱️ / ⏱️ | — | blocked · a run did not finish | — | — |
| nmr_paramag/carb_anh/ | s217c_mult.m / s217c_mult.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.540e-10 (rmsd(pred_pcs)) | 5.89× |
| nmr_paramag/carb_anh/ | s217c_point.m / s217c_point.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE ⚠️ see note | 3.530e-05 (rmsd(pred_pcs)) | 58.12× |
| nmr_paramag/carb_anh/ | s220c_kuprov.m / s220c_kuprov.py | ✅ | ✅ / ⏱️ | MATLAB only | blocked · a run did not finish | — | — |
| nmr_paramag/carb_anh/ | s220c_lcurve.m / s220c_lcurve.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.938e-16 (S) | 0.47× |
| nmr_paramag/carb_anh/ | s220c_mult.m / s220c_mult.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE ⚠️ see note | 1.170e-04 (rmsd(pred_pcs)) | 4.02× |
| nmr_paramag/carb_anh/ | s220c_point.m / s220c_point.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.154e-10 (rmsd(pred_pcs)) | 58.26× |
| nmr_paramag/carb_anh/ | s50c_kuprov.m / s50c_kuprov.py | ✅ | ✅ / ⏱️ | MATLAB only | blocked · a run did not finish | — | — |
| nmr_paramag/carb_anh/ | s50c_lcurve.m / s50c_lcurve.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.730e-16 (S) | 1.24× |
| nmr_paramag/carb_anh/ | s50c_mult.m / s50c_mult.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 2.621e-02 (rmsd(pred_pcs)) | 2.16× |
| nmr_paramag/carb_anh/ | s50c_point.m / s50c_point.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.744e-09 (rmsd(pred_pcs)) | 59.62× |
| nmr_paramag/ | combi_fit_1.m / combi_fit_1.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE ⚠️ see note | 1.064e-06 (pcs_theo) | 0.04× |
| nmr_paramag/ | combi_fit_2.m / combi_fit_2.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE ⚠️ see note | 3.304e-05 (pcs_theo) | 0.10× |
| nmr_paramag/ | dft_density.m / dft_density.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.404e-15 (pcs_distr) | 0.07× |
| nmr_paramag/ | gau_density.m / gau_density.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.117e-15 (pcs_3d) | 0.10× |
| nmr_paramag/ | point_vs_distr.m / point_vs_distr.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 2.98× |
| nmr_paramag/ | porphyrin_example_1.m / porphyrin_example_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.901e-16 (point_pcs_co) | 8.61× |
| nmr_paramag/ | porphyrin_example_2.m / porphyrin_example_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.371e-14 (distr_pcs_cu) | 5.53× |
| nmr_paramag/ | porphyrin_example_3.m / porphyrin_example_3.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.976e-14 (pde_pcs_cu) | 0.07× |
| nmr_paramag/ | simple_pcs_1.m / simple_pcs_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R1Sp) | 96.25× |
| **Total** | **29 examples** | **29 / 29** | **26 / 24** | **21** | **🟢 14 · 🟡 4 · 🔴 3** | **worst 2.826e-01** | **median 2.98× (n=22)** |

## nmr_proteins

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| nmr_proteins/ | ct_cosy_gb1.m / ct_cosy_gb1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.300e-13 (spectrum) | 2.24× |
| nmr_proteins/ | ct_hsqc_gb1.m / ct_hsqc_gb1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.447e-14 (spectrum) | 2.01× |
| nmr_proteins/expt_data/ | hnco_ubiquitin_expt.m / hnco_ubiquitin_expt.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.835e-16 (spectrum) | 3.98× |
| nmr_proteins/expt_data/ | hsqc_ubiquitin_expt.m / hsqc_ubiquitin_expt.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.625e-16 (spectrum) | 5.02× |
| nmr_proteins/expt_data/ | noesy_ubiquitin_expt.m / noesy_ubiquitin_expt.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (spectrum) | 3.11× |
| nmr_proteins/ | hcanh_gb1.m / hcanh_gb1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 7.051e-12 (spectrum) | 0.60× |
| nmr_proteins/ | hcanh_simple.m / hcanh_simple.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.353e-14 (spectrum) | 15.27× |
| nmr_proteins/ | hcch_cosy_gb1.m / hcch_cosy_gb1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.993e-12 (spectrum) | 0.42× |
| nmr_proteins/ | hcch_cosy_simple.m / hcch_cosy_simple.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.425e-14 (spectrum) | 11.08× |
| nmr_proteins/ | hnca_gb1.m / hnca_gb1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.310e-15 (spectrum) | 0.42× |
| nmr_proteins/ | hnca_simple.m / hnca_simple.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.338e-11 (spectrum) | 16.83× |
| nmr_proteins/ | hncaco_gb1.m / hncaco_gb1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.878e-14 (spectrum) | 0.36× |
| nmr_proteins/ | hncaco_simple.m / hncaco_simple.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.426e-14 (spectrum) | 16.13× |
| nmr_proteins/ | hnco_simple.m / hnco_simple.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.161e-14 (spectrum) | 17.23× |
| nmr_proteins/ | hnco_ubiquitin.m / hnco_ubiquitin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.608e-15 (spectrum) | 0.70× |
| nmr_proteins/ | hncoca_simple.m / hncoca_simple.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.512e-14 (spectrum) | 18.61× |
| nmr_proteins/ | hncoca_ubiquitin.m / hncoca_ubiquitin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.267e-13 (spectrum) | 0.83× |
| nmr_proteins/ | hsqc_ubiquitin_a.m / hsqc_ubiquitin_a.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.663e-15 (spectrum) | 0.85× |
| nmr_proteins/ | hsqc_ubiquitin_b.m / hsqc_ubiquitin_b.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.114e-14 (spectrum) | 1.29× |
| nmr_proteins/ | methyl_noesy_gb1.m / methyl_noesy_gb1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.334e-13 (spectrum) | 0.97× |
| nmr_proteins/ | noesy_ubiquitin.m / noesy_ubiquitin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.608e-13 (spectrum) | 1.38× |
| nmr_proteins/ | noesyhsqc_ubiquitin_deut.m / noesyhsqc_ubiquitin_deut.py | ✅ | ⏱️ / ⏱️ | — | blocked · a run did not finish | — | — |
| nmr_proteins/ | noesyhsqc_ubiquitin_prot.m / noesyhsqc_ubiquitin_prot.py | ✅ | ✅ / 💾 | MATLAB only | blocked · a run did not finish | — | — |
| **Total** | **23 examples** | **23 / 23** | **22 / 21** | **21** | **🟢 21 · 🟡 0 · 🔴 0** | **worst 5.338e-11** | **median 2.01× (n=21)** |

## nmr_solids

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| nmr_solids/case_studies/akbey_2h_13c_mas/ | fig2_three_site.m / fig2_three_site.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.880e-13 (spectrum) | 1.29× |
| nmr_solids/case_studies/akbey_2h_13c_mas/ | fig2_two_site.m / fig2_two_site.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.561e-13 (spectrum) | 1.22× |
| nmr_solids/case_studies/cp_square_vs_ramp/ | cp_adiabatic_vs_optimcon.m / cp_adiabatic_vs_optimcon.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 4.757e-03 (fid_b) | 0.43× |
| nmr_solids/case_studies/cp_square_vs_ramp/ | cp_square_vs_ramp.m / cp_square_vs_ramp.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.041e-15 (fid_b) | 0.08× |
| nmr_solids/case_studies/ | magic_angle_calibration.m / magic_angle_calibration.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.832e-15 (spectrum) | 0.70× |
| nmr_solids/case_studies/ | mas_powder_dd_nqi.m / mas_powder_dd_nqi.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.786e-13 (spectrum) | 1.13× |
| nmr_solids/case_studies/mathies_14n_13c/ | mas_powder_gly_13c.m / mas_powder_gly_13c.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.856e-14 (spectrum) | 2.66× |
| nmr_solids/case_studies/mathies_14n_13c/ | powder_gly_14n.m / powder_gly_14n.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.292e-16 (spectrum) | 1.34× |
| nmr_solids/case_studies/mathies_carbonate/ | cp_mas_powder_mhc_fplanck_exchange.m / cp_mas_powder_mhc_fplanck_exchange.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.255e-10 (contact_curves) | 1.04× |
| nmr_solids/case_studies/mathies_carbonate/ | mas_powder_mhc_fplanck.m / mas_powder_mhc_fplanck.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.615e-16 (spectrum) | 1.27× |
| nmr_solids/case_studies/mathies_carbonate/ | mas_powder_mhc_fplanck_exchange.m / mas_powder_mhc_fplanck_exchange.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.315e-16 (spectrum) | 5.71× |
| nmr_solids/case_studies/mathies_carbonate/ | sle_nmr_dd_csa_mhc.m / sle_nmr_dd_csa_mhc.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.911e-16 (spectrum) | 2.10× |
| nmr_solids/ | cp_acquire_mas_gly.m / cp_acquire_mas_gly.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.427e-15 (spectrum) | 1.88× |
| nmr_solids/ | cp_contact_mas_nh_floquet.m / cp_contact_mas_nh_floquet.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.025e-16 (fid) | 2.01× |
| nmr_solids/ | cp_contact_mas_nh_fplanck.m / cp_contact_mas_nh_fplanck.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.632e-15 (fid) | 1.59× |
| nmr_solids/ | cp_contact_mas_nh_gridfree.m / cp_contact_mas_nh_gridfree.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.825e-15 (fid) | 0.97× |
| nmr_solids/ | cp_contact_mas_nhh.m / cp_contact_mas_nhh.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.289e-15 (fid) | 1.40× |
| nmr_solids/ | cp_crystal_static_nh.m / cp_crystal_static_nh.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.683e-15 (fid) | 62.06× |
| nmr_solids/ | cp_crystal_static_nhh.m / cp_crystal_static_nhh.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.694e-15 (fid) | 2.47× |
| nmr_solids/ | cp_matching_1.m / cp_matching_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.377e-15 (cp) | 1.53× |
| nmr_solids/ | cp_matching_2.m / cp_matching_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.952e-15 (cp) | 2.80× |
| nmr_solids/ | cp_matching_3.m / cp_matching_3.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.827e-15 (cp) | 0.85× |
| nmr_solids/ | cp_matching_4.m / cp_matching_4.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.250e-16 (cp) | 1.24× |
| nmr_solids/ | cp_powder_static_nh.m / cp_powder_static_nh.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.097e-16 (fid) | 0.28× |
| nmr_solids/ | cp_powder_static_nhh.m / cp_powder_static_nhh.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.606e-16 (fid) | 1.35× |
| nmr_solids/ | cp_respiration.m / cp_respiration.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.934e-14 (spectrum) | 2.86× |
| nmr_solids/ | dor_powder_nav_fplanck_freq.m / dor_powder_nav_fplanck_freq.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.496e-13 (spectrum) | 0.61× |
| nmr_solids/ | dor_powder_nav_fplanck_time.m / dor_powder_nav_fplanck_time.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.614e-12 (spectrum) | 1.84× |
| nmr_solids/fitting/bromide_csa_nqi/ | kbr_mas_fitting.m / kbr_mas_fitting.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (spec_expt) | 1.08× |
| nmr_solids/fitting/vanadium_csa_nqi/ | vfit_4sim_ik.m / vfit_4sim_ik.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.173e-13 (A29) | 2.21× |
| nmr_solids/ | fslghetcor_mas_gly.m / fslghetcor_mas_gly.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.965e-15 (spectrum) | 0.82× |
| nmr_solids/ | hmqc_mas_dq.m / hmqc_mas_dq.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.795e-10 (spectrum) | 0.97× |
| nmr_solids/ | hmqc_mas_sq.m / hmqc_mas_sq.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.154e-09 (spectrum) | 1.03× |
| nmr_solids/ | mas_powder_ala_floquet.m / mas_powder_ala_floquet.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.292e-15 (spectrum) | 1.29× |
| nmr_solids/ | mas_powder_ala_fplanck.m / mas_powder_ala_fplanck.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.449e-12 (spectrum) | 1.08× |
| nmr_solids/ | mas_powder_ala_gridfree.m / mas_powder_ala_gridfree.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.617e-16 (spectrum) | 1.99× |
| nmr_solids/ | mas_powder_csa_floquet.m / mas_powder_csa_floquet.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.349e-15 (spectrum) | 10.90× |
| nmr_solids/ | mas_powder_csa_fplanck.m / mas_powder_csa_fplanck.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.128e-15 (spectrum) | 6.82× |
| nmr_solids/ | mas_powder_csa_gridfree.m / mas_powder_csa_gridfree.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.946e-11 (spectrum) | 3.75× |
| nmr_solids/ | mas_powder_dip_floquet.m / mas_powder_dip_floquet.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.503e-15 (spectrum) | 9.88× |
| nmr_solids/ | mas_powder_dip_fplanck.m / mas_powder_dip_fplanck.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.752e-15 (spectrum) | 6.97× |
| nmr_solids/ | mas_powder_dip_gridfree.m / mas_powder_dip_gridfree.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.068e-15 (spectrum) | 2.90× |
| nmr_solids/ | mas_powder_gly_floquet.m / mas_powder_gly_floquet.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.539e-16 (spectrum) | 4.57× |
| nmr_solids/ | mas_powder_gly_fplanck.m / mas_powder_gly_fplanck.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.302e-12 (spectrum) | 2.99× |
| nmr_solids/ | mas_powder_gly_gridfree.m / mas_powder_gly_gridfree.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.015e-15 (spectrum) | 1.79× |
| nmr_solids/ | mas_powder_nqi_floquet.m / mas_powder_nqi_floquet.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.517e-15 (spectrum) | 11.64× |
| nmr_solids/ | mas_powder_nqi_fplanck.m / mas_powder_nqi_fplanck.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.640e-15 (spectrum) | 6.39× |
| nmr_solids/ | mas_powder_nqi_gridfree.m / mas_powder_nqi_gridfree.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.699e-11 (spectrum) | 1.57× |
| nmr_solids/ | mas_powder_suc_floquet.m / mas_powder_suc_floquet.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.774e-16 (spectrum) | 2.19× |
| nmr_solids/ | mas_powder_suc_fplanck.m / mas_powder_suc_fplanck.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.518e-16 (spectrum) | 1.34× |
| nmr_solids/ | mas_powder_suc_gridfree.m / mas_powder_suc_gridfree.py | ✅ | ⏱️ / ⏱️ | — | blocked · a run did not finish | — | — |
| nmr_solids/ | mas_powder_trp_floquet.m / mas_powder_trp_floquet.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.767e-16 (spectrum) | 1.46× |
| nmr_solids/ | mas_powder_trp_fplanck.m / mas_powder_trp_fplanck.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.729e-16 (spectrum) | 1.29× |
| nmr_solids/ | mas_powder_trp_gridfree.m / mas_powder_trp_gridfree.py | ✅ | ⏱️ / ⏱️ | — | blocked · a run did not finish | — | — |
| nmr_solids/ | mqmas_nqi.m / mqmas_nqi.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.656e-10 (spectrum) | 1.28× |
| nmr_solids/ | pdsd_simple.m / pdsd_simple.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.899e-13 (spectrum) | 1.05× |
| nmr_solids/ | redor_curve.m / redor_curve.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.917e-15 (redor_diff) | 0.98× |
| nmr_solids/ | rframe_nqi_dante.m / rframe_nqi_dante.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 2.311e-11 (spectrum) | 1.88× |
| nmr_solids/ | rframe_nqi_fplanck.m / rframe_nqi_fplanck.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.549e-13 (spectrum) | 0.99× |
| nmr_solids/ | static_powder_ala.m / static_powder_ala.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.868e-16 (spectrum) | 5.77× |
| nmr_solids/ | static_powder_csa.m / static_powder_csa.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.521e-16 (spectrum) | 5.26× |
| nmr_solids/ | static_powder_dip.m / static_powder_dip.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.226e-16 (spectrum) | 5.46× |
| nmr_solids/ | static_powder_gly.m / static_powder_gly.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.499e-16 (spectrum) | 5.25× |
| nmr_solids/ | static_powder_nqi_a.m / static_powder_nqi_a.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.631e-16 (spectrum) | 0.47× |
| nmr_solids/ | static_powder_nqi_b.m / static_powder_nqi_b.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.524e-16 (spec) | 0.51× |
| nmr_solids/ | static_powder_suc.m / static_powder_suc.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.568e-13 (spectrum) | 1.27× |
| nmr_solids/ | static_powder_trp.m / static_powder_trp.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.472e-13 (spectrum) | 1.32× |
| nmr_solids/ | wise_mas_gly.m / wise_mas_gly.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.818e-12 (fid_sin) | 1.80× |
| **Total** | **68 examples** | **68 / 68** | **66 / 66** | **66** | **🟢 65 · 🟡 0 · 🔴 1** | **worst 4.757e-03** | **median 1.50× (n=66)** |

## nmr_spen

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| nmr_spen/ | conv_test.m / conv_test.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.031e-12 (D) | 1.43× |
| nmr_spen/ | dosy_oneshot_1.m / dosy_oneshot_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.399e-16 (spectrum) | 1.65× |
| nmr_spen/ | idosyzs_test_1.m / idosyzs_test_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.399e-12 (x) | 2.41× |
| nmr_spen/ | psyche_rotenone.m / psyche_rotenone.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.257e-15 (spectrum_ps) | 0.80× |
| nmr_spen/ | psyche_strychnine.m / psyche_strychnine.py | ✅ | ✅ / ⏱️ | MATLAB only | blocked · a run did not finish | — | — |
| nmr_spen/ | psycosy_acrolein.m / psycosy_acrolein.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.048e-14 (spectrum) | 1.21× |
| nmr_spen/ | psycosy_dbpa.m / psycosy_dbpa.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.225e-15 (spectrum) | 1.27× |
| nmr_spen/ | psycosy_salsalate.m / psycosy_salsalate.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.027e-14 (spectrum) | 0.72× |
| nmr_spen/ | ufcosy_2spin.m / ufcosy_2spin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.467e-14 (spectrum) | 7.24× |
| nmr_spen/ | ufcosy_3spin.m / ufcosy_3spin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.665e-14 (spectrum) | 2.58× |
| nmr_spen/ | ufdosy_1spin.m / ufdosy_1spin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.790e-15 (squarespectrum) | 4.04× |
| nmr_spen/ | ufdosy_2spin.m / ufdosy_2spin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.524e-15 (squarespectrum) | 1.44× |
| nmr_spen/ | ufdosycosy_2spin.m / ufdosycosy_2spin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.545e-15 (spectrum) | 1.25× |
| nmr_spen/ | ufmq_2spin.m / ufmq_2spin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.365e-14 (kwdata_sim) | 1.64× |
| nmr_spen/ | ufmq_4spin.m / ufmq_4spin.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.900e-14 (kwdata_sim) | 1.04× |
| nmr_spen/ | ufmq_6spin.m / ufmq_6spin.py | ✅ | ⏱️ / ⏱️ | — | blocked · a run did not finish | — | — |
| **Total** | **16 examples** | **16 / 16** | **15 / 14** | **14** | **🟢 14 · 🟡 0 · 🔴 0** | **worst 4.399e-12** | **median 1.44× (n=14)** |

## nmr_stochastic

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| nmr_stochastic/ | snmr_gb1.m / snmr_gb1.py | ✅ | ⏱️ / ⏱️ | — | n/a · flagged random | — | — |
| nmr_stochastic/ | snmr_strychnine.m / snmr_strychnine.py | ✅ | ❌ / ✅ | — | n/a · flagged random | — | — |
| **Total** | **2 examples** | **2 / 2** | **0 / 1** | **0** | **🟢 0 · 🟡 0 · 🔴 0** | — | — |

## nmr_zerofield

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| nmr_zerofield/ | earth_field_dfp.m / earth_field_dfp.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.220e-16 (spectrum) | 1.67× |
| nmr_zerofield/ | field_drop_acetonitrile.m / field_drop_acetonitrile.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.765e-08 (spectrum) | 6.07× |
| nmr_zerofield/ | small_field_acetonitrile.m / small_field_acetonitrile.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.988e-14 (spectrum) | 12.49× |
| nmr_zerofield/ | small_field_formic_acid.m / small_field_formic_acid.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.241e-13 (spectrum) | 11.98× |
| nmr_zerofield/ | zero_field_benzene.m / zero_field_benzene.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.037e-10 (spectrum) | 6.49× |
| nmr_zerofield/ | zero_field_methanol.m / zero_field_methanol.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.271e-13 (spectrum) | 12.15× |
| nmr_zerofield/ | zero_field_pyridine.m / zero_field_pyridine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.257e-13 (spectrum) | 14.49× |
| **Total** | **7 examples** | **7 / 7** | **7 / 7** | **7** | **🟢 7 · 🟡 0 · 🔴 0** | **worst 5.765e-08** | **median 11.98× (n=7)** |

## nqr

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| nqr/ | nutation_nqr_iodine.m / nutation_nqr_iodine.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.351e-12 (spectrum) | 2.96× |
| nqr/ | pure_nqr_iodine.m / pure_nqr_iodine.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.247e-14 (spec) | 12.16× |
| nqr/ | pure_nqr_nitrogen.m / pure_nqr_nitrogen.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.540e-15 (spec) | 12.57× |
| **Total** | **3 examples** | **3 / 3** | **3 / 3** | **3** | **🟢 3 · 🟡 0 · 🔴 0** | **worst 1.351e-12** | **median 12.16× (n=3)** |

## optimal_control

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| optimal_control/bloch_siegert/ | bloch_siegert_a.m / bloch_siegert_a.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 1.76× |
| optimal_control/bloch_siegert/ | bloch_siegert_b.m / bloch_siegert_b.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.44× |
| optimal_control/bloch_siegert/ | coote_badcop.m / coote_badcop.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.37× |
| optimal_control/bloch_siegert/ | coote_goodcop.m / coote_goodcop.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.32× |
| optimal_control/case_studies/Skinner_JMR_2011/ | toroid_oc_optim.m / toroid_oc_optim.py | ✅ | — / — | — | pending | — | — |
| optimal_control/case_studies/Smelko_ChemRxiv_2026/ | ct_selective.m / ct_selective.py | ✅ | ⏱️ / ⏱️ | — | n/a · flagged random | — | — |
| optimal_control/case_studies/Smelko_ChemRxiv_2026/ | mq_conversion.m / mq_conversion.py | ✅ | — / — | — | n/a · flagged random | — | — |
| optimal_control/case_studies/Smelko_ChemRxiv_2026/ | mq_excitation.m / mq_excitation.py | ✅ | — / — | — | n/a · flagged random | — | — |
| optimal_control/case_studies/Smelko_ChemRxiv_2026/ | mqmas_efficiency.m / mqmas_efficiency.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.011e-14 (efficiency) | 1.34× |
| optimal_control/distortions/ | distortions_figure_1.m / distortions_figure_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.017e-16 (wave_spf) | 2.92× |
| optimal_control/distortions/ | distortions_figure_2.m / distortions_figure_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.719e-16 (waveform) | 6.85× |
| optimal_control/distortions/ | distortions_figure_3.m / distortions_figure_3.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE ⚠️ see note | 6.851e-04 (spectrum) | 5.53× |
| optimal_control/distortions/ | distortions_figure_4_bot.m / distortions_figure_4_bot.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.499e-13 (infidelity) | 0.61× |
| optimal_control/distortions/ | distortions_figure_4_top.m / distortions_figure_4_top.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.170e-12 (infidelity) | 6.04× |
| optimal_control/distortions/kernel_estimation/ | kernel_application.m / kernel_application.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.298e-14 (y) | 3.88× |
| optimal_control/distortions/kernel_estimation/ | kernel_from_87rb.m / kernel_from_87rb.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.766e-14 (h) | 1.47× |
| optimal_control/distortions/kernel_estimation/ | kernel_from_antenna.m / kernel_from_antenna.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.892e-14 (h) | 3.59× |
| optimal_control/distortions/kernel_estimation/ | kernel_from_transm.m / kernel_from_transm.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.328e-14 (amp) | 1.24× |
| optimal_control/distortions/ | restrans_test.m / restrans_test.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.74× |
| optimal_control/distortions/ | rlc_response_1.m / rlc_response_1.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 1.50× |
| optimal_control/distortions/ | rlc_response_2.m / rlc_response_2.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.91× |
| optimal_control/distortions/ | rlc_response_3.m / rlc_response_3.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.25× |
| optimal_control/distortions/scope_readout/ | pulse_heterodyne.m / pulse_heterodyne.py | ✅ | ✅ / ❌ | — | not instrumented | — | — |
| optimal_control/ | features_ampl.m / features_ampl.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 1.290e-03 (spectrum) | 0.99× |
| optimal_control/ | features_bss.m / features_bss.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 1.475e-03 (fid_off) | 1.47× |
| optimal_control/ | features_curv.m / features_curv.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 3.33× |
| optimal_control/ | features_diss_drift.m / features_diss_drift.py | ✅ | ⏱️ / ⏱️ | — | n/a · flagged random | — | — |
| optimal_control/ | features_dt_opt.m / features_dt_opt.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE | 1.713e-05 (spectrum_new) | 11.20× |
| optimal_control/ | features_dt_var.m / features_dt_var.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 3.52× |
| optimal_control/ | features_freeze.m / features_freeze.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 1.90× |
| optimal_control/ | features_keyhole.m / features_keyhole.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 2.37× |
| optimal_control/ | features_multitarget.m / features_multitarget.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.89× |
| optimal_control/ | features_newton.m / features_newton.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.99× |
| optimal_control/ | features_phase_cycle.m / features_phase_cycle.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 2.81× |
| optimal_control/ | features_trapezium.m / features_trapezium.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 1.19× |
| optimal_control/ | features_wave_basis.m / features_wave_basis.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.79× |
| optimal_control/ | magic_pulse_cart.m / magic_pulse_cart.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.060e-14 (spectrum) | 1.25× |
| optimal_control/ | magic_pulse_phase.m / magic_pulse_phase.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.060e-14 (spectrum) | 0.81× |
| optimal_control/ | mas_powder_control.m / mas_powder_control.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE | 2.360e-04 (fid) | 0.84× |
| optimal_control/ | pattern_pulse_1.m / pattern_pulse_1.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 4.569e-03 (X) | 0.40× |
| optimal_control/ | pattern_pulse_2.m / pattern_pulse_2.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 7.499e-03 (X) | 0.44× |
| optimal_control/ | pulse_analysis.m / pulse_analysis.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.859e-13 (y) | 1.81× |
| optimal_control/ | state_transfer_coop.m / state_transfer_coop.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 3.86× |
| optimal_control/ | state_transfer_m2s.m / state_transfer_m2s.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 1.679e-02 (spectrum) | 1.50× |
| optimal_control/ | state_transfer_pro.m / state_transfer_pro.py | ✅ | ⏱️ / ✅ | — | n/a · flagged random | — | — |
| optimal_control/ | state_transfer_s2m.m / state_transfer_s2m.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 1.15× |
| optimal_control/ | state_transfer_wf.m / state_transfer_wf.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 2.28× |
| optimal_control/ | static_powder_control.m / static_powder_control.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 1.00× |
| optimal_control/steady_orbit/ | solid_effect_chirp.m / solid_effect_chirp.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 1.73× |
| optimal_control/steady_orbit/ | solid_effect_dq.m / solid_effect_dq.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 1.13× |
| optimal_control/steady_orbit/ | solid_effect_int.m / solid_effect_int.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.82× |
| optimal_control/steady_orbit/ | solid_effect_xix.m / solid_effect_xix.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.90× |
| **Total** | **52 examples** | **52 / 52** | **46 / 46** | **20** | **🟢 12 · 🟡 3 · 🔴 5** | **worst 1.679e-02** | **median 1.25× (n=45)** |

## parahydrogen

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| parahydrogen/ | altadena_propanal.m / altadena_propanal.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.752e-13 (spectrum) | 15.29× |
| parahydrogen/case_studies/hyperpolarised_deuterium/ | bubble_pulse_acquire.m / bubble_pulse_acquire.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.349e-09 (spectrum) | 11.91× |
| parahydrogen/case_studies/hyperpolarised_deuterium/ | just_bubbling.m / just_bubbling.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.333e-13 (obs) | 15.27× |
| parahydrogen/case_studies/hyperpolarised_deuterium/ | kinetic_isotope_effect.m / kinetic_isotope_effect.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.370e-13 (obs) | 15.36× |
| parahydrogen/case_studies/spontaneous_singlet_to_z/ | rlx_trajectory.m / rlx_trajectory.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.331e-16 (traj) | 39.07× |
| parahydrogen/ | ortho_deuterium.m / ortho_deuterium.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.686e-13 (spectrum) | 14.90× |
| parahydrogen/ | pasadena_ethylbenzene.m / pasadena_ethylbenzene.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.449e-15 (spectrum) | 14.77× |
| parahydrogen/ | pasadena_propanal.m / pasadena_propanal.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.676e-13 (spectrum) | 15.13× |
| parahydrogen/ | sabre_pyridine.m / sabre_pyridine.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.207e-10 (spectrum) | 2.36× |
| **Total** | **9 examples** | **9 / 9** | **9 / 9** | **9** | **🟢 9 · 🟡 0 · 🔴 0** | **worst 6.349e-09** | **median 15.13× (n=9)** |

## quantum_tech

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| quantum_tech/circuit_qed/ | cavity_binomial_safe.m / cavity_binomial_safe.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.443e-09 (rates) | 0.95× |
| quantum_tech/circuit_qed/ | cavity_dual_rail_safe.m / cavity_dual_rail_safe.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.639e-08 (rates) | 36.84× |
| quantum_tech/circuit_qed/ | cavity_fock_grape_a.m / cavity_fock_grape_a.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 1.247e-02 (fids) | 2.07× |
| quantum_tech/circuit_qed/ | cavity_fock_grape_b.m / cavity_fock_grape_b.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 4.290e-02 (pulse) | 4.64× |
| quantum_tech/circuit_qed/ | cavity_safe_dephasing.m / cavity_safe_dephasing.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.012e-10 (omega0) | 0.87× |
| quantum_tech/circuit_qed/ | cross_resonance.m / cross_resonance.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.483e-14 (bloch) | 33.93× |
| quantum_tech/circuit_qed/ | fluxonium_spectrum.m / fluxonium_spectrum.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.059e-14 (f01) | 4.95× |
| quantum_tech/circuit_qed/ | parametric_beam_splitter.m / parametric_beam_splitter.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.315e-12 (pops) | 23.95× |
| quantum_tech/circuit_qed/ | resonator_decay.m / resonator_decay.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.125e-14 (pops_coh) | 37.88× |
| quantum_tech/circuit_qed/ | transmon_drag.m / transmon_drag.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.066e-14 (pops) | 39.15× |
| quantum_tech/circuit_qed/ | transmon_grape_leakage.m / transmon_grape_leakage.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 5.89× |
| quantum_tech/circuit_qed/ | transmon_stark_ramp.m / transmon_stark_ramp.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.961e-13 (infid) | 18.31× |
| quantum_tech/circuit_qed/ | transmon_two_photon.m / transmon_two_photon.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 7.336e-02 (pulse) | 2.70× |
| quantum_tech/diamond_defects/ | diamond_co_epr_xw.m / diamond_co_epr_xw.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.268e-10 (spec_w) | 0.15× |
| quantum_tech/diamond_defects/ | diamond_gev0_epr_xw.m / diamond_gev0_epr_xw.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.762e-10 (spec_x) | 0.41× |
| quantum_tech/diamond_defects/ | diamond_n2vm_epr_xw.m / diamond_n2vm_epr_xw.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.097e-11 (spec_x) | 1.37× |
| quantum_tech/diamond_defects/ | diamond_ni_epr_xw.m / diamond_ni_epr_xw.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.162e-11 (spec_x) | 0.21× |
| quantum_tech/diamond_defects/ | diamond_ninter_epr_xw.m / diamond_ninter_epr_xw.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.645e-11 (spec_x) | 1.34× |
| quantum_tech/diamond_defects/ | diamond_nvm_epr_xw.m / diamond_nvm_epr_xw.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.104e-10 (spec_x) | 0.13× |
| quantum_tech/diamond_defects/ | diamond_p1_13c_epr_xw.m / diamond_p1_13c_epr_xw.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.893e-11 (spec_x) | 0.81× |
| quantum_tech/diamond_defects/ | diamond_p1_epr_xw.m / diamond_p1_epr_xw.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.774e-09 (spec_x) | 4.91× |
| quantum_tech/diamond_defects/ | diamond_siv0_epr_xw.m / diamond_siv0_epr_xw.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 7.955e-10 (spec_x) | 0.24× |
| quantum_tech/ | geometric_phase_gate.m / geometric_phase_gate.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.749e-14 (answer_stretch_pop) | 3.87× |
| quantum_tech/ | jaynes_cummings_a.m / jaynes_cummings_a.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.959e-16 (eig_array) | 43.64× |
| quantum_tech/ | jaynes_cummings_b.m / jaynes_cummings_b.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.808e-14 (traj_s) | 33.78× |
| quantum_tech/ | jaynes_cummings_c.m / jaynes_cummings_c.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.193e-15 (traj_c) | 34.86× |
| quantum_tech/optomechanics/ | optomech_sideband.m / optomech_sideband.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.967e-13 (n_cav) | 35.00× |
| quantum_tech/ | spin_cavity_purcell_effect.m / spin_cavity_purcell_effect.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.221e-13 (rates) | 29.65× |
| quantum_tech/ | spin_cavity_vacuum_rabi.m / spin_cavity_vacuum_rabi.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.887e-15 (pop_c) | 40.95× |
| quantum_tech/ | spin_phonon_avoided_crossing.m / spin_phonon_avoided_crossing.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.247e-16 (levels) | 43.21× |
| quantum_tech/ | spin_phonon_dephasing.m / spin_phonon_dephasing.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.858e-14 (traj_q) | 35.49× |
| quantum_tech/ | spin_phonon_swap.m / spin_phonon_swap.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.665e-15 (pop_v) | 40.70× |
| quantum_tech/ | tavis_cummings_splitting.m / tavis_cummings_splitting.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.953e-16 (splitting) | 28.00× |
| quantum_tech/ | transmon_cavity_swap.m / transmon_cavity_swap.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.439e-15 (pop_c) | 40.36× |
| quantum_tech/ | transmon_duffing_ladder.m / transmon_duffing_ladder.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.722e-16 (trans_frq) | 42.51× |
| quantum_tech/ | transmon_frog.m / transmon_frog.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.095e-15 (omega_y) | 2.22× |
| quantum_tech/ | transmon_rabi_leakage.m / transmon_rabi_leakage.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.826e-14 (pops) | 42.42× |
| quantum_tech/ | transmon_ramsey_chevron.m / transmon_ramsey_chevron.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.381e-13 (answer) | 16.61× |
| quantum_tech/ | transmon_stirap.m / transmon_stirap.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.486e-16 (H) | 2.11× |
| quantum_tech/ | transmon_transfer.m / transmon_transfer.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 0.77× |
| quantum_tech/ | two_transmons_RL.m / two_transmons_RL.py | ⚠️ .m withdrawn upstream | no .m / ✅ | — | n/a · no .m | — | — |
| **Total** | **41 examples** | **40 / 41** | **40 / 41** | **38** | **🟢 35 · 🟡 0 · 🔴 3** | **worst 7.336e-02** | **median 11.25× (n=40)** |

## relaxation_theory

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| relaxation_theory/ | aniso_diff_test_1.m / aniso_diff_test_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R) | 41.05× |
| relaxation_theory/ | aniso_diff_test_2.m / aniso_diff_test_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R) | 44.62× |
| relaxation_theory/ | cpmg_echo_train.m / cpmg_echo_train.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.868e-16 (fid) | 11.80× |
| relaxation_theory/ | csa_antisymm_1.m / csa_antisymm_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R1Book) | 44.43× |
| relaxation_theory/ | csa_csa_xcorr_1.m / csa_csa_xcorr_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R) | 37.08× |
| relaxation_theory/ | csa_csa_xcorr_2.m / csa_csa_xcorr_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.216e-11 (spectrum) | 15.59× |
| relaxation_theory/ | dd_csa_xcorr_1.m / dd_csa_xcorr_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R) | 32.48× |
| relaxation_theory/ | dd_csa_xcorr_2.m / dd_csa_xcorr_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.163e-12 (spectrum) | 12.10× |
| relaxation_theory/ | dd_quad_xcorr_1.m / dd_quad_xcorr_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.327e-16 (spectrum) | 12.69× |
| relaxation_theory/ | dd_relaxation_1.m / dd_relaxation_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R) | 33.96× |
| relaxation_theory/ | dd_relaxation_2.m / dd_relaxation_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R_sup) | 28.91× |
| relaxation_theory/ | dd_relaxation_3.m / dd_relaxation_3.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R1pd) | 33.30× |
| relaxation_theory/from_md/ | ngce_test.m / ngce_test.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R_red) | 2.24× |
| relaxation_theory/from_md/ | rwalk_plot.m / rwalk_plot.py | ✅ | ✅ / ✅ | — | n/a · flagged random | — | 25.28× |
| relaxation_theory/from_md/ | sucrose_eight_spins.m / sucrose_eight_spins.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 7.191e-11 (red_rates) | 0.24× |
| relaxation_theory/from_md/ | sucrose_three_spins.m / sucrose_three_spins.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.858e-15 (gce_rates_stdm) | 0.51× |
| relaxation_theory/ | hfc_antisymm_1.m / hfc_antisymm_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R) | 31.18× |
| relaxation_theory/ | hfc_relaxation_1.m / hfc_relaxation_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.396e-16 (R) | 34.07× |
| relaxation_theory/ | inv_rec_1.m / inv_rec_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.110e-16 (x_axis) | 33.94× |
| relaxation_theory/ | inv_rec_2.m / inv_rec_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 5.693e-12 (spectrum) | 1.40× |
| relaxation_theory/ | maz_noesy_1.m / maz_noesy_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 9.026e-09 (spectrum) | 3.48× |
| relaxation_theory/ | maz_noesy_2.m / maz_noesy_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.676e-08 (spectrum) | 0.54× |
| relaxation_theory/ | maz_pulse_acquire.m / maz_pulse_acquire.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 9.178e-15 (spectrum) | 2.50× |
| relaxation_theory/ | nz_vs_redfield_1.m / nz_vs_redfield_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.863e-16 (rel_diff) | 25.74× |
| relaxation_theory/ | quad_relaxation_1.m / quad_relaxation_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R) | 34.62× |
| relaxation_theory/ | quad_scalar_1.m / quad_scalar_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.195e-15 (spectrum) | 28.43× |
| relaxation_theory/ | sat_rec_1.m / sat_rec_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.110e-16 (x_axis) | 34.19× |
| relaxation_theory/ | scalar_relaxation_1.m / scalar_relaxation_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R) | 60.51× |
| relaxation_theory/ | sle_esr_nitroxide_1.m / sle_esr_nitroxide_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.774e-14 (spectrum_sle) | 3.03× |
| relaxation_theory/ | sle_esr_nitroxide_2.m / sle_esr_nitroxide_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.555e-15 (spectrum_sle) | 4.75× |
| relaxation_theory/ | sle_nmr_dd_csa.m / sle_nmr_dd_csa.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.807e-15 (spectrum_sle) | 22.64× |
| relaxation_theory/ | sle_solid_limit.m / sle_solid_limit.py | ✅ | ✅ / ✅ | ✅ | 🔴 DIFFER ⚠️ see note | 1.011e+00 (spectrum_sle) | 0.77× |
| relaxation_theory/ | t1t2_strychnine.m / t1t2_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (r1) | 2.22× |
| relaxation_theory/ | trosy_double.m / trosy_double.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.120e-14 (spectrum) | 12.38× |
| relaxation_theory/ | trosy_fluorine_num.m / trosy_fluorine_num.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.175e-16 (cright) | 17.13× |
| relaxation_theory/ | trosy_fluorine_sym.m / trosy_fluorine_sym.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.569e-15 (c_nar) | 5.55× |
| relaxation_theory/ | trosy_methyl.m / trosy_methyl.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.320e-07 (spectrum) | 2.57× |
| relaxation_theory/ | trosy_nh.m / trosy_nh.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.134e-16 (hleft) | 19.93× |
| relaxation_theory/ | trosy_proton.m / trosy_proton.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 6.011e-16 (cright) | 18.55× |
| relaxation_theory/ | trosy_selenium.m / trosy_selenium.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.434e-16 (seleft) | 23.90× |
| **Total** | **40 examples** | **40 / 40** | **40 / 40** | **39** | **🟢 38 · 🟡 0 · 🔴 1** | **worst 1.011e+00** | **median 19.24× (n=40)** |

## shaped_pulses

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| shaped_pulses/ | shaped_pulse_chirp_af.m / shaped_pulse_chirp_af.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.336e-14 (spectrum) | 9.59× |
| shaped_pulses/ | shaped_pulse_chirp_xy.m / shaped_pulse_chirp_xy.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.623e-14 (Cx) | 19.52× |
| shaped_pulses/ | shaped_pulse_fp.m / shaped_pulse_fp.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.408e-16 (spectrum) | 20.77× |
| shaped_pulses/ | shaped_pulse_gaussian.m / shaped_pulse_gaussian.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.422e-15 (spectrum) | 21.36× |
| shaped_pulses/ | shaped_pulse_oia.m / shaped_pulse_oia.py | ✅ | — / — | — | pending | — | — |
| shaped_pulses/ | shaped_pulse_q5.m / shaped_pulse_q5.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.727e-15 (spectrum) | 20.89× |
| shaped_pulses/ | shaped_pulse_slr.m / shaped_pulse_slr.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.931e-14 (Cy) | 19.92× |
| shaped_pulses/ | shaped_pulse_vg.m / shaped_pulse_vg.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.429e-15 (spectrum) | 20.99× |
| **Total** | **8 examples** | **8 / 8** | **7 / 7** | **7** | **🟢 7 · 🟡 0 · 🔴 0** | **worst 7.931e-14** | **median 20.77× (n=7)** |

## singlet_states

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| singlet_states/ | carbon_singlet.m / carbon_singlet.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.220e-16 (S) | 96.06× |
| singlet_states/ | decoherence_benzoquinone.m / decoherence_benzoquinone.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R) | 65.29× |
| singlet_states/ | decoherence_bicyclopropylidene.m / decoherence_bicyclopropylidene.py | ✅ | ✅ / ✅ | — | not instrumented | — | 2.52× |
| singlet_states/ | decoherence_diacetylene.m / decoherence_diacetylene.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 6.843e-07 (R) | 22.42× |
| singlet_states/ | decoherence_naphthalenetetrone.m / decoherence_naphthalenetetrone.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R) | 63.44× |
| singlet_states/ | decoherence_urea.m / decoherence_urea.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE | 1.222e-06 (R) | 30.48× |
| singlet_states/ | dipolar_singlet.m / dipolar_singlet.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.220e-16 (S) | 94.49× |
| singlet_states/ | eigenstate_analysis.m / eigenstate_analysis.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.470e-15 (evals_h) | 52.27× |
| singlet_states/ | m2s_example.m / m2s_example.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.105e-15 (rho) | 105.40× |
| singlet_states/ | s2m_example.m / s2m_example.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.561e-15 (rho) | 105.90× |
| singlet_states/ | singlet_imaging_1.m / singlet_imaging_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.982e-15 (tube_magn) | 5.83× |
| singlet_states/ | warren_singlet.m / warren_singlet.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (R) | 70.50× |
| **Total** | **12 examples** | **12 / 12** | **12 / 12** | **11** | **🟢 10 · 🟡 1 · 🔴 0** | **worst 1.222e-06** | **median 64.37× (n=12)** |

## spin_chemistry

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| spin_chemistry/ | cidnp_flash_acquire.m / cidnp_flash_acquire.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.616e-16 (traj) | 77.23× |
| spin_chemistry/ | cidnp_geminate.m / cidnp_geminate.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.282e-14 (rho_reac) | 107.54× |
| spin_chemistry/ | cidnp_nz_1.m / cidnp_nz_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 5.788e-14 (pol_nz) | 35.13× |
| spin_chemistry/ | cidnp_pumping_1.m / cidnp_pumping_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (P) | 74.88× |
| spin_chemistry/ | cidnp_pumping_2.m / cidnp_pumping_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 1.799e-14 (answer) | 53.56× |
| spin_chemistry/ | singlet_yield_1.m / singlet_yield_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 8.226e-13 (M) | 5.26× |
| spin_chemistry/ | singlet_yield_2.m / singlet_yield_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 2.892e-13 (M) | 3.20× |
| spin_chemistry/ | singlet_yield_3.m / singlet_yield_3.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.660e-16 (M) | 40.84× |
| spin_chemistry/ | singlet_yield_4.m / singlet_yield_4.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.600e-10 (M) | 10.13× |
| spin_chemistry/ | singlet_yield_5.m / singlet_yield_5.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 1.785e-10 (M) | 31.96× |
| spin_chemistry/ | singlet_yield_anisotropy_1.m / singlet_yield_anisotropy_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 3.065e-14 (y) | 2.20× |
| spin_chemistry/ | singlet_yield_anisotropy_2.m / singlet_yield_anisotropy_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 4.165e-13 (y) | 5.65× |
| spin_chemistry/ | singlet_yield_anisotropy_3.m / singlet_yield_anisotropy_3.py | ✅ | ✅ / ✅ | ✅ | 🟡 LOOSE | 2.952e-06 (yields_12) | 1.75× |
| spin_chemistry/ | singlet_yield_nz_1.m / singlet_yield_nz_1.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 3.509e-09 (yield_rf) | 7.35× |
| spin_chemistry/ | singlet_yield_nz_2.m / singlet_yield_nz_2.py | ✅ | ✅ / ✅ | ✅ | 🟢 CLOSE | 4.591e-12 (decay_rf) | 9.45× |
| **Total** | **15 examples** | **15 / 15** | **15 / 15** | **15** | **🟢 14 · 🟡 1 · 🔴 0** | **worst 2.952e-06** | **median 10.13× (n=15)** |

## visualisation

| Path | File (MATLAB / Python) | Translated | Runs (MATLAB / Python) | Output captured | Numeric equivalence | Max rel. diff (worst output) | Compute speed-up |
|---|---|---|---|---|---|---|---|
| visualisation/ | cst_peptide_bond.m / cst_peptide_bond.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (props_cst_1) | 10.67× |
| visualisation/ | cst_strychnine.m / cst_strychnine.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (props_cst_1) | 6.80× |
| visualisation/ | efg_silicate.m / efg_silicate.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (props_efg_193) | 8.89× |
| visualisation/ | hfc_porphyrine.m / hfc_porphyrine.py | ✅ | ✅ / ✅ | ✅ | 🟢 IDENTICAL | 0.000e+00 (props_hfc_full_matrix_26) | 8.05× |
| visualisation/ | hfc_pyrene.m / hfc_pyrene.py | ✅ | ✅ / ✅ | ✅ | 🟢 TIGHT | 7.198e-17 (props_hfc_full_matrix_10) | 7.40× |
| **Total** | **5 examples** | **5 / 5** | **5 / 5** | **5** | **🟢 5 · 🟡 0 · 🔴 0** | **worst 7.198e-17** | **median 8.05× (n=5)** |
