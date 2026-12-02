# Standalone installation isolation review — 2026-12-02

**Baseline:** b1b0e9a01598a9e24e4629f1d06ea00495459013 (main at review start).
**Status:** SOURCE REVIEW + LOCAL SUBSET IMPLEMENTATION + SELECTED UNIT TESTS PASS; full checkout and hardware installation NOT RUN.
**Scope:** Installation and benchmark frontend isolation only. No biological prediction, benchmark execution, weight download, native bridge build, uninstall, or change to any running Mac task.

## Provenance and execution limits

The repository was inspected through authenticated GitHub reads at the exact baseline, including run.py, scripts/benchmark_assets.py, scripts/managed_install.py, scripts/benchmark_runner.py, scripts/local_bridge.py, scripts/local_bridge_activation.py, scripts/install_macos_bridge.py, the platform dependency locks and interpreter pins, installation smoke code, BENCHMARK.md, and frontend tests. Five original files were reconstructed in an isolated local Git source subset; their Git blob hashes were independently checked against the upstream blobs:

- scripts/benchmark_assets.py: b2483acbb412516ba17b9de8f234884359dc3a51
- scripts/managed_install.py: 14931ed12580ef890f99d73f1e371e9ae916bf49
- scripts/benchmark_runner.py: 4383fb2efd006b5015fdfbfd79e0bbc8e0f870c7
- BENCHMARK.md: 5c6539de898da2cb819c8b7e00effa8deeb3ee11
- test_benchmark_frontend.py: 3ba96839cee4332947d50adcc2ce814f8e1635f9

The analysis sandbox cannot resolve GitHub over Git transport or directly access the owner's Mac. Therefore this is a verified source subset, not a remote fresh-clone installation. The candidate code, full unified diff and selected test log are delivered separately to the owner. Only this report is published to main; the implementation is not merged. No active or held Loop task was modified.

## Candidate modifications

1. scripts/benchmark_assets.py (+35/-43): remove implicit historical workspace discovery, direct_run.json, ALPHAFOLD_REUSE_ROOT, historical build layouts and legacy bridge fallback. find_builds accepts only explicitly specified, existing standardized asset roots. Core ML bridge selection is restricted to the current checkout's .alphafold/bridge; existing source/ABI/build/activation checks remain authoritative. Explicit weight reuse now copies bytes into a temporary file in the destination filesystem, validates the copied SHA256 and atomically replaces the destination. Reject symlink weight-cache paths and symlink download directories rather than following historical paths. Preserve both official archive and model-member SHA256 pins. Extract downloaded weights through a private temporary directory before validating and publishing.
2. scripts/managed_install.py (+18/-5): use the existing pinned managed interpreter recipe by default regardless of bootstrap interpreter version; verify the virtual environment's pyvenv.cfg home points to the current checkout's managed interpreter on both creation and reuse. Reject symlink download and partial-file paths. Preserve installation ownership, lock, pinned interpreter/archive validation, hash-locked dependencies, bridge build, and uninstall logic.
3. scripts/benchmark_runner.py (+7/-5): require the current checkout's managed worker interpreter on both platforms, and its managed Core ML bridge on macOS; remove external interpreter and bridge CLI overrides. Do not alter the scientific worker body, configuration, timing, precision, placement gates or CUDA GPU rejection checks.
4. BENCHMARK.md (+14/-5): document the two-step preparation workflow, explicit copy-based asset reuse, removed external software overrides and unsupported relocation of an installed checkout.
5. test_benchmark_frontend.py (+64/-8): replace implicit-discovery expectations and add regression cases for explicit asset roots, copied weights surviving source removal, invalid hashes and symlink rejection, local bridge selection, managed base selection and prepare-only dispatch.

Total: 5 files, 138 insertions, 66 deletions. run.py is unchanged: python3 run.py --prepare provisions software and assets; a subsequent python3 run.py dispatches the default five-target suite without extra configuration. Use two ASCII hyphens in --prepare. The existing --managed-python option remains compatible; the candidate makes managed Python the default. --asset-dir is still an explicit user-owned storage override. --reuse-root accepts a standardized params/params_model_3_ptm.npz bundle, not an old Loop build search root.

## Preserved scientific and integrity contracts

AST comparison of the original and candidate confirmed unchanged GFP, TARGETS, WEIGHTS_SHA256, BRIDGE_SHA256 and STOCK_SHA256 assignments, and unchanged check_sequence, check_msa and prepare_target implementations. The worker body from the numerical/scientific imports through prediction and acceptance is AST-identical. No inference-core file, native bridge source/patch, FASTA/MSA bundle, lock file or interpreter pin was modified. The existing local bridge recipe, source hashes, ABI checks, generated binary hashes and smoke evidence remain in force; new local native binaries are not required to reproduce the historical binary hash. The model remains model_3_ptm, seed 42, three recycles, configured Main512/Extra5120, subbatch 16, template-free, no relaxation, cold plus default one warm prediction. Backend selection and refusal to report CUDA CPU fallback as GPU success are retained.

## Residual path review

In the changed runtime files, historical direct_run.json discovery, /Volumes paths, LOOP_WORKSPACE_ROOT searches, .loop/runtime build globs, cleanroom/venv selection and ALPHAFOLD_REUSE_ROOT discovery have been removed. ALPHAFOLD_BRIDGE_BUILD_ROOT remains an internally generated worker environment value referencing the verified checkout-owned bridge; the inference core uses that interface. The per-target MSA symlink remains: it points to the validated prepared input in the selected asset directory, not to a discovered historical build. The old binary hash constants remain unchanged for compatibility but no longer gate installation selection. Historical strings in tests are negative-test fixtures. Current-install absolute paths in ownership, pyvenv.cfg, CMake and build receipts are retained deliberately; fresh installation at another checkout path is the supported portable operation, not relocating an existing installed environment. The installer still depends on external OS prerequisites (macOS SDK/compiler, Linux/WSL2 NVIDIA driver); OS-managed caches are not claimed as checkout-owned. Explicit external assets remain allowed.

## Verification

Twelve selected standard-library frontend tests passed (0.070 seconds in the source-subset sandbox):

- test_reuse_roots_are_explicit_only
- test_explicit_weight_copy_survives_source_removal
- test_weight_copy_refuses_corruption_and_existing_symlink
- test_local_bridge_selection_never_uses_legacy_receipt
- test_pinned_interpreter_and_venv_base
- test_prepare_does_not_dispatch_prediction
- test_fixed_targets
- test_automatic_suite_and_explicit_overrides
- test_msa_identity_and_width
- test_manifest_freezes
- test_status_and_csv
- test_selected_verified_weight_member_and_tampering

The dispatch tests replace run_one with mocks; their printed PASS/PREPARED rows are synthetic control-flow evidence, not actual AlphaFold results. Weight/member fixtures are small synthetic bytes; no model weights were downloaded. AST parsing of all four changed Python files and git diff --check passed. Scientific AST invariance checks passed. No invocation of RunModel.predict or actual benchmark subprocess occurred.

Platform acceptance: Linux sandbox standard-library logic PASS (limited to these tests). macOS arm64 ANE hybrid/GPU native installation and runtime NOT RUN. Linux x86_64 NVIDIA CUDA installation and runtime NOT RUN. WSL2 CUDA installation and runtime NOT RUN. Complete fresh-clone installation/uninstall and complete repository test suite NOT RUN. The current pins and backend guards were inspected, not validated by new hardware executions.

## Remaining risks and next steps

The candidate changes the default base interpreter from optionally reusing a matching host interpreter to always provisioning the pinned standalone distribution. The real pinned interpreter, dependency wheels, SDK compatibility and native compilation need a later installation-only check on a free Mac and NVIDIA host. Existing installations built with older source identity may require a separate fresh checkout; do not uninstall or interrupt the owner's active clean-house or other tasks. The real system toolchain and driver must be present. The full repository suite, all five bundled alignment extraction tests, and real hardware smoke gates were not executed in this source subset. Source review is not biological numerical parity evidence. No automatic merge of candidate code is recommended before full-checkout regression verification; this report is not a claim that main contains the candidate changes.

For an independent fresh checkout at the pinned source, review/apply the supplied diff (git apply --check before git apply), inspect git diff, run the installation/frontend unit tests without accelerator prediction, and verify the allowed file scope. Only when the owner authorizes installation testing on an idle machine should python3 run.py --prepare be executed. Do not execute the subsequent python3 run.py as part of this review.

## Publication boundary

This documentation-only publication records completed work and the limitations above; the candidate implementation remains local. No remote source code, dependency, asset or benchmark configuration was changed.
