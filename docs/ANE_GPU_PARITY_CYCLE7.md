# Cycle 7: opt-in Main stack, causal timing and CPU AMBER

This is an experimental route, default OFF, pending independent Technical and
Strategic acceptance. Main remains at admitted private commit
`6b37c3f5f5d293e37548d114e62a53b0356376c8`. The historical final report remains
unchanged at SHA256 `74f7fb1a8b3d5d2f008a6aa70e7d83df43e5c15fbc341878c964719709abbbb9`.
No public publication or main merge is authorized or performed.

The CLI and CPU AMBER measurements satisfy the fixed accuracy/output checks,
but repeatable causal ANE attribution remains unresolved pending independent
review. The reversed pair's median advantage is only0.145396s against1.295027s
combined stdev; the pooled advantage is1.372796s against1.791483s combined
stdev. The supportive pooled Mann–Whitney result does not erase this order/block
uncertainty. Combined stdev is descriptive, not a new owner-imposed threshold.
No overall engineering PASS or default-path promotion is claimed.

## Runtime selection

`run_alphafold.py --coreml_experimental_ane_main_stack=true` requires
`--use_coreml=true --coreml_compact_main_msa=true` and a GPU base runtime.
The flag passes through RunModel to CoreMLHybridRuntime. The runtime builds
three shared models directly from its current original runtime weights under
its task-local work_dir: row/column attention on CPU_AND_GPU, MSA transition
on CPU_AND_NE, and complete OPM/Pair on CPU_AND_GPU. Conversion, compilation,
loading, compiled paths and static per-operation compute preferences are
retained separately. No pre-baked probe report is an integration dependency.

Stock Core ML uses fp32 activation I/O and fp32 runtime weights, with the same
internal fp16 precision policy. Fast fp16 I/O and fp16 runtime weights require
explicit selection of the task-local experimental native binding. Direct CLI
selection is `--coreml_experimental_fp16_bridge=true`, before Core ML imports;
the measured harness can explicitly load the same binding before runpy.
Both routes require binary SHA256
`0aed351d2d8a519d36789a157477c16caea3bd39e65fa8a06a2f4f12ef46b7ac` under the
bound LOOP_BUILD_ROOT. A missing binding automatically uses the stock-compatible
fp32 contract; a mismatched binary is never loaded. The runtime independently
verifies the loaded binary path and hash before using fp16 I/O.
Cycle7 ANE and exact-stack GPU ablation measurements explicitly use the patched
fp16 bridge. Production GPU controls use the retained fp32-compatible ownership
repair binding. No Cycle7 full-CLI performance claim is made for the stock fp32
ANE stack fallback.

This is **not stock coremltools 9.0**. Build provenance remains in the retained
`parity-c5-fp16-bridge/source-gate.json`, `build-gate.json`, both native build
streams and the checked build receipts. `prepare_fp16_bridge.py` starts with
retained Apple 9.0 source and the previous GIL ownership repair, adds native
half input/output handling, corrects half item size, removes the original half
output-to-float conversion and disables the Python fp16-to-fp32 promotion only
in the task-local package. `build_fp16_bridge.py` builds this library through
the checked CMake route. The retained scientific installation is unchanged.
Source/build/binary verification does not independently establish accuracy.

All 48 Main layers and every intervening attention, normalization, residual,
MLP, OPM and Pair operation execute in their original order. Compaction and
restoration happen once per stack. All 5120 Extra MSA rows remain on the
original GPU path; no row or recycle reduction is introduced. Only supported
GFP shapes are admitted. Templates, unsupported shapes and preparation errors
use the full-shape path; training and Haiku initialization never enter the
stack callback. A mid-stack native error disables the candidate and replays
from untouched fp32 entry activations on full-shape GPU. GPU fallback errors
propagate. Defaults and full CLI/relaxation functionality remain available.

## Measurement contracts

Authentic GFP238, model_3_ptm, seed42, template-free, 353 raw/341 unique UniRef
MSA rows (SHA256 `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94`),
guarded Main 512 to342, all5120 Extra rows, official weights, subbatch16 and
three recycles (four passes) are unchanged. The balanced serial campaign order
is f16-gpu-b, f16-ne-c, f16-ne-d, f16-gpu-c, production-b. Each independent
process retains one cold and five warm samples, separate preparation and JAX
compilation, and a separate untimed intermediate capture. The exact GPU stack
ablation switches only the MSA model's compute selector on identical compiled
models, weights and I/O contracts. Cold does not mean cleared system caches.

All Cycle6 samples remain separate in their original reports, including the
51.161617s outlier. Pooled summaries retain all20 ANE, all15 exact GPU stack
and all10 production samples. Median, quartiles/IQR, min/max, mean, sample
stdev, combined stdev and two-sided Mann–Whitney U are descriptive; small
serial block counts and autocorrelation limit inference. No outlier is dropped
and no threshold is fitted to these observations. Historical48.910722s is
distinguished from fresh production observations.

The CLI harness executes the actual run_alphafold.py entry point using
precomputed retained MSA, models_to_relax=best, use_gpu_relax=false and identical
model/settings for opt-in ANE and opt-out production GPU. It records feature
generation, feature processing, Core ML preparation, prediction/JAX compilation
and CPU AMBER separately, captures actual AMBER energies and violations, and
checks standard PDB/mmCIF, ranked, confidence/PAE, ranking and timing outputs.
The fixed pre-candidate accuracy contract remains CA RMSD<=0.03511813 Angstrom
over238/238 CA, mean pLDDT delta<=0.1 and pTM delta<=0.001. The same CA bound
applies after AMBER; it is not loosened for a relaxation result. Crystal
comparisons retain authenticated1EMA/1GFL/1W7S bytes and explicit coverage.

Compiler-failure strings, Python fallback counters, layer calls, memory,
thermals, paths and preferred device assignments are measured. Runtime ANE
utilization, native fallback counts and energy are **UNMEASURED** optional
telemetry. A CPU_AND_NE selector alone is not acceleration proof. Static
assignment plus matched causal ablation and complete-model speed/quality must
be assessed by independent reviewers.

Explicit build/cache/scratch/model paths stay on the bound external checkout.
Reports record free space on both system and external volumes. Apple-managed
internal compiled paths can still occur despite external TMPDIR; recorded
paths are disclosed and absence of internal writes is not claimed. No failed
or historical artifact is deleted. No device locks, old-runner exit gates,
new Goal, backend switch or budget renewal is introduced.

Machine results and full receipts are collected in
`.loop/runtime/cycle-7-engineering-report.json`. Local and actual remote-source
regressions, private create-only publication and exact remote readback are
separate evidence; CLI exit0 is never overall engineering acceptance. Current
Cycle7 independent reviews are Controller-owned and pending. Invocation
receipts, not this document, establish worker/reviewer backend and credit
settings; actual AGY spend is UNMEASURED.

## Recorded observations

### Fresh Cycle 7 r3 blocks

| Route | Cold s | Warm median / min / max / sample stdev s | Peak RSS GiB |
|---|---:|---|---:|
| f16-gpu-b | 52.117851 | 49.035388 / 48.113822 / 49.753069 / 0.737231 | 4.635 |
| f16-ne-c | 47.654708 | 46.501173 / 46.169251 / 48.218485 / 0.810737 | 5.792 |
| f16-ne-d | 49.083211 | 47.214796 / 45.514163 / 48.914317 / 1.234214 | 6.217 |
| f16-gpu-c | 50.073260 | 47.360192 / 47.129017 / 48.080520 / 0.392186 | 6.117 |
| production-b | 55.484263 | 53.096593 / 52.918950 / 53.200455 / 0.112331 | 6.072 |

All warm samples, untrimmed:

- f16-gpu-b: 49.608359666, 49.753069000, 48.324967750, 49.035388417, 48.113822416 s.
- f16-ne-c: 46.836921500, 46.501172959, 46.169251042, 46.434340625, 48.218484833 s.
- f16-ne-d: 46.743440417, 48.914317041, 47.524237625, 47.214795958, 45.514162625 s.
- f16-gpu-c: 47.360191541, 47.188653000, 47.659593375, 48.080520166, 47.129016500 s.
- production-b: 52.918950042, 53.177898541, 53.200455041, 53.054714917, 53.096592959 s.

Alternating pairs:

- f16-ne-c versus f16-gpu-b: median gain 2.534215s; combined stdev 1.095813s; exceeds combined stdev: True.
- f16-ne-d versus f16-gpu-c: median gain 0.145396s; combined stdev 1.295027s; exceeds combined stdev: False.

Cycle 6 remains separately reported in ANE_GPU_PARITY_CYCLE6.md and its original raw reports. The original ANE median47.149242s and closing45.463174s are not substituted for either new block.

### Pooled Cycle 6 + Cycle 7

| Route | n | Median | IQR | Min | Max | Mean | Sample stdev |
|---|---:|---:|---:|---:|---:|---:|---:|
| f16-ne | 20 | 46.467757 | 1.790741 | 44.473924 | 51.161617 | 46.633498 | 1.578766 |
| f16-gpu | 15 | 47.840553 | 1.032004 | 47.129017 | 49.753069 | 48.056098 | 0.846706 |
| production | 10 | 53.189177 | 0.418576 | 52.918950 | 54.663741 | 53.386772 | 0.533357 |

Two-sided Mann–Whitney U, retaining all samples:

- ANE versus f16-gpu: U=51.000000, p=0.00102587285; median gain=1.372796s; combined stdev=1.791483s.
- ANE versus production: U=0.000000, p=1.20094411e-05; median gain=6.721420s; combined stdev=1.666425s.

Campaign machine gates: {"f16-gpu-b_complete": true, "f16-gpu-b_integrity": true, "f16-gpu-b_accuracy": true, "f16-gpu-b_coverage": true, "f16-ne-c_complete": true, "f16-ne-c_integrity": true, "f16-ne-c_accuracy": true, "f16-ne-c_coverage": true, "f16-ne-d_complete": true, "f16-ne-d_integrity": true, "f16-ne-d_accuracy": true, "f16-ne-d_coverage": true, "f16-gpu-c_complete": true, "f16-gpu-c_integrity": true, "f16-gpu-c_accuracy": true, "f16-gpu-c_coverage": true, "production-b_complete": true, "production-b_integrity": true, "production-b_accuracy": true, "f16-ne-c_median_beats_controls": true, "f16-ne-d_median_beats_controls": true}. Overall engineering acceptance remains independent and pending.

### Actual CLI and CPU AMBER

ane: CLI status PASS, peak RSS 5.513GiB; timings in seconds:

```json
{
  "features": 0.007565736770629883,
  "process_features_model_3_ptm_pred_0": 0.8660950660705566,
  "predict_and_compile_model_3_ptm_pred_0": 61.79005002975464,
  "coreml_prepare_model_3_ptm_pred_0": 4.833460540976375,
  "coreml_compact_lazy_prepare_model_3_ptm_pred_0": 0,
  "predict_and_jax_compile_model_3_ptm_pred_0": 56.95658948877826,
  "relax_model_3_ptm_pred_0": 6.563847780227661
}
```

AMBER debug: {"initial_energy": 5674.704116979494, "final_energy": -4707.278646556291, "attempts": 1.0, "rmsd": 0.39273961273921326}; violations: {"model_3_ptm_pred_0": {"remaining_violations": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "remaining_violations_count": 0.0}}.

Runtime: {"calls": 4, "executed_layers": 192, "fallbacks": [], "disabled": false, "io_dtype": "float16", "layers": 48, "experimental_only": true, "native_fallback_count": "UNMEASURED", "energy": "UNMEASURED", "actual_ane_utilization": "UNMEASURED"}; machine gates: {"cli_exit_zero": true, "relaxed_pdb_present": true, "relaxed_sequence_matches_owner": true, "zero_relax_remaining_violations": true, "all_238_residues": true, "no_python_fallback": true, "all_48_by_4_layers": true, "no_stack_fallbacks": true, "msa_typed_ops_prefer_ne": true, "three_on_demand_models": true, "verified_fp16_runtime_contract": true, "standard_outputs_present": true, "mmcif_atom_coordinates_present": true, "best_ranked_is_relaxed": true, "amber_finite_decreasing_energy": true, "amber_cpu": true, "matched_full_settings": true, "compiler_clean": true, "rss_within_16gib": true, "nominal_thermals": true}.

gpu: CLI status PASS, peak RSS 6.094GiB; timings in seconds:

```json
{
  "features": 0.007565975189208984,
  "process_features_model_3_ptm_pred_0": 0.8693802356719971,
  "predict_and_compile_model_3_ptm_pred_0": 65.735102891922,
  "coreml_prepare_model_3_ptm_pred_0": 3.8694320000358857,
  "coreml_compact_lazy_prepare_model_3_ptm_pred_0": 0.4640152920037508,
  "predict_and_jax_compile_model_3_ptm_pred_0": 61.86567089188611,
  "relax_model_3_ptm_pred_0": 5.804431200027466
}
```

AMBER debug: {"initial_energy": 6638.710493385901, "final_energy": -4719.578319043434, "attempts": 1.0, "rmsd": 0.38901404803733497}; violations: {"model_3_ptm_pred_0": {"remaining_violations": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "remaining_violations_count": 0.0}}.

Runtime: {}; machine gates: {"cli_exit_zero": true, "relaxed_pdb_present": true, "relaxed_sequence_matches_owner": true, "zero_relax_remaining_violations": true, "all_238_residues": true, "compact_main_msa_executed": true, "no_python_fallback": true, "standard_outputs_present": true, "mmcif_atom_coordinates_present": true, "best_ranked_is_relaxed": true, "amber_finite_decreasing_energy": true, "amber_cpu": true, "matched_full_settings": true, "compiler_clean": true, "rss_within_16gib": true, "nominal_thermals": true}.

Matched CLI structure comparisons: {"unrelaxed": {"ca_rmsd_angstrom": 0.003769360673254943, "coverage": 238, "tm_score": 0.9999995656767086, "sha256": {"/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpu_parity_20261201_015150_222388Z/.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c7-cli-ane/gfp/unrelaxed_model_3_ptm_pred_0.pdb": "42a2bb1c2746f64878c0f02086f3d64befde9f8e0f2f41c9dc0ed505fb9fae20", "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpu_parity_20261201_015150_222388Z/.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c7-cli-gpu/gfp/unrelaxed_model_3_ptm_pred_0.pdb": "0bd149e2f8a53cd1cb194a04afa3227e2fc5df1a35f14daa8648acaeab653a88"}}, "relaxed": {"ca_rmsd_angstrom": 0.010811455905676675, "coverage": 238, "tm_score": 0.9999964269673686, "sha256": {"/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpu_parity_20261201_015150_222388Z/.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c7-cli-ane/gfp/relaxed_model_3_ptm_pred_0.pdb": "7925ddefeafe3eca533fbcce47dacd741629170d06d1d9a92da935b1322c2aee", "/Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpu_parity_20261201_015150_222388Z/.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c7-cli-gpu/gfp/relaxed_model_3_ptm_pred_0.pdb": "1c2b0dca5c92aa88cc044c327f1f34933da176e363640a9bcba08ce7a07fed7c"}}}.

CLI comparison machine status: PASS; gates: {"ane_cli_gates": true, "gpu_cli_gates": true, "unrelaxed_accuracy": true, "relaxed_accuracy": true, "plddt_delta": true, "ptm_delta": true}. No relaxed-structure tolerance was changed.

| CLI output | Reference | CA RMSD Angstrom | TM-score | Aligned residues | Reference coverage |
|---|---|---:|---:|---:|---:|
| parity-c7-cli-ane/unrelaxed_model_3_ptm_pred_0.pdb | 1GFL | 0.459581 | 0.960607 | 230 | 1.000000 |
| parity-c7-cli-ane/unrelaxed_model_3_ptm_pred_0.pdb | 1W7S | 0.434369 | 0.948972 | 227 | 1.000000 |
| parity-c7-cli-ane/unrelaxed_model_3_ptm_pred_0.pdb | 1EMA | 0.341797 | 0.942084 | 225 | 1.000000 |
| parity-c7-cli-ane/relaxed_model_3_ptm_pred_0.pdb | 1GFL | 0.471367 | 0.960306 | 230 | 1.000000 |
| parity-c7-cli-ane/relaxed_model_3_ptm_pred_0.pdb | 1W7S | 0.438884 | 0.948806 | 227 | 1.000000 |
| parity-c7-cli-ane/relaxed_model_3_ptm_pred_0.pdb | 1EMA | 0.345639 | 0.942005 | 225 | 1.000000 |
| parity-c7-cli-gpu/unrelaxed_model_3_ptm_pred_0.pdb | 1GFL | 0.460037 | 0.960596 | 230 | 1.000000 |
| parity-c7-cli-gpu/unrelaxed_model_3_ptm_pred_0.pdb | 1W7S | 0.434532 | 0.948972 | 227 | 1.000000 |
| parity-c7-cli-gpu/unrelaxed_model_3_ptm_pred_0.pdb | 1EMA | 0.341761 | 0.942085 | 225 | 1.000000 |
| parity-c7-cli-gpu/relaxed_model_3_ptm_pred_0.pdb | 1GFL | 0.471824 | 0.960295 | 230 | 1.000000 |
| parity-c7-cli-gpu/relaxed_model_3_ptm_pred_0.pdb | 1W7S | 0.439418 | 0.948798 | 227 | 1.000000 |
| parity-c7-cli-gpu/relaxed_model_3_ptm_pred_0.pdb | 1EMA | 0.345724 | 0.942004 | 225 | 1.000000 |

Crystal coverage excludes missing/nonstandard residues exactly as in the retained analyzer; it is distinct from238/238 matched-output CA coverage.

Full local source regression: 280 passed, 1 skipped; status PASS; absolute test paths and project import origins are retained. Private branch experiment/ane-gpu-parity-c7-cli-20261201 is source-only. Exact private remote readback, fresh-clone path and actual remote-source regression are recorded after publication in parity-c7-remote-admission.json and the fresh clone’s parity-c7-remote-gate.json; local PASS alone does not establish remote clean-room PASS.
