# ANE/GPU parity Cycle 2: resident Evoformer lowering

The complete two-layer resident design does not meet GPU performance parity.
It stays opt-in in an experimental module; the production GPU and full-shape
fallback paths are unchanged. No model or scientific quality setting changed.
This is a bounded experiment, not full-model ANE acceptance or general ANE infeasibility.

Authentic model_3_ptm seed42, retained UniRef SHA256
`880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94`,
353 raw / 341 unique rows, template-free r0 pipeline produced first-pass Main
layer 0/1 entries and exits. Compact inputs are 342x238x256 MSA and 238x238x128
Pair. Captured layer chaining and full masked-row restoration are exact.
The capture is diagnostic; the historical 48.910722 s and fresh Cycle 1 median
51.202227 s measurements are full r3 observations and are kept separate.

The new OPM contracts one left projection channel at a time into [1,32,238,238]
and applies the matching output-weight slice before summation. The largest OPM
product is about 3.63 MB fp16, instead of the prior 116 MB product. There is no
rank-5 reshape/transpose. Bias is added once before division by mask.T@mask+1e-3.
All projections, masks, gates, residuals and the five intervening Pair updates
remain in order. Native layer_norm replaces the manual variance in the default
experimental graph. Explicit and SDPA attention retain uniform empty-key behavior.
The batched-head SDPA layout uses rank-4 reshape/transpose operations throughout.

Each benchmark ran in an isolated serial process. Five warm samples follow one
cold call. Reference calls export final MSA/Pair only. Initial one-layer probes
timed prepacked native predict only, with packing measured separately. Later
probes time packing, prediction and unpacking on every repetition and also retain
native timing separately. Diagnostic graphs export stages and are not speed evidence.

| Probe | Timing scope | Warm median s | Min–max s | Stdev s | MSA relative L2 | Pair relative L2 |
|---|---|---:|---:|---:|---:|---:|
| diagnostic-gpu-fp32-1 | stage diagnostic; not a speed comparison | 0.592847 | 0.544266–0.908731 | 0.149413 | 2.97895e-06 | 1.83658e-06 |
| diagnostic-ne-legacy-1 | stage diagnostic; not a speed comparison | 0.440858 | 0.436290–0.462771 | 0.010979 | 0.00241172 | 0.00194519 |
| diagnostic-ne-native-2 | stage diagnostic; not a speed comparison | 0.794410 | 0.776153–1.112513 | 0.147717 | 0.002551 | 0.00267461 |
| reference-1 | host reference call | 0.158072 | 0.157579–0.174273 | 0.007336 | 0.000309498 | 0.000274221 |
| reference-2 | host reference call | 0.318255 | 0.314861–0.336075 | 0.009737 | 0.000277118 | 0.000396053 |
| resident-all-1-explicit | native predict only | 0.286990 | 0.286250–0.298089 | 0.005125 | 0.00241172 | 0.00194519 |
| resident-all-2-explicit | pack + predict + unpack | 0.636752 | 0.634020–0.653562 | 0.008193 | 0.002551 | 0.00267461 |
| resident-gpu-1-batched | pack + predict + unpack | 0.391477 | 0.372783–0.425693 | 0.021102 | 0.000340858 | 0.000322064 |
| resident-gpu-1-explicit | native predict only | 0.269198 | 0.266476–0.281046 | 0.005654 | 0.000340858 | 0.000322064 |
| resident-gpu-2-explicit | pack + predict + unpack | 0.580126 | 0.579863–0.600063 | 0.010746 | 0.000318241 | 0.000490535 |
| resident-ne-1-batched | pack + predict + unpack | 0.360872 | 0.359646–0.386755 | 0.011431 | 0.00241172 | 0.00194519 |
| resident-ne-1-explicit | native predict only | 0.290150 | 0.286124–0.296020 | 0.003786 | 0.00241172 | 0.00194519 |
| resident-ne-1-sdpa | native predict only | 0.310380 | 0.305262–0.321290 | 0.006219 | 0.00241172 | 0.00194519 |
| resident-ne-2-explicit | pack + predict + unpack | 0.634131 | 0.632787–0.645337 | 0.005134 | 0.002551 | 0.00267461 |

The full machine observations, source/input hashes, conversion/compilation/load
times, per-operation static MLComputePlan assignments, native logs, thermal state,
storage before/after, process RSS and compiled paths are retained under
`.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c2-*`.
The manifest is `.loop/runtime/parity-c2-observations.json`. Compute plans show
static assignment, not actual utilization. Native fallback counts, energy,
utilization and aggregate compiler/service RSS remain UNMEASURED. Task-local
temporary paths cannot guarantee that every Apple-managed internal write is external.

Float32 small-shape tests use actual Haiku modules, asymmetric and empty masks,
nonzero projection/output biases, complete one/two-layer interleaving, compact
restoration and full fallback. Test tolerances remain rtol=atol=1e-3 for those
float32 translation checks. They are not a biological acceptance tolerance.
Authentic native/legacy fp16 and fp32 diagnostic graphs, plus explicit fp16 range
checks of Haiku intermediates and triangle products, are retained separately.
No full-model quality threshold was invented or loosened to accept this route.

Initial failed tests and their logs are retained: output SSA name collisions and
an SDPA mask shape error were repaired. One localization run also detected source
changes during testing and was superseded by a fresh unchanged-source run. Native
CPU_ONLY stage-export unit runs emit native BNNS graph compilation errors while
predictions still produce correct outputs. Internal fallback count is UNMEASURED;
the logs remain evidence and a pytest pass is not a claim of error-free device execution.

Source-only publication and local/fresh remote-source regression results are
recorded in `.loop/runtime/cycle-2-engineering-report.json` after publication.
The canonical private target is Ashtabula/alphafold_p, branch
`experiment/ane-gpu-parity-c2-resident-20261201`; no public push or main merge occurs.
Runtime arrays, packages, weights and native logs are excluded from the source commit.

Remaining original acceptance includes a faster valid ANE path, matched full r3
quality, aligned structures/crystal coverage, CLI relaxation, runtime contribution
evidence and independent Technical/Strategic acceptance. Current experiment
failure is not a failure imported from the cancelled prior Goal.

Preparation and process-memory measurements (seconds and GiB):

| Probe | Convert | Compile | Model load | Plan load | Cold | Peak process RSS GiB |
|---|---:|---:|---:|---:|---:|---:|
| diagnostic-gpu-fp32-1 | 1.123046 | 0.099143 | 0.126797 | 0.241778 | 2.060049 | 3.516 |
| diagnostic-ne-legacy-1 | 1.620332 | 0.089038 | 6.358140 | 6.531392 | 0.537046 | 4.518 |
| diagnostic-ne-native-2 | 3.133181 | 0.161644 | 13.263280 | 13.579720 | 1.324576 | 4.904 |
| resident-all-1-explicit | 1.543781 | 0.096815 | 6.387532 | not separately timed | 0.315705 | 3.298 |
| resident-all-2-explicit | 3.072198 | 0.158273 | 13.269926 | not separately timed | 0.674543 | 3.563 |
| resident-gpu-1-batched | 1.114466 | 0.084629 | 0.094070 | not separately timed | 1.574432 | 2.864 |
| resident-gpu-1-explicit | 1.560844 | 0.098025 | 0.117766 | not separately timed | 0.831052 | 3.232 |
| resident-gpu-2-explicit | 3.077503 | 0.162037 | 0.214761 | not separately timed | 0.915592 | 3.585 |
| resident-ne-1-batched | 1.140398 | 0.070402 | 431.012661 | not separately timed | 0.762982 | 2.747 |
| resident-ne-1-explicit | 1.575075 | 0.084476 | 6.619951 | not separately timed | 0.312734 | 3.330 |
| resident-ne-1-sdpa | 1.615073 | 0.077577 | 88.208201 | not separately timed | 0.338016 | 3.122 |
| resident-ne-2-explicit | 3.095943 | 0.149330 | 13.264177 | not separately timed | 0.675648 | 3.564 |

Stage errors from separate diagnostic graphs; these graphs are excluded from speed comparisons:

| Probe | Layer | Stage | Max absolute | Relative L2 |
|---|---:|---|---:|---:|
| diagnostic-gpu-fp32-1 | 0 | row | 1.52588e-05 | 1.02178e-06 |
| diagnostic-gpu-fp32-1 | 0 | col | 0.000267029 | 1.2018e-06 |
| diagnostic-gpu-fp32-1 | 0 | msa | 0.000617981 | 2.97895e-06 |
| diagnostic-gpu-fp32-1 | 0 | opm | 0.00117493 | 1.71056e-06 |
| diagnostic-gpu-fp32-1 | 0 | tmo | 0.00106049 | 1.55327e-06 |
| diagnostic-gpu-fp32-1 | 0 | tmi | 0.000907898 | 1.95511e-06 |
| diagnostic-gpu-fp32-1 | 0 | tas | 0.000793457 | 1.98891e-06 |
| diagnostic-gpu-fp32-1 | 0 | tae | 0.000785828 | 1.99688e-06 |
| diagnostic-gpu-fp32-1 | 0 | pt | 0.000762939 | 1.83658e-06 |
| diagnostic-ne-legacy-1 | 0 | row | 0.020319 | 0.00150832 |
| diagnostic-ne-legacy-1 | 0 | col | 0.404392 | 0.00406673 |
| diagnostic-ne-legacy-1 | 0 | msa | 0.46759 | 0.00241172 |
| diagnostic-ne-legacy-1 | 0 | opm | 1.8103 | 0.00280233 |
| diagnostic-ne-legacy-1 | 0 | tmo | 1.63943 | 0.00248172 |
| diagnostic-ne-legacy-1 | 0 | tmi | 1.34788 | 0.00266949 |
| diagnostic-ne-legacy-1 | 0 | tas | 1.15153 | 0.00252649 |
| diagnostic-ne-legacy-1 | 0 | tae | 1.11285 | 0.00246363 |
| diagnostic-ne-legacy-1 | 0 | pt | 0.85199 | 0.00194519 |
| diagnostic-ne-native-2 | 0 | row | 0.020319 | 0.00150832 |
| diagnostic-ne-native-2 | 0 | col | 0.404392 | 0.00406673 |
| diagnostic-ne-native-2 | 0 | msa | 0.46759 | 0.00241172 |
| diagnostic-ne-native-2 | 0 | opm | 1.8103 | 0.00280233 |
| diagnostic-ne-native-2 | 0 | tmo | 1.63943 | 0.00248172 |
| diagnostic-ne-native-2 | 0 | tmi | 1.34788 | 0.00266949 |
| diagnostic-ne-native-2 | 0 | tas | 1.15153 | 0.00252649 |
| diagnostic-ne-native-2 | 0 | tae | 1.11285 | 0.00246363 |
| diagnostic-ne-native-2 | 0 | pt | 0.85199 | 0.00194519 |
| diagnostic-ne-native-2 | 1 | row | 0.455833 | 0.00254934 |
| diagnostic-ne-native-2 | 1 | col | 0.579887 | 0.00290481 |
| diagnostic-ne-native-2 | 1 | msa | 1.02679 | 0.002551 |
| diagnostic-ne-native-2 | 1 | opm | 1.7337 | 0.00303801 |
| diagnostic-ne-native-2 | 1 | tmo | 1.71405 | 0.00298621 |
| diagnostic-ne-native-2 | 1 | tmi | 1.70741 | 0.00301534 |
| diagnostic-ne-native-2 | 1 | tas | 1.68292 | 0.00299186 |
| diagnostic-ne-native-2 | 1 | tae | 1.67048 | 0.00294132 |
| diagnostic-ne-native-2 | 1 | pt | 1.8754 | 0.00267461 |

The literal NumPy fp16-square emulation overflows at real Pair intermediates, including 96,399 squared elements in layer-0 outgoing triangle center normalization. MSA normalization squares do not overflow in these captured layers. This is a range hazard, not a measurement of native ANE accumulator precision. Rounded-operand/float32-accumulator triangle comparisons are retained separately.

Native and legacy layer-0 final array bytes are identical: True. Thus replacing the source variance formula did not reduce native drift in this experiment; compiler transformation/fusion has not been isolated. Drift is already visible at MSA row/column attention, before Pair triangle products.

A later full regression found a CPU_ONLY fp32 final-output-only normalization error (max MSA/Pair 0.418/0.879), although the stage-export graph matched Haiku. A bounded CPU_ONLY fp32 repair uses explicit variance instead of native layer_norm and preserves the final-only contract and original tolerances (repaired max errors 4.8e-7/2.1e-6). Both stage and final-only variants now have oracle tests. The original 198-pass/1-fail/1-skip regression is retained at `.loop/runtime/parity-c2-local-gate.json`; the fresh full regression uses the distinct `parity-c2-local-v2` label.

ANE/GPU lowering is unchanged by the CPU repair. A fresh export from the final source has byte-identical two-layer ANE MLProgram and constant weights to the measured package, verified in `.loop/runtime/parity-c2-export-binding.json`. This binds source to executable bytes; it is not a newly measured runtime sample. Earlier timings retain their actual source hashes.
