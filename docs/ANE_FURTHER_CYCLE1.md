# Further ANE optimization, Cycle 1

Goal `chatgpt-alphafold-ane-further-20261201-0630`, Run
`run-6394307f260f94a71daae28dddcb1884f8abc875bd1163f894e329f79b0eb55d`.
Start: private Ashtabula/alphafold_p accepted commit
`f0a6be9a9362662746baf87bbe614241fb17f90c`.
This checkpoint is an opt-in experiment, **not overall engineering acceptance**.

The repaired native Main loop achieved an r0 warm median of **10.498088 s**,
versus archived accepted ANE r0 **11.112172 s**: 0.614084 s / approximately
5.5% lower. That historical comparison is noncontemporaneous. The new exact
GPU ablation measured **11.318578 s**, a difference of 0.820490 s; combined
sample standard deviation is 0.332974 s. There is one isolated block per route,
so order, caches and runtime variability remain limitations. No new r3 was run.
The best accepted r3 result remains **46.467757 s**; incremental r3 benefit is
**NOT_MEASURED**. CLI, CPU AMBER and final full-source acceptance remain pending.

GOAL_ALIGNMENT: improve the accepted GFP ANE path without changing science.
PROGRESS_TO_ACCEPTANCE: measured authentic two-layer and full r0 candidate pairs.
GOAL_DRIFT_CHECK: no archived performance baseline or cancelled bridge experiment
was repeated; no larger target was run. CRITICAL_PATH: validate scaling of native
handoffs and output-buffer ownership before considering r3. COURSE_CORRECTION:
replace per-layer output backings after observing an actual r0 scaling regression.

## Input and source identity

The retained MSA, official weights, authentic Layer 0/1 oracle manifest and all
manifest entries were hash verified read-only. Verified SHA256 values:

| Input | SHA256 |
|---|---|
| UniRef MSA | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| model_3_ptm weights NPZ | `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415` |
| parity-c3-oracle manifest | `8c98cb461f0c9168dd8a914677683fdd0aa035b096d6493c021ec6e0efbe1dd6` |
| Retained FP16 bridge | `0aed351d2d8a519d36789a157477c16caea3bd39e65fa8a06a2f4f12ef46b7ac` |
| Initial native-loop bridge | `39258249a79379552c680c5040cb8eed799115e10d5cb08f2723287bd7473319` |
| Repaired two-slot bridge | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |

Retained input root is the completed parity checkout's
`.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/`.
Only the verified native dependency source/package was copied for an isolated
extension; the scientific installation and prior workspaces were not modified.
The new source template is `scripts/native_main_stack.inc`.

## Implemented contract

`build_stage` gains default-OFF stripped-input and MSA-lowering options.
MSA accepts only its activation and transition weights; row/column omits the
unused Pair mask. Native LayerNorm and float32 algebraic staging
`W1'=diag(scale) W1`, `b1'=offset W1+b1`, followed by fp16 weight staging,
remove two activation-sized affine operations. The folded MSA model has seven
typed compute operations, all statically preferred on Neural Engine.

The public ObjC++ runner owns Core ML allocated weights at initialization,
wraps invariant masks once per stack entry, releases the Python GIL for the
layer loop, and passes actual returned MLFeatureValue objects between stages.
CPU pointers are used only for owned entry/weight copies and final output
conversion, not intermediate handoffs. mach_absolute_time brackets each
predictionFromFeatures call; those times include framework work and are not
isolated kernel or utilization measurements.

IOSurface-backed CVPixelBuffer/MLMultiArray output backings worked with the
original logical shapes. Final code uses two alternating backing slots per
stage so the current Pair input cannot alias its next output. Requested logical
output storage is about 0.196 GB instead of 4.70 GB for 48 distinct sets;
physical residency and aggregate Apple-service memory are unmeasured.
FastPrediction/Infrequent hints are enabled only by the explicit experiment.
Low-precision GPU accumulation was left disabled. No dynamic convolution,
private API, row skipping, reduced recycling or production default change occurs.

## Authentic two-layer observations

Every timed route used a separate serial process, one cold and five untrimmed
warm samples. All use float32 host entry/exit, with packing, native loop and
unpacking recorded separately. These are new candidate configurations and
candidate-specific GPU ablations, not reruns of archived baselines.

| Candidate | Sum of native stage warm medians, ms/layer |
|---|---:|
| Stripped inputs, native handoff |143.990|
| Hints |143.995|
| IOSurface output backings |139.829|
| Hints + backings |139.370|
| Native LayerNorm + hints + backings |139.089|
| Folded affine + native LayerNorm + hints + backings |137.184|
| Folded 2D matmul |146.484|
| Folded transpose_y |137.385|

The archived comparable stage-median sum was 147.382 ms/layer. Folded 3D
reduces this by 10.198 ms/layer, projecting 1.958 s over 192 r3 layers. Its
two-layer native wall median is 274.955 ms; complete float32-host median is
361.637 ms, versus archived 377.477 ms. These timing scopes remain distinct.
The exact folded GPU ablation's MSA stage is 25.824 ms versus NE 13.078 ms,
an advantage of 12.745 ms/layer (archived 10.056 ms). Full-model attribution
cannot be inferred from that component result alone.

MSA/Pair oracle relative L2 is 0.000397637 / 0.000535055, slightly lower than
the archived approximately 0.000416 / 0.000537. Every requested backing was
used; retained outputs survived repeated calls, did not alias later results,
and an injected native error preserved entry arrays and allowed recovery.

## Scaling failure and bounded repair

The first r0 implementation used distinct output backings for every layer.
It was numerically valid but regressed badly: NE warm median 18.600204 s,
GPU 19.190253 s. All raw samples and native stage timers remain retained.
Warm NE MSA time rose to 2.35–2.97 s across 48 layers, despite a two-layer
projection near 0.63 s. Buffer footprint/cache behavior was a hypothesis;
physical memory traffic and cache causality were not measured.

The two-slot repair changes only output-options allocation/indexing. At two
layers its options and indices are identical, so the verified two-layer results
were reused instead of rerunning an unchanged microbenchmark. A new diagnostic
using authentic layers 0,1,0 exercised the first wrap: output matched a copying
stage control exactly, owned outputs survived reuse, and an error after the
wrap recovered correctly. This is a buffer correctness control, not a three-layer
Haiku or performance claim. The fresh native build, exact source delta and
unchanged compiled models were checked before the repaired r0 pair.

## Full r0 observations

GFP238, model_3_ptm seed42, original official weights and UniRef353 raw/341
unique, template-free, subbatch16, guarded Main512→342 and all5120 Extra rows.
Each r0 route executed one pass per prediction, 48 layers, cold plus five warm.
No previous production or accepted ANE performance path was launched.

| Route | Cold s | Warm median s | Sample stdev s | Peak RSS GiB |
|---|---:|---:|---:|---:|
| Per-layer backings NE, rejected |13.902526|18.600204|1.684902|5.390|
| Per-layer backings exact GPU ablation, rejected |12.875296|19.190253|2.030392|6.050|
| Two-slot NE |11.591803|10.498088|0.252548|6.039|
| Two-slot exact GPU ablation |12.211645|11.318578|0.217004|6.052|

Untrimmed repaired NE samples: 11.005068333, 10.338480875, 10.498088375,
10.483041125, 10.579391459 s. Repaired GPU samples: 11.805430917,
11.318578041, 11.386752708, 11.303263667, 11.298272625 s.
Original failed-scaling NE samples: 17.036167416, 17.989614000,
18.600203917, 20.156708708, 21.231655792 s. Original GPU samples:
20.551403541, 16.586112625, 21.829950792, 19.190253042, 18.228233166 s.

Both repaired outputs are bitwise equal to their corresponding pre-repair
candidate arrays, including cold/warm arrays. Against retained production GPU
r0 arrays, NE aligned CA RMSD is 0.018806815 A over 238/238 residues,
mean pLDDT delta 0.000883732 and pTM delta 0.0000253863; GPU ablation values
are 0.009282805 A, 0.001075006 and 0.0000311892. These meet the unchanged
0.03511813 A / 0.1 / 0.001 contract. Every route has 288/288 layers, zero
Python fallbacks, zero ANECCompile() FAILED messages, RSS below16GiB and
nominal recorded thermals. Actual ANE utilization, native fallback counts and
energy remain UNMEASURED.

## Validation, evidence and next direction

The initial targeted source suite passed36 tests, including stripped/default
interfaces, stock FP32 loader fallback and injected-error full-shape transaction
replay. A final unchanged-source targeted suite is recorded separately after
the ring repair. Source-only private checkpoint and fresh remote-source targeted
regression receipts are recorded after publication; full final-goal regression
and actual new-candidate CLI/CPU AMBER have not been claimed.

The SDK enum compilation failure and three initial NumPy folding-shape failures
remain retained, alongside their corrected attempts. The first compiled native
binary, source, build receipts and streams were preserved before the ring build.
No failed artifact or existing cache was cleaned. All explicit source copies,
packages, compiled models, scratch and caches use this checkout's LOOP_BUILD_ROOT.
System/external free space and actual compiler/runtime paths are in raw reports.
Apple-managed internal caches/writes cannot be certified absent from TMPDIR;
the first rejected r0 pair coincided with system free-space changes, without a
causal attribution. Git inspection also emitted a system-temporary-path warning.

Evidence index: `.loop/runtime/further-c1-observations.json`,
`further-c1-r0-admission.json`, `further-c1-ring-wrap-gate.json`,
`further-c1-ring-r0-admission.json`, `further-c1-r0-result-gate.json`,
and the `further-c1-native-*-gate.json` test reports. Native raw reports reside
under `.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build/native-main*`.
The ring candidate report is `native-main/ring-candidate.json`; it labels reused
micro evidence explicitly. R0 accuracy checks use retained GPU output arrays,
not new baseline inference.

The supported next direction for independent review is a bounded new-candidate
r3 pair using the two-slot implementation, with no archived baseline rerun.
R0 is promising but cannot establish a gain beyond accepted r3 variability,
four-pass accuracy or final CLI/AMBER acceptance. Rank2 async overlap was not
implemented in this cycle; the measured Rank1 route still has a justified
end-to-end validation step. Main, the accepted Cycle7 branch and prior Goals
remain unchanged. Independent Technical/Strategic acceptance is pending.
