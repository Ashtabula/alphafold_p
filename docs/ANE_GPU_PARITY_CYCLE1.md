# ANE/GPU parity Goal — Cycle 1

New Goal `chatgpt-alphafold-ane-gpu-parity-20261130-2050`, Run
`run-2205e7e200e3358d513e8ddad1104425155cf653eb0518bfbccbaa503bf0a89e`.
This is an active engineering checkpoint, not overall acceptance. The prior
cancelled Goal remains cancelled. Its final report is unchanged and preserved.

The remote fresh checkout is private `Ashtabula/alphafold_p` main at admitted
`6b37c3f5f5d293e37548d114e62a53b0356376c8`. Public source is provenance only.
No model or production runtime dispatch was changed. New flags only extend the
authentic benchmark with repeated warm samples and a separate diagnostic pass.

## Strategic guidance and scope

- GOAL_ALIGNMENT: establish a matched authentic r3 reference before choosing a
  different architecture-preserving ANE design. No quality reduction is allowed.
- PROGRESS_TO_ACCEPTANCE: fresh GPU reference identity, quality, repeated timing,
  memory, thermal observations and critical-path boundary costs are now measured.
- GOAL_DRIFT_CHECK: do not repeat standalone fixed Pair, selective precision or
  Extra MSA compaction experiments from the cancelled Goal. This cycle performs
  neither those experiments nor a synthetic performance substitute.
- CRITICAL_PATH: distinguish device framework time from host boundaries; choose
  a complete resident-group contract before implementing an ANE candidate.
- COURSE_CORRECTION: missing fresh-checkout packages/table and a setuptools
  import failure were repaired using retained dependencies and verified inputs.
  Both original failures remain recorded. Stop this cycle at measured reference
  and source-validation evidence; submit a bounded resident-group step for review.

## Authentic reference and fresh observations

Official model_3_ptm, GFP238, seed42, template-free, r3/four passes, subbatch16,
guarded Main MSA512→342, Extra MSA5120 unchanged. All353 raw/341 unique retained
UniRef rows are preserved. MSA SHA256 is
`880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94`;
parameter SHA256 is
`b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415`.
Both match retained baseline/provenance. The parameter archive retrieval receipt
is reused; the entire5.59GB archive was not downloaded or rehashed this cycle.

| Measurement | Fresh seconds |
|---|---:|
| Core ML preparation (combined conversion/compile/load) |3.617866|
| Separate JAX compile |7.754789|
| Cold prediction (includes lazy compact-model preparation) |57.050496|
| Warm1 |53.145054|
| Warm2 |51.202227|
| Warm3 |50.767313|
| Warm median / sample standard deviation |51.202227 /1.266055|
| Separate instrumented prediction |52.114433|

Historical fastest warm is48.910722s, not a fresh sample. The fresh range is
slower and is not redefined as meeting that historical target. pLDDT95.403898474
and pTM0.895366789563 match the retained baseline. Final pLDDT, atom positions
and masks are bit-for-bit equal; aligned CA RMSD is numerical zero
(7.23e-15Å). The instrumented prediction also has zero maximum pLDDT/coordinate
delta from the uninstrumented prediction. This establishes reference
reproducibility; it does not establish a tolerance for future ANE errors.

Peak process RSS5,191,139,328 bytes includes preparation and profiling.
Thermal endpoints and all warm sample readings were nominal. Python fallback
dictionary is empty; native compiler-failure-string count is0. Neither implies
zero native fallback. Native fallback counts, utilization and energy remain
unmeasured. MSA/feature preparation and relaxation are outside warm prediction.

## Critical-path measurements

These are from the separate instrumented run, excluded from warm speed evidence.

| Model group | Calls | Python API seconds | Native framework prediction seconds |
|---|---:|---:|---:|
| Extra row |160|3.671209|3.497867|
| Extra column global |64|1.225436|1.066829|
| Extra transition/OPM |160|5.422343|5.138717|
| Pair, Main plus Extra |208|8.458798|8.231293|
| Guarded Main MSA/OPM |192|23.207818|22.450793|

Main complete-block time35.076651s includes4.075821s outside model API calls.
Extra complete-block time13.554397s includes2.569622s outside API calls.
Block times contain their API times and must not be added to them. Remaining
end-to-end time also includes JAX/structure/callback orchestration. Host boundary
time is not all removable or exclusively memory copying. API feed byte counts
describe submitted arrays, not measured physical memory traffic; the
`weight_or_other_input_bytes` category includes unclassified activation names
(notably Extra column transposes and row pair bias). Do not call it weight-only
traffic. Main MSA/OPM submits approximately21.63GB activation-array bytes and
1.024GB other/weight-array bytes across192 calls.

The native timer brackets Core ML predictionFromFeatures, not isolated kernels.
The difference from Python predict is binding overhead, not ANE utilization.
See [Apple's timing API](https://apple.github.io/coremltools/source/coremltools.models.html).
[Apple Instruments](https://developer.apple.com/documentation/coreai/analyzing-model-runtime-performance-with-instruments)
is a possible runtime-device evidence route, but xctrace is not among the current
approved Host command families. No indirect invocation or permission bypass was
attempted. This optional probe is NOT_RUN, not a new mandatory gate.

## Storage, environment and failure history

All explicit generated artifacts/scratch are below the supplied task-local
LOOP_BUILD_ROOT. Inputs were copied and hash checked; dependency packages and
the patched native binding are reused read-only from the prior external-volume
checkout. This is not a clean dependency reinstall. Binding SHA256 is
`ced1984816bc4d72299342a5464c8bf757c05172c4fe545019af2d829368cd33`.
The retained community chemical table hash is
`24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451`;
equivalence to the originally pinned upstream table remains unverified.

Initial admission exit1 had missing packages/table. After copying the retained
inputs and table, metadata admission passed, but the first benchmark exited1
before inference with `ModuleNotFoundError: No module named 'distutils'`.
Processing the retained environment's site metadata repaired that actual
failure. Fresh actual imports then passed before the successful benchmark retry.
No failed artifact was deleted. Earlier cancelled-Goal scientific failures are
history, not newly assigned gates for this Goal.

Before the initial inspection: system free23,660,253,184 bytes, external
free814,583,201,792 bytes. Final benchmark JSON records before/after storage and
actual native compiled paths. Core ML still reports Apple-managed paths outside
the checkout; full internal-write redirection is not established. No cleanup ran.

## Evidence and next bounded step

Machine evidence is task-local, excluded from source snapshots:

- `.loop/runtime/parity-input-admission.json` — original FAIL.
- `.loop/runtime/parity-input-admission-repaired.json` — metadata repair PASS.
- `.loop/runtime/parity-runtime-admission-v2.json` — actual import admission PASS.
- `.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c1-gpu-compact-r3-v2/report.json`
  and native stdout/stderr — complete benchmark, profile and placement data.
- `.loop/runtime/parity-c1-baseline-measurement.json` — per-gate measurement
  integrity, source/native binding identity, historical comparison and failure history.
- `.loop/runtime/parity-c1-local-*` — current source regression evidence.
- `.loop/runtime/git-source/`, `git-push/`, `remote-cleanroom/` — exact private
  checkpoint/publication and actual fresh remote-source regression receipts.

The actual Codex session's turn_context identifies worker `gpt-6.1-sol`.
The run request selects independent Technical/Strategic AGY reviewers with AGY
credits allowed. Their actual invocation receipts are pending at this Runner
handoff; configuration does not prove launch, review acceptance or spending.
No paid OpenAI API or backend switch was used.

Current full local regression completed192 cases:191 passed,1 inherited skip,
including notebook_utils, native mask/fallback/template cases and CLI tests.
All observed project module origins were inside this current checkout. Exact
remote readback and the fresh remote-source suite are recorded separately in the
runtime publication and final cycle report; local tests do not substitute for
remote regression. Actual fresh crystal analysis and full CLI relaxation have
not been rerun in this reference-profiling cycle.

Recommended next bounded experiment: two consecutive complete Evoformer
iterations as one static resident graph, retaining each intervening Main
MSA/OPM and all five Pair updates, masks, biases, residuals and normalization.
Use authentic compact Main tensors with exact restoration of all masked rows
at the group boundary and keep full-shape fallback intact. Compare identical
final MSA+Pair output contracts to the current GPU path, isolate conversion,
compile/load and repeat native/wall timings, inspect per-operation assignment,
and localize intermediate error against the actual Haiku oracle. Start with one
two-layer group and bounded residency, not48 resident models. Negative timing,
native errors or unacceptable localized drift should close or repair that
candidate before full-model adoption. Complete fixed MSA and Pair models were
already slower historically: removing boundaries is a hypothesis, not a promise.

Overall ANE acceptance is **NOT_ACHIEVED**. No new ANE candidate was executed in
Cycle1. Runtime ANE evidence, matched candidate r3 performance/quality, final
crystal-reference comparisons and actual accepted-path CLI relaxation remain.
Full-shape fallback and the fastest historical GPU result remain preserved.
