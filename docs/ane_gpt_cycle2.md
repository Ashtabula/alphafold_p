# Cycle 2: preparation identity, native ownership and adaptive-shape evidence

This continues the admitted private checkout at `0bd8fa7e34aec0f8f8ad635f574274d845964dfa`
and the retained Cycle 1 changes. [Input provenance](input_provenance_cycle2.md)
records exact source URLs, private blobs, upstream revisions, successful reads
and unavailable original-resource checks. No weights, results or caches belong
in the source snapshot. Engineering acceptance remains subject to independent
review and the unmet Goal requirements.

## Correctness repair

`CoreMLHybridRuntime.prepare` now identifies parameter contents (including
same-shape replacement and in-place NumPy mutation), shapes, all three module
prefixes, block count, both chunks, selected subgraphs, compute precision/units,
plan inspection and work directory. Partial preparation failures are retried.
New preparation clears obsolete compute plans and advances a generation token.
`RunModel` uses that token as a static argument to its separate Core ML JIT;
the JAX fallback JIT stays separate. Cumulative success/fallback counters remain
available through re-preparation and recovery.

The expanded recovery regression exposed four native segmentation faults
(exit 139) with the installed coremltools 9.0 binding. Failures and macOS crash
reports remain under `.loop/runtime`. Successful recovery alone did not justify
passing the test: asynchronous failure occurred during the subsequent changed
shape/reference calculation. Native frames include `_PyObject_Free`,
`MLFeatureValue dealloc`, `MLE5InputPortBinder reset` and the E5 reset queue.

The matching upstream fix is
[apple/coremltools#2829](https://github.com/apple/coremltools/pull/2829), merged as
`a207b1a3452eafe02f2d870f486287834af2c82d`. The repair script downloads official
9.0 source `428d4b2658dfc44194f27f4f36870751be402ff7` and applies only its explicit
GIL-acquiring NumPy owner deallocation method. Build preparation removes the
upstream `python -c` include probe and unrelated kmeans packaging step; it uses
the existing environment's NumPy headers. No model math changes in this repair.

The first repaired `libcoremlpython` SHA256 was
`be4ddecfda04deaf906170b00df44bb00dbc46ed4277430dc3eab9883ad86fac`.
The original binding, SHA256
`915f478a3f2a392077012f8dacd9ae433579cbb299019ef2df23217ce536ee67`,
is retained in `LOOP_BUILD_ROOT/coreml-binding-repair`. Activation changes only
the existing checkout-local environment. Version metadata still says 9.0;
the binary hash and upstream patch revision identify this repaired build.

The first repair build used `.loop/runtime/coreml-binding-build`, on the bound
external checkout, instead of its supplied `LOOP_BUILD_ROOT` subdirectory.
That artifact is retained. A second build completed under
`LOOP_BUILD_ROOT/coreml-binding-build`, with all configure/build stdout/stderr,
actual cache/temp variables, source checks, binary hash and surrounding free
space recorded. Every native command again used the trusted checked helper.
This corrects the first build's scratch-path and truncated-transcript limitations
without deleting its history. Activation accepts an explicit existing task-local
`--built-library` and replaces the environment library atomically.
The currently installed binding SHA256 is
`ced1984816bc4d72299342a5464c8bf757c05172c4fe545019af2d829368cd33`.
Both earlier binaries remain preserved by hash.

All ten targeted macOS tests then passed, with no skips. They include parameter
replacement, mutable contents, block/prefix/chunk changes, partial-preparation
retry, callback failure after success, JAX fallback, recovery, repeated
predictions, changed-shape retracing and full output parity. A new ownership
test verifies that an input array is eventually released, without leaking, while
the GIL is held. Native process completion and this subset are not overall
engineering acceptance.

Full regression then completed with 180 passing tests and one inherited
TensorFlow "Not a test" placeholder skipped, including `notebook_utils_test.py`.
It was repeated after the fully logged rebuild, with the same outcome and a
fresh checked machine report. No source changes occurred during either test run.

## Adaptive MSA experiments

`probe_adaptive_msa.py` compares candidate and original outputs at every fused
block on authentic `model_3_ptm` tensors with seed 42, identical quality settings,
template-free r0/r3 and the retained 353/341 UniRef input. It preserves row order,
every active row and the query. Fully masked padding can be represented by one
row only when the removed activations are identical. Ordinary column attention
also requires an active key at every residue. Pair computations, all projection
biases, normalization, OPM output bias and epsilon remain in the executed graph.

* Clustered 512 to 342 rows: all 96 r0 and 384 r3 cold/warm block comparisons
  were bitwise exact for every MSA and pair element after reconstruction.
* Extra MSA 5120 to 1 row: all 8 r0 and 32 r3 comparisons failed MSA equivalence.
  Maximum absolute masked-representation differences were 12 and 12.21875,
  respectively. Pair outputs were exact. Floating-point reduction/layout changes
  prevent accepting the identical-row mathematical simplification on these
  native fp16 kernels. Extra-MSA compaction remains disabled.

The default probe always returns original full outputs. The optional
`--return-verified-clustered` diagnostic returns a clustered candidate only
after comparing that exact invocation's complete representations for bitwise
equality; every unverified case and the extra stack retains the full path.
Paired probe timings include both executions and must not be called optimized
inference latency. No production compaction or generalization claim is made.

The paired full-path runs have mean pLDDT 92.22544 (r0) and 95.40390 (r3).
Their output PDBs were compared using the official RCSB 1GFL, 1W7S and 1EMA
downloads and a PyPI-hash-verified TM-tools 0.3.0 wheel. TM-align chooses the
structural alignment; all normalization lengths, sequences and coverage are
recorded in `structure-analysis/structure-report.json`.

| r3 reference | aligned CA | CA RMSD (angstrom) | TM / prediction | TM / reference |
| --- | ---: | ---: | ---: | ---: |
| 1GFL A | 230/238 | 0.46004 | 0.96060 | 0.99383 |
| 1W7S A | 227/238 | 0.43453 | 0.94897 | 0.99475 |
| 1EMA A | 225/238 | 0.34176 | 0.94208 | 0.99633 |

Reference parsing includes standard residues and MSE mapped to M; missing
residues and the CRO chromophore are excluded. Current 1EMA alignment coverage
differs from the earlier 221-residue comparison, so these RMSDs are not asserted
to use that earlier alignment.

The independent structure script uses DSSP-like hydrogen-bond energies and the
upstream donor/acceptor `TestBridge` orientation, with explicit regressions for
both parallel orientations and antiparallel cases. Both r0/r3 structures have
11 bridge-derived strand groups forming a connected cycle with degree two at
every node. This is a closed-barrel observation using the documented grouping
rule, not a full DSSP secondary-structure assignment.

## Measurement boundaries

`benchmark_real_gfp.py --separate-jax-compile` measures AOT compilation before
cold/warm execution and records whether cold includes compilation. The default
retains earlier semantics. Use fresh `--label` directories to preserve history.
MSA service time, feature processing, Core ML preparation, JAX compilation,
execution and full CLI/relaxation remain distinct quantities.

`probe_ane_transition_groups.py` tests authentic-tensor NCHW channel normalization
and 1x1 convolutions with runtime reusable weights versus bounded 4/8/12-layer
constant-weight projection groups, on CPU_AND_NE, CPU_AND_GPU and ALL. These
isolated transition groups omit intervening attention/multiplication and cannot
replace Evoformer blocks or establish a full-stack ANE speedup. Native failures,
latency, assignment plans and peak RSS are recorded. Actual ANE runtime use,
native fallback counts and energy/power remain unavailable unless measured;
neither a compute-unit selection nor a plan certifies utilization.

All nine writable-input projection configurations completed. Initial read-only
NumPy views from JAX caused two runtime-input conversion failures; those original
directories and native ANE compiler messages remain preserved. The corrected
probe explicitly copies writable fp32 runtime inputs, as the existing hybrid
runtime already does. Constant-group versus runtime-reusable warm medians are:

| layers | CPU_AND_NE constant / runtime | CPU_AND_GPU constant / runtime | ALL constant / runtime |
| ---: | ---: | ---: | ---: |
| 4 | 17.91 / 127.43 ms | 24.27 / 55.77 ms | 17.92 / 126.46 ms |
| 8 | 33.45 / 253.84 ms | 44.86 / 104.24 ms | 33.31 / 253.40 ms |
| 12 | 48.50 / 378.92 ms | 65.28 / 139.06 ms | 48.51 / 380.09 ms |

These results favor bounded constant weights in this isolated projection test.
The variants are not bitwise equal: maximum absolute differences reach 1.0;
relative L2 differences range from 0.0001466 to 0.0005344. Native `ANECCompile`
failures in runtime-weight probes remain in the native streams even when Python
prediction completes. This does not establish a numerically accepted full-stack
replacement, runtime ANE utilization or absence of native fallback.

The separately compiled full r3 GPU run measured Core ML preparation 3.212 s,
JAX compilation 7.613 s, cold execution 58.509 s and warm execution 58.589 s,
mean pLDDT 95.403898, peak RSS 6.51 GiB and empty Python fallback counters.
This preserves the fastest valid full-model GPU strategy. The aspirational
50-second warm target is not met and is not treated as a mandatory gate.

The isolated tuned JAX CPU r3 run (subbatch 16) measured compilation 14.161 s,
cold execution 692.343 s, warm execution 692.556 s, mean pLDDT 95.403621 and
peak RSS 3.90 GiB. Current CPU and GPU use the same input SHA, seed, model,
recycles, template setting and quality settings. GPU warm execution is 11.821x
faster in this comparison. Outputs are not bitwise identical: maximum pLDDT
difference is 0.06594, maximum raw atom-position difference 0.26911 angstrom,
and aligned CA RMSD 0.009004 angstrom (unaligned 0.16273). A standalone public
NSProcessInfo sample during CPU warm inference reported nominal thermal state;
this is one measured sample, not a claim about the entire run's thermal history.
Later benchmark heartbeats include that public thermal-state measurement when
available. It does not gate or alter inference. Energy/power is not measured.

Current machine reports under `.loop/runtime` are the authority for actual test,
CLI and remote-clone outcomes. Original failures remain preserved separately.
The final corrected-binding local regression passed 180 tests with one inherited
TensorFlow placeholder skip, including notebook utilities. The fresh full CLI
passed all five gates: all 238 residues, owner sequence, relaxed PDB, successful
entrypoint and zero remaining relaxation violations. Full CLI time was 81.763 s,
including 69.705 s prediction/compilation and 5.650 s CPU AMBER relaxation.

Guarded clustered-MSA candidate execution passed 96 r0 and 384 r3 paired
intermediate comparisons and bitwise final pLDDT, atom-position and atom-mask
comparisons against the unchanged GPU path. Query and active-row order were
preserved. Every extra-MSA call retained its full original shape; production
compaction remains disabled. Paired diagnostic timings are not optimized latency.

Isolated warm r0 CPU/GPU/CPU_AND_NE execution measured 173.343/14.725/179.686 s;
r3 measured 692.556/58.589/715.620 s. CPU_AND_NE did not improve full-model latency.
Its r3 native streams retain ANE compiler failures despite empty Python fallback
counters. Native fallback counts and actual ANE utilization remain unavailable.
CPU/NE aligned CA RMSD was 0.019290 angstrom at r0 and 0.008629 at r3; maximum
pLDDT differences were 0.32837 and 0.543924. These are measured differences,
not a claim of bitwise backend equivalence or accepted ANE acceleration.

Full native Pair/MSA/Extra-MSA NCHW attention groups, complete ANE residency
evidence, safe production adaptive dispatch and independent acceptance remain
open work; no subset or source publication closes those requirements.
