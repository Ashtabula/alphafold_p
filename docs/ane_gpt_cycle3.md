# Complete NCHW subgraph experiments (Runner cycle 3)

Engineering acceptance is **not established**. These experimental builders are
not selected by `RunModel` or `CoreMLHybridRuntime`. The valid GPU/C1/C2 paths,
full Extra-MSA execution and disabled production compaction are preserved.
[Current provenance](input_provenance_cycle3.md) records actual private source
reads, upstream distribution checks, input hashes and their limitations.

## Complete architecture and numerical checks

`macos_coreml_pair.py` implements the complete outgoing multiplication, incoming
multiplication, starting attention, ending attention and transition sequence.
Every residual is applied before the next operation. A channel-last projection
`X @ W + b` becomes a 1x1 convolution with `W.T[:,:,None,None]`; normalization
reduces the channel axis. Outgoing contraction is `left @ right.T`; incoming
is `right.T @ left`, preserving `kjc,kic->ijc`. Ending attention transposes both
pair activation and mask, and transposes the update back. Heads retain their
complete key sets and original bias, gate and output projections.

`macos_coreml_msa.py` implements complete row attention, ordinary or global
column attention, transition and OuterProductMean. Pair processing follows
separately; this graph is not advertised as a complete Evoformer iteration.
Global attention retains shared K/V and its original query scale. Binary masks
give the same masked average for positive integer key counts; empty columns
have zero average and uniform attention over all projected V, including nonzero
padded representations. OPM retains both projection biases, output bias,
`mask.T @ mask + 1e-3`, and divides the output bias by that same denominator.
The all-masked case therefore still contributes the original output bias.

Optional row-attention chunking slices only the independent row batch axis.
It keeps every row and every residue key, in order. The global/ordinary column
operation and OPM still see all rows. This is not padding compaction.
The synthetic native regression exercises a five-row input in chunks of two,
including the final partial chunk, asymmetric masks, empty rows/columns,
entirely masked input, nonzero padded activations and nonzero output biases.
Its16 MSA channels give two channels per head, exercising nontrivial query
scaling for ordinary and global attention; both strengthened cases pass.
Actual Haiku modules supply all four MSA and all five Pair reference outputs.
Both reusable runtime weights and one-layer constants are tested in fp32.

Fp32 uses the original finite -1e9 masked logit. Fp16 uses finite -1e4 to avoid
all-masked softmax NaNs after conversion; its approximate kernels and changed
reduction layouts require empirical validation. The passing fp32 tests do not
prove bitwise fp16 equivalence, arbitrary-mask generality or final-model parity
for a replacement. No candidate is adopted on these tests alone.

Thirteen targeted native tests passed with no skips, including existing cache,
fallback, callback-recovery, changed-shape retracing and input-owner regressions.
All source-bound test logs, JUnit and individual machine gates are retained under
`.loop/runtime/cycle3-native-targeted*`.

## Authentic Pair observations

`probe_complete_pair.py` uses the retained complete 238x238x128 GFP pair tensor,
official model_3_ptm layer-zero weights and actual Haiku operations as reference.
Each compute-unit configuration runs in a separate process. NCHW diagnostic
models export all intermediate stages; the existing fused model exports its
final output. These are diagnostic subgraph timings, not optimized inference
or an equal-output-contract production benchmark. Python input copies are timed
separately; native/device transfers remain included in predict time.

| fp16 units | existing fused warm | NCHW runtime warm | NCHW constant warm |
| --- | ---: | ---: | ---: |
| CPU_AND_NE | 291.19 ms | 460.98 ms | 80.67 ms |
| CPU_AND_GPU | 38.18 ms | 64.62 ms | 59.20 ms |
| ALL | 40.30 ms | 462.64 ms | 80.38 ms |

The fastest measured existing GPU Pair path remains faster than either NCHW
variant. CPU_AND_NE and ALL each retain four native `ANECCompile() FAILED`
messages across their variant streams; Python completion is not evidence of
no native fallback. GPU retains zero such messages. Native fallback counts and
actual ANE runtime utilization are unavailable; message counts are not fallback
counters. Energy/power is unmeasured.

Plans assign 165 nonconstant operations of the constant NCHW Pair diagnostic to
NE for CPU_AND_NE/ALL. This is assignment evidence only. Constant NE final error
versus JAX is max0.59363, relative L2 0.001770; reusable NE max0.49500,
relative L2 0.000400. These remain unadopted observations. The GPU constant
variant has max0.34592 and relative L2 0.000281; reusable GPU max0.34964 and
relative L2 0.000278. The fp32 GPU reference diagnostic reduces reusable final
maximum error to0.00006104 and constant final maximum error to0.00033569.

One-layer constants do not demonstrate bounded 4/8/12-layer Evoformer residency.
Chaining Pair stacks across layers would omit intervening MSA/OPM architecture,
so that shortcut is not implemented. Complete MSA+Pair grouping and reduced
dispatch/copy costs remain open work after numerical validation.

## Authentic MSA observations and full execution

On the retained 512x238x256 tensor, the first CPU_AND_NE complete MSA+OPM probe
measured runtime-weight warm3.15042s versus constant-weight warm0.41494s.
Constant maximum errors versus JAX were0.47079 for full MSA output and1.88073
for full pair output. It is not adopted. Plans assign210 nonconstant operations
to NE for the constant model, with no claim of actual utilization. Two native
ANE compiler messages remain recorded across the variant streams. Peak RSS
was6.25GiB. All rows, masks and complete intermediate outputs were retained.

The benchmark capture extension retains first Extra-MSA input/output arrays
without changing prediction math or production dispatch. Fresh r0/r3 GFP runs
use the same retained input hashes, seed42, model_3_ptm, template-free settings
and full row counts. Cold execution includes capture I/O and is labeled as such;
warm execution excludes it. MSA service time is not remeasured: the retained MSA
is reused and feature processing is reported separately. Current machine reports
record exact final comparisons, full regression and actual CLI results.

The failed historical Extra-MSA compaction experiment stays disabled. Clustered
compaction also stays disabled in production: prior paired diagnostic equivalence
does not establish a sufficient general dispatch guard or optimized latency.
No lower recycle count, dropped genuine MSA row, relaxed quality setting or
changed acceptance threshold is used to claim acceleration.

All new explicit packages/compiled models and caches are under supplied
`LOOP_BUILD_ROOT`. Reports record actual native artifact paths, peak RSS and
system/external free space around native work. Existing-fused Core ML internal
compiled paths are recorded separately by compute-plan inspection; setting
TMPDIR does not certify that every Apple internal write is external. Historical
misplaced artifacts, native crashes, failed mask reports and failed probes remain
retained. Optional runtime telemetry, CPU subbatch comparisons, relaxation and
generalization retain the original Goal's conditions; the50s r3 target remains
aspirational. Source publication or passing regression is not independent overall
engineering acceptance.

## Final current-cycle measurements

These are recorded observations, not independent acceptance. Native probe models remain unadopted.

| Stack | Units | Runtime warm ms | Constant warm ms | Native ANE compiler messages |
| --- | --- | ---: | ---: | ---: |
| msa | CPU_AND_NE | 3150.422 | 414.935 | 2 |
| msa | CPU_AND_GPU | 323.128 | 326.226 | 0 |
| msa | ALL | 2742.888 | 411.362 | 2 |
| extra | CPU_AND_NE | 9806.212 | 1372.283 | 2 |
| extra | CPU_AND_GPU | 1159.282 | 1065.053 | 0 |
| extra | ALL | 5020.407 | 1370.210 | 2 |

All Extra-MSA probes retain5120 rows and use256-row attention batches; column/global attention and OPM retain the full row axis. GPU configurations emitted no recorded ANE compiler messages. Message counts are not native fallback counts.

| Existing clustered MSA+OPM | warm ms |
| --- | ---: |
| CPU_AND_NE | 1087.735 |
| CPU_AND_GPU | 169.485 |
| ALL | 180.042 |

Existing models export final MSA/pair outputs, while NCHW diagnostics export intermediate outputs as well; this is not an identical-output-contract production comparison.

Unchanged full r0: PASS, warm14.755s, mean pLDDT92.225441. Full pLDDT, atom positions and atom masks compare bitwise with retained C2 output; no NCHW candidate is being returned.

Unchanged full r3: PASS, warm58.448s, mean pLDDT95.403898. Full pLDDT, atom positions and atom masks compare bitwise with retained C2 output; no NCHW candidate is being returned.

Current complete local regression: PASS, 183 passed, 1 skipped. The inherited TensorFlow placeholder skip remains separate from executed notebook utilities and native tests.

Fresh full CLI: PASS, total79.430s, mean pLDDT95.403898. Read its individual gates and timings for prediction/compilation, CPU AMBER relaxation, all238 residues, owner sequence and remaining violations. Full CLI time is not warm inference time.

The original in-progress Extra-MSA checkpoint used a misleading initial FAIL status; its exact snapshot is retained under `.loop/runtime/cycle3-extra-ne-inprogress-fail-snapshot.json`. Future probes use RUNNING until a terminal observation/failure. Actual native compiler failures are unchanged and retained separately. Optional plan-inspection exceptions are recorded without preventing prediction.

Source publication and fresh remote-source regression are recorded separately after the source snapshot, including exact remote readback. They do not establish overall engineering acceptance.
