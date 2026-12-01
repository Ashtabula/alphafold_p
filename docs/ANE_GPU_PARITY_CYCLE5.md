# Cycle 5: surgical MLP offload and scaling boundaries

Overall ANE/GPU parity remains **NOT_ACHIEVED**. A shared runtime-matmul ANE
MSA transition is compiler-clean and scales across all 48 authentic weight
sets. Its complete one/two-layer surgical hybrid beats the contemporaneous
fused GPU and identical split GPU controls in these bounded samples. A genuine
r0 run executed all 48 Main blocks per prediction on that route. Its small
paired median improvement is not robust evidence against the fastest GPU
observation in this cycle. No r3 campaign, default adoption, accepted-path
relaxation or final numerical acceptance follows from these observations.

The admitted private main commit remains
`6b37c3f5f5d293e37548d114e62a53b0356376c8`. Earlier checkpoints are retained.
`docs/ALPHAFOLD2_MACOS_FINAL_REPORT.md` is unchanged at SHA256
`74f7fb1a8b3d5d2f008a6aa70e7d83df43e5c15fbc341878c964719709abbbb9`.
Default GPU, guarded compact GPU, full-shape fallback, templates, relaxation
and production CLI dispatch remain intact. The new full-model route is exposed
only by the benchmark's explicit `--surgical-main` flag, restricted to admitted
r0/c2/guarded Main-MSA experiments. Production RunModel does not select it.

## Inputs and matched contracts

The retained official model_3_ptm weights, seed42, template-free GFP238 and
353-raw/341-unique UniRef alignment are reused. Alignment SHA256 is
`880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94`.
Main Layer0/1 Haiku arrays and the Extra oracle are rehashed against their
manifests in every probe. All 5120 Extra rows execute. They are all masked on
this GFP input; separate nonzero-bias, asymmetric, unmasked and empty-mask
Haiku tests are therefore essential and do not establish biological-input
generalization on their own.

Every timing process is isolated and run serially, with one first prediction
and five warm samples. Main comparisons begin at the same float32 HWC host
arrays and return only final float32 MSA/Pair arrays. Native transfers and
dispatch are included; fp16 entry/output conversions are timed explicitly.
Conversion, explicit compilation, loading, static compute plans, native API
intervals, packing/unpacking, thermal endpoints, RSS, compiled paths and both
volume storage snapshots are retained beside each report. First prediction
does not mean a cleared Apple cache. Production-reference initial preparation
combines conversion/compilation/loading; conversion alone is UNMEASURED there.

## Main surgical designs

The three-model design is GPU(row+column) -> NE(MSA transition) ->
GPU(OPM+complete Pair stack). The four-model ablation is GPU(row+column) ->
NE(MSA transition) -> GPU(OPM+triangle multiplication+triangle attention) ->
NE(Pair transition). All sigmoid operations and all attention remain on GPU.
GPU models share runtime weight interfaces across layers. Constant MLP models
use in-graph HWC/NCHW conversion; the dynamic alternative uses rank-3 matmul.
The split GPU controls have the same stages, I/O dtype and final host contract.
For dynamic Main the GPU ablation uses the same HWC matmul graph and runtime
weights; only the transition compute-unit selection differs.

Warm medians in milliseconds:

| Contract | One layer | Two consecutive layers |
|---|---:|---:|
| Fresh fused GPU reference |166.766|343.550|
| Three-model, constant NE MLP, fp32 I/O |161.816|314.130|
| Three-model matched GPU split, fp32 I/O |172.428|357.622|
| Three-model, constant NE MLP, fp16 I/O |224.033|367.935|
| Three-model matched GPU split, fp16 I/O |255.660|393.359|
| Four-model, constant NE MLPs, fp32 I/O |167.772|339.971|
| Four-model matched GPU split, fp32 I/O |185.625|350.235|
| Four-model, constant NE MLPs, fp16 I/O |227.064|387.687|
| Four-model matched GPU split, fp16 I/O |240.550|404.995|
| Three-model, shared dynamic NE MLP, fp32 I/O |161.769|323.477|

The three-model Pair error returns close to GPU precision: constant NE relative
L2 is0.000316/0.000458; dynamic NE is0.000317/0.000460, versus fused GPU
0.000274/0.000396 and split GPU0.000312/0.000448. Dynamic MSA errors are
0.000409/0.000453. Four-model fp32 Pair errors0.000394/0.000564 show that
offloading Pair transition buys little and adds drift. These are intermediate
observations, not an accepted biological tolerance.

## Native fp16 boundary repair and costs

The retained Core ML Python wrapper promotes fp16 inputs to float32, and its
native binding promotes fp16 outputs to float32. Initial dtype tests failed.
A separate task-local package was built from the hash-verified retained Apple
9.0 source, preserving the upstream GIL ownership repair. It supports fp16
MLMultiArray input/output directly; the retained installed dependency remains
unchanged. Its explicit loader checks the build receipt and binary SHA256
`0aed351d2d8a519d36789a157477c16caea3bd39e65fa8a06a2f4f12ef46b7ac`.
This is an experimental patched binding, not stock coremltools9.0.

MIL internal conversion ignores the requested output TensorType dtype unless
the program itself casts the output. Explicit fp16 placeholders/casts fix the
second observed contract failure. Tests check serialized output types and
host output types. Benchmarks assert native fp16 output on the selected route.
An intermediate Placeholder API error is also retained, then repaired without
changing assertions.

Isolated Main MLP fp32 medians are20.761 ms NE versus35.396 ms HWC GPU.
With native fp16 I/O they are88.720/111.306 ms under the identical final
float32 host contract. In the one-layer three-model hybrid, native predict
drops to144.752 ms but entry and final output conversion cost about45.846
and33.733 ms. Smaller intermediate arrays do not offset those conversions.
No fp16 I/O speed claim is made from native-only timing.

## Scaling 48 layers

Dynamic runtime-weight matmul compiles without the dynamic-convolution failure
seen in Cycle4. Isolated Main MLP/Pair MLP medians are25.397/9.735 ms, with
relative L2 error0.000379/0.000237, rank at most3, and all23 typed compute
operations preferred on NE. Untyped constants and output identity aliases have
no device assignment; they are not counted as compute operations. No CPU/GPU
compute operation is hidden in that accounting.

Eight distinct constant Main MLP models load in0.629 s total, after1.026 s
conversion and0.195 s explicit compilation. Their complete warm sweep is
153.372 ms. Extending to48 exposes a major boundary: the corrected streamed
probe takes **74.902 s per warm sweep**, with individual warm calls ranging
189.829–5603.225 ms. Conversion/compile/load totals are6.031/1.131/3.573 s.
Peak process RSS is5.522 GB; compilation is clean and every typed compute
operation is NE-assigned. Tiny weights and cheap initial loading do not prove
fast sustained switching. Internal eviction/fallback mechanisms are UNMEASURED.

The single shared dynamic model processes all48 distinct authentic weight sets
in1.069 s per warm sweep. Individual warm calls range20.930–28.048 ms.
Conversion/compile/load are0.176/0.050/0.819 s; peak RSS is3.781 GB. Every
layer is compared with the real Haiku Transition on the same authentic stage
input in a separate numerical pass. This tests distinct-weight residency and
MLP arithmetic, not48 consecutive complete Evoformer blocks.

The first48-model attempt unnecessarily retained all Haiku/native activation
arrays and was interrupted after two predictions. Its native streams,
5.639 GB peak RSS, RUNNING checkpoint and separate failure/exit receipt remain.
Managed session Ctrl-C produced KeyboardInterrupt and verified exit130, wrapper
reaping and stream closure. Python model handles ended with that process;
Apple service-cache release is UNMEASURED. No raw PID operation or cleanup was
used. Streaming oracles to external task storage and comparing separately
removed that retention; the sustained switching problem still reproduced.

The initial eight-model gate misclassified three untyped output aliases as
compute operations. Its FAIL remains; the separately named corrected gate
requires every typed operation on NE and excludes only constants/output aliases.

## Extra MLP and partial OPM pipeline

All ten512-row chunks are executed. Only the sigmoid-free ReLU MLP goes to
ANE. A single ordered GPU worker computes partial OPM for chunk k-1 while the
caller computes MLP k. Outstanding work is drained before any fallback. The
float32 join applies the original OPM bias once and the full original mask
denominator. API interval overlap is not hardware utilization.

| Whole5120-row contract | NE or NE+GPU ms | Matched GPU ms |
|---|---:|---:|
| MLP only, fp32 host contract |90.797|95.137|
| MLP only, fp16 boundaries |300.574|301.781|
| MLP/partial OPM pipeline, fp32 |405.941|406.028|
| MLP/partial OPM pipeline, fp16 |726.046|701.917|

These do not improve on the fresh production-builder control of387.223 ms
(Cycle4's384.881 ms is historical). That fresh control is retained as
`parity-c5-extra-production-gpu`. Extra execution is not integrated into the
full-model candidate. NE MLP relative L2 is0.000515 versus GPU0.000089
(fp32 I/O). Empty-mask Pair output is exact with fp32 boundaries; fp16 Pair
quantization contributes0.000175 relative L2. Synthetic unmasked/empty tests
verify the algebra separately.

Tiny16-channel native fixtures exposed mixed CPU/NE assignment in dynamic MLPs
and excess constant Extra MLP error. Their five test failures remain retained.
The experimental NE MLP builder now rejects unmeasured shapes rather than
generalizing from GFP. Positive native tests use standalone real Haiku
Transition/OPM modules at the measured342x238x256 Main,238x238x128 Pair and
512x238x64 Extra chunk shapes, including nonzero biases and three mask classes.
The final23-test native suite passes without relaxing numerical assertions.

## Genuine r0 observation and its limits

The first candidate encountered a read-only JAX host-view conversion error on
layer0, disabled itself, and executed GPU fallback for every block. Its zero
surgical calls/288 fallback records are an explicit FAIL, not ANE evidence.
The correction uses writable contiguous native inputs and preserves the full
GPU fallback. The benchmark now aborts any candidate measurement that uses
fallback, and a regression test verifies the read-only boundary and single
native-error disable behavior.

Fresh corrected serial r0 runs use identical source, inputs and quality settings:

| Measurement | GPU | Shared dynamic Main MLP hybrid |
|---|---:|---:|
| Cold prediction s |14.756|14.652|
| Warm median s |13.338351|13.042892|
| Warm min / max s |13.281639 /14.369911|12.926415 /13.469332|
| Warm stdev s |0.466035|0.219270|
| Core ML prepare s |3.349|3.397|
| Separate JAX compilation s |4.615|4.527|
| Mean pLDDT |92.225441|92.227134|
| pTM |0.877041298|0.877031413|
| Peak process RSS GB |6.122|6.053|

The hybrid executed288/288 Main blocks across cold plus five warm predictions,
with zero Python fallback and zero native compiler-failure messages. Extra stays
on GPU, with all5120 rows. Thermals are nominal at both endpoints and every
warm sample. Mean pLDDT changes by+0.001693; maximum residue delta is0.074484.
Aligned C-alpha RMSD versus the matched GPU is0.004710 Angstrom over238/238
residues; TM-score is0.999999322. Cold and warm arrays are bitwise reproducible
within each route.

The paired median difference is about2.2%, but the earlier same-cycle GPU median
is12.920311 s, faster than the candidate. That observation used the same GPU
dispatch/settings; later source changes affect the unused experimental adapter.
Five serial samples and endpoint thermals do not separate a small gain from
order/cache/system variability. No robust r0 acceleration or r3 performance
acceptance is claimed. The historical fastest GPU r3 remains48.910722 s;
Cycle1's fresh r3 median51.202227 s is a separate observation. This cycle runs
no new r3. No biological tolerance is fitted to the candidate's observed error;
accepted r3 quality, crystal-reference comparisons and CLI/relaxation remain
unmet acceptance work.

## Evidence, validation and publication

`.loop/runtime/parity-c5-observations.json` indexes raw reports and hashes;
`parity-c5-measured-table.md` retains cold/warm median/min/max/stdev.
`parity-c5-r0-observations.json` separates execution integrity from numerical
and final engineering acceptance. All43 benchmark process attempts are retained,
including the interrupted residency attempt and completed-but-invalid first
r0 candidate. Native stdout/stderr are never replaced by dispatch success.
The stream scan found no E5 or `ANECCompile() FAILED` string in Cycle5 benchmark
streams. Actual runtime ANE utilization, native fallback count and energy remain
UNMEASURED; static preferred placement is distinct from runtime telemetry.

Maximum benchmark process RSS is7.141 GB, including the fresh production Extra
control. Process RSS excludes aggregate Apple compiler/service memory.
All explicit generated packages, compiled paths, source copies, binding build,
oracles and scratch use the task's external-volume build root. System/external
free space is recorded around native work. Apple-managed internal cache/swap
writes cannot be certified absent from TMPDIR; observed system-volume changes
are retained without attributing every byte to this process. No existing,
failed or temporary data was automatically deleted.

Full local and actual remote-source regression outcomes, exact private source
snapshot/push/readback and fresh-clone receipts are recorded separately. The
remote run must execute tests in its fresh clone, with project imports verified
inside that clone. Dependencies and the verified chemical table may be reused
read-only; this is not a dependency reinstall. No public push or main merge is
performed. Actual counts and completion status are retained in the final
engineering report and the local/remote gate files, independently of this
source snapshot's publication time.

Before this source snapshot, full local regression completed259 passed and1
inherited TensorFlow placeholder skip in318.19 s. Every gate is true, including
source stability and current-checkout project imports. It covers notebook_utils,
mask/fallback/template and CLI suites as well as the23 new native cases. Two
BNNS repeated-output diagnostics in intermediate-export tests also occur in
Cycle4's retained regression streams; they are not suppressed or represented as
clean candidate compilation. The fresh remote-source run is pending at source
snapshot time and has its own required completion receipt.

Current Runner invocation identifies GPT/Codex `gpt-6.1-sol`. Requested roles
remain Codex worker and independent AGY Technical/Strategic reviewers with
expressly authorized AGY credits. Prior-cycle actual reviewer receipts are
historical; current-cycle independent reviews are not yet available. Actual AGY
spend is UNMEASURED. No paid OpenAI API, automatic backend switch, new Goal,
budget extension or control-plane mutation is performed.
