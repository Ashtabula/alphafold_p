# Shape generalization: Cycle 1 — partial, numerical gate failed

This is an unaccepted implementation checkpoint, not completed generalization.
The bounded Cycle 1 action stopped at its first hardware numerical failure.
No tolerance was changed and no further model work was run after that failure.

The pinned HEAD remains `e7716dc712134d82d564d51eab92d75315a41e13` on
`experiment/ane-further-c3-cli-closeout-20261201`. Main, accepted branches,
historical artifacts, scientific installation and retained bridge were not
modified. The cancelled benchmark was not resumed. No commit, push, merge or
remote cleanroom regression was performed in this cycle.

## Implementation and removed shape dependencies

Current file/line inventory and exact source hashes are in the engineering JSON
linked below. The changes are:

| File | Previous dependency | Current behavior |
| --- | --- | --- |
| `alphafold/model/macos_coreml.py` | `(N,M,layers)==(238,512,48)`; compaction mandatory | Separate template/architecture boundary, live allocation admission before base graph compilation, lazy shape dispatcher, cached runner close |
| `alphafold/model/model.py` | Experimental Main required compaction | Compaction can be disabled; experimental multimer rejected explicitly; attention head configuration forwarded |
| `alphafold/model/macos_coreml_heterogeneous.py` | GFP-only NE guard and literal attention heads | Actual positive graph dimensions; heads from projection weights/config with backward-compatible defaults |
| `alphafold/model/macos_coreml_stack_builder.py` | `build_stage(342,238,...)`, default 48 layers, timestamp directories | Actual K/N/channels/layer count, deterministic specialization identity, hash-verified compiled cache, per-stage placement diagnostics, explicit backing selection |
| `alphafold/model/macos_coreml_surgical.py` | Default `(342,238,256)` and GFP-only benchmark guard | Callback-derived compaction or full K=M, explicit graph constraints, owned staging, full-input transactional fallback |
| `scripts/native_main_integration.py` | Literal 48 layers | Complete contiguous weight-derived layer count and graph-derived input constraints |
| New `alphafold/model/macos_coreml_shapes.py` | Single compiled shape | Shape identity, conservative allocation estimates, live admission, bounded memory LRU and disk capacity refusal |

The experimental flags remain default-OFF. Ordinary FP32/GPU paths and template
paths remain available. Experimental Main excludes templates, multimer and
`outer_product_mean.first`; shape generality is not architecture generality.

`build_stack(runtime, layers=None)` now returns a lazy dispatcher. At callback
entry it validates shapes, finite activations and binary masks. Compaction uses
the existing padding-equivalence proof; no-saving, nonuniform padding, missing
query activity and empty columns execute the full valid depth. Disabling
`compact_main_msa` also executes the full depth. Invalid inputs, preparation
failure and native transaction errors are recorded and replay from untouched
full inputs through the original GPU callback. GPU fallback is not ANE success.

The identity includes K/N/channels/layers, actual weight contents, prepared model
hash, graph version and implementation hash, I/O and weight dtype, precision,
layout, backend, compute units, lowering, stripped inputs, native-loop setting,
backings and bridge hash. Memory defaults to two live specializations. Disk
defaults to 16 identities and a 4 GiB admission cap; capacity refuses additional
specializations rather than deleting failed or historical artifacts. Actual
compiled files are hash-checked before reuse. Incomplete artifacts are retained
and rejected. Compile products may exceed their pre-write size reservation;
the post-compile byte check then rejects further preparation and retains them.
This is an admission cap, not an OS-enforced disk quota.

Allocation estimates include entry/cast buffers, masks, two backing slots,
weights and the maximum of serial MSA transition, OPM, row/column attention and
triangle attention temporaries. Live admission reserves 10% of physical memory
and a 1.5 workspace multiplier. These are conservative planning estimates, not
measured compiler memory requirements or physical residue limits. Their
conservatism must be assessed before GFP regression or larger predictions;
this cycle does not establish that the old GFP workload passes new admission.

## Local validation

Final full suite: **329 passed, 2 skipped**, 371.26 seconds. All machine gates
passed: exit zero, tests collected, no failures, unchanged source/test table
during execution, and project imports from this checkout. Current code also
matched those test hashes after the hardware attempt.

New tests cover N=17/37/65/129, full Haiku/JAX stage-stack parity on synthetic
tensors, multiple M/K values, compaction changes, no compaction, all-active and
all-masked masks, empty columns, nonuniform padding, invalid values, cache
switching/hits/eviction/identity isolation, disk reuse/corruption/capacity,
missing/wrong bridge, resource rejection, architecture boundaries and untouched
entry fallback. Synthetic tests are not biological benchmarks.

Earlier FAIL artifacts remain: initial implementation/old guard expectations;
then four obsolete GFP-only rejection assertions; then the first full run with
five missing chemistry-table failures and a live-memory syscall failure in a
mocked builder test. The final run used deterministic memory input only for
mocked unit tests; production admission and the hardware probe used live state.
Existing BNNS compiler diagnostics are retained in the full native logs.

The chemistry table was staged from the exact retained accepted community
fallback, SHA256
`24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451`.
Equivalence to original pinned upstream bytes remains unverified. Its staged
bytes live under the current build root, with a package data symlink.

## Actual hardware attempt and mandated stop

The preserved native bridge SHA256 was independently verified:
`e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b`.
Official model_3_ptm weights and retained GFP MSA hashes also matched the owner
handoff. No bridge rebuild occurred.

The first point used synthetic random activations and the first **two actual
official model_3_ptm layers**, K=342, N=64, C_m=256, C_z=128. It was an isolated
component probe, not a full biological prediction or a changed architecture.

| Observation | Actual result |
| --- | --- |
| Stage static preferred devices | row_col: 91 GPU ops; msa: 7 NE ops; opm_pair: 219 GPU ops |
| Native stage calls / layers | 6 / 2 |
| IOSurface backing matches | 6/6 |
| Output dimensions / finite / input ownership | Correct dimensions, finite, entry unchanged, nonaliasing observed |
| Preparation | 2.427358 s; includes native load/prewrap 0.827937 s |
| Cold prediction / native wall | 1.005516 s / 1.003243 s |
| Peak process RSS | 1,682,259,968 bytes; excludes separate system compiler services |
| `ANECCompile() FAILED` occurrences at this point | 0 |
| MSA relative L2 vs fp32 Haiku, identical rounded input | **0.001974963411190256 — FAIL against predeclared <=0.001** |
| Pair parity | NOT_MEASURED: stopped at MSA failure |

Static preference and native calls do not prove runtime ANE residency. Actual
ANE utilization, internal fallback and energy remain **UNMEASURED**. No warm
performance conclusion is available.

After the numerical failure, `psutil.virtual_memory()` raised
`host_statistics64(HOST_VM_INFO64) syscall failed: (ipc/mig) array not large enough`
during finalization. The original primary JSON remains aggregate `RUNNING`, with
its individual observation `FAIL` and its numerical gate false. It is invalid
as completed aggregate evidence. It was not overwritten: a separate hash-bound
`outcome.json` records **FAIL**, exit 1, the original numerical failure and the
interrupted finalization/stream-close path. The process exited; no signal or
destructive cleanup was issued. Native runners had been released before Haiku
comparison. All original native streams and compiler products remain.

The remaining K=342/512 size ladder, N=128 through 949, independent IOSurface
ladder and odd-channel stride probe are **NOT_RUN after the mandatory stop**.
No N=505/949 compiler or physical memory wall has been established. No unsafe
large allocation or OOM was observed. Generalized code is not advertised as
accepted ANE support on untested shapes.

Root/external free space around the measured point was approximately
32,461,340,672 / 759,387,369,472 bytes before and
32,459,325,440 / 759,386,243,072 bytes after. Explicit packages, compiled
products, scratch, logs and caches are task-local. Unloaded graphs expose no
implicit compiled path; Apple-internal compiler/cache paths remain unavailable
through these APIs. No claim is made that every Apple-managed write is external.

## Evidence and remaining acceptance

Build root:
`.loop/runtime/runner/530f6ca3fad23ae04a24521fab5c0568/build/`

- [Engineering JSON with source/asset hashes and line inventory](../.loop/runtime/runner/530f6ca3fad23ae04a24521fab5c0568/build/shape-c1-engineering-report.json)
- [Failed hardware outcome sidecar](../.loop/runtime/runner/530f6ca3fad23ae04a24521fab5c0568/build/shape-c1-hardware-full/outcome.json)
- [Unmodified interrupted primary hardware report](../.loop/runtime/runner/530f6ca3fad23ae04a24521fab5c0568/build/shape-c1-hardware-full/report.json)
- [Native stderr](../.loop/runtime/runner/530f6ca3fad23ae04a24521fab5c0568/build/shape-c1-hardware-full/stderr.log)
- [Final full local test gate](../.loop/runtime/runner/530f6ca3fad23ae04a24521fab5c0568/build/test-evidence/shape-c1-full-repaired-gate.json)

Effective authority SHA256:
`b529a872d7ec302750e11cb22d58b801038f7caff49c87a1757c1d0b9703d462`.

Gate 1 local regression passed; Cycle 1 hardware validation failed. Next-cycle
direction requires independent review of the numerical discrepancy and memory
sampler failure. GFP r3 accuracy regression, real non-GFP full r3 predictions,
larger hardware admission, private publication/readback and remote cleanroom
regression remain unmet. Historical GFP performance/accuracy is historical
evidence, not modified-source regression evidence. **Overall acceptance is not
established.**
