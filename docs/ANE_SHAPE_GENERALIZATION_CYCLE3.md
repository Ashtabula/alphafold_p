# Cycle 3: retained numerical failure, not generalized acceptance

Pinned HEAD remains `e7716dc712134d82d564d51eab92d75315a41e13`.
No checkpoint push, remote cleanroom, protected-branch change or merge was made.
The effective owner authority is
`bb02f088bae95459d70295736c334388f5961b93f5c8f841621b701c452e32c9`.
The current host remains a validation host, not an implementation capacity cap.

`RunModel.predict` now clears callback error state before preparation and before
resource-error rethrow, draining `jax.effects_barrier()` safely if a result
exists. A regression reuses one instance: resource failure at N=17 followed by
a non-resource preparation failure at N=37. The second call takes the existing
non-resource fallback. The targeted test passed. Full local regression collected
336 tests: **334 passed, 2 skipped, zero failures**. Both source-unchanged and
current-checkout import gates passed. Tested Python bytes match final Python
bytes. Original failed invocations and scientific artifacts are retained.

The requested factorial diagnostic used K=342, two official model_3_ptm layers,
and the unchanged bridge
`e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b`.
Authentic activations are full N=238 or the [:64] slice of the authenticated
Evoformer entry. Synthetic inputs are N(0,0.5), explicitly not biological data.
Each run recorded input/stage norms, CPU/Haiku, GPU/Haiku, native/Haiku,
native/staged NE, and same-input MSA NE/GPU measurements.

| Distribution | N | Native vs Haiku MSA / Pair relative L2 | NE vs GPU16 MSA / Pair | Layer 0 same-input MSA NE/GPU |
| --- | ---: | --- | --- | --- |
| Authentic | 64 | .000405947 / .000593987 | .000425447 / .000284399 | .000412551 |
| Authentic | 238 | .000393765 / .000513480 | .000413291 / .000230566 | .000415908 |
| Synthetic | 64 | .001974402 / .005062710 | .000786533 / .001537963 | .000604409 |
| Synthetic | 238 | Undefined: nonfinite | Undefined: nonfinite | .000611318 |

CPU FP32 matches Haiku within 1e-4 in all four cases. Native/staged NE are
bit-exact on finite cases; the N=238 synthetic numerical comparison is undefined,
not zero. Static MSA placement prefers NE for all 7 typed operations in each
case, with zero ANECCompile failures. This is not runtime residency telemetry.

The authentic N=64 Pair error exceeds the archived absolute .000537 oracle
bound; matched NE/GPU errors for both authentic lengths are below .0005. These
measurements are reported separately, not substituted for biological accuracy.
The original synthetic N=64 .0005 MSA/Pair gate still fails. Early per-case
diagnostic PASS labels concern only their listed computational gates; they do
not establish the factorial release condition or overall engineering acceptance.

The finite-value rerun is **FAIL**: synthetic N=238 becomes nonfinite in Layer 0
`opm_pair` on both GPU16 and staged NE. Layer 1 and final two-layer differences
are therefore unmeasurable. A separate bounded instrumented graph reports finite
OPM output (maximum magnitude 1080), then 60,800 nonfinite values after
`tri_mul`; triangle attention propagates them through Pair. Taps can affect
compiler fusion. This localizes the observed failure but does not yet prove
the exact primitive/cast causing it. No production arithmetic was changed to
optimize synthetic inputs, and no tolerance was relaxed.

The complete requested zero-shape-defect proof is **not established**. The
full-stage size ladder and full r3 modified-source GFP CLI validation are
**NOT_RUN_PREREQUISITE**. N=505 admission and compiler feasibility have not been
evaluated; no NOT_RUN_CAPACITY claim is made for an unexecuted shape. Existing
GFP biological tolerances remain CA RMSD <= .03511813 A, 238/238 coverage,
mean pLDDT delta <= .1, and pTM delta <= .001. No archived baseline was rerun.

The independent data audit downloaded official CASP14 sequences:

| Target | Residues | SHA256 of sequence without FASTA header/newlines |
| --- | ---: | --- |
| T1079 | 505 | `755cff0de1fa657782bc064dfbb72427cfb78521d01ebe10eb42ed05e324b8d9` |
| T1061 | 949 | `7caafb829beb06d8f8a4e538c78b78c9f9289a4ab54dcc0e1b65411fcaa9d479` |
| T1044 | 2180 | `1e76f727493830d097532854fd2469829183984f2f23aad8050a126dd44704d9` |

Sources are the Prediction Center official target sequence endpoints and CASP14
sequence archive. All original responses, URLs and file hashes are in the data
audit. No non-GFP homolog MSA was found in the local project experiments. The
official CASP14 download index does not advertise MSAs; this is not proof that
none exist elsewhere. AFDB metadata identifies smaller real candidates P69905
(142 aa) and P68871 (147 aa), but both provider-supplied MSA URLs returned HTTP
403. Their MSAs remain unavailable; no synthetic homologs were created.

Evidence is under task-local `LOOP_BUILD_ROOT`: `shape-c3-*-n*/report.json`,
`shape-c3-synthetic-n238-finite`, `shape-c3-pair-localizer`,
`shape-c3-target-data`, `test-evidence/shape-c3-*`, and
`shape-c3-engineering-report.json`. The checked helper retained a FAIL receipt
for the finite-value report and PASS receipts for targeted/full local tests.
All diagnostics and tests exited; native stdout/stderr and failed products remain.
Explicit products/cache/tmp/logs are task-local. Apple-managed compiler cache
paths are not fully exposed; preparation records retain available path/error
observations and storage readings for `/` and `/Volumes/WD`. Runtime ANE
utilization, native internal fallback and energy remain **UNMEASURED**.

Independent review must assess the shared FP16 Pair failure before dependent
execution. Source generalization remains in progress; no accepted non-GFP
biological hybrid result has been established.
