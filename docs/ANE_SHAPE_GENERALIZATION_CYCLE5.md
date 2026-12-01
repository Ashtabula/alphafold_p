# Shape generalization Cycle 5

Only triangle product and center normalization form an FP32 island. Projection/attention/MLP precision and preserved bridge are unchanged. Full interactions retained.

Retained synthetic N238 outgoing contraction reaches 74419.8046875, exceeding FP16 max65504. Input LayerNorm tap remained finite. Center variance squares also exceed half range. Native LayerNorm alone did not prevent raw contraction overflow.

Synthetic activation at GFP dimensions exposed the failure; authentic GFP biological failure was not established.

Two-layer synthetic diagnostic is finite and native/staged bit-exact, but NE vs GPU MSA .000742540543 and Pair .001328428839 exceed its earlier .0005 reference tolerance; same-input MSA L0 .000611318126 also exceeds .0005. Its aggregate finite PASS does not establish that tolerance or biological acceptance.

Current artifacts:

- `shape-c5-stable-triangle/report.json`: PASS
- `shape-c5-triangle-boundaries/report.json`: PASS
- `shape-c5-synthetic-n238/report.json`: PASS
- `shape-c5-authentic-operator/report.json`: PASS
- `test-evidence/shape-c5-full-gate.json`: FAIL
- `test-evidence/shape-c5-final-gate.json`: PASS
- `shape-c5-finalsource-gfp-cli/report.json`: PASS
- `shape-c5-finalsource-gfp-regression.json`: PASS
- `shape-c5-homologs/report.json`: AVAILABLE
- `shape-c5-P10599-gpu-final/report.json`: PASS
- `shape-c5-P10599-cold-final/report.json`: PASS
- `shape-c5-P10599-warm-final/report.json`: PASS
- `shape-c5-P10599-cold-comparison.json`: PASS
- `shape-c5-P10599-warm-comparison.json`: PASS
- `shape-c5-P69905-gpu/report.json`: PASS
- `shape-c5-P69905-cold/report.json`: PASS
- `shape-c5-P69905-warm/report.json`: PASS
- `shape-c5-P69905-cold-comparison.json`: PASS
- `shape-c5-P69905-warm-comparison.json`: PASS
- `shape-c5-P04406-capacity/report.json`: NOT_RUN_CAPACITY
- `shape-c5-T1079-capacity/report.json`: NOT_RUN_CAPACITY

Numerical errors use `CoreMLNumericalRangeError`, structured `NUMERICAL_RANGE` diagnostic and CLI exit65. Recoverable resource errors use exit75. Neither error silently changes route.

The CLI harness accepts `--input-receipt <homolog-report> --target-name <accession>` and validates retained sequence/MSA hashes. `--cache-work-dir` selects task-local cold/warm specialization storage. Standard model_3_ptm, seed42, subbatch16, Main512/Extra5120, full r3 settings are retained.

Boundary component tests cover odd/even N17/64/105/238/335, awkward channels, zero products, variance-only overflow and raw contraction overflow, against FP64 on exact half inputs. Complete model accuracy remains a separate gate.

Prediction TM scores are explicitly Kabsch full-index lower bounds on globally optimized TM-score, not an exact maximum claim.

## Measured numerical and biological results

The retained overflowing stage is now finite, with relative L2 0.0007111974
against the FP32 matched-weight oracle. The old lowering still reproduces
7,250,432 nonfinite final elements. Thirty component boundary cases passed
against FP64 at N=17/64/105/238/335, including zero products, variance-only
overflow and contraction overflow. Maximum relative L2 was 0.0002103013 and
maximum absolute error 0.0009770524, below the predeclared 0.002/0.01 bounds.
Finite differences are recorded separately from overflow; the unresolved
NE/GPU discrepancy above is not attributed solely to quantization.

On authenticated GFP layer-0 OPM inputs, baseline/repaired relative L2 versus
the FP32 matched-weight oracle was 0.0003080644 / 0.0003076459. Five ordered
warm operator trials gave median 64.32 / 65.44 ms (+1.74%). This small sample
does not establish a statistically significant latency change. Final-source
GFP prediction plus compilation took 63.413 s versus historical Cycle 4's
61.714 s; scopes include preparation/JAX compilation and are not the accepted
43.051 s warm benchmark. A prior Cycle 5 source run took 61.604 s. No zero
regression or new statistically reliable speedup is asserted.

All following full predictions used official model_3_ptm weights, seed42,
template-free input, subbatch16, Main512/Extra5120 and r3 (four passes), with
CPU AMBER. Smaller proteins are separately authenticated generalization
inputs, not substitutes for the requested CASP14 benchmark results.

| Target | N | Unrelaxed CA RMSD (A) | Relaxed CA RMSD, cold / warm (A) | Mean pLDDT delta | pTM delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| GFP regression | 238 | 0.00520146 | 0.01325838 (single final-source run) | 0.00220625 | 0.0000006075 |
| P10599, human thioredoxin | 105 | 0.00288359 | 0.00596942 / 0.00846453 | 0.00106370 | 0.0000337391 |
| P69905, human hemoglobin alpha | 142 | 0.00158336 | 0.00991093 / 0.00781111 | 0.00193345 | 0.0000377692 |

Coverage and sequence match are complete in every comparison. GFP retains
the 0.03511813 A / 0.1 pLDDT / 0.001 pTM contract. Non-GFP thresholds were
declared before these predictions: unrelaxed RMSD <=0.10 A, relaxed <=0.20 A,
TM-score lower bound >=0.995, mean pLDDT delta <=0.15 and pTM delta <=0.002.
Non-GFP unrelaxed TM-score lower bounds are 0.999999411 and 0.999999872;
every relaxed bound exceeds 0.999994. Exact globally maximized TM-scores
were not measured. CPU AMBER has finite decreasing energy and zero remaining
violations. Each hybrid prediction has 4 native calls, 192 executed layers,
576 backing matches, 7/7 typed MSA NE preferences, zero reported Python/stack
fallbacks, zero ANECCompile failures, nominal thermals and completed close.
Static preference and native dispatch do not measure device residency.

| Target | GPU prediction + compile (s) | Hybrid cold (s) | Hybrid cache-warm (s) | Peak RSS GB, GPU / cold / warm |
| --- | ---: | ---: | ---: | --- |
| P10599 | 33.094 | 33.138 | 31.116 | 4.507 / 5.117 / 5.088 |
| P69905 | 43.293 | 44.990 | 40.095 | 5.058 / 5.673 / 5.660 |

These are single-run observations with distinct cache states, not matched
steady-state GPU versus hybrid inference speed estimates. Full CLI times
(including CPU AMBER and harness startup) are respectively 46.142 / 45.665 /
43.541 s for P10599 and 57.117 / 57.689 / 53.479 s for P69905. The sum of four
native Main calls is 12.881 / 12.392 s (P10599 cold/warm) and 18.859 / 18.636 s
(P69905). Cold conversion plus explicit compilation for the three specialized
models is approximately 1.19 s at each shape, excluding native load/weight
wrapping and compiler-managed internal work. Warm records carry `reused=true`;
their saved conversion times describe the original compile, not new warm work.
Both proteins use actual K=512 (all Main rows active); GFP uses K=342. There is
no reduced-MSA speed claim. Warm cache reuse is practically promising here,
while cold setup provides no demonstrated advantage and hybrid peak RSS is
about 0.6 GB higher. Larger-host performance and statistical uncertainty beyond
these samples remain unmeasured.

## Capacity, source and retained failure history

Both larger real-input CLI probes returned exit75 with structured
`INSUFFICIENT_RESOURCES` at `main_stack_prepare`, before base compilation or
JAX inference. Neither is biological/ANE acceptance:

| Target | N | Required estimate (bytes) | Observed available (bytes) | Usable budget after reserve (bytes) |
| --- | ---: | ---: | ---: | ---: |
| P04406 | 335 | 5656470960 | 7349567488 | 5631580570 |
| Official CASP14 T1079 | 505 | 8564637840 | 8089370624 | 6371383706 |

These are live admission outcomes, with the documented 1.5x workspace
uncertainty, not physical upper bounds. T1061 (949) and T1044 (2180) full
predictions remain NOT_RUN: authenticated full sequences are retained, but
their real homolog MSAs were not acquired, and historical capacity evidence
does not establish an admissible full run. No forced retry or tiling campaign
was used to fit the validation host.

Final full local regression: **339 passed, 2 skipped, 0 failures**. Imports
resolve to this checkout, source is unchanged during tests and each final CLI,
and current Python bytes match tested hashes. The first Cycle 5 full suite
remains FAIL (336 passed, 2 skipped, 1 failed): its older test expected ANE
admission to defer rejection. It was replaced with explicit ordinary-GPU
preservation and early-ANE-rejection cases; a separate test verifies template
rows do not reshape a Main-only mask. All original scientific failures remain
retained; the Cycle 4 decision to leave the overflowing lowering is historical
and superseded by Owner STEER.

Current source anchors: shape-driven `build_stage(num_seq,num_res,...)` at
`macos_coreml_stack_builder.py:169`, metadata-derived native dimensions at
`:219`, mask-derived preparation depth at `model.py:275`, early typed resource
rejection at `macos_coreml.py:1632`, shape/weight/graph cache identity at
`macos_coreml_shapes.py:81`, selective triangle arithmetic at
`macos_coreml_heterogeneous.py:16` and `:216`, native finite checks at
`macos_coreml_surgical.py:105`, and numerical diagnostics at
`macos_coreml_numerics.py:6`. Original fixed preparation eligibility, fixed
builder K/N, fixed compaction count and fixed native Pair/MSA dimensions were
removed in earlier cycles; production macos_coreml modules contain no 238/342
shape constants. Those values remain legitimate regression test fixtures.
The architecture still honestly excludes experimental templates, multimer and
`outer_product_mean.first`; ordinary supported paths remain available.

Remote cleanroom and private publication are NOT_RUN this cycle; overall acceptance remains partial. Runtime ANE utilization, native internal fallback and energy are UNMEASURED.

Engineering report SHA256: `63ced53ef4ba44a304a101ada8d3270af07124c033fca841b175d95b9588f89b`
Bridge SHA256: `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b`
Weights SHA256: `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415`
