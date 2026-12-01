# Main Evoformer shape generalization final engineering record

Gate 4 closeout documentation; overall engineering acceptance is pending independent review.
Cycle 5 model Python bytes are frozen. Local and remote closeout results are recorded in
`shape-c6-engineering-report.json` under the task-local LOOP_BUILD_ROOT. This document
is published before those operations; it does not assert that publication or remote tests passed.

The source starts directly from accepted private parent
`e7716dc712134d82d564d51eab92d75315a41e13`. Publication uses a new private
`experiment/ane-shape-generalization-20261201` branch. Main and the accepted branch
are preserved. The public source repository is provenance only.

## Removed fixed-shape dependencies and current source anchors

The old preparation `(N,M,layers)==(238,512,48)` eligibility is replaced by actual
feature/configuration dimensions and architecture checks. The old builder
`build_stage(342,238,...)` now takes the actual K/N and architecture weights.
The old default compact `(342,238,256)`, fixed plan length 342, fixed MSA
`(238,256)` and Pair `(238,238,128)` checks now validate specialization metadata.
Main depth is never forced to 512 by the implementation. Layer count, channels,
outer channels and heads derive from supported configuration and weights.
The preserved native bridge reads model dimensions/strides rather than protein
identifiers; two-slot nonaliasing, backing handoff and error drain are validated
by the retained native tests. Shape changes dispatch through separate cache entries.
Fallback for compatible non-resource/non-numerical errors replays the full original
input transaction, never partial native output. Requested missing/wrong native
bridge is explicit failure, never accepted ANE execution.

| Source location | Current implementation anchor |
| --- | --- |
| `alphafold/model/macos_coreml.py:1491` | `experimental_ane_main_stack: bool = False,` |
| `alphafold/model/macos_coreml.py:1501` | `if experimental_ane_main_stack and compute_units != 'CPU_AND_GPU':` |
| `alphafold/model/macos_coreml.py:1503` | `self.experimental_ane_main_stack = bool(experimental_ane_main_stack)` |
| `alphafold/model/macos_coreml.py:1504` | `if experimental_native_main and not experimental_ane_main_stack:` |
| `alphafold/model/macos_coreml.py:1554` | `expected_main_seq: Optional[int] = None,` |
| `alphafold/model/macos_coreml.py:1573` | `self.experimental_ane_main_stack, self.experimental_native_main, templates_enabled,` |
| `alphafold/model/macos_coreml.py:1576` | `expected_main_seq,` |
| `alphafold/model/macos_coreml.py:1608` | `if self.experimental_ane_main_stack and not templates_enabled and num_evoformer_blocks:` |
| `alphafold/model/macos_coreml.py:1623` | `depth=num_seq if expected_main_seq is None else int(expected_main_seq)` |
| `alphafold/model/macos_coreml.py:1632` | `raise CoreMLResourceError(dict(stage='main_stack_prepare',` |
| `alphafold/model/macos_coreml.py:1951` | `if self.experimental_ane_main_stack:` |
| `alphafold/model/macos_coreml.py:1952` | `self.compile_stats['main_stack_prepare_admission']=admission` |
| `alphafold/model/macos_coreml.py:1954` | `self.compile_stats['main_stack_prepare_note']='full_depth_estimate_exceeds_live_budget; actual_K_checked_at_callback'` |
| `alphafold/model/macos_coreml.py:1966` | `self.fallback_counts['experimental_main_stack_prepare'] = self.fallback_counts.get(` |
| `alphafold/model/macos_coreml.py:1967` | `'experimental_main_stack_prepare', 0) + 1` |
| `alphafold/model/macos_coreml_stack_builder.py:67` | `def build_stack(runtime, layers=None):` |
| `alphafold/model/macos_coreml_stack_builder.py:90` | `def _build_specialization(runtime, shape, identity):` |
| `alphafold/model/macos_coreml_stack_builder.py:169` | `graph = build_stage(num_seq, num_res, weights, stage, backend='hwc',head_counts=heads,` |
| `alphafold/model/macos_coreml_stack_builder.py:219` | `stack.compact_shape=(num_seq,num_res,c_m)` |
| `alphafold/model/macos_coreml_stack_builder.py:220` | `stack.compiled_pair_shape=(num_res,num_res,c_z)` |
| `alphafold/model/macos_coreml_surgical.py:6` | `def execution_plan(m, mask, z, pmask, *, compact):` |
| `alphafold/model/macos_coreml_surgical.py:23` | `def gpu_stack_fallback(stack, path, m, mask, z, pmask, original_entry=None):` |
| `alphafold/model/macos_coreml_surgical.py:94` | `raise ValueError('Compiled stack shape mismatch')` |
| `alphafold/model/macos_coreml_surgical.py:115` | `raise ValueError('Invalid native loop output contract')` |
| `alphafold/model/macos_coreml_surgical.py:147` | `def close(self):` |
| `alphafold/model/macos_coreml_shapes.py:28` | `def allocation_estimate(shape, *, heads, outer_channels, weight_bytes=0,` |
| `alphafold/model/macos_coreml_shapes.py:64` | `def admit(estimate, memory=None):` |
| `alphafold/model/macos_coreml_shapes.py:81` | `def cache_identity(runtime, shape, *, bridge_sha256, half, native):` |
| `alphafold/model/macos_coreml_shapes.py:102` | `class ShapeStackCache:` |
| `alphafold/model/macos_coreml_resources.py:12` | `class CoreMLResourceError(MemoryError):` |
| `alphafold/model/macos_coreml_resources.py:20` | `def live_memory():` |
| `alphafold/model/macos_coreml_resources.py:59` | `def resource_failure(exc, *, shape, stage, admission=None):` |
| `alphafold/model/macos_coreml_numerics.py:6` | `class CoreMLNumericalRangeError(FloatingPointError):` |
| `alphafold/model/macos_coreml_numerics.py:14` | `def require_finite(value, *, stage, tensor):` |
| `alphafold/model/macos_coreml_heterogeneous.py:16` | `def _triangle_center_norm(left, right, scale, offset, tag):` |
| `alphafold/model/macos_coreml_heterogeneous.py:103` | `center=_triangle_center_norm(l,rr,pw[tag+'_cln_s'],pw[tag+'_cln_b'],tag)` |
| `alphafold/model/macos_coreml_heterogeneous.py:122` | `def build_stage(num_seq,num_res,weights,stage,*,backend='hwc',row_chunk=None,col_chunk=None,` |
| `alphafold/model/model.py:275` | `expected_main_seq=num_seq` |
| `alphafold/model/model.py:284` | `expected_main_seq=max(depths)` |
| `alphafold/model/model.py:286` | `self._coreml_runtime.main_stack_heads=dict(` |
| `alphafold/model/model.py:291` | `self._coreml_runtime.main_stack_architecture_unsupported=(` |
| `alphafold/model/model.py:300` | `expected_main_seq=expected_main_seq,` |
| `run_alphafold.py:293` | `flags.DEFINE_boolean('coreml_compact_main_msa', False,` |
| `run_alphafold.py:295` | `flags.DEFINE_boolean('coreml_experimental_ane_main_stack', False,` |
| `run_alphafold.py:298` | `flags.DEFINE_boolean('coreml_experimental_fp16_bridge', False,` |
| `run_alphafold.py:301` | `flags.DEFINE_boolean('coreml_experimental_native_main', False,` |
| `run_alphafold.py:861` | `def run_cli():` |
| `scripts/validate_gfp_cli.py:31` | `parser.add_argument('--input-receipt', type=Path,` |
| `scripts/validate_gfp_cli.py:32` | `help='Retained authenticated homolog acquisition report; requires --target-name')` |
| `scripts/validate_gfp_cli.py:33` | `parser.add_argument('--target-name')` |
| `scripts/validate_gfp_cli.py:34` | `parser.add_argument('--cache-work-dir', type=Path)` |
| `scripts/validate_gfp_cli.py:56` | `if not args.target_name:raise ValueError('--input-receipt requires --target-name')` |
| `scripts/validate_gfp_cli.py:65` | `elif args.target_name:raise ValueError('--target-name requires --input-receipt')` |
| `scripts/run_macos_validation.py:104` | `source_paths = sorted((ROOT / 'alphafold').rglob('*.py')) + sorted((ROOT / 'scripts').glob('*.py')) + [` |
| `scripts/run_macos_validation.py:163` | `gates['project_imports_from_current_checkout']=bool(origins) and all(` |

## Shape, cache and error contracts


The implementation and biological evidence are documented in [the final engineering record](ANE_SHAPE_GENERALIZATION_FINAL.md). **Overall acceptance requires independent review**.
The default remains OFF. Enable the existing CLI flags `--use_coreml`,
`--coreml_experimental_ane_main_stack` and, for the preserved native bridge,
`--coreml_experimental_native_main`. `--coreml_compact_main_msa` is optional.
Stock GPU/FP32 paths remain available. Templates, multimer architecture and
`outer_product_mean.first` are outside the experimental Main stack contract.

The dispatcher derives full residue count N, configured Main depth M and valid
compact depth K from actual activations and masks. Compaction only merges
provably equivalent padding. No-compaction, all-active and nonuniform masked
inputs use full M. Layer count, channels and attention heads come from model
configuration/weights. Static Core ML models specialize to actual K/N/channels;
the implementation contains no protein whitelist, residue cap or universal RAM
limit. Larger-memory hardware is untested; the current host is a validation host.

The cache identity includes full shape and layers, parameter content, graph
source/version, dtype, precision, layout, backend, compute units, lowering,
native bridge hash and output-backing policy. The live LRU defaults to two
entries; closing a runtime releases its cached models. Disk specialization
limits default to 16 entries and 4 GiB. Capacity exhaustion is reported as
`SPECIALIZATION_CACHE_CAPACITY`; historical or incomplete products are retained.
These are cache limits, not tensor shape limits.

Resource admission uses live selected-host memory, proportionate reserve and
source-derived allocations: owned entries/casts, two-slot IOSurface storage,
weights, MSA transition, OPM outer, the triangle FP32 island and fused-SDPA broadcast bias. Disjoint stages
are not summed. A 1.5x workspace allowance represents uncertainty; it is not
measured peak RSS or a guaranteed compiler bound. For the requested experimental
Main stack, preparation now rejects unadmitted shapes before base compilation or
JAX inference, using the largest mask-derived expected K over recycles. Templates
skip that Main-only mask calculation. Callback admission independently checks the
actual activation-derived K, including padding-equality semantics. No fixed
16 GiB or M4 policy is present. If psutil's macOS query fails, `vm_stat` plus
`hw.memsize` supplies free+inactive memory with raw outputs retained. If neither
query works, admission fails closed.

`CoreMLResourceError` is a `MemoryError` subclass. A denied allocation estimate
or recoverable memory/allocation exception produces a structured diagnostic
with shape, stage, required/available estimates (null when unknown), uncertainty,
observed hardware/memory and actual error when available. The CLI writes JSON to
stderr and exits **75**. Memory failure propagates through the JAX callback error
boundary without retrying GPU or CPU. It never counts as ANE success. Compiler,
bridge, cache and CoreVideo backing errors retain their distinct actual errors;
the previously documented transactional full-input fallback remains for
other non-numerical errors. Neither compiler failure nor CoreVideo dimension rejection
establishes a universal physical shape bound. OS-level fatal process termination
cannot be caught as a Python allocation exception.

The HWC triangle contraction and its center LayerNorm now form a selective FP32
island. Rounding the raw contraction to half can overflow even when its final
normalized update is representable; variance squares have an earlier range
boundary. Projections, attention and the seven-operation NE MSA transition retain
their existing precision and placement. The graph source hash invalidates older
specializations automatically. No bridge rebuild, clipping, value replacement,
weight change or reduced interaction is used.

`CoreMLNumericalRangeError` is a distinct `FloatingPointError` subclass. Invalid
native input casts or nonfinite outputs produce structured `NUMERICAL_RANGE`
diagnostics and CLI exit **65**, propagated through callbacks without implicit
GPU/CPU fallback. This error does not prove that a representable case was fixed:
the retained N238 synthetic overflow has separate finite/oracle evidence.

Cycle 2 evidence lives under the task's `LOOP_BUILD_ROOT` in
`shape-c2-authentic`, `shape-c2-synthetic`, `shape-c2-synthetic-localized`,
`shape-c2-iosurface` and `test-evidence`. Explicit temporary and compilation
products use the task checkout; Apple-managed internal cache writes are not
fully observable or controlled by TMPDIR and remain disclosed in model records.

Historical generalized authentic two-layer GFP evidence passes its archived MSA/Pair
bounds. The historical N=64 synthetic two-layer comparison fails its predeclared
NE-versus-matched-GPU FP16 threshold, despite close CPU FP32/Haiku agreement.
The preserved native loop exactly matches stage-by-stage NE outputs. Switching
to manual MSA normalization did not eliminate the discrepancy. These results
do not justify loosening biological or component tolerances or claiming a pure
quantization explanation. Cycle 5 separately records the repaired N238 case,
FP64 boundary tests, typed numerical-error tests, and authentic full-r3 checks.
The N238 synthetic native/staged outputs are bit-exact and finite after repair,
but its NE/GPU discrepancy still exceeds the older 0.0005 reference tolerance.
Component finite PASS must not be read as passing that separate tolerance.

See `ANE_SHAPE_GENERALIZATION_CYCLE5.md` and the hash-bound Cycle 5 engineering
report for current full-r3 GFP and non-GFP validation, cold/warm cache behavior,
and the retained failure history. Remote-source cleanroom regression and private
publication remain required for overall acceptance.
Identity IOSurface probes and synthetic component checks are not biological
benchmarks, device residency measurements or end-to-end acceptance. Runtime ANE
utilization, energy and native internal fallback remain UNMEASURED.


## Verified numerical, biological, performance and capacity evidence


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

Historical Cycle 5 status: remote cleanroom and private publication were NOT_RUN.
Cycle 6 publication and remote regression outcomes are bound in
`shape-c6-engineering-report.json`; overall acceptance remains pending independent
review. Runtime ANE utilization, native internal fallback and energy are UNMEASURED.

Engineering report SHA256: `63ced53ef4ba44a304a101ada8d3270af07124c033fca841b175d95b9588f89b`
Bridge SHA256: `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b`
Weights SHA256: `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415`

## Final API and reproducibility

`RunModel(..., use_coreml=True, coreml_experimental_ane_main_stack=True,
coreml_experimental_native_main=True, coreml_compact_main_msa=True)` selects
the experimental route; the compaction option can be omitted. CLI counterparts
are `--use_coreml`, `--coreml_experimental_ane_main_stack`,
`--coreml_experimental_native_main`, optional `--coreml_compact_main_msa`,
`--coreml_precision`, `--coreml_compute_units`, and `--coreml_work_dir`.
The separate `--coreml_experimental_fp16_bridge` flag also defaults OFF.
The native route uses the preserved Rank 1 bridge; default stock FP32/GPU behavior
is preserved. Model_3_ptm is biologically validated; compatible monomer architecture
dimensions are derived, but other variants are not advertised as biologically validated.
Templates, multimer and `outer_product_mean.first` are excluded from this experimental
stack; ordinary supported AlphaFold routes remain available. Extra MSA NO-GO is retained.

Use `scripts/validate_gfp_cli.py --input-receipt <homolog-report>
--target-name <accession> --cache-work-dir <task-local-cache>` for retained real-MSA
validation. Full regression is `scripts/run_macos_validation.py --retained-environment
--label <unique-label>`, using the authorized project Python and checked host helper.
The environment reuses retained scientific dependencies, not project imports.
Fresh remote tests verify import origins, source immutability, all published hashes,
remote commit equality and clean Git state before a runtime-only chemical data link.
That data is SHA256 `24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451`;
it is not committed. Weights, bridge, biological data and compiled products are not published.

Tests cover non-GFP/odd N, varying M/K, no compaction, all-masked and nonuniform
padding, cache collision/shape switching, bridge errors, resource admission and full
transactional fallback. Synthetic tests establish component properties, not biological
benchmarks. No mandatory tiling or hardware-fit optimization was added.

All explicit outputs/cache/temp use LOOP_BUILD_ROOT inside this checkout. Core ML
may create Apple-managed internal compilation/loading paths outside that root;
actual paths where exposed are in model records (`apple_managed_compiled_path`).
They cannot all be redirected or observed. Storage before/after is in each execution
receipt; no automatic cleanup or preserved-artifact deletion occurs.

## Exact artifact identities

Preserved bridge SHA256: `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b`.
Official model_3_ptm weights SHA256: `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415`.
The following inventory is extracted from retained report bytes, including sequence,
MSA and prediction provenance fields. Full path-bearing reports remain task-local.

| Artifact / report field | SHA256 |
| --- | --- |
| `shape-c3-target-data/report.json` | `10dee4016cd48af23c89d8ff50469b129c14a1264d066cc1d905967dbd5292a9` |
| `shape-c3-target-data/report.json/local_alignment_files/0/sha256` | `46be7c363c3477c73cdc5a808ff05b9bf23eac2483a75f1d29a43f7fec3c8191` |
| `shape-c3-target-data/report.json/local_alignment_files/1/sha256` | `b88d4d8468aa3e84aa727bb8a976053c2634392897b6ca117afd28c5f2bf5dc1` |
| `shape-c3-target-data/report.json/local_alignment_files/10/sha256` | `b88d4d8468aa3e84aa727bb8a976053c2634392897b6ca117afd28c5f2bf5dc1` |
| `shape-c3-target-data/report.json/local_alignment_files/11/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/12/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/13/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/14/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/15/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/16/sha256` | `b88d4d8468aa3e84aa727bb8a976053c2634392897b6ca117afd28c5f2bf5dc1` |
| `shape-c3-target-data/report.json/local_alignment_files/17/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/18/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/19/sha256` | `b88d4d8468aa3e84aa727bb8a976053c2634392897b6ca117afd28c5f2bf5dc1` |
| `shape-c3-target-data/report.json/local_alignment_files/2/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/20/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/21/sha256` | `b88d4d8468aa3e84aa727bb8a976053c2634392897b6ca117afd28c5f2bf5dc1` |
| `shape-c3-target-data/report.json/local_alignment_files/22/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/3/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/4/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/5/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/6/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/7/sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c3-target-data/report.json/local_alignment_files/8/sha256` | `8be731bba7f5f64b7ad2b3d849f1f36736c1faf4acc09cf906249a34ba387b22` |
| `shape-c3-target-data/report.json/local_alignment_files/9/sha256` | `f6308df4d337384e0aa2c5e488e89262e015a68d993ba6dbf9d3bb3eeb1af5f6` |
| `shape-c3-target-data/report.json/requests/0/sha256` | `252781d0ffd187b1137833125927975f54c8db92ab18e4ba648df3a28b3d7eab` |
| `shape-c3-target-data/report.json/requests/1/sha256` | `e389147e46d3a354ef2c01be5ce71b889fe882e6c38e0e77a53e498e03d79455` |
| `shape-c3-target-data/report.json/requests/2/sha256` | `3d6abb36011d9962b73f3cb8f1bcd5e8ab6225d860101288ba6e3ac801f0239c` |
| `shape-c3-target-data/report.json/requests/3/sha256` | `3822c6cea9bad03d04a7c8e69f92131cd7bc5ad2bf161237446ed39a45b1049d` |
| `shape-c3-target-data/report.json/requests/4/sha256` | `2b122e86a4e62486556eb83e653f9ca24b9f3166d33caf31c650cee4869a2990` |
| `shape-c3-target-data/report.json/requests/5/sha256` | `af907bb73c411790ac6a24764314287e5cd331c0ed5b13eae9924ce45b27d8f9` |
| `shape-c3-target-data/report.json/requests/7/sha256` | `7a4ab449f01a2d36cac886f2f3d360552f52a1d1147c4525b4765b9324704078` |
| `shape-c3-target-data/report.json/smaller_candidates/P68871/metadata_sha256` | `7a4ab449f01a2d36cac886f2f3d360552f52a1d1147c4525b4765b9324704078` |
| `shape-c3-target-data/report.json/smaller_candidates/P68871/sequence_sha256` | `9ebf320eb707d71644444fe5006ed58af56a0bf0ec9568eb6a3a65e0e8191465` |
| `shape-c3-target-data/report.json/smaller_candidates/P69905/metadata_sha256` | `af907bb73c411790ac6a24764314287e5cd331c0ed5b13eae9924ce45b27d8f9` |
| `shape-c3-target-data/report.json/smaller_candidates/P69905/sequence_sha256` | `14725a10598943a7aa719eed7d24c7fee599192a6c63c75b051ee6f156341242` |
| `shape-c3-target-data/report.json/targets/T1044/fasta_sha256` | `2b122e86a4e62486556eb83e653f9ca24b9f3166d33caf31c650cee4869a2990` |
| `shape-c3-target-data/report.json/targets/T1044/sequence_sha256` | `1e76f727493830d097532854fd2469829183984f2f23aad8050a126dd44704d9` |
| `shape-c3-target-data/report.json/targets/T1061/fasta_sha256` | `3822c6cea9bad03d04a7c8e69f92131cd7bc5ad2bf161237446ed39a45b1049d` |
| `shape-c3-target-data/report.json/targets/T1061/sequence_sha256` | `7caafb829beb06d8f8a4e538c78b78c9f9289a4ab54dcc0e1b65411fcaa9d479` |
| `shape-c3-target-data/report.json/targets/T1079/fasta_sha256` | `3d6abb36011d9962b73f3cb8f1bcd5e8ab6225d860101288ba6e3ac801f0239c` |
| `shape-c3-target-data/report.json/targets/T1079/sequence_sha256` | `755cff0de1fa657782bc064dfbb72427cfb78521d01ebe10eb42ed05e324b8d9` |
| `shape-c4-homologs/report.json` | `f4c69d9ad118c085632c912dfaff6bf82f0420ccf37337b0e766e4bdf764826f` |
| `shape-c4-homologs/report.json/prior_audit_sha256` | `10dee4016cd48af23c89d8ff50469b129c14a1264d066cc1d905967dbd5292a9` |
| `shape-c4-homologs/report.json/requests/0/body_sha256` | `1c56ae48ee8a804db1a4d760c990af27893cae350bf29af07307962b56ebee7f` |
| `shape-c4-homologs/report.json/requests/0/request_sha256` | `8f8839b6998da3abeb71593726953f387c225dd6dbaf883631bedaa0c9bd9fd2` |
| `shape-c4-homologs/report.json/requests/1/body_sha256` | `4ee74baf56fb7bb9be64609992d6b34d34c60c6c92e09f1efe728e612d490257` |
| `shape-c4-homologs/report.json/requests/10/body_sha256` | `04a3cd4bb8312191e5a4db603bb7d703e3239552dca66d05b8ccdc7a283ecd02` |
| `shape-c4-homologs/report.json/requests/11/body_sha256` | `375fbb9568a76d736e330375fcfb1849b2c0c75a47a043c6e719ea19da0a2ef6` |
| `shape-c4-homologs/report.json/requests/12/body_sha256` | `f8e3dd3ae66685baacb488c2278227d2f906c24ec443010718e6aa2e7249cabe` |
| `shape-c4-homologs/report.json/requests/12/request_sha256` | `4c7990528092294b716794483704f564492ea80c7f48e3fdbaf89994b667e20b` |
| `shape-c4-homologs/report.json/requests/13/body_sha256` | `3fcd53b79337213ad54f8b26b1daedceffab203ece09ee93cee13455d07aa380` |
| `shape-c4-homologs/report.json/requests/14/body_sha256` | `50895184144c08f342a17650ebdcec3b10293b7f8a8a3f14cc8072e14eb326a4` |
| `shape-c4-homologs/report.json/requests/15/body_sha256` | `5a749f2bf9805ecfcb4cd3ec079d0293d58fed6fb3556e67556c8cfbd4461171` |
| `shape-c4-homologs/report.json/requests/15/request_sha256` | `bffb3ddfdd2538218147bb277fbc1ba1e1d566094a507daf065907954a369062` |
| `shape-c4-homologs/report.json/requests/16/body_sha256` | `6ec87c78449f3a0dc0f15ac761473e930fd0199719f64f8b3fd1a5712ec7637d` |
| `shape-c4-homologs/report.json/requests/2/body_sha256` | `4ee74baf56fb7bb9be64609992d6b34d34c60c6c92e09f1efe728e612d490257` |
| `shape-c4-homologs/report.json/requests/3/body_sha256` | `4ee74baf56fb7bb9be64609992d6b34d34c60c6c92e09f1efe728e612d490257` |
| `shape-c4-homologs/report.json/requests/4/body_sha256` | `4ee74baf56fb7bb9be64609992d6b34d34c60c6c92e09f1efe728e612d490257` |
| `shape-c4-homologs/report.json/requests/5/body_sha256` | `4ee74baf56fb7bb9be64609992d6b34d34c60c6c92e09f1efe728e612d490257` |
| `shape-c4-homologs/report.json/requests/6/body_sha256` | `4ee74baf56fb7bb9be64609992d6b34d34c60c6c92e09f1efe728e612d490257` |
| `shape-c4-homologs/report.json/requests/7/body_sha256` | `4ee74baf56fb7bb9be64609992d6b34d34c60c6c92e09f1efe728e612d490257` |
| `shape-c4-homologs/report.json/requests/8/body_sha256` | `4ee74baf56fb7bb9be64609992d6b34d34c60c6c92e09f1efe728e612d490257` |
| `shape-c4-homologs/report.json/requests/9/body_sha256` | `4ee74baf56fb7bb9be64609992d6b34d34c60c6c92e09f1efe728e612d490257` |
| `shape-c4-homologs/report.json/targets/P04406/alignments/0/sha256` | `d2f92b49cb8febb79ce50dc36327daba867fb7c8a02f688b16112844e385d751` |
| `shape-c4-homologs/report.json/targets/P04406/alignments/1/sha256` | `6850eef57d187e129324b98b4cac60700380c632ca3a0d8b4ebbbeafef439cc5` |
| `shape-c4-homologs/report.json/targets/P04406/download_sha256` | `6ec87c78449f3a0dc0f15ac761473e930fd0199719f64f8b3fd1a5712ec7637d` |
| `shape-c4-homologs/report.json/targets/P04406/msa_sha256` | `1ecb252129dfc9a0b93faf15dec7e952f866e6023232f7d1392fbf6dd78d3d84` |
| `shape-c4-homologs/report.json/targets/P04406/sequence_provenance/sha256` | `50895184144c08f342a17650ebdcec3b10293b7f8a8a3f14cc8072e14eb326a4` |
| `shape-c4-homologs/report.json/targets/P04406/sequence_sha256` | `4b2c2bd32a59c45cd89bf42b340c41f03a8517f2fd427d837cfa76b63742ffee` |
| `shape-c4-homologs/report.json/targets/P69905/alignments/0/sha256` | `16aac1a8e51e543a13e2915cb98ec4d642eed924e80878478fd83458b957354a` |
| `shape-c4-homologs/report.json/targets/P69905/alignments/1/sha256` | `9bfe864bbbec0fd04f05a7cc393dba29f6dc4053d69e5fd067dc78c23ed39bb2` |
| `shape-c4-homologs/report.json/targets/P69905/download_sha256` | `3fcd53b79337213ad54f8b26b1daedceffab203ece09ee93cee13455d07aa380` |
| `shape-c4-homologs/report.json/targets/P69905/msa_sha256` | `6ab322b52d4a2a880d0965312c8ad0143f88f5e1b1e0e5940aec0c60a1e73ffd` |
| `shape-c4-homologs/report.json/targets/P69905/sequence_provenance/sha256` | `af907bb73c411790ac6a24764314287e5cd331c0ed5b13eae9924ce45b27d8f9` |
| `shape-c4-homologs/report.json/targets/P69905/sequence_sha256` | `14725a10598943a7aa719eed7d24c7fee599192a6c63c75b051ee6f156341242` |
| `shape-c4-homologs/report.json/targets/T1079/alignments/0/sha256` | `1dac9357cac3581b7c13c55ab521a61b709377989c0819bf92bd368ac8b4132d` |
| `shape-c4-homologs/report.json/targets/T1079/alignments/1/sha256` | `36638aaca53025139deadafbd4a48c368cfce50bc2ef0b47735ad2d5a12367e2` |
| `shape-c4-homologs/report.json/targets/T1079/download_sha256` | `375fbb9568a76d736e330375fcfb1849b2c0c75a47a043c6e719ea19da0a2ef6` |
| `shape-c4-homologs/report.json/targets/T1079/msa_sha256` | `4d883715132a477d61cd2b58d76c8e1c0dc25199fe83307c0bb0349c4856db75` |
| `shape-c4-homologs/report.json/targets/T1079/sequence_provenance/sha256` | `3d6abb36011d9962b73f3cb8f1bcd5e8ab6225d860101288ba6e3ac801f0239c` |
| `shape-c4-homologs/report.json/targets/T1079/sequence_sha256` | `755cff0de1fa657782bc064dfbb72427cfb78521d01ebe10eb42ed05e324b8d9` |
| `shape-c5-P04406-capacity/report.json/report/experimental_bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P04406-capacity/report.json/report/input_provenance/sha256` | `f4c69d9ad118c085632c912dfaff6bf82f0420ccf37337b0e766e4bdf764826f` |
| `shape-c5-P04406-capacity/report.json/report/input_provenance/target/alignments/0/sha256` | `d2f92b49cb8febb79ce50dc36327daba867fb7c8a02f688b16112844e385d751` |
| `shape-c5-P04406-capacity/report.json/report/input_provenance/target/alignments/1/sha256` | `6850eef57d187e129324b98b4cac60700380c632ca3a0d8b4ebbbeafef439cc5` |
| `shape-c5-P04406-capacity/report.json/report/input_provenance/target/download_sha256` | `6ec87c78449f3a0dc0f15ac761473e930fd0199719f64f8b3fd1a5712ec7637d` |
| `shape-c5-P04406-capacity/report.json/report/input_provenance/target/msa_sha256` | `1ecb252129dfc9a0b93faf15dec7e952f866e6023232f7d1392fbf6dd78d3d84` |
| `shape-c5-P04406-capacity/report.json/report/input_provenance/target/sequence_provenance/sha256` | `50895184144c08f342a17650ebdcec3b10293b7f8a8a3f14cc8072e14eb326a4` |
| `shape-c5-P04406-capacity/report.json/report/input_provenance/target/sequence_sha256` | `4b2c2bd32a59c45cd89bf42b340c41f03a8517f2fd427d837cfa76b63742ffee` |
| `shape-c5-P04406-capacity/report.json/report/msa_sha256` | `1ecb252129dfc9a0b93faf15dec7e952f866e6023232f7d1392fbf6dd78d3d84` |
| `shape-c5-P04406-capacity/report.json/report/weights_sha256` | `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415` |
| `shape-c5-P04406-capacity/report.json/sha256` | `09cddce75bef72f681e5e9a98f184e9399e21fa6d043af1c45b18e9444877f93` |
| `shape-c5-P10599-cold-comparison.json/report/candidate_sha256` | `800a2b5b35af5cc606a0d99c6d715b348c5a21eb38ecf955c2fcd00c66e43094` |
| `shape-c5-P10599-cold-comparison.json/report/reference_sha256` | `3447583ebda77b906215d54fffd4dff07516b0278a63caabbee6b1292a2611e2` |
| `shape-c5-P10599-cold-comparison.json/sha256` | `f61cf372f4c51af8d3625db9f8375140205641c880f0b9b8389572d435ee4c70` |
| `shape-c5-P10599-cold-final/report.json/report/experimental_bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-cold-final/report.json/report/input_provenance/sha256` | `0d66d0ee324a97cc063558c7a955442ea766b9b6eb0d3e75ff955fdb83f24af2` |
| `shape-c5-P10599-cold-final/report.json/report/input_provenance/target/alignments/0/sha256` | `d3fe1aaf097cc280ec795fb4805e70590a4a5765b8ced857ed41df6fc4e707df` |
| `shape-c5-P10599-cold-final/report.json/report/input_provenance/target/alignments/1/sha256` | `4fa06b3fe8d2124c212907e069da4f91fa060fc50f7c0037b9daa1dc14b060bb` |
| `shape-c5-P10599-cold-final/report.json/report/input_provenance/target/download_sha256` | `4574b87a4747d9edc93173cc768a3d08a98422a8eb4f95e0a333660d36d276a4` |
| `shape-c5-P10599-cold-final/report.json/report/input_provenance/target/msa_sha256` | `4dd954a518a5415fba75f8982ca58c1283ace013182bcb36936512f04581019a` |
| `shape-c5-P10599-cold-final/report.json/report/input_provenance/target/sequence_provenance/sha256` | `59ecb6f99ef30f7f17b28b0d36f8bdc97eed9dd6eb5b4544fdb1ee37429541ec` |
| `shape-c5-P10599-cold-final/report.json/report/input_provenance/target/sequence_sha256` | `b4e779decb4a567276d8385aefc4b0b7d43c5f6973b9f554511e6ca472f4fbc0` |
| `shape-c5-P10599-cold-final/report.json/report/msa_sha256` | `4dd954a518a5415fba75f8982ca58c1283ace013182bcb36936512f04581019a` |
| `shape-c5-P10599-cold-final/report.json/report/runtime/compile_stats/experimental_main_stack/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-cold-final/report.json/report/runtime/compile_stats/experimental_main_stack/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-cold-final/report.json/report/runtime/compile_stats/experimental_main_stack/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-P10599-cold-final/report.json/report/runtime/compile_stats/experimental_main_stack/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-P10599-cold-final/report.json/report/runtime/compile_stats/experimental_main_stack/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P10599-cold-final/report.json/report/runtime/compile_stats/parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/cache_events/0/key` | `e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/cache_events/1/key` | `e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/cache_events/2/key` | `e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/cache_events/3/key` | `e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/specializations/e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e/preparation/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/specializations/e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e/preparation/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/specializations/e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e/preparation/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/specializations/e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e/preparation/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-P10599-cold-final/report.json/report/surgical_main_stack/specializations/e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e/preparation/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P10599-cold-final/report.json/report/weights_sha256` | `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415` |
| `shape-c5-P10599-cold-final/report.json/sha256` | `800a2b5b35af5cc606a0d99c6d715b348c5a21eb38ecf955c2fcd00c66e43094` |
| `shape-c5-P10599-gpu-final/report.json/report/input_provenance/sha256` | `0d66d0ee324a97cc063558c7a955442ea766b9b6eb0d3e75ff955fdb83f24af2` |
| `shape-c5-P10599-gpu-final/report.json/report/input_provenance/target/alignments/0/sha256` | `d3fe1aaf097cc280ec795fb4805e70590a4a5765b8ced857ed41df6fc4e707df` |
| `shape-c5-P10599-gpu-final/report.json/report/input_provenance/target/alignments/1/sha256` | `4fa06b3fe8d2124c212907e069da4f91fa060fc50f7c0037b9daa1dc14b060bb` |
| `shape-c5-P10599-gpu-final/report.json/report/input_provenance/target/download_sha256` | `4574b87a4747d9edc93173cc768a3d08a98422a8eb4f95e0a333660d36d276a4` |
| `shape-c5-P10599-gpu-final/report.json/report/input_provenance/target/msa_sha256` | `4dd954a518a5415fba75f8982ca58c1283ace013182bcb36936512f04581019a` |
| `shape-c5-P10599-gpu-final/report.json/report/input_provenance/target/sequence_provenance/sha256` | `59ecb6f99ef30f7f17b28b0d36f8bdc97eed9dd6eb5b4544fdb1ee37429541ec` |
| `shape-c5-P10599-gpu-final/report.json/report/input_provenance/target/sequence_sha256` | `b4e779decb4a567276d8385aefc4b0b7d43c5f6973b9f554511e6ca472f4fbc0` |
| `shape-c5-P10599-gpu-final/report.json/report/msa_sha256` | `4dd954a518a5415fba75f8982ca58c1283ace013182bcb36936512f04581019a` |
| `shape-c5-P10599-gpu-final/report.json/report/runtime/compile_stats/parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P10599-gpu-final/report.json/report/weights_sha256` | `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415` |
| `shape-c5-P10599-gpu-final/report.json/sha256` | `3447583ebda77b906215d54fffd4dff07516b0278a63caabbee6b1292a2611e2` |
| `shape-c5-P10599-warm-comparison.json/report/candidate_sha256` | `1f8c821cdf64fd1456e411ab763562d0d2978644bd3fe7784316440ad125b31a` |
| `shape-c5-P10599-warm-comparison.json/report/reference_sha256` | `3447583ebda77b906215d54fffd4dff07516b0278a63caabbee6b1292a2611e2` |
| `shape-c5-P10599-warm-comparison.json/sha256` | `6415d964f67ed059427d4d83a7450178e221b5e275e04f379f74a562ec811e00` |
| `shape-c5-P10599-warm-final/report.json/report/experimental_bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-warm-final/report.json/report/input_provenance/sha256` | `0d66d0ee324a97cc063558c7a955442ea766b9b6eb0d3e75ff955fdb83f24af2` |
| `shape-c5-P10599-warm-final/report.json/report/input_provenance/target/alignments/0/sha256` | `d3fe1aaf097cc280ec795fb4805e70590a4a5765b8ced857ed41df6fc4e707df` |
| `shape-c5-P10599-warm-final/report.json/report/input_provenance/target/alignments/1/sha256` | `4fa06b3fe8d2124c212907e069da4f91fa060fc50f7c0037b9daa1dc14b060bb` |
| `shape-c5-P10599-warm-final/report.json/report/input_provenance/target/download_sha256` | `4574b87a4747d9edc93173cc768a3d08a98422a8eb4f95e0a333660d36d276a4` |
| `shape-c5-P10599-warm-final/report.json/report/input_provenance/target/msa_sha256` | `4dd954a518a5415fba75f8982ca58c1283ace013182bcb36936512f04581019a` |
| `shape-c5-P10599-warm-final/report.json/report/input_provenance/target/sequence_provenance/sha256` | `59ecb6f99ef30f7f17b28b0d36f8bdc97eed9dd6eb5b4544fdb1ee37429541ec` |
| `shape-c5-P10599-warm-final/report.json/report/input_provenance/target/sequence_sha256` | `b4e779decb4a567276d8385aefc4b0b7d43c5f6973b9f554511e6ca472f4fbc0` |
| `shape-c5-P10599-warm-final/report.json/report/msa_sha256` | `4dd954a518a5415fba75f8982ca58c1283ace013182bcb36936512f04581019a` |
| `shape-c5-P10599-warm-final/report.json/report/runtime/compile_stats/experimental_main_stack/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-warm-final/report.json/report/runtime/compile_stats/experimental_main_stack/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-warm-final/report.json/report/runtime/compile_stats/experimental_main_stack/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-P10599-warm-final/report.json/report/runtime/compile_stats/experimental_main_stack/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-P10599-warm-final/report.json/report/runtime/compile_stats/experimental_main_stack/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P10599-warm-final/report.json/report/runtime/compile_stats/parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/cache_events/0/key` | `e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/cache_events/1/key` | `e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/cache_events/2/key` | `e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/cache_events/3/key` | `e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/specializations/e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e/preparation/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/specializations/e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e/preparation/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/specializations/e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e/preparation/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/specializations/e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e/preparation/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-P10599-warm-final/report.json/report/surgical_main_stack/specializations/e27f1d778fb4b4696a27a3610bccf36280786fcd90346c8dfbaa1ab8d36bf25e/preparation/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P10599-warm-final/report.json/report/weights_sha256` | `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415` |
| `shape-c5-P10599-warm-final/report.json/sha256` | `1f8c821cdf64fd1456e411ab763562d0d2978644bd3fe7784316440ad125b31a` |
| `shape-c5-P69905-cold-comparison.json/report/candidate_sha256` | `46e1c94f21ae0b8babecc5383810901f03306330e59b8a11201949b8c9722ec6` |
| `shape-c5-P69905-cold-comparison.json/report/reference_sha256` | `2a77b2e15a14cc63309c0804eb640b6838f5c19c479a3e7388459796479f197c` |
| `shape-c5-P69905-cold-comparison.json/sha256` | `451c95e898d3b1c12034836ece219f07e2f545fcce22036b5bac17afeb52f2dd` |
| `shape-c5-P69905-cold/report.json/report/experimental_bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-cold/report.json/report/input_provenance/sha256` | `f4c69d9ad118c085632c912dfaff6bf82f0420ccf37337b0e766e4bdf764826f` |
| `shape-c5-P69905-cold/report.json/report/input_provenance/target/alignments/0/sha256` | `16aac1a8e51e543a13e2915cb98ec4d642eed924e80878478fd83458b957354a` |
| `shape-c5-P69905-cold/report.json/report/input_provenance/target/alignments/1/sha256` | `9bfe864bbbec0fd04f05a7cc393dba29f6dc4053d69e5fd067dc78c23ed39bb2` |
| `shape-c5-P69905-cold/report.json/report/input_provenance/target/download_sha256` | `3fcd53b79337213ad54f8b26b1daedceffab203ece09ee93cee13455d07aa380` |
| `shape-c5-P69905-cold/report.json/report/input_provenance/target/msa_sha256` | `6ab322b52d4a2a880d0965312c8ad0143f88f5e1b1e0e5940aec0c60a1e73ffd` |
| `shape-c5-P69905-cold/report.json/report/input_provenance/target/sequence_provenance/sha256` | `af907bb73c411790ac6a24764314287e5cd331c0ed5b13eae9924ce45b27d8f9` |
| `shape-c5-P69905-cold/report.json/report/input_provenance/target/sequence_sha256` | `14725a10598943a7aa719eed7d24c7fee599192a6c63c75b051ee6f156341242` |
| `shape-c5-P69905-cold/report.json/report/msa_sha256` | `6ab322b52d4a2a880d0965312c8ad0143f88f5e1b1e0e5940aec0c60a1e73ffd` |
| `shape-c5-P69905-cold/report.json/report/runtime/compile_stats/experimental_main_stack/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-cold/report.json/report/runtime/compile_stats/experimental_main_stack/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-cold/report.json/report/runtime/compile_stats/experimental_main_stack/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-P69905-cold/report.json/report/runtime/compile_stats/experimental_main_stack/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-P69905-cold/report.json/report/runtime/compile_stats/experimental_main_stack/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P69905-cold/report.json/report/runtime/compile_stats/parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/cache_events/0/key` | `8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/cache_events/1/key` | `8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/cache_events/2/key` | `8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/cache_events/3/key` | `8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/specializations/8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211/preparation/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/specializations/8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211/preparation/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/specializations/8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211/preparation/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/specializations/8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211/preparation/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-P69905-cold/report.json/report/surgical_main_stack/specializations/8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211/preparation/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P69905-cold/report.json/report/weights_sha256` | `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415` |
| `shape-c5-P69905-cold/report.json/sha256` | `46e1c94f21ae0b8babecc5383810901f03306330e59b8a11201949b8c9722ec6` |
| `shape-c5-P69905-gpu/report.json/report/input_provenance/sha256` | `f4c69d9ad118c085632c912dfaff6bf82f0420ccf37337b0e766e4bdf764826f` |
| `shape-c5-P69905-gpu/report.json/report/input_provenance/target/alignments/0/sha256` | `16aac1a8e51e543a13e2915cb98ec4d642eed924e80878478fd83458b957354a` |
| `shape-c5-P69905-gpu/report.json/report/input_provenance/target/alignments/1/sha256` | `9bfe864bbbec0fd04f05a7cc393dba29f6dc4053d69e5fd067dc78c23ed39bb2` |
| `shape-c5-P69905-gpu/report.json/report/input_provenance/target/download_sha256` | `3fcd53b79337213ad54f8b26b1daedceffab203ece09ee93cee13455d07aa380` |
| `shape-c5-P69905-gpu/report.json/report/input_provenance/target/msa_sha256` | `6ab322b52d4a2a880d0965312c8ad0143f88f5e1b1e0e5940aec0c60a1e73ffd` |
| `shape-c5-P69905-gpu/report.json/report/input_provenance/target/sequence_provenance/sha256` | `af907bb73c411790ac6a24764314287e5cd331c0ed5b13eae9924ce45b27d8f9` |
| `shape-c5-P69905-gpu/report.json/report/input_provenance/target/sequence_sha256` | `14725a10598943a7aa719eed7d24c7fee599192a6c63c75b051ee6f156341242` |
| `shape-c5-P69905-gpu/report.json/report/msa_sha256` | `6ab322b52d4a2a880d0965312c8ad0143f88f5e1b1e0e5940aec0c60a1e73ffd` |
| `shape-c5-P69905-gpu/report.json/report/runtime/compile_stats/parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P69905-gpu/report.json/report/weights_sha256` | `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415` |
| `shape-c5-P69905-gpu/report.json/sha256` | `2a77b2e15a14cc63309c0804eb640b6838f5c19c479a3e7388459796479f197c` |
| `shape-c5-P69905-warm-comparison.json/report/candidate_sha256` | `8bebe8af97bbe294884d6ac764c81244dd6e406bc4faa8ac47e966de01cd7d26` |
| `shape-c5-P69905-warm-comparison.json/report/reference_sha256` | `2a77b2e15a14cc63309c0804eb640b6838f5c19c479a3e7388459796479f197c` |
| `shape-c5-P69905-warm-comparison.json/sha256` | `5946d571c8d891159d730f73f728df068ca5ff5a785efd45c999970d9bba9926` |
| `shape-c5-P69905-warm/report.json/report/experimental_bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-warm/report.json/report/input_provenance/sha256` | `f4c69d9ad118c085632c912dfaff6bf82f0420ccf37337b0e766e4bdf764826f` |
| `shape-c5-P69905-warm/report.json/report/input_provenance/target/alignments/0/sha256` | `16aac1a8e51e543a13e2915cb98ec4d642eed924e80878478fd83458b957354a` |
| `shape-c5-P69905-warm/report.json/report/input_provenance/target/alignments/1/sha256` | `9bfe864bbbec0fd04f05a7cc393dba29f6dc4053d69e5fd067dc78c23ed39bb2` |
| `shape-c5-P69905-warm/report.json/report/input_provenance/target/download_sha256` | `3fcd53b79337213ad54f8b26b1daedceffab203ece09ee93cee13455d07aa380` |
| `shape-c5-P69905-warm/report.json/report/input_provenance/target/msa_sha256` | `6ab322b52d4a2a880d0965312c8ad0143f88f5e1b1e0e5940aec0c60a1e73ffd` |
| `shape-c5-P69905-warm/report.json/report/input_provenance/target/sequence_provenance/sha256` | `af907bb73c411790ac6a24764314287e5cd331c0ed5b13eae9924ce45b27d8f9` |
| `shape-c5-P69905-warm/report.json/report/input_provenance/target/sequence_sha256` | `14725a10598943a7aa719eed7d24c7fee599192a6c63c75b051ee6f156341242` |
| `shape-c5-P69905-warm/report.json/report/msa_sha256` | `6ab322b52d4a2a880d0965312c8ad0143f88f5e1b1e0e5940aec0c60a1e73ffd` |
| `shape-c5-P69905-warm/report.json/report/runtime/compile_stats/experimental_main_stack/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-warm/report.json/report/runtime/compile_stats/experimental_main_stack/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-warm/report.json/report/runtime/compile_stats/experimental_main_stack/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-P69905-warm/report.json/report/runtime/compile_stats/experimental_main_stack/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-P69905-warm/report.json/report/runtime/compile_stats/experimental_main_stack/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P69905-warm/report.json/report/runtime/compile_stats/parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/cache_events/0/key` | `8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/cache_events/1/key` | `8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/cache_events/2/key` | `8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/cache_events/3/key` | `8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/specializations/8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211/preparation/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/specializations/8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211/preparation/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/specializations/8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211/preparation/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/specializations/8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211/preparation/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-P69905-warm/report.json/report/surgical_main_stack/specializations/8b43a5325a728bfd21c17023ea4c206d14746ab04532f786bb545bf51e31c211/preparation/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-P69905-warm/report.json/report/weights_sha256` | `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415` |
| `shape-c5-P69905-warm/report.json/sha256` | `8bebe8af97bbe294884d6ac764c81244dd6e406bc4faa8ac47e966de01cd7d26` |
| `shape-c5-T1079-capacity/report.json/report/experimental_bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-T1079-capacity/report.json/report/input_provenance/sha256` | `f4c69d9ad118c085632c912dfaff6bf82f0420ccf37337b0e766e4bdf764826f` |
| `shape-c5-T1079-capacity/report.json/report/input_provenance/target/alignments/0/sha256` | `1dac9357cac3581b7c13c55ab521a61b709377989c0819bf92bd368ac8b4132d` |
| `shape-c5-T1079-capacity/report.json/report/input_provenance/target/alignments/1/sha256` | `36638aaca53025139deadafbd4a48c368cfce50bc2ef0b47735ad2d5a12367e2` |
| `shape-c5-T1079-capacity/report.json/report/input_provenance/target/download_sha256` | `375fbb9568a76d736e330375fcfb1849b2c0c75a47a043c6e719ea19da0a2ef6` |
| `shape-c5-T1079-capacity/report.json/report/input_provenance/target/msa_sha256` | `4d883715132a477d61cd2b58d76c8e1c0dc25199fe83307c0bb0349c4856db75` |
| `shape-c5-T1079-capacity/report.json/report/input_provenance/target/sequence_provenance/sha256` | `3d6abb36011d9962b73f3cb8f1bcd5e8ab6225d860101288ba6e3ac801f0239c` |
| `shape-c5-T1079-capacity/report.json/report/input_provenance/target/sequence_sha256` | `755cff0de1fa657782bc064dfbb72427cfb78521d01ebe10eb42ed05e324b8d9` |
| `shape-c5-T1079-capacity/report.json/report/msa_sha256` | `4d883715132a477d61cd2b58d76c8e1c0dc25199fe83307c0bb0349c4856db75` |
| `shape-c5-T1079-capacity/report.json/report/weights_sha256` | `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415` |
| `shape-c5-T1079-capacity/report.json/sha256` | `2507db30f333f1a3eb4c69bfad562536f611bd1e0fdd57a7fab26522a3168b60` |
| `shape-c5-authentic-operator/report.json/report/oracle_manifest_sha256` | `8c98cb461f0c9168dd8a914677683fdd0aa035b096d6493c021ec6e0efbe1dd6` |
| `shape-c5-authentic-operator/report.json/report/retained_input_sha256` | `b64e9a0ab73b00dd25b2079580b4b038a59c753d2dc5254cad570967b5fdbc37` |
| `shape-c5-authentic-operator/report.json/sha256` | `793616bee10018de4bd1f5d6d98124c9c369e5d490f1723ce7ebdaf48506a0ad` |
| `shape-c5-finalsource-gfp-cli/report.json/report/experimental_bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-finalsource-gfp-cli/report.json/report/msa_sha256` | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| `shape-c5-finalsource-gfp-cli/report.json/report/runtime/compile_stats/experimental_main_stack/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-finalsource-gfp-cli/report.json/report/runtime/compile_stats/experimental_main_stack/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-finalsource-gfp-cli/report.json/report/runtime/compile_stats/experimental_main_stack/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-finalsource-gfp-cli/report.json/report/runtime/compile_stats/experimental_main_stack/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-finalsource-gfp-cli/report.json/report/runtime/compile_stats/experimental_main_stack/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-finalsource-gfp-cli/report.json/report/runtime/compile_stats/parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/cache_events/0/key` | `d550d84f80851aa024cb48df7c8c38bf6deebe9da7fe15c29812efb97d313a40` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/cache_events/1/key` | `d550d84f80851aa024cb48df7c8c38bf6deebe9da7fe15c29812efb97d313a40` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/cache_events/2/key` | `d550d84f80851aa024cb48df7c8c38bf6deebe9da7fe15c29812efb97d313a40` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/cache_events/3/key` | `d550d84f80851aa024cb48df7c8c38bf6deebe9da7fe15c29812efb97d313a40` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/retired_specializations/0/report/preparation/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/specializations/d550d84f80851aa024cb48df7c8c38bf6deebe9da7fe15c29812efb97d313a40/preparation/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/specializations/d550d84f80851aa024cb48df7c8c38bf6deebe9da7fe15c29812efb97d313a40/preparation/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/specializations/d550d84f80851aa024cb48df7c8c38bf6deebe9da7fe15c29812efb97d313a40/preparation/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/specializations/d550d84f80851aa024cb48df7c8c38bf6deebe9da7fe15c29812efb97d313a40/preparation/identity/parameter_sha256` | `66d3da4cb9b481cb0d3eedd7895d7f5715cd43c02365261a79357b575a7b7b3c` |
| `shape-c5-finalsource-gfp-cli/report.json/report/surgical_main_stack/specializations/d550d84f80851aa024cb48df7c8c38bf6deebe9da7fe15c29812efb97d313a40/preparation/identity/prepared_parameter_sha256` | `85f6e7090ef14680d72cb06be345c97180b7166e5a8ee8331cb11d76fa1de8a8` |
| `shape-c5-finalsource-gfp-cli/report.json/report/weights_sha256` | `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415` |
| `shape-c5-finalsource-gfp-cli/report.json/sha256` | `e8591f17e5f9965ff4b1a831f8c05f540f14c40d35e7f96f311ca880dae2d4f1` |
| `shape-c5-finalsource-gfp-regression.json/report/cli_report_sha256` | `e8591f17e5f9965ff4b1a831f8c05f540f14c40d35e7f96f311ca880dae2d4f1` |
| `shape-c5-finalsource-gfp-regression.json/report/comparisons/relaxed/candidate_sha256` | `77b4e87c8a089134e058f389db64e8bcdb245441489aeeb73d015d36af494cd1` |
| `shape-c5-finalsource-gfp-regression.json/report/comparisons/unrelaxed/candidate_sha256` | `5b47fae4feb93845f71ba08a8150f03b4a0e962b038589486ec3b5379e1e562a` |
| `shape-c5-finalsource-gfp-regression.json/report/reference_hashes//Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpu_parity_20261201_015150_222388Z/.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c7-cli-gpu/gfp/relaxed_model_3_ptm_pred_0.pdb` | `1c2b0dca5c92aa88cc044c327f1f34933da176e363640a9bcba08ce7a07fed7c` |
| `shape-c5-finalsource-gfp-regression.json/report/reference_hashes//Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpu_parity_20261201_015150_222388Z/.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c7-cli-gpu/gfp/unrelaxed_model_3_ptm_pred_0.pdb` | `0bd149e2f8a53cd1cb194a04afa3227e2fc5df1a35f14daa8648acaeab653a88` |
| `shape-c5-finalsource-gfp-regression.json/report/reference_hashes//Volumes/WD/Codes/loop/LOOP_WORKSPACE_ROOT/alphafold_p/alphafold_ane_gpu_parity_20261201_015150_222388Z/.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c7-cli-gpu/report.json` | `05e1a582a35d0b4b9baae9ee3afe287eba71294025cad404c925248aa907097a` |
| `shape-c5-finalsource-gfp-regression.json/sha256` | `09da19c4ee8a5f26b61e78b523c85f38a8192cd624c35b9bf47eff705d803416` |
| `shape-c5-homologs/report.json/report/prior_audit_sha256` | `10dee4016cd48af23c89d8ff50469b129c14a1264d066cc1d905967dbd5292a9` |
| `shape-c5-homologs/report.json/report/requests/0/body_sha256` | `59ecb6f99ef30f7f17b28b0d36f8bdc97eed9dd6eb5b4544fdb1ee37429541ec` |
| `shape-c5-homologs/report.json/report/requests/1/body_sha256` | `ff9a396b447c464d63f4ede61ed16b8b157c023d1c50cd1c1c6de4d11a486d26` |
| `shape-c5-homologs/report.json/report/requests/1/request_sha256` | `6b37a0fd79ad38427e3e31f3b63c84e9b556bf88df0c61ba3614051a6fc6eee0` |
| `shape-c5-homologs/report.json/report/requests/2/body_sha256` | `4574b87a4747d9edc93173cc768a3d08a98422a8eb4f95e0a333660d36d276a4` |
| `shape-c5-homologs/report.json/report/targets/P10599/alignments/0/sha256` | `d3fe1aaf097cc280ec795fb4805e70590a4a5765b8ced857ed41df6fc4e707df` |
| `shape-c5-homologs/report.json/report/targets/P10599/alignments/1/sha256` | `4fa06b3fe8d2124c212907e069da4f91fa060fc50f7c0037b9daa1dc14b060bb` |
| `shape-c5-homologs/report.json/report/targets/P10599/download_sha256` | `4574b87a4747d9edc93173cc768a3d08a98422a8eb4f95e0a333660d36d276a4` |
| `shape-c5-homologs/report.json/report/targets/P10599/msa_sha256` | `4dd954a518a5415fba75f8982ca58c1283ace013182bcb36936512f04581019a` |
| `shape-c5-homologs/report.json/report/targets/P10599/sequence_provenance/sha256` | `59ecb6f99ef30f7f17b28b0d36f8bdc97eed9dd6eb5b4544fdb1ee37429541ec` |
| `shape-c5-homologs/report.json/report/targets/P10599/sequence_sha256` | `b4e779decb4a567276d8385aefc4b0b7d43c5f6973b9f554511e6ca472f4fbc0` |
| `shape-c5-homologs/report.json/sha256` | `0d66d0ee324a97cc063558c7a955442ea766b9b6eb0d3e75ff955fdb83f24af2` |
| `shape-c5-stable-triangle/report.json/report/retained_input_sha256` | `b64e9a0ab73b00dd25b2079580b4b038a59c753d2dc5254cad570967b5fdbc37` |
| `shape-c5-stable-triangle/report.json/sha256` | `ea22ad2e2c1d6793c453422ba54c0bbd820e574d3e437ae31c33b179f3744cbe` |
| `shape-c5-synthetic-n238/report.json/report/entry_sha256/msa_act` | `f519880f0c7f1e56f02593ba7cc8c30df12c9575bd0f667b589efd74f4e765db` |
| `shape-c5-synthetic-n238/report.json/report/entry_sha256/msa_mask` | `40a29b31566b4a5e573a34adc02a12fe49eb647d6dadae53536fd8539f9ac25a` |
| `shape-c5-synthetic-n238/report.json/report/entry_sha256/pair_act` | `7f60d3a8db11c769c83da19ae05d7fc8394c32b33bbc88f657fdc2fac65f5cbe` |
| `shape-c5-synthetic-n238/report.json/report/entry_sha256/pair_mask` | `9c86a7903f827bcce5cafbcf620d958b4052133e6d71c760e3bf54650956d4f2` |
| `shape-c5-synthetic-n238/report.json/report/oracle_manifest_sha256` | `8c98cb461f0c9168dd8a914677683fdd0aa035b096d6493c021ec6e0efbe1dd6` |
| `shape-c5-synthetic-n238/report.json/report/preparation/bridge/sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-synthetic-n238/report.json/report/preparation/identity/bridge_sha256` | `e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b` |
| `shape-c5-synthetic-n238/report.json/report/preparation/identity/graph_sha256` | `25ae91e9ba2b6b45e262e104fdd8517634a097e2b3eb1ad9655275578329b030` |
| `shape-c5-synthetic-n238/report.json/report/preparation/identity/parameter_sha256` | `dc281581db5b5816f8b2a6e7aee34822afb7d326a6b5836ccba45476cf0d19d9` |
| `shape-c5-synthetic-n238/report.json/sha256` | `f32757f401386cceb7ec76f880c0286f2788e0ca8887e31aa345f8bfaf5f3170` |
| `shape-c5-triangle-boundaries/report.json/sha256` | `f2ba0956975a4d4b6578928a13b95e7c64712927cc161acd07fa0d671ff2a16d` |
| `test-evidence/shape-c5-final-gate.json/sha256` | `11c4ee040afcb70706d2121513574b48ae83ffcf454b99bb5a24d23d682925f1` |
| `test-evidence/shape-c5-full-gate.json/sha256` | `d7bca3097bef3ef7ad5b246979785edab7e72ad5345c3db013eccab9beac05a2` |
