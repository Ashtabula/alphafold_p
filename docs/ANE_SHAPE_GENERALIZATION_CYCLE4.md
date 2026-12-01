# Cycle 4: shape ladder, overflow decision and authentic input preparation

This cycle follows owner authority
`bb02f088bae95459d70295736c334388f5961b93f5c8f841621b701c452e32c9`.
Pinned HEAD remains `e7716dc712134d82d564d51eab92d75315a41e13`.
No non-GFP full prediction, remote push, cleanroom run or merge is authorized
in this cycle. General engineering acceptance remains incomplete pending real
non-GFP full r3 predictions and independent review.

The native bridge remains
`e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b`;
official model_3_ptm parameter SHA256 remains
`b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415`.
Neither was rebuilt or modified.

## FP16 isolation decision

The retained `shape-c3-pair-localizer/layer0-pair-input.npz` has SHA256
`b64e9a0ab73b00dd25b2079580b4b038a59c753d2dc5254cad570967b5fdbc37`.
The new internal tap diagnostic records FP32 and GPU FP16 maxima/nonfinite
counts for each outgoing/incoming triangle normalization, raw product,
center normalization and residual output, plus centered-input differences.

FP32 outgoing triangle product reaches **74419.8046875**, above the FP16
maximum **65504**. GPU FP16 has one nonfinite raw outgoing-product element,
128 nonfinite outgoing center-normalization/output elements, and 60800
nonfinite incoming center-normalization/output elements. Final Pair contains
7250432 nonfinite elements. The native LayerNorm experiment leaves these
counts unchanged. Both GPU variants have finite outgoing input normalization.
All FP32 taps are finite; zero ANECCompile failures were observed.

Taps can change compiler fusion. These observations nevertheless directly show
raw product range overflow and that replacing normalization does not cure it.
Under the assigned decision rule, the verified production lowering is retained.
No normalization patch is adopted, no biological tolerance is relaxed, and the
earlier synthetic FAIL artifacts remain FAIL. No further white-noise
optimization or small-N factorial rerun was performed.

## Serial full-stage ladder

The ladder uses official layers 0-1 and tiled/sliced authenticated Evoformer
entry activations. **biological_benchmark=false**. These are full-stage
component checks, not predictions of the proteins represented by those lengths.

| N | K=342 | K=512 |
| ---: | --- | --- |
| 64 | Component PASS | Component PASS |
| 128 | Component PASS | Component PASS |
| 238 | Component PASS | Component PASS |
| 384 | Component PASS | NOT_RUN_CAPACITY |
| 505 | NOT_RUN_CAPACITY | NOT_RUN_CAPACITY |
| 768 | NOT_RUN_CAPACITY | NOT_RUN_CAPACITY |
| 949 | NOT_RUN_CAPACITY | NOT_RUN_CAPACITY |

Each of the seven executed cases has finite row_col, msa and opm_pair outputs,
bit-exact native/staged NE final results, matching two-slot output backings,
repeatable warm results, 7/7 typed MSA operations with static NE preference,
and zero ANECCompile failures. N384/K342 NE/GPU relative L2 is
0.000417090563 MSA / 0.000237011996 Pair; peak process RSS is 2628894720
bytes. Its preparation is 10.633942 s, native cold two-layer execution
1.219517 s and warm two-layer execution 0.586271 s. Single measurements do
not establish a statistically reliable speedup.

N384/K512 passed the first admission check but failed a later check after input
preparation reduced live available memory. The later typed CoreMLResourceError
retains required=5659565184, available=5949095936 and usable budget=4231109018
bytes, including the reserve policy. N505/K342 required=5622025626 versus
usable budget=5046835610 bytes. N505/K512 required=7761405606 versus usable
budget=4979382682 bytes. Required values are source-derived estimates with a
1.5x compiler-workspace allowance, not measured compiler peaks. Process RSS
also includes the scientific runtime and weights, so it is not interchangeable
with model-allocation estimates.

Capacity skips are not native successes or compiler-limit findings. No physical
upper bound, arbitrary residue cutoff, mandatory tiling or universal 16 GiB
budget is inferred. Probe orchestration records capacity skips and exits normally;
the underlying typed resource error/CLI exit-75 contract is unchanged. The CLI
validation harness no longer enforces its inherited fixed 16 GiB RSS gate; it
retains measured RSS, runtime admission and explicit close-completion evidence.

## Real homolog inputs

The repository's ColabFold protocol was used: `/ticket/msa`, `mode=env`,
UniRef30 and environmental databases. All tickets completed and all requests
returned HTTP 200. Raw request bodies, tickets/polls, headers, tar downloads,
provider alignment members and SHA256 receipts are retained. Every alignment's
query exactly matches the authenticated full sequence. No synthetic homologs
were produced.

| Input | N | UniRef non-query homolog rows | Environmental non-query homolog rows |
| --- | ---: | ---: | ---: |
| Official CASP14 T1079 | 505 | 2661 | 5002 |
| P69905, human hemoglobin alpha | 142 | 3991 | 495 |
| P04406, human GAPDH | 335 | 10382 | 12102 |

P04406 was authenticated with raw UniProt API metadata. Its sequence SHA256 is
`4b2c2bd32a59c45cd89bf42b340c41f03a8517f2fd427d837cfa76b63742ffee`.
Merged MSA SHA256 values are:

* T1079: `4d883715132a477d61cd2b58d76c8e1c0dc25199fe83307c0bb0349c4856db75`
* P69905: `6ab322b52d4a2a880d0965312c8ad0143f88f5e1b1e0e5940aec0c60a1e73ffd`
* P04406: `1ecb252129dfc9a0b93faf15dec7e952f866e6023232f7d1392fbf6dd78d3d84`

These smaller proteins are separately identified generalization inputs, not
substitutes for CASP14 benchmark results. Full predictions remain NOT_RUN.

## GFP full r3 and local regression

Full local regression collected 336 tests: **334 passed, 2 skipped, zero
failures**. Source remained unchanged during tests; project import origins
belong to this checkout. The final engineering report verifies that current
Python source hashes still match the tested bytes.

The single GFP CLI run used model_3_ptm, seed42, no templates, subbatch16,
configured Main512/Extra5120, r3 (four passes), native Main and CPU AMBER.
Archived GPU PDB hashes and GPU metadata hash were checked before comparison;
processed feature metadata and MSA hashes match. No baseline was rerun.

| Metric | Measured | Required |
| --- | ---: | ---: |
| Unrelaxed CA RMSD | 0.00273618543 A | <=0.03511813 A |
| Relaxed CA RMSD | 0.01263032579 A | <=0.03511813 A |
| CA coverage | 238/238, both | 238/238 |
| Mean pLDDT delta | 0.002232524785 | <=0.1 |
| pTM delta | 0.000008888230 | <=0.001 |

All CLI machine gates passed, including four native calls, 192 layers,
576 matching stage backings, seven typed MSA NE preferences, zero Python/stack
fallbacks, zero ANECCompile failures, unchanged source during CLI, complete
standard outputs, CPU AMBER with decreasing finite energy and no remaining
violations, nominal thermals and runtime close completion. Process exit was 0;
stdout/stderr streams were closed and retained.

Full CLI wall time was 78.323625 s and peak RSS 5783486464 bytes. The run's
predict-and-compile time was 61.713641 s, including Core ML prepare 3.385064 s;
AMBER took 6.425282 s. Four native pass times were 7.077700, 6.841607,
6.774146 and 6.758584 s. This is one cold modified-source regression run,
not a matched warm speed comparison against the historical 43.050965 s
accepted result. No new performance advantage or zero latency regression is
claimed from these unlike timing scopes. No production LayerNorm change was
adopted, so its conditional matched-latency release gate was not invoked.

Current CLI evidence exposes an Apple-managed compiled path
`/var/folders/ln/wndplfxn3gj_0z468hd8vf6m0000gn/T/tmpjqzmmfwj.mlmodelc`
in its runtime compute-plan records. This is disclosed rather than represented
as external-volume-only internal behavior. Explicit native shape-specialization
products, input files, logs, test scratch and caches remain task-local. No
Apple-managed cache cleanup was attempted.

The final machine-readable report is `shape-c4-engineering-report.json`,
SHA256 `10b836b7e072f75b7bd025317db51338af3f08c6e657f16b98aa1cadf3e100ce`.
Its six Cycle 4 completion checks are true; its overall acceptance status remains
partial. It retains source/bridge/weights/data hashes, per-shape measurements,
failed history, fresh GFP results, provider receipts and unrun actions.

All evidence is under task-local LOOP_BUILD_ROOT: `shape-c4-tri-isolation`,
`shape-c4-resolution.json`, `shape-c4-ladder-*`, `shape-c4-ladder-gate.json`,
`shape-c4-homologs`, and `test-evidence/shape-c4-*`. Explicit compilation,
scratch/cache and log paths are task-local. Core ML's internal Apple-managed
cache writes are not fully exposed; available path/error observations and
`/` versus `/Volumes/WD` free-space measurements are retained. Runtime ANE
utilization, native internal fallback and energy remain **UNMEASURED**.
