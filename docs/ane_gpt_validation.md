# GPT/Codex validation of the saved Core ML C2 snapshot

This page records Cycle 1 observations. See [Cycle 2](ane_gpt_cycle2.md) for
the preparation-cache repair, native ownership failure/repair, current regression
and adaptive-shape evidence. Earlier PASS records are historical.

The admitted private source is `Ashtabula/alphafold_p`, branch
`experiment/gfp-coreml-runtime-fixes-c2`, commit
`0bd8fa7e34aec0f8f8ad635f574274d845964dfa`. The earlier benchmark numbers in
`macos_apple_silicon.md` are historical measurements, not current validation.

## Inputs and reproduction

`scripts/prepare_gfp_inputs.py` downloads the official 2022-12-06 parameter
archive into `LOOP_BUILD_ROOT/gfp_inputs` and verifies archive SHA-256
`36d4b0220f3c735f3296d301152b738c9776d16981d054845a68a1370b26cfe3`.
It extracts only `params_model_3_ptm.npz`. The archive is 5,587,968,000 bytes;
both the archive and extracted parameters remain outside Git.

The ColabFold service protocol is documented in its
[upstream implementation](https://github.com/sokrypton/ColabFold/blob/main/colabfold/colabfold.py).
The returned UniRef A3M has 353 rows and 341 unique sequences after AlphaFold's
deduplication, matching the historical counts. Its SHA-256 is
`880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94`.
Historical byte identity is unverified because the previous A3M hash is not
available. The combined environmental search contains 743/721 raw/unique rows;
that input is retained but is not used for the comparisons below.

`scripts/benchmark_real_gfp.py --inspect-only` records actual processed masks
without predicting. At zero recycles, clustered MSA is `[1,512,238]` with
341 active and 171 masked rows; extra MSA is `[1,5120,238]` with zero active
rows. No rows are compacted in these measurements. Random seed is 42,
model is `model_3_ptm`, and templates are disabled.

## All-masked representation correction

The original eight macOS tests passed on this checkout. Extending extra-MSA
parity to the full output representation, including fully masked rows and a
fully masked residue column, exposed a failure: 3993/20480 entries differed,
maximum absolute error 0.1848869. The original test checked only active MSA
entries and therefore missed the error.

JAX replaces all masked attention logits with one constant. When all keys
are masked this gives a uniform softmax, hence the mean of the value vectors.
An additive finite mask preserves QK and pair-bias differences in this case.
The fused attention implementation now explicitly selects the mean of V when
all keys are masked. Column GlobalAttention now uses replacement masking.
The expanded full-representation test and all eight targeted tests pass after
this correction. Original failing XML and a checked FAIL receipt are retained
under `.loop/runtime`; the passing reruns do not erase that history.

## Current same-input r0 observations

Each configuration uses a fresh isolated process, full architecture, full
padding, subbatch 16, fp16 Core ML GPU, and the reproduced UniRef input above.
The C1 strategy selects `evoformer_block_fused` and `extra_msa_pair_stack`;
C2 additionally offloads the extra-MSA row, global-column, and transition/OPM
stages. Both use the current mask correction.

| Strategy | Core ML prepare | Cold prediction | Warm prediction | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| C1 strategy | 2.387 s | 37.832 s | 32.554 s | 4.25 GiB |
| C2 | 3.084 s | 22.381 s | 15.006 s | 4.56 GiB |

These measurements show 2.169x faster warm prediction for C2 on this input.
Saved pLDDT and atom positions are exactly equal between these two runs;
both report zero runtime fallbacks. This is not a comparison against a fresh
JAX CPU baseline, nor a claim of ANE acceleration or overall acceptance.
Cold prediction includes JAX compilation but excludes the separately measured
Core ML preparation. Neither number includes MSA search or relaxation.

C2 with three recycles measured 67.436 s cold prediction (including first
intermediate-tensor capture) and 58.542 s warm prediction, mean pLDDT 95.4039,
and peak RSS 6.13 GiB. The aspirational 50-second warm target is not met.
The captured first Evoformer tensors are retained outside Git for independent
compute-unit probes. These r3 observations have not yet been compared with a
fresh same-input JAX CPU or C1 r3 result.

On the captured pretrained first Evoformer block, separate-process fp16 probes
measured median warm fused-block latency of 0.217 s (`CPU_AND_GPU`), 0.232 s
(`ALL`), and 2.425 s (`CPU_AND_NE`). GPU and ALL outputs exactly matched the
captured GPU outputs. CPU_AND_NE relative L2 differences were 0.001016 for MSA
and 0.000548 for pair output; full-model quality for that selection is untested.
Its plan assigned 113 pair operations to ANE and 72 to CPU, with 272 unknown
entries; the MSA plan assigned 89 to ANE and 45 to CPU, with 197 unknown entries.
These are raw plan counts, including non-compute entries, not utilization.
The process also emitted four `ANECCompile() FAILED` messages through E5RT.
Python-level fallback counters were empty, demonstrating why those counters
cannot certify absence of native fallback. Actual ANE utilization and native
fallback counts remain unavailable. The current shared models are not an
accepted ANE speedup; the GPU strategy remains faster in these probes.

## Validation tools and remaining work

Use `scripts/run_macos_validation.py` with a fresh `--label` for each run.
It retains XML, native stdout/stderr, source hashes, storage observations, and
a machine gate report; it writes an actual process heartbeat during testing.
The full suite includes `alphafold/notebooks/notebook_utils_test.py`.
The current local run completed with 177 passing tests and one skipped
TensorFlow inherited `test_session` placeholder ("Not a test."). All four
machine gates passed, including source consistency during the run. The
original failing mask regression remains separately recorded as FAIL.
All native commands must still use the current run's checked-step helper and
actual required PASS receipts. These scripts confer no additional authority.

`scripts/benchmark_gfp_fused_devices.py` measures shared fused models on
captured pretrained intermediate tensors for each compute-unit selection in
a separate process. Compute plans report assignment; actual ANE utilization
and energy telemetry remain unavailable until measured independently.
Core ML has still emitted compiled paths under `/var/folders` despite supplied
task-local temporary directories. Reports preserve these paths and root/external
free space; internal writes are not silently described as redirected.

The actual `run_alphafold.py` entry point also completed through
`scripts/validate_gfp_cli.py` (runpy in the same supervised process), using
the count-matched UniRef input, seed 42, `model_3_ptm`, default three recycles,
Core ML GPU, and OpenMM CPU AMBER. Prediction plus compilation took 68.345 s;
relaxation took 6.574 s; full CLI wall time was 80.248 s. The relaxed PDB has
all 238 owner-sequence residues and zero remaining relaxation violations.
Five dedicated CLI machine gates passed. This includes relaxation and differs
from the warm benchmark. Full CLI peak RSS was 6.56 GiB.

Open acceptance work includes adaptive-shape equivalence and reconstruction of
masked representations, runtime cache/retrace audit, real JAX CPU comparisons,
ANE-native layout optimization, crystal-reference and
beta-barrel validation, and independent technical/strategic acceptance.
No generalized performance claim beyond GFP is established.
