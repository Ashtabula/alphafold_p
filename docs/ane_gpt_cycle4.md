# Guarded Main MSA consolidation and Pair experiments

The published C2 checkpoint `25bafefc6cb0562610a08aae0600a22d18fa0a79`
and C3 checkpoint `33941500dceef785a625fe01b462fdbfa350d3c9` remain
preserved. Full-shape execution is the default. Extra MSA compaction remains
disabled; its historical complete-MSA representation failures remain failures.
No NCHW candidate is integrated into inference.

`--coreml_compact_main_msa=true` enables an experimental per-block guard.
The equivalent Python `RunModel` argument is `coreml_compact_main_msa=True`;
the isolated benchmark uses `--compact-main-msa`. No input feature processing,
random seed, recycle count, weights or quality settings are changed.

The guard requires finite MSA activations, binary masks, an active query row,
at least one active key in every column, and at least two identical fully
masked rows. It retains all active rows in original order plus one representative
masked row. After MSA processing it reconstructs the entire original row shape;
Pair processing retains its original shape and operations. It does not remove
partially masked rows. Empty columns, fully masked input, unequal padding and
unsupported shapes use the original model.

With zero probability on masked keys, identical padded rows undergo identical
row/column attention and transitions. Masking before OPM eliminates padded
contributions without changing its output bias or epsilon denominator. Retaining
a representative preserves the nonzero padded activation updates. Empty columns
are excluded because uniform all-masked attention depends on multiplicity.
This is an algebraic equivalence argument, not a universal bitwise guarantee:
finite additive mask sentinels require numerical underflow of masked-key
probabilities, and backend reduction layouts can change rounding. Arbitrary
weights and activations are not certified by these necessary guards. The option
therefore remains off by default even if retained GFP arrays match exactly.

Compact models reuse all original runtime weight dictionaries and the original
Pair model. Up to four compact row shapes are cached per parameter/shape
preparation. Parameter-content changes invalidate those models through the
existing preparation key. Compile or predict errors retain the error and fall
back to the full MSA model; failed buckets stay disabled until preparation resets.
Normal successful execution does not compute a full reference. A separate
`probe_guarded_msa.py` performs paired comparisons for validation only, and its
timings must never be reported as isolated optimized inference.

Initial isolated r0 measured 12.700s warm versus retained C3 14.755s with
bitwise-equal pLDDT, positions and atom masks, no Python fallback, nominal
thermal state at both endpoints, and peak RSS 5,725,863,936 bytes. Initial r0
Core ML preparation was 3.211s and JAX compilation 4.493s; cold prediction
15.299s includes lazy compact-model preparation. Subsequent instrumentation
records compact preparation separately in compile statistics. These are
input-specific observations, not a production/default-path or general speed claim.

Initial isolated r3 measured 48.911s warm versus retained C3 58.448s, with
bitwise-equal final arrays and cold/warm outputs, no Python fallback, nominal
thermal endpoints and peak RSS 6,489,849,856 bytes. Core ML preparation was
3.216s, JAX compilation 7.615s and cold prediction 51.936s (including lazy
compact-model preparation). This single GFP result meets the aspirational
50s timing on this input; it does not establish ANE acceleration or arbitrary
mask/input generalization. All 5120 Extra-MSA rows remain in execution.

Current tests cover interspersed padding, query/order preservation, partial rows,
empty columns, nonbinary masks, nonuniform padding, NaNs, reconstruction and
native-error fallback without double execution. Native representative cases use
nonzero padded activations and biases and compare both MSA and pair outputs
against full Core ML and the actual Haiku modules.

Current native targeted validation executed four tests with no failures/skips.
Paired GFP validation completed 96 r0 and 384 r3 block comparisons across
cold/warm predictions. Both complete MSA and Pair outputs were bitwise equal
on every block, including reconstructed padded rows. Final pLDDT, positions
and masks also matched retained full-path arrays exactly. The paired probe's
25.298s r0 and 104.503s r3 warm times are double-execution diagnostic costs,
not optimized inference latency. Its early per-observation PASS reporting is
retained in the raw artifacts; the separate terminal validators require complete
expected block counts and completed predictions. The published probe now uses
RUNNING until terminal completion to avoid that ambiguity.

Pair probes now support `--final-only` so existing fused, NCHW runtime-weight
and NCHW constant-weight variants export the same final Pair output. All five
Pair operations, residuals, masks and weights remain intact. The full intermediate
diagnostic remains available. Probes run serially in separate processes and
record thermal endpoints, preparation/conversion, compilation/loading, cold/warm,
Python copies, parity, RSS and native compiler messages separately. Compute plans
are assignment evidence only; runtime ANE utilization, actual native fallback
counts and energy/power are unavailable. Source publication and passing machine
gates do not establish independent engineering acceptance.

All explicit outputs use the supplied checkout-volume build root and temporary
directories. Reports retain system/external storage before and after native work.
Apple-managed internal writes cannot be certified absent merely by setting TMPDIR;
historical internal-write and storage-placement deviations remain retained.

The affected full CLI completed in75.189s: prediction/compilation62.139s,
CPU AMBER relaxation6.598s and feature processing0.839s. It executed all192
Main MSA blocks compactly with no Python fallback, produced the full238-residue
owner-sequence relaxed PDB and reported zero remaining relaxation violations.
Mean pLDDT was95.403898; peak RSS was6,757,515,264 bytes. This is full CLI
time, not warm inference. Lazy compact342-row preparation took0.457s.

Core ML returned the actual compact compiled path
`/var/folders/ln/wndplfxn3gj_0z468hd8vf6m0000gn/T/tmpu9l528gj.mlmodelc`.
This is a measured Apple-managed internal write despite supplied external
TMPDIR, not an assertion that all writes were external. No manual internal
fallback or automatic cleanup occurred. System/external free space after CLI
was18,233,966,592/834,387,456,000 bytes.

Full current local regression completed187 passed and1 inherited skip,
including all28 notebook utility cases, fallback/retracing tests and native mask
tests. The skip remains the inherited TensorFlow placeholder marked "Not a test".
Private source publication, remote SHA readback and actual fresh remote-source
regression have separate receipts; local test success alone never establishes
remote-source validation. Further Pair measurements are deliberately deferred
until this source checkpoint is durable, with runtime reports retained outside Git.
