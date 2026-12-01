# Experimental Main Evoformer shape support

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
