# Isolated Pair precision boundaries

The published checkpoints `d72e522981de47c4ac392b57ec6a1dd3f9e1cb65`
and `25bafefc6cb0562610a08aae0600a22d18fa0a79` remain preserved. The
default full-shape GPU/C1 paths are unchanged. Main MSA consolidation remains
opt-in with its original fallback; failed Extra-MSA compaction stays disabled.
No experimental Pair implementation is dispatched by RunModel.

Before editing, authenticated GitHub reads completed for the private checkpoint's
[input producer](https://github.com/Ashtabula/alphafold_p/blob/d72e522981de47c4ac392b57ec6a1dd3f9e1cb65/scripts/prepare_gfp_inputs.py)
(blob `277db6f7077e7e77492f70af0bff7500e7e7b2b3`),
[feature/capture producer](https://github.com/Ashtabula/alphafold_p/blob/d72e522981de47c4ac392b57ec6a1dd3f9e1cb65/scripts/benchmark_real_gfp.py)
(blob `c003469017a4bd587a59e7faf84adea03de7c2d1`), and
[complete Pair probe](https://github.com/Ashtabula/alphafold_p/blob/d72e522981de47c4ac392b57ec6a1dd3f9e1cb65/scripts/probe_complete_pair.py).
Fresh hashes verified all35 published files and retained model_3_ptm parameters,
353-sequence/341-unique UniRef MSA and authentic post-MSA/OPM Pair-entry capture.
The capture exists and is a generated artifact, rather than a missing original
distribution input. Its retained chain verifies original MSA/OPM then Pair against
the full pipeline. Historical MSA byte identity remains unverified.

Official upstream reads completed for the
[AF2 v2.3.2 archive producer](https://raw.githubusercontent.com/google-deepmind/alphafold/v2.3.2/scripts/download_alphafold_params.sh)
and [ColabFold v1.5.5 producer](https://raw.githubusercontent.com/sokrypton/ColabFold/v1.5.5/colabfold/colabfold.py).
They confirm respectively
`https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar`
and `https://api.colabfold.com/ticket/msa`, `/ticket/{id}` and
`/result/download/{id}`. The archive browser check was inaccessible without HTTP
status; API root GET returned404. Neither disproves the availability of retained
authenticated inputs or tests the MSA ticket endpoints. No download/submission or
manufactured substitute was needed. Exact URLs/hashes/read results are retained
in `.loop/runtime/cycle5-admission-gate.json`.

Retained authentic stage diagnostics associate the largest excess constant-weight
fp16 error with incoming triangle multiplication: NE relative L2 grows from
0.000344 at outgoing to0.001202 at incoming, reaching0.001274 at the final output.
This localizes an observed stage, not the precise normalization/compiler cause.
An initial selective fp32 normalization/contraction/residual experiment failed
severely: final relative L2 about317 and max error over10million, despite zero
observed ANECCompile failure messages. Its builder, raw outputs, reports and
streams remain retained under `cycle5-pair-norm-contract-ne-stages`; its explicit
FAIL gate is `cycle5-selective-failure-gate.json`. The failed selective policy
was removed from current source.

The bounded correction uses two explicit contiguous partitions: outgoing and
incoming triangle multiplication in fp32, followed by both triangle attentions
and Pair transition in fp16. Every original weight, projection bias, mask,
normalization, residual and operation order is retained. The first partition's
complete activation is passed to the second. This is one Pair stack; it does
not skip the MSA/OPM operations between Evoformer layers or create Pair-only
resident groups. The builder accepts only nonempty contiguous stage sequences.

Initial separate-process measurements ran serially on identical authentic input,
with nominal thermal endpoints and no observed ANECCompile failure strings:

| Compute units | Cold ms | Warm median ms | Final relative L2 vs JAX | Final max abs vs JAX |
| --- | ---: | ---: | ---: | ---: |
| CPU_AND_NE |145.896|128.482|0.00033633|0.424805|
| CPU_AND_GPU | see raw report |62.371|0.00016262|0.126770|
| ALL | see raw report |80.599|0.00033638|0.424805|

These initial reports did not separately time initial NCHW packing. Per-repeat
totals start from packed inputs, include Python feed copies and both predictions,
and include native transfers inside predict. Preparation, conversion, compilation,
loading, partition timings, copy timings and peak RSS are retained separately.
The probe now also times initial layout packing; later runs use fresh directories
and never rewrite the initial reports.

The repeated source-bound measurements include initial packing separately:

| Compute units | Packing ms | Cold ms | Warm median ms | Final relative L2 vs JAX |
| --- | ---: | ---: | ---: | ---: |
| CPU_AND_NE |14.627|145.969|127.630|0.00033633|
| CPU_AND_GPU |15.604|122.781|61.701|0.00016262|
| ALL |14.459|119.969|80.644|0.00033638|

Final arrays reproduce the initial partition results. Peak RSS ranges from
1,875,918,848 to2,287,190,016 bytes. Nominal thermal endpoints were recorded
on all three repeats; no ANECCompile failure string was observed. The complete
source-bound reports retain partition assignment, compilation/loading paths,
storage and all timing samples. `cycle5-pair-measurement-v2-gate.json` verifies
measurement completeness, not numerical acceptance.

The NE plan assigns40 first-partition operations to CPU and121 second-partition
operations to ANE. ALL assigns the first partition to GPU and the second to ANE;
CPU_AND_GPU assigns both to GPU. Plans are assignment evidence only. Actual ANE
runtime utilization, native fallback counters and energy/power are unavailable,
optional telemetry; compiler-message absence does not establish zero fallback.
The earlier all-fp32 diagnostic remains a CPU-assigned diagnostic, not ANE proof.
Historical existing/runtime-weight NE/ALL native failures remain retained;
constant-weight sections recorded none.

The correction reduces the measured discrepancy but is slower than the preserved
historical fused GPU38.236ms subgraph. That timing is historical, not a fresh
contemporaneous speed trial. Speed is an observed tradeoff, not a new owner
acceptance threshold. Full-model hybrid r0/r3 validation remains NOT_RUN;
`cycle5-pair-adoption-gate.json` stays FAIL and no candidate is adopted. No
multilayer resident experiment follows this result. Full-model GPU validation,
source publication and remote-source tests have their own independent gates.

New explicit packages, compiled paths, scratch and outputs are checkout-local
under the supplied LOOP_BUILD_ROOT. Both volumes' free space is recorded before
and after compilation/loading. Apple-managed internal writes cannot be certified
absent from supplied environment variables. All prior storage deviations and
failed artifacts remain; no automatic cleanup occurred.

Targeted current native regression passed both complete/partitioned cases with
no skips, against actual Haiku stages for constant and runtime weights,
asymmetric/empty masks and nonzero projections/biases. Current full local
regression completed188 passed and1 inherited skip, including all28 notebook
utility cases. The skip remains the TensorFlow placeholder marked "Not a test".

The current preserved GPU CLI completed in74.536s, including63.345s
prediction/compilation,0.834s feature processing and5.925s CPU AMBER relaxation.
It produced the full238-residue owner-sequence relaxed PDB, mean pLDDT95.403898,
zero remaining relaxation violations,192 compact Main MSA blocks and no Python
fallback. Peak RSS was5,685,493,760 bytes. This is full CLI time, not warm
inference or new ANE-hybrid validation.

The CLI recorded the actual Apple-managed compiled path
`/var/folders/ln/wndplfxn3gj_0z468hd8vf6m0000gn/T/tmpvg83rign.mlmodelc`
despite supplied external scratch. That is an observed internal write, not a
manual fallback or proof of complete storage redirection. System/external free
space after CLI was18,172,985,344/831,325,908,992 bytes. No cleanup occurred.
Private source publication, exact remote readback and fresh remote-source
regression are recorded separately in runtime receipts; local regression and
CLI success alone do not establish remote-source or engineering acceptance.
