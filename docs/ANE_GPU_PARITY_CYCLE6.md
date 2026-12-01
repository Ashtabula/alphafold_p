# Cycle 6: one callback for the complete Main Evoformer stack

This checkpoint adds an experimental, explicitly selected SurgicalMainStack.
Overall engineering acceptance remains pending independent review. Production
GPU, guarded compact GPU, all Extra MSA rows, templates, full-shape fallback,
relaxation and the standard CLI remain available. The historical final report
is unchanged at SHA256
`74f7fb1a8b3d5d2f008a6aa70e7d83df43e5c15fbc341878c964719709abbbb9`.

The stack executes GPU row/column attention, ANE MSA transition, then fused
GPU OPM/Pair for every original Main layer. It compacts once and restores once,
with weights split by layer/stage before prediction. No intervening operation
is skipped. The exact GPU ablation uses the identical compiled models, loop,
weights and I/O contract, switching only the MSA transition compute unit.
All 5120 Extra rows execute on the original GPU path.

Dispatch requires explicit runtime selection, inference rather than training or
Haiku initialization, OPM-last ordering, invariant masks, supported full shapes,
all 48 parameter slices, and a valid compaction plan. Unsupported entry inputs
use GPU fallback. A mid-stack error disables the candidate and replays every
layer from untouched full-precision entry activations on full-shape GPU;
partially updated native state is discarded. The half-output contract is
restored at the callback exit. Errors in fallback itself propagate.

The stock-compatible route uses fp32 I/O and runtime weights. Native fp16 uses
the retained hash-verified task-local bridge, binary SHA256
`0aed351d2d8a519d36789a157477c16caea3bd39e65fa8a06a2f4f12ef46b7ac`.
It is a patched experimental Core ML binding, not stock coremltools 9.0.
Both fp16 and fp32 runtime weights were measured in the two-layer diagnostic.
When the bridge is unavailable, the benchmark can select its supplied fp32
report automatically; a hash mismatch never loads the bridge.

Authentic input contracts remain GFP238/model_3_ptm/seed42/template-free,
UniRef SHA256 `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94`,
353 raw/341 unique rows, guarded Main 512 to342, original weights and settings.
No historical MSA byte-identity or larger-target generalization claim is added.

Every full-model process runs serially with one cold and five warm predictions,
separate JAX compilation, and a separate untimed post-Evoformer capture. Order
is production, fp32 NE, fp32 GPU, fp16 GPU, fp16 NE, closing production.
This reverses the device-pair order and brackets system drift. Every sample is
retained, including slow first warm samples. Cold is not a cleared Apple cache.
The genuine r3 order is ANE stack, GPU stack, production GPU, then one closing
ANE replicate to resolve the first ANE series' high variability. Both ANE
series remain separate, and the pooled summary retains all ten warm samples.
Microbenchmarks separately record conversion, compilation, loading and casts;
production model preparation combines conversion/compilation/loading.

Before inspecting candidate predictions, retained crystal bytes were verified
against their original input receipt. Pairwise 1EMA/1GFL/1W7S aligned CA RMSDs
were0.364539/0.361380/0.351181 Angstrom. The fixed comparison contract requires
full238-residue CA coverage, drift at most0.0351181 Angstrom (one tenth the
smallest inter-crystal RMSD and below0.1 Angstrom), mean pLDDT change at most0.1,
and pTM change at most0.001. These confidence bounds are conservative reporting
scales, not proof of biological generalization. Intermediate arrays and TM-score
are reported separately. The contract is retained as
`.loop/runtime/parity-c6-accuracy-contract.json`; no candidate-fitted tolerance
is used.

Promotion requires compiler-clean/rank-3/fully statically NE-preferred MSA,
zero observed Python fallbacks, RSS below16GiB and clean r0 quality. Warm median
gain must beat production controls and the exact GPU stack ablation by more
than their combined sample standard deviation, and beat Cycle5's12.920311s GPU
median. Failure to satisfy this gate prevents a losing r3 campaign.

Static preferred compute assignment is not utilization. Runtime utilization,
native fallback counts and energy remain UNMEASURED. Compiler-failure strings,
Python fallback counters, actual output dtypes and layer coverage are measured.
The initial micro gate incorrectly counted untyped constants as compute ops;
its FAIL is preserved. Revised gates exclude only constants and output identity
aliases, matching the typed-operation contract. No assigned compute operation
is dropped.

All explicit packages, model products, caches and scratch are task-local on the
external volume. Both volume capacities and actual compiler paths are recorded.
Apple-managed internal caches/writes remain possible despite TMPDIR; absence
of internal writes is not claimed. No retained or failed artifact is cleaned.
The r3 ANE process actually reported the Apple-managed compiled path
`/var/folders/ln/wndplfxn3gj_0z468hd8vf6m0000gn/T/tmpcu4c1a8g.mlmodelc`
and four other internal model paths despite external scratch settings. These
are observed library-managed writes, not an explicitly chosen internal fallback.

Current worker invocation is GPT/Codex `gpt-6.1-sol`. Historical Cycle5 receipts
verify independent AGY Technical/Strategic reviewers with credits enabled;
current Cycle6 reviews are Controller-owned and pending. Actual credit spend
is UNMEASURED. No paid OpenAI API, backend switch, new Goal or budget extension
is used. Source-only private publication, exact remote readback and actual
fresh remote-source regression have separate receipts and do not establish
overall engineering acceptance.

Final measurement tables and validation outcomes are recorded in the runtime
Cycle6 engineering report after completion, independently of publication time.

The first r3 ANE/GPU-stack medians were47.149/47.587s; the closing ANE median
was45.463s. Across all ten ANE samples, median45.613507s beats both the
historical48.910722s and fresh production53.503672s GPU observations. However,
its1.973828s median advantage over the exact GPU stack ablation is just below
the combined sample standard deviation (about2.042s). This pooled variability
criterion remains unmet; no threshold is lowered and no GPU-only gain is
represented as established ANE acceleration. The closing series is positive
evidence, while repeatable full-r3 causal attribution remains for independent
review. No further r3 campaign runs in this cycle.

The pooled r3 standard-deviation comparison is a descriptive uncertainty
statistic for independent review, not an additional owner-imposed acceptance
threshold. It does not replace the owner's effective Goal or the independent
review requirement. Overall engineering acceptance and accepted-path CLI/AMBER
remain pending; the default route is not changed.

Local regression retained BNNS repeated-output/IO-declaration diagnostics in
intermediate-export tests, also observed historically. A pytest PASS means its
assertions passed; it does not claim that every native library diagnostic was
absent. Candidate benchmark compiler-message counts are recorded separately.

The exact pre-mixed-I/O graph generator used by the measured full-stack model
artifacts is retained at `.loop/runtime/parity-c6-h-before-mixed.py`, verified
against the original report SHA256
`6fd611553c35bc04e7e3c0a67fd79d481bda6315ae9363303aa7b141972ed8aa`.
The later optional Pair-I/O extension preserves default graph contracts and is
covered by the current full-source regression; no full-model mixed-I/O result
is claimed. The byte-recovery method and current-source hash are explicit in
`parity-c6-generator-provenance.json`.

### Fresh two-layer microbenchmarks

All times below start at float32 host entry and finish at float32 host output;
native-only timing is a separate column. One cold plus five warm samples and
individual preparation/compile/load statistics remain in the raw reports and
`.loop/runtime/parity-c6-micro-observations.json`.

| Contract | Cold ms | Total warm median ms | Native warm median ms | Haiku MSA / Pair relative L2 |
|---|---:|---:|---:|---|
| Fresh fused GPU |565.979|332.295|included|0.000277 /0.000396|
| Dynamic NE, fp32 I/O and weights |1150.624|318.507|318.502|0.000453 /0.000460|
| Dynamic NE, fp16 I/O, fp32 weights |1212.047|373.956|295.401|0.000411 /0.000537|
| Dynamic NE, fp16 I/O and weights |2046.120|377.477|294.203|0.000416 /0.000537|
| Exact GPU split, fp16 I/O and weights |1228.928|394.632|313.140|0.000317 /0.000531|

The fp16 micro total loses to fused GPU because NumPy boundary conversions
cost about80ms. Native-only timing is not promoted as a complete-contract win.
The stack instead uses measured fast JAX casts once at each stack boundary.

## Recorded measurements

### r0: cold and five warm samples

| Route | Cold s | Warm median / min / max / stdev s | pLDDT | pTM | Peak RSS GB |
|---|---:|---|---:|---:|---:|
| f32-ne | 13.385 | 12.159088 / 11.978443 / 13.926944 / 0.807243 | 92.227134 | 0.877031413 | 6.115 |
| f16-ne | 12.584 | 11.112172 / 10.956247 / 11.764757 / 0.314585 | 92.228576 | 0.877032709 | 6.243 |
| production-a | 15.416 | 13.180042 / 12.998048 / 13.938266 / 0.375672 | 92.225441 | 0.877041298 | 5.976 |
| f32-gpu | 13.669 | 12.713143 / 12.516280 / 13.813199 / 0.520131 | 92.232381 | 0.877093290 | 6.504 |
| f16-gpu | 13.142 | 11.968308 / 11.823328 / 12.601842 / 0.305120 | 92.224192 | 0.877001601 | 6.346 |
| production-b | 14.643 | 13.270081 / 13.208295 / 13.543930 / 0.135190 | 92.225441 | 0.877041298 | 6.198 |

f32-ne: aligned CA RMSD 0.004710 Angstrom over 238/238 residues; TM-score 0.999999322. Post-stack relative L2 MSA/Pair: 0.004844/0.001518.

f16-ne: aligned CA RMSD 0.015518 Angstrom over 238/238 residues; TM-score 0.999992641. Post-stack relative L2 MSA/Pair: 0.004820/0.001835.

### r3: cold and five warm samples

| Route | Cold s | Warm median / min / max / stdev s | pLDDT | pTM | Peak RSS GB |
|---|---:|---|---:|---:|---:|
| repeat-f16-ne | 46.535 | 45.463174 / 44.473924 / 45.878027 / 0.556591 | 95.406078 | 0.895355144 | 6.384 |
| production-a | 54.810 | 53.503672 / 52.954817 / 54.663741 / 0.637842 | 95.403898 | 0.895366790 | 6.309 |
| f16-ne | 47.905 | 47.149242 / 44.701514 / 51.161617 / 2.564339 | 95.406078 | 0.895355144 | 6.056 |
| f16-gpu | 48.636 | 47.587335 / 47.312065 / 48.473584 / 0.470605 | 95.404395 | 0.895342606 | 6.875 |

repeat-f16-ne: aligned CA RMSD 0.003757 Angstrom over 238/238 residues; TM-score 0.999999569. Post-stack relative L2 MSA/Pair: 0.006671/0.002354.

f16-ne: aligned CA RMSD 0.003757 Angstrom over 238/238 residues; TM-score 0.999999569. Post-stack relative L2 MSA/Pair: 0.006671/0.002354.

r0 selected promotion: {"f32-ne": {"speed_beats_both_beyond_variability": false, "beats_cycle5_fastest": true, "clean_accuracy": true}, "f16-ne": {"speed_beats_both_beyond_variability": true, "beats_cycle5_fastest": true, "clean_accuracy": true}}.

r3 speed observations: {"repeat-f16-ne": {"beats_historical_gpu": true, "beats_fresh_production_and_gpu_ablation_beyond_variability": true}, "f16-ne": {"beats_historical_gpu": true, "beats_fresh_production_and_gpu_ablation_beyond_variability": false}}. Independent acceptance remains pending.

All-sample r3 repeat analysis: {"candidate": {"samples": [45.14881120802602, 47.60881100001279, 51.161616750003304, 47.14924175001215, 44.70151412504492, 44.473924458026886, 45.24987633305136, 45.87802662496688, 45.46317445801105, 45.76384033297654], "median": 45.6135073954938, "min": 44.473924458026886, "max": 51.161616750003304, "stdev": 1.987095369549735}, "controls": {"production-a": {"samples": [52.9548169169575, 54.66374108300079, 53.424028083041776, 53.87284920801176, 53.50367175001884], "median": 53.50367175001884, "min": 52.9548169169575, "max": 54.66374108300079, "stdev": 0.637841692262792}, "f16-gpu": {"samples": [47.31206458300585, 48.473584291990846, 47.840552792011295, 47.37435258401092, 47.58733529201709], "median": 47.58733529201709, "min": 47.31206458300585, "max": 48.473584291990846, "stdev": 0.4706050078159492}}, "protocol": "All five original and all five closing warm samples, untrimmed; original series and controls retained separately", "beats_historical_gpu": true, "beyond_combined_sample_variability": {"production-a": true, "f16-gpu": false}}. Original and repeat series remain separately visible above.

### Crystal comparisons

| Route | Reference | CA RMSD Angstrom | TM-score (prediction norm) | Aligned residues /238 | Reference coverage |
|---|---|---:|---:|---:|---:|
| parity-c6-r3-f16-ne | 1GFL | 0.459581 | 0.960607 | 230/238 | 1.000000 |
| parity-c6-r3-f16-ne | 1W7S | 0.434369 | 0.948972 | 227/238 | 1.000000 |
| parity-c6-r3-f16-ne | 1EMA | 0.341797 | 0.942084 | 225/238 | 1.000000 |
| parity-c6-r3-f16-gpu | 1GFL | 0.459419 | 0.960611 | 230/238 | 1.000000 |
| parity-c6-r3-f16-gpu | 1W7S | 0.434360 | 0.948975 | 227/238 | 1.000000 |
| parity-c6-r3-f16-gpu | 1EMA | 0.341411 | 0.942092 | 225/238 | 1.000000 |
| parity-c6-r3-production-a | 1GFL | 0.460037 | 0.960596 | 230/238 | 1.000000 |
| parity-c6-r3-production-a | 1W7S | 0.434532 | 0.948972 | 227/238 | 1.000000 |
| parity-c6-r3-production-a | 1EMA | 0.341761 | 0.942085 | 225/238 | 1.000000 |

Chain A standard amino acids and MSE with CA are included; CRO and missing residues are excluded. Crystal alignment coverage is distinct from full238/238 matched-prediction coverage. The analyzer also retains its explicitly limited DSSP-like bridge analysis; it is not full DSSP assignment.

### Bounded mixed-I/O diagnostic

ne: two-layer total/native warm medians 358.962/299.457ms, Haiku MSA/Pair relative L2 0.000415/0.000462.

gpu: two-layer total/native warm medians 376.274/317.227ms, Haiku MSA/Pair relative L2 0.000316/0.000456.

This diagnostic keeps MSA I/O fp16 and Pair I/O fp32 while retaining the original GPU internal precision policy. It is not integrated as a full-stack contract; full-fp16 r3 quality already passes. Compiler messages, host dtypes, static typed assignments, raw casts, native timing and full host timing remain separate in its reports.

Joint synchronized JAX entry/exit cast medians are 2.568/2.364 ms; all five samples in each direction are below5ms. These are shape-matched cast diagnostics using uniform arrays; authentic full-model timings include the actual casts. Core ML cast medians6.176/8.318ms are slower and are not integrated.

Full local regression: 270 passed, 1 inherited skip; machine status PASS. Absolute project test paths cover notebook_utils, masks, fallback, templates, CLI and the new native stack tests. Remote source regression is recorded separately after publication.
