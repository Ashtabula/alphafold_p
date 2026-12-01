# Cycle 3: authentic stage decomposition and concurrent execution

This cycle does not establish ANE performance or prediction-quality acceptance.
All new lowerings and orchestration remain opt-in experiments in
`macos_coreml_resident.py`; production GPU, guarded Main MSA compaction,
full-shape fallback, templates, relaxation and CLI dispatch are unchanged.
The retained `ALPHAFOLD2_MACOS_FINAL_REPORT.md` is unchanged.

## Inputs and measurement contract

The checkout admission is private Ashtabula/alphafold_p main at
`6b37c3f5f5d293e37548d114e62a53b0356376c8`. The original Goal/Run and budget
remain unchanged. Current worker and historical independent AGY invocation
evidence are in `.loop/runtime/parity-c3-observations.json`; current-cycle
independent acceptance is pending. AGY credit authorization applies to AGY
roles, not a paid API fallback; actual credit spend is unmeasured.

Authentic model_3_ptm, seed42, template-free r0 first-pass capture from Cycle 2
provides compact 342x238x256 MSA and 238x238x128 Pair. Every authentic retained
MSA row is preserved: UniRef SHA256
`880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94`,
353 raw / 341 unique sequences. Capture layer-0/1 hashes and exact chaining are
checked. Stage inputs for layers 0–3 are independently generated with actual
Haiku modules and official weights, hash-bound by `parity-c3-oracle/manifest.json`.
These are derived authentic-input oracles, not synthetic primary evidence.

Each benchmark runs serially in its own process, with one cold prediction and
five completed warm predictions. Cold means first prediction after preparation,
compilation, loading and static-plan inspection, not a system cold boot. Stage
timings return only the selected final residual output. Complete groups return
only final MSA and Pair. Native prediction, Python pack/unpack, conversion,
compile/load and static-plan load are separately recorded. A resident-layout
measurement avoids the caller's HWC/NCHW transformation; it does not establish
zero-copy device residency or count as complete host-contract speedup.
Earlier raw reports name the extra prepacked series' first sample
`resident_layout_cold_s`; that sample follows six completed predictions and is
already warm. The producer now names it `resident_layout_first_sample_s`.
Primary `cold_s` / `native_cold_s` fields retain the actual first prediction.

Raw reports, full native stdout/stderr, compiled models, candidate arrays and
five-sample statistics are retained under task-local
`.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build/parity-c3-*`.
The indexed paths and SHA256s are in `.loop/runtime/parity-c3-observations.json`.
Existing standalone row/transition GPU builders are also measured with native
residuals added to match the stage output contract. Other existing fused
MSA/OPM and Pair models lack those isolated stage entry/output APIs; complete
reference-1/reference-2 measurements cover their production execution.
The standalone legacy row residual variant itself has max error 0.566686
(relative L2 0.001887); it is not the validated fused reference or a new
accepted baseline. Its result and different lowering are retained separately.

## What the measurements establish

Fresh fused GPU reference-1/reference-2 warm medians are 0.161239/0.318599 s.
The initial improved two-layer resident NE graph is 0.576569 s host / 0.501134 s
native; the same lowered graph on GPU is 0.576593 / 0.497859 s. Cycle 2's
0.6341 / 0.5581 s NE and 0.5801 / 0.5011 s GPU observations are historical
comparisons from the same Run. The approximately 1.81x host-contract gap remains.
The GPU-versus-GPU lowering penalty remains material; reduced source operation
counts alone did not remove it. Isolated stage predictions materialize extra
intermediate arrays, so summing their medians is not an exact attribution of
the complete graph's latency. Per-kernel runtime profiling remains unavailable.

On exact Layer 0 inputs, baseline native NE/GPU milliseconds are: row attention
82.467/54.747, column attention 95.200/80.926, MSA transition 19.296/39.180,
OPM 38.914/58.828, triangle multiplication 20.068/23.659, triangle attention
55.794/33.285, Pair transition 8.742/14.698. Batched explicit attention reduces
NE row/column/triangle attention to approximately 73/83/48 ms. Pre-scaling Q
does not repair column error: local relative L2 remains about 0.00326, versus
GPU 0.000367. This local column error accounts for substantial drift without
requiring preceding stages' inaccurate activations. Its exact native arithmetic
source remains unresolved; neither operation placement nor pre-scaling proves it.

Residue-blocked OPM uses Q=16 or Q=32 tiles, rank at most four, with one
1024-to-128 projection per tile. It eliminates the 32 full-residue residual
writes and preserves the full masked sequence contraction. The original output
bias and `mask.T @ mask + 1e-3` denominator are retained algebraically. Q32
improves isolated GPU native OPM from 58.828 to 39.916 ms, while NE remains
about 38.4 ms. Q16 provides no material NE advantage.

The unscaled tiled lowering fails on Layer 1: isolated max error 91.4816 versus
0.244789 for the channel loop. The resulting complete two-layer NE Pair max
error is 80.00285. This failure is retained, not reclassified as acceptance.
The exact final pre-denominator reference projection has maximum magnitude
42306 (below fp16's 65504), while the failing native update exhibits a value
near 65504/341. The evidence supports an internal accumulation/range problem,
not a proven final-output overflow or a rank/axis equivalence failure.

Opt-in power-of-two preconditioning computes
`((P/16 + bias/16) / (mask.T@mask + 1e-3)) * 16`.
It leaves epsilon, masks, residual order and real-arithmetic model unchanged;
bias remains before division, including the all-masked case. Actual Layer 1
NE max error falls to 0.242035, relative L2 0.000259745. This repairs the newly
introduced large local failure; it does not certify accumulated fp16 or final
biological prediction accuracy. Unscaled artifacts and executable source
snapshots remain under `.loop/runtime/`.
The repaired complete two-layer NE graph is 0.583543 s host / 0.501141 s native,
with Pair max error restored to 1.875397. Its host latency is still about 1.83x
the matched fused GPU reference. This is the repaired experimental observation,
not an accepted full-model ANE result. Model loading took 76.67 seconds.
One four-layer group measured 1.063266 s host / 0.984066 s native, versus
1.081387 / 1.004518 s for two sequential two-layer groups retaining NCHW
between groups on the same four layers. Final errors are identical:
MSA max 17.425705 / relative L2 0.00304458 and Pair max 5.528957 /
relative L2 0.00435825. Keeping layout across the boundary avoids repeated
HWC packing but does not remove native API materialization or accumulated drift.
The four-layer model loaded in 177.31 seconds and process peak RSS was
2,960,539,648 bytes; aggregate service memory remains unmeasured.

The concurrent prototype splits independent row-attention/transition rows and
column-attention residue columns. All keys remain intact. OPM and Pair groups
remain sequential and run on GPU in this prototype. A two-thread executor calls
separate CPU_AND_NE and CPU_AND_GPU models, then concatenates the exact batch
axis. GPU-only ablations run both identical shards on GPU. Both variants keep
the same final host output contract. This prototype is slower than the fused
GPU reference: mixed two-layer warm median is 3.757785 s. Isolated transition
mixed/GPU-only shard medians are 0.109176/0.119591 s host, or
0.036298/0.044387 s within the orchestrated prediction. That bounded differential
does not make the complete path competitive, establish utilization, or certify
an accepted ANE contribution. No wider concurrent inference claim follows.
Additional API-traced, range-preconditioned one-layer conditions measured
0.431575 s mixed median (0.401343–1.532204, stdev 0.482907), and 0.893257 s
GPU-only shard median (0.433474–1.694554, stdev 0.583378). Their five-sample
series show strong initialization transients, so these medians do not establish
a stable relative speedup. Mixed median API-call overlaps are 41.4 ms row,
42.2 ms column and 23.9 ms transition. Prediction calls overlap in wall time;
simultaneous hardware kernels and ANE utilization remain unmeasured. The traced
and initial prototypes differ in OPM preconditioning/instrumentation and remain
separate conditions. Even the minimum mixed observation exceeds reference-1.

## Evidence limits and acceptance

FP32 Haiku tests cover asymmetric and empty masks, nonzero biases, partial tiles,
batched/pre-scaled attention, two consecutive layers, exact compact restoration,
concurrent shard equivalence and native-error fallback with worker reaping.
The range-preconditioned targeted suite collected and passed 23 cases.
The existing 1e-3 FP32 unit tolerance is not an fp16 adoption threshold or a
biologically justified full-model tolerance. No threshold was relaxed to pass.

MLComputePlan counts are static preferred-device assignments, never measured
utilization. Runtime ANE counters, native fallback counts, energy and power are
UNMEASURED. `ANECCompile() FAILED` counts are literal log occurrences, not fallback
counters. Native CPU unit-test streams also retain BNNS compiler diagnostics
despite numerically passing predictions. These are distinct observations.

Every benchmark records process peak RSS and thermal endpoints, system/external
free space before and after, explicit compiled paths, and task-local temporary
environment. Peak RSS excludes aggregate Apple service/compiler memory.
Task-local TMP/cache routing does not prove that every Apple internal write
stays external; Apple-managed internal cache paths/writes remain unmeasured.
There is no broad cleanup or deletion of earlier artifacts. Native Python
process completion and closed log streams are observed separately from the
unmeasured lifetime of system-managed Apple services.
Across 49 benchmark conditions, maximum process peak RSS was 4,054,564,864 bytes,
minimum recorded system/external free space was 16,638,107,648 /
799,287,685,120 bytes, and observed `ANECCompile() FAILED` occurrences totaled
zero. System free-space changes do not identify individual Apple internal
writes. Zero compiler strings do not establish zero native fallback.

Historical fastest full r3 GPU is 48.910722 s. Fresh Cycle 1 full r3 GPU median
was 51.202227 s and reproduced retained final arrays exactly. Current stage/group
experiments are not full r3 results. Full candidate r3 structure/pLDDT/pTM,
crystal-reference coverage and relaxation acceptance remain NOT_RUN; the
performance/precision gate blocks adoption. No general ANE infeasibility claim,
default adoption, main merge, public push, new Goal or budget renewal is made.

Full local and fresh remote-source regression and private checkpoint receipts
are indexed in `.loop/runtime/cycle-3-engineering-report.json`. Fresh source
regression reuses retained scientific dependencies and a verified chemical table;
it is not a fresh dependency installation. Current-cycle independent Technical
and Strategic review remains necessary for any overall engineering acceptance.

## Measured table

The table below is generated from the retained reports; all errors are against
the matched Haiku oracle. Detailed pack/unpack, cold/load, assignment, storage
and native logs remain in each indexed JSON report.

| Experiment | Native median s | Host median s | Host min–max s | Host stdev s | Relative L2 error(s) |
|---|---:|---:|---|---:|---|
| co-gpu-ablation-1 | 1.672624 | 1.773430 | 1.572741–1.846778 | 0.102527 | msa_out: 0.000232735, pair_out: 0.000239165 |
| co-gpu-ablation-2 | 6.931726 | 7.142462 | 7.030157–7.485895 | 0.182582 | msa_out: 0.000243259, pair_out: 0.000347253 |
| co-msa-gpu-ablation | 0.044387 | 0.119591 | 0.118600–0.133696 | 0.006365 | out: 8.49961e-05 |
| co-msa-ne-gpu | 0.036298 | 0.109176 | 0.105473–0.117802 | 0.004745 | out: 0.000315165 |
| co-ne-gpu-1 | 0.417184 | 0.496181 | 0.399786–1.382429 | 0.414123 | msa_out: 0.00168804, pair_out: 0.00119947 |
| co-ne-gpu-2 | 3.670028 | 3.757785 | 3.688067–4.097627 | 0.184520 | msa_out: 0.0020092, pair_out: 0.00181467 |
| co-traced-gpu-ablation-1 | 0.807710 | 0.893257 | 0.433474–1.694554 | 0.583378 | msa_out: 0.000232735, pair_out: 0.000239163 |
| co-traced-ne-gpu-1 | 0.352129 | 0.431575 | 0.401343–1.532204 | 0.482907 | msa_out: 0.00168804, pair_out: 0.00119949 |
| existing-gpu-msa | 0.037857 | 0.112620 | 0.111572–0.125048 | 0.005661 | out: 8.49961e-05 |
| existing-gpu-pt | 0.012252 | 0.082963 | 0.080441–0.086424 | 0.002242 | out: 4.78078e-05 |
| existing-gpu-row | 0.057296 | 0.132361 | 0.131081–0.139776 | 0.003490 | out: 0.00188686 |
| improved-gpu-col-explicit_prescale | 0.078565 | 0.156262 | 0.153307–0.184533 | 0.013193 | out: 0.000367215 |
| improved-gpu-opm-32 | 0.039916 | 0.109158 | 0.108671–0.122306 | 0.005841 | out: 6.08304e-05 |
| improved-gpu-row-explicit_prescale | 0.060893 | 0.139196 | 0.135061–0.204583 | 0.029239 | out: 0.000171909 |
| improved-gpu-tri_attn-explicit_prescale | 0.038878 | 0.108162 | 0.107951–0.117581 | 0.004231 | out: 0.000167691 |
| improved-ne-col-explicit_batched | 0.083110 | 0.156250 | 0.155320–0.173781 | 0.007741 | out: 0.00326488 |
| improved-ne-col-explicit_prescale | 0.083075 | 0.156641 | 0.155828–0.172992 | 0.007301 | out: 0.00326341 |
| improved-ne-opm-16 | 0.038548 | 0.106067 | 0.104786–0.114361 | 0.003896 | out: 0.000266132 |
| improved-ne-opm-32 | 0.038406 | 0.106258 | 0.104834–0.118065 | 0.005546 | out: 0.000266132 |
| improved-ne-row-explicit_batched | 0.072311 | 0.148688 | 0.144732–0.185055 | 0.016996 | out: 0.00150832 |
| improved-ne-row-explicit_prescale | 0.072986 | 0.154326 | 0.151948–0.174305 | 0.009139 | out: 0.00150894 |
| improved-ne-tri_attn-explicit_prescale | 0.048450 | 0.116264 | 0.115011–0.125384 | 0.004366 | out: 0.00030795 |
| opm-layer1-ne-loop | 0.038977 | 0.105397 | 0.105250–0.113157 | 0.003402 | out: 0.000299454 |
| opm-layer1-ne-scaled | 0.038396 | 0.105541 | 0.104870–0.112544 | 0.003222 | out: 0.000259745 |
| opm-layer1-ne-tile | 0.038486 | 0.105139 | 0.103988–0.112042 | 0.003253 | out: 0.00273666 |
| reference-1 | included | 0.161239 | 0.157171–0.174741 | 0.007110 | msa: 0.000309498, pair: 0.000274221 |
| reference-2 | included | 0.318599 | 0.316323–0.325040 | 0.003347 | msa: 0.000277118, pair: 0.000396053 |
| resident-gpu-1 | 0.259634 | 0.341150 | 0.336245–0.393212 | 0.024273 | msa_out: 0.000341349, pair_out: 0.000284528 |
| resident-gpu-2 | 0.497859 | 0.576593 | 0.572434–0.641501 | 0.029364 | msa_out: 0.000318918, pair_out: 0.000440912 |
| resident-gpu-2-scaled | 0.530566 | 0.617281 | 0.605313–0.673403 | 0.029681 | msa_out: 0.000318843, pair_out: 0.000441184 |
| resident-ne-1 | 0.258495 | 0.334035 | 0.332298–0.355866 | 0.009941 | msa_out: 0.00241322, pair_out: 0.00195914 |
| resident-ne-2 | 0.501134 | 0.576569 | 0.573679–0.602783 | 0.012055 | msa_out: 0.00256091, pair_out: 0.00370242 |
| resident-ne-2-scaled | 0.501141 | 0.583543 | 0.572667–0.614632 | 0.018781 | msa_out: 0.0025615, pair_out: 0.00269977 |
| resident-ne-4-chain2-scaled | 1.004518 | 1.081387 | 1.073202–1.152160 | 0.033112 | msa_out: 0.00304458, pair_out: 0.00435825 |
| resident-ne-4-scaled | 0.984066 | 1.063266 | 1.058643–1.089163 | 0.012573 | msa_out: 0.00304458, pair_out: 0.00435825 |
| stage-gpu-col | 0.080926 | 0.158880 | 0.149896–0.168416 | 0.008508 | out: 0.000366552 |
| stage-gpu-msa | 0.039180 | 0.114339 | 0.113758–0.139973 | 0.011285 | out: 8.49961e-05 |
| stage-gpu-opm | 0.058828 | 0.129652 | 0.128402–0.149231 | 0.008776 | out: 5.77912e-05 |
| stage-gpu-pt | 0.014698 | 0.089174 | 0.087047–0.093656 | 0.002662 | out: 4.78078e-05 |
| stage-gpu-row | 0.054747 | 0.130499 | 0.128845–0.162986 | 0.014582 | out: 0.000172049 |
| stage-gpu-tri_attn | 0.033285 | 0.105967 | 0.104195–0.120741 | 0.006938 | out: 0.000167688 |
| stage-gpu-tri_mul | 0.023659 | 0.092874 | 0.090341–0.106871 | 0.006574 | out: 0.000176141 |
| stage-ne-col | 0.095200 | 0.168707 | 0.167570–0.190936 | 0.009945 | out: 0.00326488 |
| stage-ne-msa | 0.019296 | 0.093926 | 0.091467–0.105381 | 0.005576 | out: 0.000379903 |
| stage-ne-opm | 0.038914 | 0.105557 | 0.103000–0.119429 | 0.006466 | out: 0.000317735 |
| stage-ne-pt | 0.008742 | 0.076658 | 0.075460–0.089454 | 0.005922 | out: 0.000236027 |
| stage-ne-row | 0.082467 | 0.156283 | 0.155501–0.181194 | 0.011046 | out: 0.00150832 |
| stage-ne-tri_attn | 0.055794 | 0.124572 | 0.123188–0.157853 | 0.014776 | out: 0.000308005 |
| stage-ne-tri_mul | 0.020068 | 0.087466 | 0.086491–0.097753 | 0.004743 | out: 0.00121443 |

