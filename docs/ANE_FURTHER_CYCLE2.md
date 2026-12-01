# Further ANE optimization — Cycle 2

Stage 1 machine gates PASS. Overall engineering acceptance remains pending independent review and CLI/CPU AMBER/full regression. Stage 2 recommendation: close Extra ANE offload; do not integrate it.

Rank 1 source is private commit a3c15c457865518c1d9f25f64ea995a045b9192d; verified bridge e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b was not rebuilt or modified. Accepted Cycle 7 commit f0a6be9a9362662746baf87bbe614241fb17f90c and main are preserved.

GFP 238 aa, model_3_ptm, seed42, official weights, retained UniRef MSA 353 raw/341 unique, template-free, guarded Main 512→342, full 5120 Extra rows, subbatch16, three recycles/four passes. Four isolated serial processes in ABBA order, each one cold + five untrimmed warm samples. No archived performance baseline or larger target was run.

| Block | Cold s | Warm median s | IQR s | Sample SD s | Peak GiB |
|---|---:|---:|---:|---:|---:|
| native-main-ring-r3-ne-a | 47.293245 | 43.718872 | 0.520766 | 0.895980 | 4.534 |
| native-main-ring-r3-gpu-a | 49.976020 | 47.765040 | 2.227348 | 1.230692 | 4.762 |
| native-main-ring-r3-gpu-b | 49.224446 | 46.333720 | 0.843885 | 3.538248 | 6.324 |
| native-main-ring-r3-ne-b | 43.895324 | 42.658915 | 0.291750 | 0.678255 | 5.933 |

Pooled NE median 43.050965 s versus matched GPU 46.759577 s: 3.708612 s advantage. Versus archived accepted ANE 46.467757 s: 3.416792 s (7.353%) faster, explicitly NONCONTEMPORANEOUS.

All 24 predictions pass the fixed Cycle 6 CA RMSD / pLDDT / pTM contract at 238/238 CA coverage. Cold/warm arrays are identical within each block. Every sample has four passes with 144/144 backing matches per pass; 576/sample. Zero compiler failures and Python fallbacks; all recorded thermals nominal. A 54.075155 s GPU sample is retained untrimmed.

The matched GPU comparison supports an ANE integration contribution under these ABBA conditions; historical improvement cannot all be attributed causally to ANE. Individual pass/stage timing, residual non-Main time, raw samples, min/max/mean/SD, preparation/JAX/load timing and descriptive two-sided Mann–Whitney U are in `.loop/runtime/further-c2-r3-observations.json`. Samples are clustered within two blocks per route; the U test is descriptive.

Stage 2 uses an isolated bridge and three new models. The actual GFP all-masked case reuses the archived Haiku oracle. The active component case derives 341 rows from real retained UniRef homologs and official Extra embedding weights, including gaps; all 5120 rows and masks are evaluated without compaction. Its Haiku oracle is newly generated for this new representative input, not a rerun of an old baseline.

| Input | Route | Warm median s | MSA rel L2 | Pair rel L2 |
|---|---|---:|---:|---:|
| active | ne-serial | 0.340893 | 0.00044553 | 0.00013827 |
| active | ne-overlap | 0.288885 | 0.00044553 | 0.00013827 |
| active | gpu-serial | 0.321941 | 0.00032577 | 0.00011780 |
| active | gpu-overlap | 0.313608 | 0.00032577 | 0.00011780 |
| active | gpu-fused | 0.320168 | 0.00027518 | 0.00011989 |
| gfp | ne-serial | 0.342245 | 0.00051595 | 0.00000000 |
| gfp | ne-overlap | 0.288128 | 0.00051595 | 0.00000000 |
| gfp | gpu-serial | 0.322694 | 0.00016270 | 0.00000000 |
| gfp | gpu-overlap | 0.304838 | 0.00016270 | 0.00000000 |
| gfp | gpu-fused | 0.319223 | 0.00015283 | 0.00000000 |

For actual GFP, overlap projects 0.267 s versus matched split GPU and 0.498 s versus fused GPU over 16 blocks. These are descriptive projections, not full-model gains. Compare with NE/GPU r3 block drifts of 1.060/1.431 s and pooled NE SD 0.922 s. Active-row NE MSA relative L2 error is 1.619× the fused GPU control. No new accuracy threshold is imposed; the small projected benefit and numerical risk do not justify integration.

Native overlap has a small causal ANE advantage, while serial NE loses to serial GPU. Projected 16-block gain is not persuasive relative to r3 variability, with higher active-row numerical error and another native model boundary. Do not integrate Extra or pursue a GPU/host-only rewrite.

Original Extra failure is retained: direct IOSurface dataPointer access caused a locked-output-backing Core ML error before any sample. Repair uses public getBytesWithHandler/getMutableBytesWithHandler; original binary/source/logs are preserved in native-extra/locked-buffer-history and active-ne-serial. Ten revised route processes complete six predictions plus bounded error/recovery checks, with all integrity gates true. Transition static placement is 7/7 NE-preferred typed ops; runtime ANE utilization, native fallback counts and energy remain UNMEASURED. API interval overlap is not hardware telemetry.

All explicit outputs/caches/builds are task-local under LOOP_BUILD_ROOT. Apple-managed paths and system/external free space are retained in reports and further-c2-summary.json. Internal Apple writes/service-cache release remain unmeasured. No existing data or failures were deleted.

Recommended Cycle 3, subject to independent review: Rank 1 on-demand CLI integration, actual CLI + CPU AMBER, 1EMA/1GFL/1W7S controls and full local/fresh remote-source regression. Those are NOT_RUN in Cycle 2. No Extra full-model integration or GPU/host-only rewrite. Default-OFF and stock FP32 fallback remain unchanged.

Targeted local source regression: 59 tests, 0 skipped, all gates PASS. This is not final full local/remote regression. New Python harness source parsed successfully; isolated native source compiled and ten component processes verified native lifetime, error recovery and overlap equivalence.

Stage 1 pooled native Main medians: NE 27.779138 s / GPU 30.748290 s. MSA stage medians: NE 2.575720 s / GPU 5.423687 s. Residual non-Main medians: NE 15.575448 s / GPU 16.133576 s. These support Main MSA attribution, while non-Main variation means the full 3.708612 s pooled difference is not a pure device-kernel measurement.
