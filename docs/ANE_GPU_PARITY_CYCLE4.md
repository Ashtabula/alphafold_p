# Cycle 4: HWC boundaries and heterogeneous execution

ANE parity remains **NOT_ACHIEVED**. These experiments are opt-in and have no production dispatch. Default GPU, guarded compact Main MSA, full-shape fallback, templates, relaxation and CLI behavior are preserved. `docs/ALPHAFOLD2_MACOS_FINAL_REPORT.md` remains unchanged at SHA256 `74f7fb1a8b3d5d2f008a6aa70e7d83df43e5c15fbc341878c964719709abbbb9`.

The admitted checkout remains private `Ashtabula/alphafold_p` main at `6b37c3f5f5d293e37548d114e62a53b0356376c8`. Earlier private source checkpoints and failed experiments are retained. This cycle uses the retained official model_3_ptm weights, seed42, template-free GFP238 and UniRef bytes `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94`. Main tensors and stage oracles are hash-verified from the preceding capture; a fresh r0 inference captures Extra Layer0 and produces a new Haiku oracle. All 5120 Extra rows are retained. For this authentic GFP input all Extra rows are masked; this limits generalization, but does not authorize dropping their transitions or changing empty-mask attention.

The shortest acceptance path was to check whether lower boundary costs and heterogeneous non-attention stages beat the actual fused GPU reference. They did not. Historical 48.910722 s r3 and Cycle1's fresh 51.202227 s r3 GPU median remain separate observations. This cycle makes no new full-r3 speed or structure acceptance claim.

## Actual HWC GPU targets

The new isolated HWC builders use the same last-axis normalization, matmul and fused SDPA operations as `build_parameterized_msa_opm_coreml` and `build_parameterized_pair_stack_coreml`, with runtime stage weights and residual outputs. Initial row/column runs also supplied unused weights; separately retained `-trimmed` runs remove those inputs.

| Layer0 residual stage | HWC GPU median ms | In-graph HWC I/O constant ANE median ms |
|---|---:|---:|
| Row SDPA | 43.993 | tiled 74.428–76.344 |
| Column SDPA | 39.404 | tiled 82.715–83.231 |
| MSA transition | 33.102 | 19.297 |
| OPM | 29.114 | 38.416 |
| Outgoing + incoming triangle multiplication | 19.411 | 20.470 |
| Starting + ending triangle SDPA | 23.847 | not retested as a standalone ANE stage |
| Pair transition | 10.264 | 8.493 |

The isolated targets sum to 199.135 ms. They are measurements of separated output contracts, not additive kernel times inside the fused graph: extra dispatch/materialization and lost fusion prevent that interpretation. Fresh complete fused reference-1 is 166.792 ms and reference-2 is 330.894 ms. The instruction's 161.2 ms reference was a preceding-cycle observation. HWC GPU OPM and triangle multiplication are already faster than, or close to, ANE; the preceding NCHW GPU comparison overstated the opportunity.

## Layout and attention findings

Five constant ANE stages accept raw float32 HWC tensors and transpose only inside MIL: transition, scaled Q32 OPM, fused transition+OPM, triangle multiplication and Pair transition. They record zero `ANECCompile() FAILED` occurrences and NE preferred assignment for compute ops. Transition Python pack/unpack medians are 1.08/3.29 microseconds; Core ML's internal transfers remain included in predict. This eliminates the measured NumPy transpose cost, not all CPU or native transfer work. Fused transition+OPM is 54.000 ms.

Row tiles32/16 and column tiles32/16 retain complete keys, masks, biases and residuals. They do not remove the attention wall or improve the column relative L2 error of 0.003263. SRAM residency itself is UNMEASURED; a tile size is not proof of SRAM placement.

The bounded column diagnostic uses16 authentic residue columns with all342 sequence keys. It exports normalization, Q/K/V, logits, softmax, context, gating logits, sigmoid gate, gated context, output projection and residual. Conditional Haiku/JAX calculations hold each native sub-op's inputs fixed to separate local from propagated error. The first extended exporters (`v2`, `v3`) emitted two ANE compiler failures each; their mixed-device results are retained and are not evidence for clean ANE execution. Repairing gating/multiplication/projection/residual to remain NCHW yields compiler-clean `v4`, with all54 compute ops NE-assigned, including `ios18.sigmoid`.

In that repaired graph, sigmoid on the same measured pre-sigmoid logits has relative L2 error0.010347 on CPU_AND_NE versus0.000191 on CPU_AND_GPU; local gating-logit projection error is0.000237. Its full residual error0.003224 closely tracks the unexported column0.003263. This localizes a major extra drift contribution to gating sigmoid. Normalization/QK propagation also contributes; exported diagnostics perturb fusion and are not a proof that sigmoid is the sole cause. No precision threshold is relaxed and no numerical repair is adopted.

## Complete heterogeneous contracts

The Main design groups adjacent GPU row+column SDPA, ANE transition+OPM+triangle multiplication, GPU triangle SDPA, then ANE Pair transition. It keeps four models per layer, eight for two consecutive layers. Each comparison begins with the same HWC input and returns only final HWC MSA and Pair outputs.

| Complete contract | One layer ms | Two consecutive layers ms |
|---|---:|---:|
| Actual fused HWC GPU reference | 166.792 | 330.894 |
| Heterogeneous GPU attention + ANE non-attention | 175.384 | 347.415 |
| Same partitioning, all GPU | 182.207 | 363.942 |
| Pure ANE resident, scaled blocked OPM | 348.798 | 596.721 |

The heterogeneous route improves over its partitioned GPU ablation but remains slower than the actual fused reference. Pair relative L2 errors are0.001303/0.001497, versus0.000274/0.000396 in the references. No full-model quality conclusion follows from those intermediate errors. The two-layer resident model still loads in61.916 s in this retained-cache environment.

The Main sequence-split transition+partial OPM uses one constant ANE worker and one runtime-weight GPU worker, each with171 rows, one join, full original mask denominator and output bias applied exactly once before division. Warm medians are83.715 ms heterogeneous,85.645 ms two-GPU and94.320 ms one GPU processing the same two chunks. These are slower than the54.000 ms fused ANE stage; no complete-layer expansion of this losing split is made.

## Extra MSA chunk scheduling

Every configuration retains all5120 rows. Row and transition/partial OPM use the existing ten512-row chunks. Global attention uses four64-residue query chunks with every sequence key retained, padding the last query chunk and trimming only that padding. One or two reusable models run ordered worker queues, join once, and drain outstanding futures before fallback. The GPU side uses the actual existing parameterized Extra builders and production layout adapters. Timings include chunk copies, scheduling, native calls, output assembly and full denominator/bias work.

| Whole Layer0 stage, all rows | Existing GPU ms | Constant ANE ms | ANE + GPU ms | Two-GPU ms |
|---|---:|---:|---:|---:|
| Transition + partial OPM | 384.881 | 511.433 | 442.110 | 374.492 |
| Global column attention | 155.888 | 126.389 | 136.047 | 135.634 |
| Row attention | 276.506 | 899.745 | 593.173 | 269.622 |

Global attention's ANE latency gain accompanies relative L2 error0.017473 versus GPU0.000269; heterogeneous error is0.012815. Extra transition and row scheduling lose latency and accuracy. All-masked OPM Pair output matches the Haiku oracle exactly; this does not establish correctness on unmasked biological inputs. Asymmetric/empty-mask unit fixtures separately exercise that algebra.

Runtime-parameterized Main ANE transition+OPM, triangle multiplication and Pair transition take272.685,117.078 and37.917 ms. Each emits two `ANECCompile() FAILED` messages and receives mixed CPU/ANE assignment. Successful prediction after native failure is not clean ANE feasibility or zero fallback. This does not solve scaling across48 layers or justify an accepted route.

## Evidence and validation

Every timing experiment is serial in its own process, with one first prediction and five warm samples. `.loop/runtime/parity-c4-observations.json` contains report hashes, median/min/max/stdev, cold/native/host observations, conversion/compile/load, packing, oracle errors, static compute plans, thermal endpoints, compiled paths, storage and retained failure history. The full timing table is `.loop/runtime/parity-c4-measured-table.md`. Native stdout/stderr remain beside each `report.json` under `LOOP_BUILD_ROOT/parity-c4-*`. Ten native compiler-failure occurrences are retained: six in runtime-weight feasibility and four in superseded extended diagnostic exporters. The repaired exporter and constant in-graph layout stages are separately compiler-clean.

Peak measured process RSS is6,270,189,568 bytes (<16GiB). Minimum observed free space is approximately16.78GB on the system volume and786.74GB on the external build volume. Process RSS excludes aggregate Apple compiler/service memory. Explicit packages, compiled models, captures, caches and scratch are task-local. Internal Apple cache writes are not fully observable or redirected; existing production builder preparation combines initial conversion/compilation/loading, so that initial conversion-only interval is UNMEASURED. Cold denotes first prediction, not a cleared system cache. No existing or failed data is deleted. Static assignment and overlapping predict API intervals are not utilization. Actual ANE utilization, native fallback count and energy remain UNMEASURED.

The initial numerical test failure is retained; CPU fp32 normalization uses the previously validated explicit variance lowering, and Haiku views are copied to writable native inputs. The repaired targeted suite passed22 tests. Full local regression passed236 tests with one inherited skip, including notebook_utils, mask/fallback/template and CLI suites. Source publication, exact private remote readback, and actual fresh remote-source regression have separate receipts; a local pass alone is not remote clean-room PASS. Dependencies and a hash-verified retained chemical table are reused read-only; remote-source validation is not a dependency reinstall.

Worker receipt identifies Codex/GPT `gpt-6.1-sol`. Prior-cycle independent Technical and Strategic receipts identify AGY with authorized credits enabled; actual spend is UNMEASURED. Current-cycle independent reviews are not yet available. No paid API fallback, control-plane mutation, public push or main merge is performed. Candidate adoption remains FAIL; final-r3 pLDDT/pTM/structure/crystal-reference, accepted-path relaxation/CLI and overall independent acceptance remain unmet.
