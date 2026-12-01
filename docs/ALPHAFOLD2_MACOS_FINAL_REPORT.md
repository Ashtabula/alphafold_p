# AlphaFold2 on macOS: final engineering report

Report-only closeout, 2026-12-01 UTC. Private development repository: **Ashtabula/alphafold_p**. Goal `chatgpt-alphafold-ane-gpt-20261130-1348`, run `run-3502b1172732ff5a79b866edd963a62f5071a34369f09396e28f9f61119766a4`, finalization cycle 7 with a Cycle 8 provenance-only addendum. Engineering and review executor: GPT/Codex CLI; no paid API or AGY fallback.

## Outcome and authority

The owner amended the objective after Cycle 6: “没有实质性能提高，这个循环结束就停止吧。 Steer出一份详细报告.” This report closes the work after preserving Cycle 6; it authorizes no further experiment. The original ANE-first objective is **not achieved**. There is partial technical success: a working macOS port, substantial validated GPU improvements, guarded Main MSA padding optimization, repaired native ownership/cache/fallback behavior, real GFP structural validation, CPU AMBER relaxation, and private source checkpoints with remote-source regressions.

The fastest validated same-input GFP `num_recycle=3` warm observation is **48.910722 seconds**, using opt-in guarded Main MSA compaction on the GPU path. It is not an ANE result. Full-shape GPU warm observations are approximately 58.45–58.59 seconds. Cycle 6's bounded ANE-focused Pair substitution measured 59.429634 seconds versus its equivalent full-shape GPU reference 58.544939 seconds, and retained accumulated intermediate numerical drift. It did not improve practical r3 latency. The tiny r0 single-observation difference does not establish acceleration. No arbitrary speed threshold is substituted for the owner's objective; the original <50-second aspiration was optional and was reached only by the GPU optimization on retained GFP.

The effective closeout objective and original acceptance are separate: report/source verification can complete while ANE adoption remains failed/unestablished. Both final reviewers must assess these separately. Earlier CONTINUE advice to optimize is superseded by the Cycle 7 closeout STEER, authority SHA256 `48156c03622597ed256d7045c6364c0984da020690c758f3aa0b8446c1601cf1`. No protected main merge, successor optimization, new target, Goal, budget extension, controller mutation or process termination is part of closeout.

## Starting source, durable checkpoints and regression history

The checkout was freshly admitted from private `experiment/gfp-coreml-runtime-fixes-c2` at `0bd8fa7e34aec0f8f8ad635f574274d845964dfa`, containing prior saved work including `6a682fcf448cff88cc431e03aa3de35fbd372137`. Public `Ashtabula/alphafold` is provenance only; it was not the commit/push target. Scoped snapshots preserve original worktree HEAD/index. Consequently HEAD alone does not describe the accumulated working source; explicit source manifests and checkpoint commits do.

| Cycle | Private branch | Verified checkpoint | Principal change and regression |
|---|---|---|---|
| 1 | `experiment/gpt-ane-c1-mask-validation-20261130` | `deaa9bae2fdcd71da1005045bbb3a9b3f20c3bb9` | Complete masked-output repair; authentic inputs; C1/C2 GPU comparison; 177 pass, 1 inherited skip locally/remotely |
| 2 | `experiment/gpt-ane-c2-cache-recovery-20261130` | `25bafefc6cb0562610a08aae0600a22d18fa0a79` | Native binding ownership, preparation identity/JIT generations, CPU/GPU/NE comparisons, shape proof/probes; 180 pass, 1 skip |
| 3 | `experiment/gpt-ane-c3-complete-nchw-20261130` | `33941500dceef785a625fe01b462fdbfa350d3c9` | Complete architecture-preserving NCHW Pair, Main/Extra MSA experiments; regression/publication recorded in cycle gates |
| 4 | `experiment/gpt-ane-c4-guarded-main-msa-20261130` | `d72e522981de47c4ac392b57ec6a1dd3f9e1cb65` | Guarded opt-in 512→342 Main MSA, fastest GFP r3 GPU observation; 187 pass, 1 skip |
| 5 | `experiment/gpt-ane-c5-pair-precision-boundaries-20261130` | `131da341ca88f6203ebf5644c277df7e0e293b98` | Failed selective precision retained; explicit two-part Pair correction, unadopted; 188 pass, 1 skip |
| 6 | `experiment/gpt-ane-c6-bounded-full-model-pair-20261130` | `2cef9e6face055e481cd8b30a588f648bd7a15c7` | Layer-zero-only full-model diagnostic, accumulated error and serial r0/r3 timings; 191 pass, 1 skip locally/remotely |
| 7 | `experiment/gpt-ane-final-report-20261201` | `4c312a3955a8bed0860449e293afe4cb5ada0900` | Documentation-only closeout; identical Cycle 6 executable source preserved |
| 8 | `experiment/gpt-ane-closeout-provenance-20261201` | `2891f35f48ec39fcc740fc247e6dc36c5ffa74b3` | Provenance-only addendum; exact private remote readback and fresh clone; all 164 source paths compared, only this report changed |

All listed older checkpoints remain preserved. Cycle 6 is the latest engineering source reference; Cycle 4 is the isolated guarded-GPU milestone. These are experimental checkpoints, not claims of production certification. Final commit SHA, exact remote readback, report SHA256 and fresh-clone path are recorded in `.loop/runtime/closeout-final-verification.json` and the scoped `git-source/*/result.json`, `git-push/*/result.json` receipts. A report cannot embed its own final Git commit hash without changing that hash; the final handoff identifies it explicitly.

Cycle reports and detail: [validation](ane_gpt_validation.md), [C2](ane_gpt_cycle2.md), [C3](ane_gpt_cycle3.md), [C4](ane_gpt_cycle4.md), [C5](ane_gpt_cycle5.md), [C6](ane_gpt_cycle6.md), [input provenance C2](input_provenance_cycle2.md), [input provenance C3](input_provenance_cycle3.md). Their earlier future-work paragraphs are historical, superseded by closeout.

## Cycle 8 provenance-only closeout addendum

Cycle 7 published this report at private branch `experiment/gpt-ane-final-report-20261201`, commit `4c312a3955a8bed0860449e293afe4cb5ada0900`, report blob `e262508f8a87ed11d710b921d7853c19f5b0627d`, SHA256 `5047a7c576826ad05c058a13651cc0aa4958c393c5c4cd4b07474d0b48acef91`. Both retained independent reviews recommended DONE for amended closeout and NOT_ACHIEVED for the original ANE objective. The Controller's actual Cycle 7 decision was CONTINUE with `source_checks_accepted=false`. The review recommendations did not terminate the Goal. Cycle 8 only inspects provenance, records that discrepancy and publishes this documentation correction; it runs no optimization, prediction, compilation, dependency installation or regression campaign.

Authenticated GitHub `fetch_file` reads in Cycle 8 returned the full contents of these files at that exact private commit, before upstream inspection:

| Producer/report path | Returned Git blob | Necessary authentic inputs and generated outputs inspected |
|---|---|---|
| [prepare_gfp_inputs.py](https://github.com/Ashtabula/alphafold_p/blob/4c312a3955a8bed0860449e293afe4cb5ada0900/scripts/prepare_gfp_inputs.py) | `277db6f7077e7e77492f70af0bff7500e7e7b2b3` | Owner sequence; official parameter archive extraction/checksum; ColabFold env-mode ticket/result and component MSA extraction |
| [benchmark_real_gfp.py](https://github.com/Ashtabula/alphafold_p/blob/4c312a3955a8bed0860449e293afe4cb5ada0900/scripts/benchmark_real_gfp.py) | `06bb635d08755887562923a421cdc2ba68af7a67` | Retained UniRef MSA and model_3_ptm parameters; seed42/features; model conversion, captures and predictions; separate diagnostic execution |
| [setup_macos_env.py](https://github.com/Ashtabula/alphafold_p/blob/4c312a3955a8bed0860449e293afe4cb5ada0900/scripts/setup_macos_env.py) | `076611131733e545382af3f50e301bb07bb7a9a7` | Chemical-table original/fallback URLs, existing-file reuse and venv requirements |
| [prepare_coreml_binding_repair.py](https://github.com/Ashtabula/alphafold_p/blob/4c312a3955a8bed0860449e293afe4cb5ada0900/scripts/prepare_coreml_binding_repair.py) | `334a2b1ca5888c9d9fc0218f13caf637b04b4db9` | Apple base/repair revisions, source archive, NumPy headers and vendored build inputs; bounded deallocator patch and preserved installed-library backup |
| [prepare_structure_analysis.py](https://github.com/Ashtabula/alphafold_p/blob/4c312a3955a8bed0860449e293afe4cb5ada0900/scripts/prepare_structure_analysis.py) | `c3a2d7e7c5f071c9041ad04df8d0e6576d9386f7` | RCSB PDBs, resolved DSSP source, metadata-selected TM-tools wheel with checksum; generated structure-analysis dependencies |
| [Published final report](https://github.com/Ashtabula/alphafold_p/blob/4c312a3955a8bed0860449e293afe4cb5ada0900/docs/ALPHAFOLD2_MACOS_FINAL_REPORT.md) | `e262508f8a87ed11d710b921d7853c19f5b0627d` | Prior report/source publication, observations, retained failures and input hashes |

Subsequent exact HTTPS browser reads established these results; READ means content inspection, not a newly executed download/build or a guarantee of future availability:

| Exact source/distribution URL | Revision/authority and observed result |
|---|---|
| [AF2 parameter producer](https://raw.githubusercontent.com/google-deepmind/alphafold/v2.3.2/scripts/download_alphafold_params.sh) | READ, official v2.3.2 source, file `scripts/download_alphafold_params.sh`; identifies the 2022-12-06 archive and extraction procedure |
| [AF2 parameter documentation](https://github.com/google-deepmind/alphafold/blob/v2.3.2/README.md) | READ, official v2.3.2 distribution authority; model-parameter section links the archive and describes pTM models |
| [AF2 archive](https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar) | UNAVAILABLE through browser: “not accessible via this tool,” no HTTP status returned. This is not an unavailable-original-input finding: archive, extracted model_3_ptm and successful retrieval receipt remain task-local. Upstream documentation authenticates the URL, not the project's checksum constant |
| [ColabFold MSA producer](https://raw.githubusercontent.com/sokrypton/ColabFold/v1.5.5/colabfold/colabfold.py) | READ, upstream v1.5.5 file `colabfold/colabfold.py`; inspected env mode, `https://api.colabfold.com` host, ticket submission/poll/download and UniRef/environment components. No new ticket submitted; retained result is used. Historical MSA byte identity remains unverified |
| [AF2 Dockerfile](https://raw.githubusercontent.com/google-deepmind/alphafold/v2.3.2/docker/Dockerfile) | READ, official v2.3.2 chemical-table setup source; opening lines59–60 confirmed the exact project-pinned OpenStructure URL after an inconclusive text search. This authenticates its origin, not original/fallback byte identity |
| [Project-pinned chemical table](https://git.scicore.unibas.ch/schwede/openstructure/-/raw/7102c63615b64735c4941278d92b554ec94415f8/modules/mol/alg/src/stereo_chemical_props.txt) | UNAVAILABLE through browser without HTTP status; earlier Runner HTTP403 remains historical. Retained fallback table exists; equivalence to this original is unverified |
| [Established bootstrap fallback](https://raw.githubusercontent.com/sokrypton/alphafold/main/alphafold/common/stereo_chemical_props.txt) | READ, mutable community source, bond/angle table inspected; it is already explicit in the published setup producer, not a new substitute manufactured for closeout |
| [Apple base source](https://raw.githubusercontent.com/apple/coremltools/428d4b2658dfc44194f27f4f36870751be402ff7/coremlpython/CoreMLPythonArray.mm) | READ, exact Apple revision and file; retains NumPy owner without the later explicit deallocator |
| [Apple repair source](https://raw.githubusercontent.com/apple/coremltools/a207b1a3452eafe02f2d870f486287834af2c82d/coremlpython/CoreMLPythonArray.mm) | READ, exact Apple revision and file; explicit deallocator acquires GIL for NumPy owner release |
| [Apple 9.0 release](https://github.com/apple/coremltools/releases/tag/9.0) and [upstream repair PR2829](https://github.com/apple/coremltools/pull/2829) | READ, official Apple distribution/review authority; patched9.0 must not be represented as stock9.0 |
| [1GFL](https://files.rcsb.org/download/1GFL.pdb), [1W7S](https://files.rcsb.org/download/1W7S.pdb), [1EMA](https://files.rcsb.org/download/1EMA.pdb) | READ, actual GFP PDB text from official RCSB distribution; retained comparison bytes/receipts remain the benchmark authority, not current page identity |
| [TM-tools0.3.0](https://pypi.org/project/tmtools/0.3.0/) | READ, version-specific PyPI distribution page. Current browser text search did not expose the earlier recorded wheel checksum; earlier wheel retrieval/hash evidence remains separate |

Locally missing generated models, compiler products or captures would require their producing code, authentic parameters/MSA and the native runtime; their absence alone would not establish loss of an indispensable original. The existing authentic GFP FASTA, UniRef MSA, extracted parameters, service result archive, chemical table, reference PDBs, wheel and receipts remain inspectable. No new substitute or synthetic primary evidence was created. Historical MSA identity, chemical-table equivalence and actual ANE utilization remain limited exactly as described elsewhere in this report.

The read-only inspection of the supplied Controller release's `scripts/loop_controller/review_rules.py:157` found that `are_source_checks_complete` requires every distribution entry to have an observed URL and a status other than UNAVAILABLE. Thus truthful browser limitations can keep that protocol gate false despite retained inputs. This addendum does not remove those failed reads, edit policy, relabel them READ, assert Controller acceptance, or authorize another engineering cycle. The original ANE goal remains NOT_ACHIEVED. The requested terminal outcome is report-only closeout; if the unchanged protocol still rejects these records, record a terminal/held provenance-verification blocker and cease optimization, as the owner instructed.

## Final provenance disposition (Cycle 9, report only)

Cycle 8 Technical and Strategic reviewers independently recommended DONE for the amended closeout objective, while retaining original ANE acceptance as NOT_ACHIEVED. The actual Controller decision remained CONTINUE with `source_checks_accepted=false`; reviewer recommendations are not Controller acceptance. The immutable decision is `.loop/.chatgpt-alphafold-ane-gpt-20261130-1348-cycle-8-decision.json`. No successor optimization is authorized.

Cycle 9 read all five producer scripts and this report through authenticated GitHub file reads at exact private revision `2891f35f48ec39fcc740fc247e6dc36c5ffa74b3`. Paths were `scripts/prepare_gfp_inputs.py`, `scripts/benchmark_real_gfp.py`, `scripts/setup_macos_env.py`, `scripts/prepare_coreml_binding_repair.py`, and `scripts/prepare_structure_analysis.py`; each URL is `https://github.com/Ashtabula/alphafold_p/blob/2891f35f48ec39fcc740fc247e6dc36c5ffa74b3/` followed by that path. Full returned source and Git blob identities are retained in `.loop/runtime/cycle9_source_reads.json`. Producer inputs are the owner FASTA, retained official parameter archive/extracted model, retained ColabFold service archive/UniRef alignment, documented chemical table, Apple source revisions, native toolchain and official structure/wheel inputs. Conversion additionally requires the retained real pretrained-tensor captures and native runtime; no captured tensors or models were manufactured for closeout.

Fresh upstream reads reconfirmed the exact AF2 v2.3.2 download script/archive URL and Dockerfile chemical-table URL, ColabFold v1.5.5 service producer, Apple 9.0 release and exact repair source, versioned PyPI metadata, and RCSB 1EMA distribution listed above. Direct browser archive and pinned chemical-table opens again returned “not accessible via this tool,” without an upstream HTTP status. These are retrieval limitations, not proof of global unavailability or lost retained inputs. Full observations are retained in `.loop/runtime/cycle9-distribution-reads.json`. Existing failed-read history and the original chemical-table equivalence limitation remain unchanged.

Generated models, compiler caches and captures are derived artifacts with inspected producers; fresh regeneration is NOT_RUN under the owner's stop instruction. Retained-input reproducibility is distinct from historical MSA byte identity, fresh-install reproducibility and universal distribution availability. Those latter claims remain unverified. This report-only clarification changes no runtime source, model, threshold or default. Prior local/remote regression is reused only after executable-source equality; no new test campaign, native compilation, prediction or dependency installation is claimed. If the unchanged provenance protocol prevents terminal closeout, the truthful disposition is HELD for that protocol blocker, with no further optimization or repeated finalization dispatch.

## Hardware, software and storage

Host: Apple M4 Mac mini, 16 GiB unified memory, arm64. Closeout readback: macOS 27.0, Python 3.12.16 (Clang 21.0.0). Scientific environment: JAX/jaxlib 0.4.38, coremltools 9.0 with the explicit native ownership patch below, TensorFlow 2.18.1, NumPy 1.26.4, pytest 8.4.2, OpenMM 8.6.1, pdbfixer 1.12.0; TM-tools 0.3.0 for alignment. Core ML GPU executes on Apple's GPU, while the JAX baseline uses CPU. This is not CUDA or JAX Metal benchmarking.

The task checkout and explicit build root are on `/Volumes/WD`. Runtime scientific venv is `.loop/runtime/venv`; supplied build root is `.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build`. The original venv placement and first native binding build outside the supplied build-root subdirectory are historical placement deviations, retained rather than erased. Later explicit packages, models, captures, cache and scratch use the supplied build root. Environment defaults initially pointed TMPDIR/XDG cache outside the checkout; benchmark harnesses explicitly set checkout-local values.

Apple-managed compiled paths still appeared under `/var/folders/ln/wndplfxn3gj_0z468hd8vf6m0000gn/T/*.mlmodelc`, even with external TMPDIR. For example Cycle 6's original fused models reported `tmpdbny_vt7.mlmodelc`; explicit new partition models were under the task build root. Complete internal-write redirection is not established. Cycle 6 handoff free space was 18,145,955,840 bytes system and 816,800,432,128 bytes external. Before/after compilation/loading/inference capacity and actual paths are retained in raw reports. No broad cleanup or deletion of failures occurred. Peak RSS is whole-process high-water memory, often including preparation and diagnostic passes, not isolated device memory.

## Authentic inputs and equivalence boundary

All current retained-input comparisons use official `model_3_ptm`, owner GFP238, seed 42, template-free, original quality settings, subbatch16 unless explicitly labeled, and `num_recycle=0` or 3. Three recycles mean four model passes; r0 and r3 are never interchangeable. Main feature shape is 512 rows with 341 active unique sequences; guarded execution uses 341 active rows plus one masked representative. Extra MSA retains 5120 rows, all fully masked on this GFP input; their nonzero intermediate representations still matter.

```text
>GFP_238aa
MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK
```

| Input | SHA256 |
|---|---|
| Sequence bytes, without FASTA framing | `44f2688342a00e4b01e82be5e655b26499f981515d5da9a6076315627355b403` |
| `gfp.fasta`, 250 bytes | `b88d4d8468aa3e84aa727bb8a976053c2634392897b6ca117afd28c5f2bf5dc1` |
| Official AF2 archive | `36d4b0220f3c735f3296d301152b738c9776d16981d054845a68a1370b26cfe3` |
| `params/params_model_3_ptm.npz`, 371746284 bytes | `b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415` |
| Used `uniref.a3m`, 108331 bytes, 353 raw/341 unique | `880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94` |
| Merged service `msa.a3m`, not the benchmark UniRef component | `8be731bba7f5f64b7ad2b3d849f1f36736c1faf4acc09cf906249a34ba387b22` |
| Retained authentic post-MSA/OPM Pair capture | `39e1bdc255d737ab1a2e0382da086ece6d9c9c2c0e2a3b2e8cd80e79d4e24256` |
| Chemical table, 9119 bytes | `24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451` |

Official producer provenance: AF2 v2.3.2 `scripts/download_alphafold_params.sh` identifies `https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar`. ColabFold v1.5.5 `colabfold/colabfold.py` identifies `https://api.colabfold.com/ticket/msa`, ticket polling and `/result/download/{id}`. Current retained inputs were successfully downloaded and hashed in this run. Later browser archive access failed without HTTP status, and API root GET returned 404; neither tests the ticket endpoint nor invalidates existing inputs. Generated Pair captures have producing code and verified authentic input chains; they are not missing original inputs.

The historical pre-goal MSA hash was unavailable. Matching documented 353/341 counts does **not** prove byte-identical historical inputs. Old 32.582/129.458-second GPU and 653.126-second CPU observations are context, not matched-input speed trials against this run. The primary pinned chemical-table URL returned 403; bootstrap fallback succeeded. Identity to the inaccessible original chemical table remains unverified. Do not silently substitute merged/environment MSA for the pinned UniRef file or claim historical parity.

## Architecture, correctness repairs and rejected shortcuts

Separate JAX and Core ML JIT functions prevent tracing callback dispatch into the CPU fallback. Async callback failure is caught around synchronized prediction and returns through the original JAX path. Preparation identity includes actual parameter contents (same-shape replacement and in-place mutation), shapes/template-aware dimensions, module prefixes, block count, chunks, selected subgraphs, precision/units, plan inspection and work directory. Generation tokens force the appropriate Core ML retrace after preparation changes. Partial preparation is retried, obsolete plans cleared, and cumulative success/fallback counters preserved. Original C1 two-model GPU selection and full-shape fallback remain available.

Cycle 1 found an actual all-masked error: 3993/20480 MSA elements differed, max abs 0.1848869; active-only checks had hidden it. Complete output tests now retain projection biases, masked-row updates and nonzero OPM bias. OPM denominator is `mask.T @ mask + 1e-3`, including division of its output bias. Global column attention retains shared K/V and original scaling; fully masked columns have zero masked average but uniform attention over projected V. Empty rows/columns, nonzero padding/bias, asymmetric masks, templates and retracing/fallback are tested. Chunking slices independent row batches, including a partial last chunk, while column attention/OPM retain all rows and all residue keys.

Native recovery expansion exposed four segfaults (exit139), with frames `_PyObject_Free`, `MLFeatureValue dealloc`, `MLE5InputPortBinder reset` and E5 reset queue. Official coremltools 9.0 source `428d4b2658dfc44194f27f4f36870751be402ff7` was patched with the GIL-acquiring NumPy-owner deallocator from upstream PR2829/merge `a207b1a3452eafe02f2d870f486287834af2c82d`. No model math changed. Original binding hash `915f478a3f2a392077012f8dacd9ae433579cbb299019ef2df23217ce536ee67`, first repair `be4ddecfda04deaf906170b00df44bb00dbc46ed4277430dc3eab9883ad86fac`, corrected installed repair `ced1984816bc4d72299342a5464c8bf757c05172c4fe545019af2d829368cd33` are retained. Version string remains9.0; binary hash and patch identify the repair. Eventual input-array release with the GIL is tested.

Main MSA compaction is **off by default**. It requires finite activations, binary masks, active query, an active key per residue column, and at least two identical fully masked rows. It preserves query/all active rows/order and partial rows, keeps one masked representative, reconstructs the full output shape, and leaves Pair operations unchanged. Empty columns, all-masked input, unequal padding, unsupported shape or native failure use the original model. At most four compact shapes are cached per preparation; failing buckets stay disabled until preparation resets. Algebraic equivalence assumes masked-key softmax underflow; finite sentinels and reduction layout prevent a universal bitwise guarantee. GFP paired validation completed96 r0/384 r3 comparisons, with every complete MSA/Pair and final pLDDT/position/mask element bitwise equal. Normal optimized execution does not run a reference twice.

Extra MSA 5120→1 was rejected: all8 r0/32 r3 comparisons failed complete MSA equivalence, max masked-representation differences12/12.21875, although Pair output was exact. It remains disabled. No genuine sequence was discarded or recycle reduced to claim speed.

Complete experimental NCHW builders use channel-axis normalization and equivalent 1x1 convolution `W.T[:,:,None,None]`, full masks, gates, residuals and original Haiku weights. Pair contains outgoing/incoming triangle multiplication, starting/ending attention and transition; incoming contraction preserves `kjc,kic->ijc`, ending attention transposes both activation/mask and restores output. Main/Extra MSA builders contain row attention, ordinary/global column attention, transition and OPM. MSA+OPM is not an entire Evoformer iteration. fp32 uses finite -1e9 logits; fp16 finite -1e4 avoids all-masked NaNs but is empirically approximate. Passing fp32 native tests do not certify fp16 replacements.

Runtime weights enable reusable models but can impede ANE placement. Layer-specific constants improve isolated placement/latency at the cost of additional models/loading/cache pressure. Bounded4/8/12-layer transition projection groups preserve the tested projections but omit intervening attention/multiplication, so cannot replace blocks. Pair-only chaining across Evoformer layers would omit intervening MSA/OPM and was not adopted. Historical145-model hybrid runs exhibited `ANE model load has failed for on-device compiled macho. Must re-compile the E5 bundle`, high dispatch/copy costs and E5 churn; they are not evidence for present fused-group residency.

Cycle 5 localized excess fp16 error near incoming multiplication. A selective fp32 normalization/contraction/residual experiment failed catastrophically (relative L2 about317, max error >10million), despite no `ANECCompile() FAILED` string. Its failed artifacts remain. The bounded correction uses fp32 outgoing/incoming multiplication then fp16 two attentions+transition, passing the complete activation between contiguous partitions. It preserves all operations but remains unadopted. Cycle6 tested only Main Pair layer0, once per model pass, with stacks1..47, Extra Pair, MSA/OPM and all interleaving unchanged. Native errors/invalid output fall back to the original complete Pair model; unknown layer weight identity fails closed. It is a benchmark opt-in, not default runtime dispatch or all48-layer validation.

## Latency, quality and scope of measurement

The appended tables transcribe existing JSON reports; no new timing campaign was run for closeout. Core ML preparation combines conversion/compilation/loading unless a subgraph report separates them. AOT JAX compile is separate where recorded; cold inference then excludes it. Without that flag, cold includes JAX compilation. Initial compact cold also includes lazy bucket preparation. Warm is one completed subsequent prediction, not total CLI. Paired diagnostic probes execute two paths and their timings are never optimized speed evidence. Capture and third diagnostic pass costs are excluded from Cycle6 timed predictions. Native transfers remain inside predict; Python packing/feed copies are separately measured where available. Single observations and nominal thermal endpoints do not establish statistical speedups or continuous thermal history.

Current same-input isolated CPU/GPU/NE r3 warm values are692.556/58.589/715.620 seconds. CPU subbatch16 is tuned; the original historical r0 CPU subbatch4 warm205.334 versus subbatch16 173.986 comparison remains historical. No fresh matched current r3 subbatch4 campaign was completed. Historical full-shape C1 r3 GPU129.458 and C2 current58.589 are not claimed as a strict matched-input ratio. Current C1/C2 r0 warm32.554/15.006 use the same retained inputs and produce equal final arrays.

For guarded GPU r3: pLDDT95.403898, pTM0.89536679, warm48.910722s, peak RSS6,489,849,856 bytes. Relative to retained full-shape58.447688s it reduces this observation by about16.3%; it is input-specific and opt-in. No accepted ANE candidate beats it. This conclusion is supported by current failed adoption, slower equivalent Cycle6 r3 and broader subgraph costs, not by treating plan assignment as utilization.

Cycle6 final max pLDDT difference is0.054187(r0)/0.123027(r3); aligned CA RMSD0.002933/0.003477Å; raw max coordinate difference0.505435/0.037425Å. Coordinates depend on global frame, so both are retained. Pair relative L2 r0 grows0.000380 after layer0→0.000878 after layer47. At r3 pass maxima are0.000902,0.004767,0.006120,0.007160; final layer47 is0.002803. Small final structure differences do not erase accumulated representation drift. Measurement-integrity PASS is distinct from Pair-adoption FAIL. Four full-model diagnostic processes peaked5,722,750,976–6,928,318,464 bytes, with nominal endpoints, zero observed compiler-failure strings and no Python fallback; native fallback count/utilization remain unknown.

Structure comparison uses TM-align (TM-tools0.3.0), with both normalization lengths and reference chainA. Standard residues and MSE→M retained; missing residues/CRO chromophore excluded. Current preserved GPU r3 results:

| Crystal | Aligned/prediction | Coverage | CA RMSD Å | TM / 238-aa prediction | TM / parsed reference |
|---|---:|---:|---:|---:|---:|
| 1GFL A |230/238|96.64%|0.46004|0.96060|0.99383|
| 1W7S A |227/238|95.38%|0.43453|0.94897|0.99475|
| 1EMA A |225/238|94.54%|0.34176|0.94208|0.99633|

Reference-normalized scores use parsed reference lengths230/227/225, respectively, not238. Earlier 1EMA221-residue CPU0.3464Å/GPU0.3430Å comparisons have different coverage and are not identical alignments. Current CPU/GPU r3 aligned CA RMSD is0.009004Å, max pLDDT difference0.06594, raw max atom difference0.26911Å. CPU/NE RMSD0.008629Å and max pLDDT difference0.543924 at r3 show backend numerical differences, not accepted ANE equivalence.

Parallel beta-bridge orientation was corrected and regression tested against upstream donor/acceptor rules. The DSSP-like hydrogen-bond grouping observes11 strand groups, connected degree-two cycle for r0/r3: evidence of a closed11-strand barrel under this method, not a full DSSP assignment. Full actual `run_alphafold.py` CLI produced all238 owner residues in relaxed PDBs with zero remaining OpenMM CPU AMBER violations. Cycle6 CLI73.4753s total comprises prediction+compilation62.4853s and relaxation5.5887s plus processing/overhead; it is not warm hybrid latency. It validates the preserved compact GPU path, not experimental Pair adoption.

## Device assignment, native failures and unavailable telemetry

MLComputePlan is static assignment evidence only. CPU_AND_NE includes CPU; ALL may choose GPU. Unknown entries include constants/support operations and are not assumed compute-device utilization. Constant NCHW Pair plans assign165 nonconstant ops to ANE, Main MSA210, Extra MSA1867; the fp32 Pair partition assigns40 ops to CPU and fp16 partition121 to ANE. ALL assigns the fp32 partition to GPU and fp16 to ANE. These facts do not prove runtime residency or utilization. Actual ANE runtime counters, native fallback counts, energy and power were unavailable; no zero fallback or energy benefit is claimed.

Actual native error `ANECCompile() FAILED` occurs in existing/runtime-weight NE/ALL streams even when Python predict returns and Python fallback dictionaries are empty. Cycle3 Pair NE/ALL recorded4 strings across variants; MSA/Extra NE/ALL2 each; GPU0. These are string counts, not native fallback counters. Writable fp32 feed copies repaired initial read-only NumPy runtime-input failures, with original failures preserved. Zero strings on later constant/partition runs is not universal native success. Four exit139 crashes, original mask failures, rejected Extra compaction, severe selective precision failure, earlier prerequisite/execution-order/publication-coverage failures and storage placement deviations are retained as history; later passes do not erase them.

## Regression, independent review and acceptance ledger

Cycle6 full local and actual fresh remote-source suites completed192 cases: **191 passed, 1 skipped**, all24 test files, including28 `notebook_utils_test.py` tests. The skip is inherited TensorFlow “Not a test.” Targeted final run passed5 without skips. Remote recorded95 project import origins inside the clone, all40 selected source hashes matched, and private remote readback/fresh-clone HEAD equaled `2cef9e6face055e481cd8b30a588f648bd7a15c7`. Existing scientific venv and hash-verified chemical input were reused: this is fresh source regression, not a clean dependency reinstall. Local tests never substitute for remote checks.

Cycle6 independent technical review verified measurements, regression, CLI and publication, while retaining Pair-adoption FAIL, historical native/storage FAILs, unavailable telemetry NOT_RUN and overall ANE acceptance unestablished. Its direction predated closeout. The retained Controller decision had `source_checks_accepted=false` despite successful authenticated revision-bound source reads; that discrepancy remains historical, not silently relabeled accepted. Final technical and strategic review artifacts under `.loop/runtime/closeout-*-review.json` must assess the amended report objective separately. A Runner-authored gate is not independent acceptance.

| Original requirement | Final state |
|---|---|
| Saved C2 audit, fallback/template/cache/mask tests | Partial technical success, tested repairs; historical failures retained |
| Adaptive Main MSA exact retained-GFP behavior | Validated opt-in; full fallback; arbitrary-input generality unestablished |
| Extra padding compaction | FAIL, disabled |
| Complete NCHW Pair/Main/Extra architecture experiments | Implemented/measured, experimental; not adopted |
| Material practical full-model ANE improvement/substantial residency | NOT ACHIEVED; current candidate adoption FAIL |
| Isolated CPU/GPU/ANE-focused r0/r3 | Measured; NE slower; current subbatch4 r3 NOT_RUN |
| Structural alignment/barrel/CPU relaxation | Preserved GPU path validated with documented methods/coverage |
| Peak RSS within16GiB measured configurations | Observed, including Extra experiments up to~9.86GiB; no broader residency claim |
| Real utilization/energy | UNAVAILABLE/NOT_RUN optional telemetry, not invented mandatory gates |
| CUDA | NOT_RUN, not required |
| Larger proteins toward500aa | NOT_RUN, conditional; no generalization claim |
| Final source publication/report closeout | Final receipts/reviews determine closeout only; not original ANE PASS |

## Reproduction and usage

These are reproducibility instructions, not instructions to continue this stopped Goal. Preserve input receipts and use fresh label directories so prior evidence is not overwritten. In this managed host, execute native commands only through the exact checked-step helper/context supplied by the active authorized handoff, after checking actual prerequisite JSON; do not reuse an expired receipt as permission. Plain invocations below describe program argv for a separately authorized execution. No commands in this section were rerun as a closeout benchmark.

Set `PROJECT` to this checkout and `LOOP_BUILD_ROOT` to its supplied task-local build directory; all scratch/cache variables must resolve inside it. Existing environment can be reused. For a new environment, the source bootstrap is:

```bash
/opt/homebrew/opt/python@3.12/bin/python3.12 "$PROJECT/scripts/setup_macos_env.py" --venv-dir "$LOOP_BUILD_ROOT/venv"
```

This installs `requirements-macos.txt` and downloads the chemical table. Pin the recorded package versions for matching this report; requirements ranges alone do not guarantee identical dependency resolution. `prepare_coreml_binding_repair.py` and `build_coreml_binding_repair.py` provide the official-source ownership patch/build/activation route; inspect their argparse actions and source-bound receipts before any separately authorized native rebuild. A stock9.0 wheel does not equal the repaired binary above. Keep package downloads/venv/cache task-local. Parameters/MSA are runtime assets, excluded from Git. `prepare_gfp_inputs.py params` and `prepare_gfp_inputs.py msa` are the exact producer actions; retain the pinned UniRef component rather than assuming a future service response is identical.

Isolated fastest guarded GPU r3 and its full-shape fallback, using the unchanged model/quality/seed and separate compilation:

```bash
"$PROJECT/.loop/runtime/venv/bin/python" "$PROJECT/scripts/benchmark_real_gfp.py" --backend c2 --recycles 3 --subbatch 16 --msa-file uniref.a3m --separate-jax-compile --compact-main-msa --label authorized-new-compact-r3
"$PROJECT/.loop/runtime/venv/bin/python" "$PROJECT/scripts/benchmark_real_gfp.py" --backend c2 --recycles 3 --subbatch 16 --msa-file uniref.a3m --separate-jax-compile --label authorized-new-fullshape-r3
```

Use the explicit existing venv interpreter shown above for standalone execution. These scripts do not activate a venv automatically. Managed native dispatch uses only its approved executable/checked-helper routing with its supplied scientific dependency environment. A base-Python command without that setup fails if dependencies are absent. `--backend c1` retains original two-model GPU selection; `cpu` selects JAX CPU; `ane` selects experimental CPU_AND_NE, whose slower/error-prone evidence is described above. Do not pass `--pair-diagnostic candidate` for routine use. For r0 change only `--recycles 0` and fresh label, never compare it as equivalent r3. Inspect `report.json`, native streams, compile statistics, fallback/compaction counters and actual outputs, not just exit code.

Affected real CLI with CPU AMBER relaxation, exact preserved harness argv:

```bash
"$PROJECT/.loop/runtime/venv/bin/python" "$PROJECT/scripts/validate_gfp_cli.py" --compact-main-msa --label authorized-new-gpu-cli
```

The harness copies pinned `uniref.a3m` into target `gfp/msas/msa.a3m` and executes this actual entrypoint argument set (r3 is the unchanged monomer_ptm default):

```bash
"$PROJECT/.loop/runtime/venv/bin/python" "$PROJECT/run_alphafold.py" --fasta_paths="$LOOP_BUILD_ROOT/gfp_inputs/gfp.fasta" --data_dir="$LOOP_BUILD_ROOT/gfp_inputs" --output_dir="$LOOP_BUILD_ROOT/authorized-new-gpu-cli" --model_preset=monomer_ptm --models_to_run=model_3_ptm --random_seed=42 --use_precomputed_msas=true --use_templates=false --sequential_model_loading=true --subbatch_size=16 --use_coreml=true --coreml_precision=fp16 --coreml_compute_units=CPU_AND_GPU --use_gpu_relax=false --models_to_relax=all --coreml_compact_main_msa=true
```

Use `--coreml_compact_main_msa=false` (or omit the opt-in) for full-shape fallback. `--use_coreml=false` selects original JAX CPU inference. The harness option omitted is likewise full-shape. CPU AMBER relax remains selected by `--use_gpu_relax=false`; it is unrelated to Core ML inference-device selection. MSA service/download elapsed time is separate (current original ticket/download about1.81s; no later MSA campaign), feature processing is timed separately, and CLI relaxation is additional.

`scripts/run_macos_validation.py` accepts explicit test paths and configures project imports, scratch, logs, JUnit and machine gates; it does not enumerate the entire suite or activate the venv. The retained `.loop/runtime/cycle6_regression.py` launcher enumerated all `alphafold/**/*_test.py`, `run_alphafold_test.py`, `scripts/*_test.py`; its execution environment supplied dependencies. The appendix gives an explicit standalone argv. Finalization reuses Cycle6 full regression because executable source is unchanged, verifies every source hash and final remote source tree, and performs only report/source readback. It does not pretend to rerun192 tests or repeat expensive prediction.

## Stop boundary and possible separate future work

No further optimization is authorized. The stable deliverable is the preserved GPU/full-shape execution plus explicitly guarded opt-in Main MSA path, with experimental ANE builders disabled. Original ANE blockers are numerical propagation, slower complete subgraphs, host packing/copy/dispatch and model loading, runtime-weight compiler/device constraints, and lack of measured broad residency/utilization. These explain the result without proving a universal hardware limitation.

A separately authorized future project could study supported ANE runtime profiling, precision error localization on authentic per-recycle tensors, and architecture-preserving MSA+Pair resident groups with all interleaved operations. It would need its own acceptance plan and permission/budget; none is requested or started here. Existing evidence, failures and source checkpoints stay intact. Final closeout is subject to both independent reviews and exact private publication readback; it must never be labeled original ANE goal PASS.

## Evidence appendix: retained measurements and provenance

### Explicit standalone full-regression argv

Existing repaired scientific venv required. This is documented for separate authorization, not run again during closeout. The reused Cycle6 environment is not a clean dependency reinstall.

```bash
"$PROJECT/.loop/runtime/venv/bin/python" "$PROJECT/scripts/run_macos_validation.py" --label authorized-new-full-regression "$PROJECT/alphafold/common/confidence_test.py" "$PROJECT/alphafold/common/protein_test.py" "$PROJECT/alphafold/common/residue_constants_test.py" "$PROJECT/alphafold/model/all_atom_test.py" "$PROJECT/alphafold/model/base_config_test.py" "$PROJECT/alphafold/model/config_test.py" "$PROJECT/alphafold/model/layer_stack_test.py" "$PROJECT/alphafold/model/lddt_test.py" "$PROJECT/alphafold/model/macos_coreml_msa_test.py" "$PROJECT/alphafold/model/macos_coreml_pair_test.py" "$PROJECT/alphafold/model/macos_coreml_test.py" "$PROJECT/alphafold/model/msa_compaction_test.py" "$PROJECT/alphafold/model/prng_test.py" "$PROJECT/alphafold/model/quat_affine_test.py" "$PROJECT/alphafold/model/tf/protein_features_test.py" "$PROJECT/alphafold/model/tf/shape_helpers_test.py" "$PROJECT/alphafold/notebooks/notebook_utils_test.py" "$PROJECT/alphafold/relax/amber_minimize_test.py" "$PROJECT/alphafold/relax/cleanup_test.py" "$PROJECT/alphafold/relax/relax_test.py" "$PROJECT/alphafold/relax/utils_test.py" "$PROJECT/run_alphafold_test.py" "$PROJECT/scripts/analyze_gfp_structure_test.py" "$PROJECT/scripts/full_model_pair_diagnostic_test.py"
```

### Full-model observations

All times seconds; RSS GiB. Rows labeled paired/adaptive execute diagnostic double paths; they are excluded here. C3 cold includes capture I/O. C1/C2 initial cold includes JAX compilation; other rows separate AOT. Lazy compact preparation remains inside initial compact cold. Preparation is not necessarily pure compiler time.

| Retained report directory | Recycles | Core ML prepare | JAX compile | Cold | Warm | pLDDT | pTM | RSS GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|gfp-c1-r0-s16|0|2.387163|not separated|37.832361|32.554452|92.225441|0.877041|4.254227|
|gfp-c2-r0-s16|0|3.083714|not separated|22.380503|15.006326|92.225441|0.877041|4.558029|
|gfp-c2-r3-s16|3|3.078775|not separated|67.436342|58.541985|95.403898|0.895367|6.130020|
|cycle2-cpu-r0|0|0.000000|7.662883|169.743329|173.343145|92.224971|0.877037|3.102997|
|cycle2-cpu-r3|3|0.000001|14.160951|692.342912|692.556486|95.403621|0.895337|3.901382|
|cycle2-gpu-r0|0|3.325845|4.557335|15.011891|14.725082|92.225441|0.877041|6.065842|
|cycle2-gpu-r3|3|3.211680|7.613483|58.508705|58.589039|95.403898|0.895367|6.510910|
|cycle2-ane-r0|0|50.366308|4.522588|117.971578|179.685885|92.213021|0.877103|7.313705|
|cycle2-ane-r3|3|51.319717|7.651795|625.102843|715.619794|95.403637|0.895444|6.679703|
|cycle3-gpu-r0|0|3.262791|4.529978|16.383050|14.754973|92.225441|0.877041|5.605804|
|cycle3-gpu-r3|3|3.223712|7.633073|59.311248|58.447688|95.403898|0.895367|6.191742|
|cycle4-compact-r0|0|3.211343|4.492621|15.299042|12.700279|92.225441|0.877041|5.332626|
|cycle4-compact-r3|3|3.216489|7.615441|51.936114|48.910722|95.403898|0.895367|6.044144|
|cycle6-pair-reference-r0|0|3.223256|4.568923|16.122834|15.199512|92.225441|0.877041|5.329727|
|cycle6-pair-candidate-r0|0|7.204783|4.560452|15.634049|14.999776|92.227442|0.877037|6.114120|
|cycle6-pair-reference-r3|3|3.237860|7.631785|58.600868|58.544939|95.403898|0.895367|6.395538|
|cycle6-pair-candidate-r3|3|7.435062|7.630406|59.778722|59.429634|95.405167|0.895376|6.452499|

### Complete NCHW subgraph diagnostics

C3 authentic tensors; all times seconds. Main MSA and Pair stage-export variants have a different output contract from existing final-only fused models; these are diagnostics, not equal-contract speed trials. Extra MSA includes all5120 rows. Plans and errors are retained per stage in the referenced JSON. Native failure-string counts belong to the enclosing process, not individual variants.

| Report | Variant | Convert | Compile | Load | Warm median |
|---|---|---:|---:|---:|---:|
|cycle3-extra-all|nchw_runtime|5.839964|0.261805|208.024566|5.020407|
|cycle3-extra-all|nchw_constant|6.046592|0.189334|38.864079|1.370210|
|cycle3-extra-gpu|nchw_runtime|5.808137|0.238924|0.466723|1.159282|
|cycle3-extra-gpu|nchw_constant|6.761253|0.228500|0.478580|1.065053|
|cycle3-extra-ne|nchw_runtime|5.872697|0.227610|174.793192|9.806212|
|cycle3-extra-ne|nchw_constant|6.002334|0.190358|38.912402|1.372283|
|cycle3-msa-all|nchw_runtime|0.697173|0.072235|6.664452|2.742888|
|cycle3-msa-all|nchw_constant|0.710720|0.048028|5.980802|0.411362|
|cycle3-msa-gpu|nchw_runtime|0.691382|0.074629|0.086413|0.323128|
|cycle3-msa-gpu|nchw_constant|0.695837|0.048677|0.052863|0.326226|
|cycle3-msa-ne|nchw_runtime|0.717218|0.057196|6.500316|3.150422|
|cycle3-msa-ne|nchw_constant|0.726792|0.044511|6.049372|0.414935|
|cycle3-pair-all|existing_fused|not separated|not separated|not separated|0.040298|
|cycle3-pair-all|nchw_runtime|0.534087|0.046694|2.890820|0.462643|
|cycle3-pair-all|nchw_constant|0.559532|0.039607|1.858583|0.080378|
|cycle3-pair-gpu|existing_fused|not separated|not separated|not separated|0.038180|
|cycle3-pair-gpu|nchw_runtime|0.535084|0.045659|0.093064|0.064625|
|cycle3-pair-gpu|nchw_constant|0.576246|0.040257|0.043893|0.059197|
|cycle3-pair-ne|existing_fused|not separated|not separated|not separated|0.291190|
|cycle3-pair-ne|nchw_runtime|0.555724|0.058906|2.776412|0.460983|
|cycle3-pair-ne|nchw_constant|0.573321|0.041128|1.856423|0.080674|

### Equal final-output Pair trials

C4 same authentic Pair capture, same final-only output contract; times seconds. Includes complete five stages and residuals. Python feed copies and native transfers are reported separately/in predict respectively; no end-to-end adoption follows.

| Report | Variant | Cold | Warm median | Final relative L2 vs JAX |
|---|---|---:|---:|---:|
|cycle4-pair-final-all|existing_fused|0.095713|0.039999|0.000268|
|cycle4-pair-final-all|nchw_runtime|0.498910|0.451968|0.000391|
|cycle4-pair-final-all|nchw_constant|0.079568|0.072647|0.001274|
|cycle4-pair-final-gpu|existing_fused|0.098405|0.038236|0.000268|
|cycle4-pair-final-gpu|nchw_runtime|0.114132|0.054649|0.000271|
|cycle4-pair-final-gpu|nchw_constant|0.086332|0.050258|0.000274|
|cycle4-pair-final-ne|existing_fused|0.349445|0.293915|0.000394|
|cycle4-pair-final-ne|nchw_runtime|0.510058|0.455345|0.000391|
|cycle4-pair-final-ne|nchw_constant|0.080382|0.071904|0.001274|
|cycle4-pair-final-ne-fp32|existing_fused|0.254712|0.233050|0.000000|
|cycle4-pair-final-ne-fp32|nchw_runtime|0.225528|0.211587|0.000000|
|cycle4-pair-final-ne-fp32|nchw_constant|0.222263|0.207862|0.000002|

### Retained CLI and regression evidence

- `cycle2-full-cli`: full CLI 81.763411s; timings `{"features": 0.007718086242675781, "predict_and_compile_model_3_ptm_pred_0": 69.70468616485596, "process_features_model_3_ptm_pred_0": 0.8364067077636719, "relax_model_3_ptm_pred_0": 5.650496006011963}`; peak RSS 6990757888 bytes; status PASS.
- `cycle3-full-cli`: full CLI 79.429914s; timings `{"features": 0.007748842239379883, "predict_and_compile_model_3_ptm_pred_0": 68.48529195785522, "process_features_model_3_ptm_pred_0": 0.836406946182251, "relax_model_3_ptm_pred_0": 5.630300760269165}`; peak RSS 6832291840 bytes; status PASS.
- `cycle4-compact-cli`: full CLI 75.189438s; timings `{"features": 0.007738828659057617, "predict_and_compile_model_3_ptm_pred_0": 62.13895606994629, "process_features_model_3_ptm_pred_0": 0.8388659954071045, "relax_model_3_ptm_pred_0": 6.5979228019714355}`; peak RSS 6757515264 bytes; status PASS.
- `cycle5-gpu-cli`: full CLI 74.535756s; timings `{"features": 0.007751941680908203, "predict_and_compile_model_3_ptm_pred_0": 63.34497690200806, "process_features_model_3_ptm_pred_0": 0.8338470458984375, "relax_model_3_ptm_pred_0": 5.924549102783203}`; peak RSS 5685493760 bytes; status PASS.
- `cycle6-gpu-cli`: full CLI 73.475306s; timings `{"features": 0.007641792297363281, "predict_and_compile_model_3_ptm_pred_0": 62.48529887199402, "process_features_model_3_ptm_pred_0": 0.8335471153259277, "relax_model_3_ptm_pred_0": 5.588677883148193}`; peak RSS 6703054848 bytes; status PASS.

### Evidence hashes

Runtime evidence is deliberately excluded from Git. This inventory preserves exact identities for the retained task-local artifacts; it does not make artifacts portable or claim independent acceptance. Full native streams, JUnit, failed snapshots and scoped receipts remain alongside these files.

| Task-relative artifact | SHA256 |
|---|---|
|`.loop/.chatgpt-alphafold-ane-gpt-20261130-1348-cycle-1-decision.json`|`c00465b50c2a29845b3aa821eea179e1377986e5f3d562e2c9c10b74a3069bb1`|
|`.loop/.chatgpt-alphafold-ane-gpt-20261130-1348-cycle-1-direction.json`|`51deced0f918f93640e96dd16d5d7faa55367e4e4aa63e31a27049d9ca77bef8`|
|`.loop/.chatgpt-alphafold-ane-gpt-20261130-1348-cycle-2-decision.json`|`10cd96a4d0ed5c5aea0e55e1cceb9fc3c45e5b33920d5b16acc2c6a79f64917a`|
|`.loop/.chatgpt-alphafold-ane-gpt-20261130-1348-cycle-2-direction.json`|`363b2a9907f221b0d2ce8736ff93bfacccb713be9003ffe5e194ede955174acb`|
|`.loop/.chatgpt-alphafold-ane-gpt-20261130-1348-cycle-3-decision.json`|`25172a0856eba7bc550d68d37bdb7c395716dc41ed60f17d6bd0acaf1f919d4e`|
|`.loop/.chatgpt-alphafold-ane-gpt-20261130-1348-cycle-3-direction.json`|`cec817a4d330f3ca0fc938a8bc702e1b2aad42bfcf8225bab5d009a18c384352`|
|`.loop/.chatgpt-alphafold-ane-gpt-20261130-1348-cycle-4-decision.json`|`d9e32148378142fafa910af85433415d1592ecce73787ed1c770788a0659a556`|
|`.loop/.chatgpt-alphafold-ane-gpt-20261130-1348-cycle-4-direction.json`|`d48b6cd1741cf0af162eb50bc50fc270f69c6224ebb1528649af3cd8ed3e6029`|
|`.loop/.chatgpt-alphafold-ane-gpt-20261130-1348-cycle-5-decision.json`|`4c994deb142b15a90cde469f24467b8b5b279feddc287141262a11fd362d4d57`|
|`.loop/.chatgpt-alphafold-ane-gpt-20261130-1348-cycle-5-direction.json`|`16e392d78bf9b8e3fbfc55bc4d91dd5ee20979f5d8ce0d37956ef1336cb589a9`|
|`.loop/.chatgpt-alphafold-ane-gpt-20261130-1348-cycle-6-decision.json`|`7f76d19b81a53f80f54fbbac33f7203d21751f3788518ef1f6beaa7cc4c1e8ac`|
|`.loop/.chatgpt-alphafold-ane-gpt-20261130-1348-cycle-6-direction.json`|`bb7a0d622631955221d9734cf3c80a7ee5e4a33058537ebe0c253d879fd6c676`|
|`.loop/runtime/cycle-1-engineering-report.json`|`6fd3de786143e6d48fb07356b9f0fd61149ca41f6983369e69a490eb9fbd8cff`|
|`.loop/runtime/cycle-2-engineering-report.json`|`6316f47814d927a8e287e51f556fd79fa81610a917ff2b2872a4e584b6b27848`|
|`.loop/runtime/cycle-3-engineering-report.json`|`42a929551a2c650b984b845896dafa6484d6a6b5c059519456b2be1bbed6f938`|
|`.loop/runtime/cycle-4-engineering-report.json`|`cb02913acaf1413866885fbd268eb65b37ed674e980b3e775b44547ac9e0772f`|
|`.loop/runtime/cycle-5-engineering-report.json`|`ca551537b824ac8394757050e478dcea1b8926ed92f21f0ff4fcfbb249d15a10`|
|`.loop/runtime/cycle-6-engineering-report.json`|`fc90efd0406679d9ec29a2997419a3de1846dc5d720cecda979e9dff845b5185`|
|`.loop/runtime/cycle2-binding-repaired-targeted-gate.json`|`d2daf7ca6893bea3bb7b7b2143dc81ac0968b003089906ce25b85d3730cd1335`|
|`.loop/runtime/cycle2-cache-static-generation-gate.json`|`df03ea65384335e6f50ff23040d41dd0ee4fdc381a5ce6cf2eaaa8e137390a4a`|
|`.loop/runtime/cycle2-cache-targeted-env-gate.json`|`9bc70e3d4954a6bc93f184932176e006f5795c4cba455c4045ffec474a64fd7c`|
|`.loop/runtime/cycle2-clustered-candidate-r0-gate.json`|`d93bbd8d27a65f0f2c7502f05cfd20777d831341b86c3cfa44eea12c53d12d68`|
|`.loop/runtime/cycle2-clustered-candidate-r3-gate.json`|`fe1c7bf1c7bee76281695b6046b3bfc7ede8c77a90ae253224746f9c1f39a178`|
|`.loop/runtime/cycle2-evo-equivalence-r0-gate.json`|`5306676a033ed6beac9a032dc0443883d35fd29c8da204b79b0ad86d780b5e10`|
|`.loop/runtime/cycle2-evo-equivalence-r3-gate.json`|`9cbb8d7d76ce0c8ed1d9485b440332675a827924f3dea3e7afe5d278a054c224`|
|`.loop/runtime/cycle2-extra-equivalence-r0-gate.json`|`4eadbb07c138bd7c8a5f422c8fad68b14ac0d47c0aae5614c4007eea03769863`|
|`.loop/runtime/cycle2-extra-equivalence-r3-gate.json`|`a428227b326e9637b4b3e6580ab3c358289f7890af1b16640405dbc373bdf606`|
|`.loop/runtime/cycle2-full-corrected-gate.json`|`3be67339b7fd02f622f31140680211d620bd0eee2b5a531eaf58428251a62130`|
|`.loop/runtime/cycle2-full-local-gate.json`|`21fc272ef6f05305b11df80db4f7e346c273846a7ffbd421cf04447601f9b661`|
|`.loop/runtime/cycle2-publication-validation-gate.json`|`e3cca1de2b4d4650c6f17371b5e70301c7575d4f76ad94e26d6ef31e6edda128`|
|`.loop/runtime/cycle2-recovery-localize-gate.json`|`8bae5b09b7099960e630735fd71e3e39daf915e2edc1e77cd55eaff52d575d83`|
|`.loop/runtime/cycle2-retrace-localize-gate.json`|`7abaf3d8845dfde349269288027f01e452493158b2e03a579eb84d7af0e5ec86`|
|`.loop/runtime/cycle3-full-final-gate.json`|`7e81028259f1ba4c1344cedd7771878b6a711e641e99bb5d2749e3ad97332abb`|
|`.loop/runtime/cycle3-full-local-gate.json`|`77803c9a7648aed5317debf46fd62023dc3ef37526de37c248994db55f1ebcb3`|
|`.loop/runtime/cycle3-gpu-r0-gate.json`|`5efc3c756cdff08cdf8ff7ced41035d3dc87aab0bf86deb0a93507ffd1257e91`|
|`.loop/runtime/cycle3-gpu-r3-gate.json`|`d0513eae8bfc04b2a54dc2f266744cdd504f6bb1f163b791406b92bda8c9436b`|
|`.loop/runtime/cycle3-head-scale-targeted-gate.json`|`ffdc3e9bbe92982e4e2bfa303bcfe9b4ed7ac2ce6026c4a6a755c079386d8bbf`|
|`.loop/runtime/cycle3-msa-targeted-gate.json`|`3d62bd3dbc4faddffefe2574bfb83b9383fd0e906b3f7abff4f184e728ff5592`|
|`.loop/runtime/cycle3-native-targeted-gate.json`|`6f07856a7614760425f8c4d6a14c8f236f301a3d1e35bec032a515acb35b1baf`|
|`.loop/runtime/cycle3-observations-summary.json`|`ff5e98ad54ba20c5ce51bd47bb0fad974a615bc6820ff3168d4be1fe071a3962`|
|`.loop/runtime/cycle3-pair-entry-chain-gate.json`|`8530095b30c4b7270c64cfe2cb918c8b5e6423e4949f81c4234f7de196dccc82`|
|`.loop/runtime/cycle3-pair-entry-input-gate.json`|`a3414ca6d1824ee0eaee933c0281eb9108853e75fc404d845c34943e62832b75`|
|`.loop/runtime/cycle3-pair-targeted-gate.json`|`0bec264f48281601232006c493dc3d25949bfad5ac41b923abd2eec6f7c6099f`|
|`.loop/runtime/cycle3-prior-gate-audit.json`|`839062bbf7ad9f36762a22b0f4070ff3518086356468bd23ab134c7b488b0ee6`|
|`.loop/runtime/cycle3-publication-validation-gate-original.json`|`59211e2606bd8d7909f750c9273ebbb8fe6ec86c377406e8acbe0b39c8a5625d`|
|`.loop/runtime/cycle3-publication-validation-gate.json`|`90a80df62216737a61d5d64cef5b8bfb4c95e6902b79ebd83afe0386a1f6c92d`|
|`.loop/runtime/cycle3-remote-admission-gate.json`|`25d2acf292b3541a917f4cfae858949d75647869eedbfba49ccbcbab813a6c7b`|
|`.loop/runtime/cycle3-remote-input-gate.json`|`c7445fd6909d2ceb4d1a170c95e1c0b335f5980dd6e21dd23f08b982c4d05d7e`|
|`.loop/runtime/cycle3-source-push-gate.json`|`ad002f4f32049102687a243be8981a1011eb7b779da2749cd6beb4f74c58c87f`|
|`.loop/runtime/cycle4-compact-r0-gate.json`|`4972c9910f370e39b16cef598c8acc0fcfd9d32fd336d945ad98d9779d06288c`|
|`.loop/runtime/cycle4-compact-r3-gate.json`|`8fcaca2461260f4bba2e5c83a34a0170ea32ced3ab23b9de8a884b366a3572ad`|
|`.loop/runtime/cycle4-full-local-gate.json`|`aca7952ff9323f6919784d97c4bae533d367a8f021016bc5ef7f233d1e04d653`|
|`.loop/runtime/cycle4-guard-repaired-gate.json`|`65e492e40aa2c12e4f3d85b7789618454406a732dd2bc32262182d0304597162`|
|`.loop/runtime/cycle4-guard-targeted-venv-gate.json`|`e13c4098f29d82dfc7fa6975caa71168d0ad093d134dde7d970f8fd33bd551ff`|
|`.loop/runtime/cycle4-native-mask-gate.json`|`12b9025c3c128247c458a6a43927b826b50b0157707ebbc0aea8fccabfbe55f8`|
|`.loop/runtime/cycle4-pair-admission-gate.json`|`8d459cb7a800cbc5679560f6ee9909f9ec0089bffac46b7ec87bf7b3b46747fc`|
|`.loop/runtime/cycle4-pair-adoption-gate.json`|`d1ad5e3d44e51bffd882092861e87b69147fa614a4c8197e5d7b193658c93407`|
|`.loop/runtime/cycle4-pair-observations.json`|`644f428dc8e50dc9f38aaa048195d4aaa453bf6963a38e94e9321257ea872742`|
|`.loop/runtime/cycle4-paired-r0-gate.json`|`71dc0137a37a5aa0de303db01f2aafab4a987b7d763dffeb97faa61aff0a1d24`|
|`.loop/runtime/cycle4-paired-r3-gate.json`|`e56a8c2f362d9a3d280576edbf9f6c184216c60f7ecb84f5b309cd292d62a2fd`|
|`.loop/runtime/cycle4-publication-validation-gate.json`|`63b5fed63cfe43253d34d2fe6b81c0148bd12e551deb5a8d600288b25a7824a1`|
|`.loop/runtime/cycle4-remote-admission-gate.json`|`904eb57f03c0972e83689da2b8c5fa9a4ce6102d251ec0b45ae4bf7bb21cabe3`|
|`.loop/runtime/cycle4-source-admission-gate.json`|`2c1a6e9068a1432c28be7d48285ce30d5432453a4b6f8955e1b25eeae3d8517b`|
|`.loop/runtime/cycle4-source-push-gate.json`|`3e0d895d2b0c476b1c9ca35b7cc5a22f406d862d7db1eac78ff838a3634c4e5b`|
|`.loop/runtime/cycle5-admission-gate.json`|`3bcbd7dc506d3fc59958c09be5ebbafb843c93381aa1359e83bef9514a29cb7e`|
|`.loop/runtime/cycle5-full-local-gate.json`|`08f048aaad938325a2679b57ae6a9dd56b36cd3ef66182e054e674599cb56165`|
|`.loop/runtime/cycle5-pair-adoption-gate.json`|`c4a0cb65e7a631f68940de0588131fbefb3bbc573b96ffeaed3e4f75dbb4cdd3`|
|`.loop/runtime/cycle5-pair-measurement-gate.json`|`af8d11b42a423b83e76de517c9db3f2310cff4ea16c478d05ce23b7d005c200d`|
|`.loop/runtime/cycle5-pair-measurement-v2-gate.json`|`9d3edbbbf8b586f47d15d84f431eedaf7de0970f09c69ebdbebadd29e0150e7f`|
|`.loop/runtime/cycle5-pair-targeted-gate.json`|`bc7f8271ff7cba32debb59ee3e0d05e2faf82a3b67e1411eec6cf5ab71d29942`|
|`.loop/runtime/cycle5-publication-validation-gate.json`|`77471ef431a8a1b851cc40b32f5105470924be106507a126f2bf67ff4e1a2427`|
|`.loop/runtime/cycle5-remote-admission-gate.json`|`296a51bbdf16297d250b3f29908375465aa6d295261a4a6d82971c05cc626c0f`|
|`.loop/runtime/cycle5-repeatability-gate.json`|`af2d746ecd7947ad25eb9aa64c039219119864d91d92d75aebda47292690aa10`|
|`.loop/runtime/cycle5-selective-failure-gate.json`|`c336ea059bcffc5458ade0289d35f339962ed586c67f943d5e73a5a443869fe5`|
|`.loop/runtime/cycle5-source-admission-gate.json`|`4fe255a9e2da087d5000d7bcf80c3b611919d9bd7155a5eb06e01a618a8d4cca`|
|`.loop/runtime/cycle5-source-push-gate.json`|`04d07468b7c51f9c4834044a2a88908741f09c8292d5ba0160c31ede8622e56b`|
|`.loop/runtime/cycle6-admission-gate.json`|`0664ef657ed88d5b151c66e9e4396b515340248747d7d88e925a581d9400a213`|
|`.loop/runtime/cycle6-full-local-gate.json`|`9b1d501a1f34e67ecc033481c123b6c1a9f5c4faac92e20a0b91246615e894c1`|
|`.loop/runtime/cycle6-harness-source-gate.json`|`83190c0be8fd9e65d5d70d46ebb7c532e3dfafc4481c178fed970f61bb1245d2`|
|`.loop/runtime/cycle6-pair-adoption-gate.json`|`162d74d3c63f70c109456e9fdc2ba5cf681de9df2980016dd7a8aac86f1578a2`|
|`.loop/runtime/cycle6-publication-validation-gate.json`|`8f9ae7cd186c53f7725e563bb48ce91b6e223ba789956d165b42084581c003bb`|
|`.loop/runtime/cycle6-r0-measurement-gate.json`|`ba757c50aa712f08e575ae622652c2e4b3c47119e63c081406c01cd780721af9`|
|`.loop/runtime/cycle6-r3-measurement-gate.json`|`87bc6484c1e26d2af2f31075e0b5c9e972fe2bb8fb0c9f300837440cca822037`|
|`.loop/runtime/cycle6-reference-r0-gate.json`|`cf4ccce70d5ccaf016e628a0bc2cd9ff361f549645f2b2aafdd03c53e62296ff`|
|`.loop/runtime/cycle6-reference-r3-gate.json`|`878b8985bc9f57b7f5512ec1074e4c2d24b6754eb58f8978e97bdb60b833f39c`|
|`.loop/runtime/cycle6-remote-admission-gate.json`|`5de6dd8c5cd488a8704477aaa05d353ea81e83a47ce24a767679e3a54269b8e7`|
|`.loop/runtime/cycle6-resource-gate.json`|`e9b89a980c4b66a875f12df98e2f74f1b5595282ed3914938eaad96ae0aeb726`|
|`.loop/runtime/cycle6-source-admission-gate.json`|`3e5ad2877461a2a1bbf160af8ec717221f43a40386e111e6e94b923bd8dcf3c0`|
|`.loop/runtime/cycle6-source-push-gate.json`|`775214fe1447a5c7d72e101caa9108111ea8cd31e0922c62c75660577d2359f9`|
|`.loop/runtime/cycle6-targeted-final-gate.json`|`2ffcc4fa97234f341f00bef56f20e472938e616d79e55381244c145f4e2cacf1`|
|`.loop/runtime/cycle6-targeted-gate.json`|`06ee7a9b113410c1726903648571308f0980cbeffe830953c6e253e156ceb9c2`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle2-ane-r0/report.json`|`e35f2b281ac82f749e02b37b392e41431bc49f6d2b14aa64d96d570d376c6ca7`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle2-ane-r3/report.json`|`66550cbb8c67bc3590026696a3f34758f356be1755b8d7bb6e9c63a16b5cc892`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle2-cpu-r0/report.json`|`f1caf2ab437c74b62ec0f2510031f7695e3001855bc7095ba70e59b4e1d4726f`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle2-cpu-r3/report.json`|`2c2e49489e7c10597b084387f39b7c621a4bff023547be15d3a1770a72a5cb91`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle2-full-cli/report.json`|`1f608463b62141898251b160bcb6baa0edd71267b927a505cb4da51e233aa2ac`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle2-gpu-r0/report.json`|`0019aaac63ed048f4a3e3a6c7d0f5f7a51438176703e2e114bf27b5e2c91e170`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle2-gpu-r3/report.json`|`bd01b8b51d0d795d5ef0a3014121a7fa83dc705c0f1d86fc317e8e26d1759a29`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle3-full-cli/report.json`|`145c2365c92facfc21707820f0f16bb40b20b8fa2108cb3676d1f130066f1031`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle3-gpu-r0/report.json`|`b94471acde7e05be5755f946023bae8e231dd1fce72de0ac54df6570b82d1ea2`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle3-gpu-r3/report.json`|`30ade1f7c5bf0d95b6c17f45a1758c1a1431bc10b04c6134a6839a0e809029fe`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle4-compact-cli/report.json`|`bb14ea07a3e28c7d83ae921228bf30061d2e76da56c8d53fd3b01938ec47e938`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle4-compact-r0/report.json`|`bdebeec661309eb41b8545ad8a6dbac71bc1727e2a0d5d61e4f79ebba87a723a`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle4-compact-r3/report.json`|`13e34a1d9a3be1dae0e10f09d41aa65ba3100f45e1c9aa82f899723e9470da22`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle5-gpu-cli/report.json`|`447127741c6ff427fb2b3bda5ce8ba159d85ce5a13c3f6f2e1166b6aad17b8a0`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle6-gpu-cli/report.json`|`838a8c0486f61919a0abf4eeb4d0c6eb75418c4a8b63325651f3586dfa4c6962`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle6-pair-candidate-r0/report.json`|`0d6f781434685e0ed64827785ebcf58e2f9323e2e91d15d2860a68474c3094d2`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle6-pair-candidate-r3/report.json`|`48ca38be68f249e52d329cbc39dc6c7af70db8a3c96a6d44c022682148bc323c`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle6-pair-reference-r0/report.json`|`0aaa35ee3439c2089cae946e5dff0c41c01bb2e08453ad6b5fa11816f7fc00bd`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/cycle6-pair-reference-r3/report.json`|`bb4f2f01e178f37d6ca722df517d3a840052f3461b85afa34f05d6a6ff48334f`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/gfp-c1-r0-s16/report.json`|`ddbdfb560fcf7a81199165386db19cce8670e6a95c85fd117dd2a423210feb87`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/gfp-c2-r0-s16/report.json`|`3ce2b9a58d52976b46e050ea447f19ac325cf6c2d4dec3be18122b5428acd004`|
|`.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build/gfp-c2-r3-s16/report.json`|`b86004e3bed9f16f735ac69191c10db98bd0001d9ef0fb4060461c0b889c6b84`|
