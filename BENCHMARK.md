# Portable AlphaFold2 benchmark

From a new source checkout, run `python3 run.py` to provision missing software
and verified model weights and immediately benchmark. With no options,
macOS runs GPU and Hybrid serially for each target; Linux/WSL runs CUDA GPU.
All five fixed public targets run without prompts. Verified installations and
weights are reused. Optional overrides:

```sh
python3 run.py --reuse-root /path/to/verified-input-bundle
python3 run.py --device npu --target gfp --warm-runs 1
python3 run.py --device gpu --target all
python3 run.py --list
```

No Loop session, runner ID or historical build path is needed on the command line. `npu` means the validated Apple Core ML ANE + GPU + JAX CPU hybrid, not a pure NPU model. On Mac `gpu` means the Core ML CPU_AND_GPU route with JAX CPU for the rest. On Linux/WSL2 `gpu` requires a working single NVIDIA CUDA JAX device. CPU fallback must not be reported as a successful GPU benchmark. Windows-native is not supported by this launcher.

Select `gfp`, `500`, `1000`, `1500`, `2000` or `all` with `--target`.
The GFP command above runs one cold prediction and one warm prediction.
Explicit `--device npu` and `--device gpu` runs have no separate baseline.
On Mac, `--device both` runs and compares the two backends.

## Assets and first run

The source clone includes every benchmark FASTA and its compressed A3M under
[`benchmark_inputs/`](benchmark_inputs/README.md). The launcher verifies the
fixed sequence identity, FASTA and alignment hashes, and the A3M row count and
width while unpacking or reusing each dataset. The extracted files live under
`bundled_targets/` inside the asset directory. Existing local alignments are
preserved separately. The benchmark has no public MSA submission or download
step. Archived GFP and T1079 use their original pinned MSA bytes. The three
larger targets use separately pinned datasets, described by their manifests.
Compare only identical sequence, alignment, processed-feature and weight hashes.

The first ordinary run provisions a compatible interpreter and a
hash-locked environment in `.alphafold/`. On Mac it builds and checks both Core
ML bridges and runs native smokes. The compiler/SDK and NVIDIA driver remain
external. `--install-only` validates software without downloading model weights.

The default asset directory is `.alphafold/assets/`. `--asset-dir` chooses a
writable external directory that uninstall preserves. `--reuse-root` accepts
`params/params_model_3_ptm.npz` and reuses it only after hashing. If no verified
weights are available, the launcher downloads the official archive and checks
the archive and model-member hashes separately. Verified reusable weights are
copied into the asset directory rather than symlinked to the source. Optional
`--prepare` provisions without prediction; it is not required before a run.

`python3 uninstall.py` removes `.alphafold/` software, interpreter, builds,
owned downloads, caches and temporary state. It preserves `benchmark_results/`,
external assets, source and Git metadata. Use `--dry-run` for paths/sizes or
`--purge-results` to additionally remove only marked results from this clone.
Corrupt ownership or unsafe symlinks cause refusal, and active use blocks
uninstall. OS-managed Core ML caches are disclosed and remain untouched.

The fixed targets are GFP (238 aa; prior validated sequence), CASP14 T1079 (505 aa), T1061 (949 aa, monomer chain only), UniProt canonical P11388 TOP2A (1531 aa), and CASP14 T1044 (2180 aa). These are size-bucket representatives, not a claim that DeepMind's published timing table used these exact proteins. Sources: https://predictioncenter.org/casp14/targetlist.cgi and https://www.uniprot.org/uniprotkb/P11388. Exact lengths and hashes are in `scripts/benchmark_assets.py`.

## Timing and comparison

Every target is run in a separate subprocess using `RunModel` and the normal single precomputed A3M data pipeline, official `model_3_ptm`, seed 42, template-free, one ensemble, 3 recycles (4 passes), configured Main512/Extra5120, and subbatch16 (explicit override `--subbatch`). No relaxation. One cold prediction (includes graph preparation/compilation) then `--warm-runs` same-process predictions on the same processed features (default one). RunModel synchronizes JAX results before returning. Core ML compiled models use a fresh target-local cache. The requested backend is not silently relabeled after fallback. No estimate-based memory veto or artificial sequence/MSA truncation is introduced. Large proteins may fail on a particular device.

The primary comparison metric is `warm_prediction_s`, the median of all reported warm samples (one sample is not a statistical study). `cold_prediction_and_compile_s`, `cold_minus_warm_s`, initialization, features, process features, model load, and total wall time are separate. `compilation_time_s` is null because the exact compiler-only contribution cannot be inferred by subtraction. Core ML preparation/stage timings are retained in the JSON runtime records. The published AF2 README A100 reference (https://github.com/google-deepmind/alphafold#alphafold-prediction-speed) excludes MSA/template search and AMBER, 3 recycles: nominal 500/1000/1500/2000 aa = 29/96/280/450 s. It is a reference, not a matched comparison. Compare only identical sequence, MSA, weights, processed feature hash, seed, recycles, subbatch, and clearly recorded precision/backend settings. CUDA stock JAX and Core ML mixed precision are not numerically identical precision paths.

Each run produces `benchmark_results/<timestamp>-<id>-<device>/benchmark.csv`, `benchmark.json`, per-target `report.json`, `worker.json`, `unrelaxed.pdb`, and original stdout/stderr logs. Reports include hardware/software versions, source commit/dirty state, MSA active/actual depth, native calls/placement and reported fallback, cold/warm timing, confidence, and peak process RSS in bytes (divide by 2^30 for GiB). NVIDIA sampled process VRAM uses `nvidia-smi` at approximately one-second intervals, a sampled lower bound, not exact peak device allocation. Actual ANE utilization, internal native fallback and energy remain unmeasured. A hardware-specific power/energy measurement is needed before making efficiency claims.

Actual recoverable resource errors return 75; numerical errors return 65; OS signals retain signed child return codes and map to 128+signal at the terminal. Missing assets produce exit 2; route mismatches and compiler failures are not valid performance results. `all` records each target independently and continues after failed targets; the suite returns the first nonzero status. Do not delete prior evidence or overwrite frozen input manifests.

For a Mac dual-backend suite, results are under `benchmark_results/<id>-both/{gpu,npu}/<target>/`; the suite root contains the combined CSV/JSON and incremental `comparison.json`. The existing per-target replay bundle format is unchanged. Comparisons require successful routes, matching manifest identities and verified artifacts; metrics do not imply a scientific PASS. Comparison errors are recorded separately and do not determine the inference exit code; scientific acceptance is deferred to Colab replay. A failed target is recorded and the other targets/backends continue. Each worker emits a 15-second heartbeat and writes `progress.json` with observed progress, phase, elapsed time, RSS and system swap. Cycle 5's stage_progress.jsonl, stage timings, storage/swap telemetry and pred_metrics.npz are also retained. The display preserves original logs and never fabricates per-layer progress for fused native stacks or CUDA. ANE utilization remains unmeasured.

## Scope

The installer lifecycle and small native smoke tests are separate from full
biological acceptance. Actual root-workflow GFP NPU/GPU comparison, remote
fresh-clone installation/run/uninstall, and NVIDIA runtime results must be
reported separately when performed. Historical timings are not results for a
new dependency lock, dataset profile or environment.

## Cross-platform replay (Mac, A100, T4)

Mac benchmark runs now export a per-target `replay_bundle/` before prediction:
`processed_features.npz`, `model_config.json`, and a hash-bound `manifest.json`.
Completed cold and last warm predictions additionally export `prediction_cold.npz`
and `prediction_warm.npz` (unrounded atom positions, masks, residue identities,
pLDDT, PAE and pTM). Exports are outside measured prediction time and can add
substantial disk/time overhead. Failed predictions can retain an input-only bundle.
Keep the original parent `report.json` with each bundle for Mac timing and route
verification. Historical results lacking arrays cannot be reconstructed from
their hashes or PDB alone.

Copy a completed Mac benchmark run to a Drive data folder. Open the canonical
[AlphaFold_CUDA_Replay notebook](notebooks/AlphaFold_CUDA_Replay.ipynb), select an
A100 or T4 Colab runtime, set the input path and run it. If a private source
checkout is required, supply the read-only GitHub token using Colab Secrets
(`GITHUB_TOKEN`); never put credentials in notebook code. The notebook uses the
project's Linux dependency provisioning and pinned official AlphaFold2 source
(`c77e5d2a8961d1a353632c462914ff0a32a950f6`), verifies the weight and exact
processed feature hashes, and calls stock `RunModel.predict` directly without
MSA search or feature preprocessing. It records actual CUDA device, software
versions, cold and warm prediction times and reuses only hash-verified matching
GPU references. Run it separately on the other GPU type to accumulate A100/T4
comparisons. Colab does not guarantee either GPU's availability or sufficient
memory; failed targets retain logs and are not counted as valid timings.

The comparison output includes C-alpha Kabsch RMSD, name-matched all-atom RMSD
under the C-alpha alignment (not symmetry corrected), TM-align scores if
tmtools is available, C-alpha lDDT, per-residue pLDDT errors, PAE errors, pTM
difference and timing ratios. The notebook additionally compares matching
A100/T4 reference results directly, without repeating inference. Input,
model, seed and timing protocol identity are checked; environment differences
are disclosed. No Amber relaxation is used. The GPU reference is a numerical
comparison, not an experimental structural ground truth.

This addition has source/readback verification; physical Mac and Colab A100/T4
execution and cross-platform numerical acceptance require separate runtime
evidence.
