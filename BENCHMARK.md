# Portable AlphaFold2 benchmark

Clone this repository into any directory, enter it, and run `python3 run.py`. Without arguments, the launcher automatically selects NPU hybrid on macOS or CUDA GPU on Linux/WSL, runs all five fixed public targets, and acquires missing public MSAs without prompts. Verified existing assets are reused. Optional overrides:

```sh
python3 run.py --device npu --target gfp
python3 run.py --device gpu --target all
python3 run.py --device npu --target all --no-fetch-msas
python3 run.py --list
```

No Loop session, runner ID or historical build path is needed on the command line. `npu` means the validated Apple Core ML ANE + GPU + JAX CPU hybrid, not a pure NPU model. On Mac `gpu` means the Core ML CPU_AND_GPU route with JAX CPU for the rest. On Linux/WSL2 `gpu` requires a working single NVIDIA CUDA JAX device. CPU fallback must not be reported as a successful GPU benchmark. Windows-native is not supported by this launcher.

## Assets and first run

The source clone contains no weights, interpreter or installed native binary.
`run.py` provisions a compatible interpreter and hash-locked environment in
`.alphafold/`, builds both Core ML bridges from pinned source/patch inputs on
Mac, checks their source/build/binary/wrapper integrity, and runs real native
smokes. Existing system Python is only a read-only base when compatible; a
mismatched caller acquires the pinned portable distribution. Explicit package,
compiler and pip scratch paths are clone-local. The compiler/SDK and NVIDIA
driver remain external. Installation and uninstall hold a clone-specific lock
through child execution. `python3 run.py --install-only` validates software
without downloading the large parameter archive. CUDA runtime acceptance is
not claimed without an actual NVIDIA run.

The default asset bundle is `.alphafold/assets/`. An explicit `--asset-dir`
selects a writable bundle outside installer ownership; uninstall preserves it.
`--reuse-root /path/to/bundle` imports existing verified inputs read-only
(weights may be linked, alignments are copied). Bundles contain
`params/params_model_3_ptm.npz` and `targets/<accession>/target.fasta`, `msa.a3m`
and `manifest.json`. Missing weights trigger the official parameter archive
download, verified against its archive hash before bounded member extraction
and verification of the distinct required model hash. Partial downloads remain
for retries; exact verified local weights avoid the large download. Chemistry
data are acquired from a fixed revision with the original required hash.

Historical GFP and T1079 MSA hashes remain pinned. If those bytes cannot be
imported, the automatic benchmark permits a newly acquired public ColabFold
dataset (`--fetch-msas` is the explicit equivalent). Its date/service/ticket/archive hash and
frozen alignment hash are recorded separately; it must not be compared as the
historical dataset. With `--no-fetch-msas`, missing alignments are an error. No private
sequence is submitted: this launcher uses only the five fixed public targets.
`--prepare --target all --fetch-msas` prepares inputs without inference after
software installation. Transfer the same frozen bundle to CUDA machines,
dereferencing weight links when copying. Compare only identical sequence,
alignment, processed-feature and weight hashes.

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

## Scope

The installer lifecycle and small native smoke tests are separate from full
biological acceptance. Actual root-workflow GFP NPU/GPU comparison, remote
fresh-clone installation/run/uninstall, and NVIDIA runtime results must be
reported separately when performed. Historical timings are not results for a
new dependency lock, dataset profile or environment.
