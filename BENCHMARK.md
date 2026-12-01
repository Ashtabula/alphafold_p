# Portable AlphaFold2 benchmark

Clone the private repository, enter it, and run `python3 run.py`. The interactive menu selects GPU/NPU and a target. Noninteractive examples:

```sh
python3 run.py --device npu --target gfp
python3 run.py --device gpu --target all
python3 run.py --device npu --target all --fetch-msas
python3 run.py --list
```

No Loop session, runner ID or historical build path is needed on the command line. `npu` means the validated Apple Core ML ANE + GPU + JAX CPU hybrid, not a pure NPU model. On Mac `gpu` means the Core ML CPU_AND_GPU route with JAX CPU for the rest. On Linux/WSL2 `gpu` requires a working single NVIDIA CUDA JAX device. CPU fallback must not be reported as a successful GPU benchmark. Windows-native is not supported by this launcher.

## Assets and first run

The source clone does not contain weights or installed native binaries. The launcher reuses the previous verified Mac installation and scientific assets if they are found in the known sibling historical workspace layout or an explicitly provided `--reuse-root`. It records the selected read-only dependency build in `assets/installation.json`. It does not rebuild, reinstall or alter that installation. If discovery is unavailable, use `--dependency-build` once; the original validated bridge receipts are path-bound and must remain intact. On CUDA use a compatible installed AlphaFold/JAX environment, optionally `--python /path/to/venv/bin/python`. No CUDA installation is performed by this launcher.

The stable bundle is `assets/` (or `--asset-dir`, or `ALPHAFOLD_ASSET_ROOT`). It contains `params/params_model_3_ptm.npz` and `targets/<accession>/target.fasta`, `msa.a3m`, and `manifest.json`. Existing verified data are reused; the launcher validates sequence identity, weight hash, MSA query and aligned width. GFP and T1079 must use their previously accepted exact MSA SHA256 hashes; missing originals are an explicit error, not replaced by a different alignment. The other targets may be acquired once via the public sequence sources and ColabFold MMseqs2 API with `--fetch-msas` (or by accepting the interactive prompt). Successful MSA bytes and hashes are then frozen. Existing manifests are never silently rewritten. `--prepare --target all --fetch-msas` prepares inputs without running inference. If an acquisition or weight lookup fails, provide the original verified assets. The launcher intentionally does not redownload the multi-gigabyte weights archive. Transfer the *same* frozen bundle to other machines; dereference weight symlinks when copying it. Do not regenerate independent alignments for different GPUs.

The fixed targets are GFP (238 aa; prior validated sequence), CASP14 T1079 (505 aa), T1061 (949 aa, monomer chain only), UniProt canonical P11388 TOP2A (1531 aa), and CASP14 T1044 (2180 aa). These are size-bucket representatives, not a claim that DeepMind's published timing table used these exact proteins. Sources: https://predictioncenter.org/casp14/targetlist.cgi and https://www.uniprot.org/uniprotkb/P11388. Exact lengths and hashes are in `scripts/benchmark_assets.py`.

## Timing and comparison

Every target is run in a separate subprocess using `RunModel` and the normal single precomputed A3M data pipeline, official `model_3_ptm`, seed 42, template-free, one ensemble, 3 recycles (4 passes), configured Main512/Extra5120, and subbatch16 (explicit override `--subbatch`). No relaxation. One cold prediction (includes graph preparation/compilation) then `--warm-runs` same-process predictions on the same processed features (default one). RunModel synchronizes JAX results before returning. Core ML compiled models use a fresh target-local cache. The requested backend is not silently relabeled after fallback. No estimate-based memory veto or artificial sequence/MSA truncation is introduced. Large proteins may fail on a particular device.

The primary comparison metric is `warm_prediction_s`, the median of all reported warm samples (one sample is not a statistical study). `cold_prediction_and_compile_s`, `cold_minus_warm_s`, initialization, features, process features, model load, and total wall time are separate. `compilation_time_s` is null because the exact compiler-only contribution cannot be inferred by subtraction. Core ML preparation/stage timings are retained in the JSON runtime records. The published AF2 README A100 reference (https://github.com/google-deepmind/alphafold#alphafold-prediction-speed) excludes MSA/template search and AMBER, 3 recycles: nominal 500/1000/1500/2000 aa = 29/96/280/450 s. It is a reference, not a matched comparison. Compare only identical sequence, MSA, weights, processed feature hash, seed, recycles, subbatch, and clearly recorded precision/backend settings. CUDA stock JAX and Core ML mixed precision are not numerically identical precision paths.

Each run produces `benchmark_results/<timestamp>-<id>-<device>/benchmark.csv`, `benchmark.json`, per-target `report.json`, `worker.json`, `unrelaxed.pdb`, and original stdout/stderr logs. Reports include hardware/software versions, source commit/dirty state, MSA active/actual depth, native calls/placement and reported fallback, cold/warm timing, confidence, and peak process RSS in bytes (divide by 2^30 for GiB). NVIDIA sampled process VRAM uses `nvidia-smi` at approximately one-second intervals, a sampled lower bound, not exact peak device allocation. Actual ANE utilization, internal native fallback and energy remain unmeasured. A hardware-specific power/energy measurement is needed before making efficiency claims.

Actual recoverable resource errors return 75; numerical errors return 65; OS signals retain signed child return codes and map to 128+signal at the terminal. Missing assets produce exit 2; route mismatches and compiler failures are not valid performance results. `all` records each target independently and continues after failed targets; the suite returns the first nonzero status. Do not delete prior evidence or overwrite frozen input manifests.

## Scope

This is an additive benchmark frontend. The previously accepted production inference core is unchanged. Host-specific dependency installation, A3M acquisition, and actual Mac/RTX/A100 inference still require verification on those devices; passing the frontend's unit tests alone is not proof of hardware success.
