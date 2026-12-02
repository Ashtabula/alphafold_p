# Portable AlphaFold2 benchmark

Clone this repository into any directory, enter it, and run `python3 run.py`. The interactive menu selects GPU/NPU and a target. Noninteractive examples:

```sh
python3 run.py --device npu --target gfp
python3 run.py --device gpu --target all
python3 run.py --device npu --target all --fetch-msas
python3 run.py --list
```

No Loop session, runner ID or historical build path is needed on the command line. `npu` means the validated Apple Core ML ANE + GPU + JAX CPU hybrid, not a pure NPU model. On Mac `gpu` means the Core ML CPU_AND_GPU route with JAX CPU for the rest. On Linux/WSL2 `gpu` requires a working single NVIDIA CUDA JAX device. CPU fallback must not be reported as a successful GPU benchmark. Windows-native is not supported by this launcher.

## Installation and clean uninstall

The entry point requires an existing Python 3.8+ only to bootstrap. It does not
install AlphaFold packages into the calling interpreter. A host Python 3.8,
3.10, 3.11, 3.12, 3.13 or 3.14 may start the launcher; the runtime is selected
independently. Apple Silicon uses managed CPython 3.12; Linux/WSL2 NVIDIA CUDA
uses managed CPython 3.11. Native Windows and Intel Mac are not supported.

```sh
python3 run.py                       # auto-install, select target, benchmark
python3 run.py install               # install environment and prepare GFP, no inference
python3 run.py install --target all  # prepare all five target bundles
python3 run.py --device npu --target gfp
python3 run.py --device gpu --target all
python3 run.py --offline --device npu --target gfp
python3 run.py uninstall              # remove owned environment, assets, build/scratch/cache
python3 run.py uninstall --purge-results  # also remove this installer's result directories
```

All managed software, managed Python, uv, dependencies, native build source,
compiled assets, downloaded weights/MSAs, caches, and scratch live under the
checkout's `.alphafold/`. A pinned uv 0.8.22 wheel is checked against its PyPI
SHA256; uv installs the correct Python minor version and an isolated virtual
environment, then installs the platform requirements and runs import and
package-consistency checks. The resolved dependency versions are recorded in
`.alphafold/install/requirements-installed.txt`. A completed environment is
reused, not reinstalled at each run. A changed install recipe requires uninstall
and reinstall; errors are not silently swallowed. No sudo, Homebrew install,
PATH/shell change, or global pip/conda install is performed.

On Mac a fresh install builds both stock (with upstream GIL lifetime repair)
and FP16 NativeMainStack bindings from the pinned coremltools 9.0 source and
committed NativeMainStack include. The two packages are isolated; source, binary
hashes and actual small component smoke tests are recorded. A new local build is
not an archived, biologically validated binary: the actual GFP benchmark must
pass on this host before claiming success. Mac requires Apple Silicon, macOS 15
or newer, an appropriate SDK, and existing Apple Xcode Command Line Tools
(`xcode-select --install` if absent). The launcher does not change system tools.
Linux/WSL2 requires a functioning compatible NVIDIA host driver; CUDA 12 runtime
libraries are installed into the managed environment via JAX wheels. The driver
is not installed/uninstalled by this project. No CUDA or ANE success is asserted
merely from an import test.

Default assets live in `.alphafold/assets/` (or the user-specified `--asset-dir`
or `ALPHAFOLD_ASSET_ROOT`). Verified model weights and MSAs are reused from the
checkout or an explicit `--reuse-root /path/to/assets` (also supported via
`ALPHAFOLD_REUSE_ROOT`). The launcher does not search parent workspaces or mounted
volumes automatically. If weights are missing, download the pinned official parameter
archive, verify SHA256, extract only `params_model_3_ptm.npz`, check its hash, and
remove the verified download archive. Missing authentic sequence/MSA data are
acquired on first use and frozen in a manifest. For GFP/T1079, prefer archived
exact MSA bytes; a newly acquired valid alignment records `archived_msa_match`
false if different and cannot be compared to the historical reference as though
it were identical. No artificial MSA is generated. `--offline` prevents network
acquisition; missing assets/installations produce a real nonzero error. Existing
manifests are not overwritten. Transfer the same frozen asset bundle to other
machines (dereference weight symlinks) for matched cross-device comparisons.

A normal uninstall deletes only an ownership-marked `.alphafold/` in the current
checkout and the chemistry-data link it created. It does not follow external
asset symlinks, remove the repository, existing user assets, external Python
installations, system tools, or other workspaces. Reports/PDB/logs in
`benchmark_results/` are preserved by default. `--purge-results` deletes only
result directories bearing this checkout's generated ownership marker; it does
not remove pre-existing unmarked results. An active checkout operation is locked
against simultaneous uninstall. Apple/driver-managed internal caches outside
project control cannot all be removed or attributed by this installer.

Explicit legacy `--dependency-build` (Mac) or `--python` (CUDA) overrides remain
available for an existing external installation and are not the default. They
are never uninstalled. On Mac the legacy bridge retains its existing exact
historical receipt/binary checks. No Loop session is required.

The fixed targets are GFP (238 aa; prior validated sequence), CASP14 T1079 (505 aa), T1061 (949 aa, monomer chain only), UniProt canonical P11388 TOP2A (1531 aa), and CASP14 T1044 (2180 aa). These are size-bucket representatives, not a claim that DeepMind's published timing table used these exact proteins. Sources: https://predictioncenter.org/casp14/targetlist.cgi and https://www.uniprot.org/uniprotkb/P11388. Exact lengths and hashes are in `scripts/benchmark_assets.py`.

## Timing and comparison

Every target is run in a separate subprocess using `RunModel` and the normal single precomputed A3M data pipeline, official `model_3_ptm`, seed 42, template-free, one ensemble, 3 recycles (4 passes), configured Main512/Extra5120, and subbatch16 (explicit override `--subbatch`). No relaxation. One cold prediction (includes graph preparation/compilation) then `--warm-runs` same-process predictions on the same processed features (default one). RunModel synchronizes JAX results before returning. Core ML compiled models use a fresh target-local cache under `.alphafold/scratch/`, removable by uninstall. The requested backend is not silently relabeled after fallback. No estimate-based memory veto or artificial sequence/MSA truncation is introduced. Large proteins may fail on a particular device.

The primary comparison metric is `warm_prediction_s`, the median of all reported warm samples (one sample is not a statistical study). `cold_prediction_and_compile_s`, `cold_minus_warm_s`, initialization, features, process features, model load, and total wall time are separate. `compilation_time_s` is null because the exact compiler-only contribution cannot be inferred by subtraction. Core ML preparation/stage timings are retained in the JSON runtime records. The published AF2 README A100 reference (https://github.com/google-deepmind/alphafold#alphafold-prediction-speed) excludes MSA/template search and AMBER, 3 recycles: nominal 500/1000/1500/2000 aa = 29/96/280/450 s. It is a reference, not a matched comparison. Compare only identical sequence, MSA, weights, processed feature hash, seed, recycles, subbatch, and clearly recorded precision/backend settings. CUDA stock JAX and Core ML mixed precision are not numerically identical precision paths.

Each run produces `benchmark_results/<timestamp>-<id>-<device>/benchmark.csv`, `benchmark.json`, per-target `report.json`, `worker.json`, `unrelaxed.pdb`, and original stdout/stderr logs. Reports include hardware/software versions, source commit/dirty state, MSA active/actual depth, native calls/placement and reported fallback, cold/warm timing, confidence, and peak process RSS in bytes (divide by 2^30 for GiB). NVIDIA sampled process VRAM uses `nvidia-smi` at approximately one-second intervals, a sampled lower bound, not exact peak device allocation. Actual ANE utilization, internal native fallback and energy remain unmeasured. A hardware-specific power/energy measurement is needed before making efficiency claims.

Actual recoverable resource errors return 75; numerical errors return 65; OS signals retain signed child return codes and map to 128+signal at the terminal. Missing assets produce exit 2; route mismatches and compiler failures are not valid performance results. `all` records each target independently and continues after failed targets; the suite returns the first nonzero status. Do not delete prior evidence or overwrite frozen input manifests.

## Scope

This is an additive benchmark frontend. The previously accepted production inference core is unchanged. The installer automates host-specific dependency installation and A3M acquisition. Actual first-install native builds and CUDA/ANE inference require verification on their respective hosts; offline launcher/uninstall unit tests are not hardware acceptance.

## Distribution and privacy

The managed launcher does not require a particular repository owner, name, or
Git remote. A source-only snapshot can be installed in an independently named
checkout. Keep LICENSE, upstream notices, and citation information. Never
publish local installation directories, model assets, logs, result directories,
legacy local configuration, or prior internal Git history. Before sharing a
benchmark report or asset manifest, review machine-local paths and service
receipts. Fresh installation and accelerator inference remain host-specific
acceptance steps; a successful source audit is not a hardware benchmark.
