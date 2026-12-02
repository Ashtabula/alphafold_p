# AlphaFold 2 Native Apple Silicon macOS Port

These are historical observations on the original validation host, not a hardware limit or fresh-install qualification. For the current portable launcher and managed environment, see [BENCHMARK.md](../BENCHMARK.md).

## 1. Port Summary (Preserving Original Architecture & Pretrained Weights)

This port enables native execution of DeepMind AlphaFold 2 on Apple Silicon macOS (arm64, tested on Apple M4 with 16 GB unified memory and macOS 27.0 / Python 3.12.16) without CUDA or Linux-only assumptions, while preserving the exact Haiku model architecture and official pretrained parameter format (`params_model_*.npz`):

1. **Removed Linux-only `os.sched_getaffinity` assumption**: `run_alphafold.py` uses `_get_available_cpu_count()`, falling back to `os.cpu_count() or 1` on macOS/BSD.
2. **Removed hardcoded OpenMM `"CUDA"` platform assumption**: `alphafold/relax/amber_minimize.py` uses `select_openmm_platform(use_gpu)`, selecting `"CUDA"` -> `"Metal"` -> `"OpenCL"` -> `"CPU"` based on registered OpenMM platforms. On Apple M4, OpenMM 8.6.1 registers `["Reference", "CPU", "OpenCL"]`, so `use_gpu=True` selects `"OpenCL"` and `use_gpu=False` selects `"CPU"`.
3. **macOS-compatible dependency metadata**: Updated `pyproject.toml` with platform markers (excluding `openmm[cuda12]` and Linux-only `tensorflow-cpu` on `darwin`) and added `requirements-macos.txt` and `scripts/setup_macos_env.py` (which also fetches `alphafold/common/stereo_chemical_props.txt`).
4. **Headless macOS Matplotlib safety**: `conftest.py` defaults `MPLBACKEND=Agg` on `darwin` when unset, preventing macOS WindowServer XPC hangs during headless test runs.
5. **Core ML / ANE / GPU subgraph acceleration & hybrid runtime**: `alphafold/model/macos_coreml.py` translates exact AlphaFold 2 Haiku weights into 4D NCHW Core ML `mlprogram` subgraphs (`Transition`, `TriangleMultiplication` outgoing & incoming, `MSARowAttentionWithPairBias`, `TriangleAttention`, StructureModule `FoldIteration` transition MLP, and IPA linear projections), inspects actual hardware placement via Apple `MLComputePlan`, and integrates into `RunModel` (`alphafold/model/model.py`, `modules.py`, `folding.py`, `layer_stack.py`) via `jax.pure_callback` with automatic JAX CPU fallback.
6. **Executable 16 GB Mac mini inference path**: `run_alphafold.py` and `alphafold/data/pipeline.py` now support:
   - `--sequential_model_loading=true` (default on `darwin`): loads, predicts, and immediately releases (`close()` + `gc.collect()`) one model at a time instead of holding all 5 models in RAM simultaneously.
   - `--use_precomputed_msas=true --use_templates=false`: runs directly from precomputed MSA files (`msa.a3m` or standard `uniref90_hits.sto`/`mgnify_hits.sto`/`small_bfd_hits.sto`/`bfd_uniref_hits.a3m`) without requiring 600 GB+ local databases or all 6 external MSA binaries.
   - `--subbatch_size`, `--use_coreml`, `--coreml_precision`, `--coreml_compute_units`, and `--models_to_run`.

## 2. Reproducible Native Environment & `jax-metal` Compatibility Status

```bash
python3 run.py install
```

Key verified package versions on macOS arm64 (Python 3.12.16):
- `jax==0.4.38` / `jaxlib==0.4.38` (`TFRT_CPU_0`)
- `dm-haiku==0.0.17`
- `numpy==1.26.4`
- `coremltools==9.0`
- `openmm==8.6.1` (`Reference`, `CPU`, `OpenCL`)
- `pdbfixer==1.12.0`
- `tensorflow==2.18.1` (CPU)
- `biopython==1.88`, `pytest==8.4.2`, `psutil==7.2.2`

**`jax-metal` compatibility status (factual)**: `jax-metal` is **not** installed or enabled in this environment. Apple's `jax-metal` PJRT plugin is tightly pinned to older `jax`/`jaxlib` releases (incompatible with `jax==0.4.38` on Python 3.12) and lacks complete, numerically stable support for AlphaFold 2's full XLA op set (e.g., `int64`, complex/triangular ops, and `lax.scan` control flow). Accordingly, this port uses native arm64 JAX CPU (`TFRT_CPU_0`, utilizing Apple AMX/Accelerate) as the reliable baseline and evaluates/integrates Core ML (`MLProgram` on ANE/GPU) for targeted subgraphs with automatic JAX CPU fallback.

## 3. GFP-Scale Synthetic Benchmarks (`N_res=256, N_seq=128`)

All Cycle 2 benchmarks used **synthetic random features and weights only** — no real protein sequence, no GFP sequence, and no database download. Run via:

```bash
<venv>/bin/python scripts/benchmark_macos_gfp_scale.py --num-res 256 --num-seq 128 --evoformer-blocks 48 --num-recycle 0 --iters 3
```

### 3.1 Extended Core ML / ANE / GPU Component Subgraphs (`N_res=256, N_seq=128`)

Measured on Apple M4 (16 GB unified memory), full JSON in `.loop/runtime/macos_gfp_scale_benchmark.json`:

- **Pair Transition (`c_z=128`, 4D NCHW `1x1` conv)**:
  - JAX CPU (`fp32`): `48.453 ms`
  - Core ML `fp16_ALL`: `6.150 ms` (**7.88x** over JAX CPU), `MLComputePlan` confirmed **100%** `MLNeuralEngineComputeDevice` (`6/6` compute ops, `device_cost_share=1.0`), `rel_l2_err=7.11e-4`, `cosine_sim=0.9999998`.
  - Core ML `fp16_CPU_AND_GPU`: `9.203 ms` (`100%` GPU); `fp32_ALL`: `11.456 ms` (`100%` GPU, `max_abs_diff=4.29e-6`).
- **TriangleMultiplication Outgoing (`ikc,jkc->ijc`, 4D NCHW)**:
  - JAX CPU (`fp32`): `154.188 ms`
  - Core ML `fp16_CPU_AND_GPU`: `9.340 ms` (**16.51x** over JAX CPU, `100%` `MLGPUComputeDevice`, `rel_l2_err=7.25e-4`).
  - Core ML `fp16_CPU_AND_NE`: `9.847 ms` (**15.66x** over JAX CPU), `MLComputePlan` confirmed **100%** `MLNeuralEngineComputeDevice` (`18/18` ops, `rel_l2_err=2.94e-3`).
- **TriangleMultiplication Incoming (`kjc,kic->ijc`, 4D NCHW)**:
  - JAX CPU (`fp32`): `118.147 ms`
  - Core ML `fp16_CPU_AND_GPU`: `9.420 ms` (**12.54x** over JAX CPU, `100%` `MLGPUComputeDevice`, `rel_l2_err=7.26e-4`).
  - Core ML `fp16_CPU_AND_NE`: `9.926 ms` (**11.90x** over JAX CPU), `MLComputePlan` confirmed **100%** `MLNeuralEngineComputeDevice` (`18/18` ops, `rel_l2_err=2.95e-3`).
- **MSARowAttentionWithPairBias (4D NCHW, replacing Cycle 1's 3D ANE-failing layout)**:
  - JAX CPU (`fp32`): `169.173 ms`
  - Core ML `fp16_ALL` / `fp16_CPU_AND_NE`: `32.142 ms` (**5.26x** over JAX CPU), `MLComputePlan` confirmed **100%** `MLNeuralEngineComputeDevice` (`87/87` compute ops, `device_cost_share=1.0`, `rel_l2_err=7.96e-3`, `cosine_sim=0.999969`).
  - Core ML `fp16_CPU_AND_GPU`: `20.787 ms` (**8.14x** over JAX CPU, `100%` `MLGPUComputeDevice`, `rel_l2_err=9.77e-4`).
- **TriangleAttention Starting Node (4D NCHW)**:
  - JAX CPU (`fp32`): `140.132 ms`
  - Core ML `fp16_CPU_AND_NE`: `30.115 ms` (**4.65x** over JAX CPU), `MLComputePlan` confirmed **100%** `MLNeuralEngineComputeDevice` (`53/53` compute ops, `rel_l2_err=7.30e-3`).
  - Core ML `fp16_CPU_AND_GPU`: `16.127 ms` (**8.69x** over JAX CPU, `100%` `MLGPUComputeDevice`, `rel_l2_err=9.95e-4`).
- **StructureModule FoldIteration Transition MLP (4D NCHW)**:
  - JAX CPU (`fp32`): `0.831 ms`
  - Core ML `fp16_ALL`: `0.177 ms` (**4.69x** over JAX CPU), `MLComputePlan` confirmed **100%** `MLNeuralEngineComputeDevice` (`9/9` compute ops, `rel_l2_err=6.56e-4`).
- **StructureModule IPA Projections (4D NCHW)**:
  - JAX CPU (`fp32`): `1.826 ms`
  - Core ML `fp16_ALL`: `1.664 ms` (**1.10x** over JAX CPU), `MLComputePlan` confirmed **100%** `MLNeuralEngineComputeDevice` (`6/6` compute ops, `rel_l2_err=3.67e-4`).

### 3.2 Full 48-Block `RunModel` Isolated Fresh-Subprocess Comparison (`N_res=256, N_seq=128`)

Each configuration ran in a **fresh isolated subprocess** (`model_3`, `evoformer_num_block=48`, `extra_msa_stack_num_block=4`, `structure_module.num_layer=8`, `num_recycle=0`) so `ru_maxrss` is unconfounded:

- **Unoptimized Mac baseline (`subbatch_size=4`, JAX CPU)**:
  - `predict_and_compile_s`: `101.398 s`, `predict_warm_s`: `97.301 s`
  - Isolated peak RSS: **`2,849.61 MB` (~2.78 GiB)** — well within 16 GB unified memory.
- **Optimized Mac JAX CPU (`subbatch_size=16`, JAX CPU)**:
  - `predict_and_compile_s`: `94.640 s`, `predict_warm_s`: `89.980 s` (**1.08x** speedup over baseline)
  - Isolated peak RSS: **`2,873.97 MB` (~2.81 GiB)**
  - Parity vs baseline: `max_abs_diff=0.0`, `rel_l2_err=0.0` (exact).
- **Optimized Mac Core ML/ANE-GPU Hybrid (`subbatch_size=16`, `use_coreml=True`, `fp16`, `ALL`, 145 compiled subgraphs)**:
  - `predict_and_compile_s`: `133.448 s` (includes `52.214 s` one-time compilation of 145 Core ML models), `predict_warm_s`: `116.739 s`
  - Isolated peak RSS: **`3,592.39 MB` (~3.51 GiB)** — well within 16 GB unified memory.
  - Parity vs baseline: `plddt max_abs_diff=0.0`, `final_atom_positions max_abs_diff=5.04e-3`, `rel_l2_err=3.09e-4`, `cosine_sim=0.99999995`.
  - **Empirical trade-off note**: Loading 145 distinct per-layer ANE models simultaneously triggers macOS ANE E5 bundle cache thrashing (`ANE model load has failed for on-device compiled macho. Must re-compile the E5 bundle`) plus 288 host-side `jax.pure_callback` tensor copies per pass. Therefore, `--subbatch_size=16 --sequential_model_loading=true` on JAX CPU is the fastest end-to-end default (`89.98 s` / `2.81 GiB`), while `--use_coreml=true` remains available as a verified hybrid option.
  - **Temporary storage note**: Even with build output and `TMPDIR` on an external workspace volume, `coremltools` internally writes compiled `.mlmodelc` directories under `/var/folders/.../T/tmp*.mlmodelc` on `/` (root `/` free space dipped by ~1.73 GiB during the 145-model hybrid run and recovered to `14.09 GiB` upon process exit).

## 4. MSA & Pretrained Parameter Prerequisites (Feasible 16 GB Mac mini Inference Path)

Full AlphaFold 2 genetic databases (`full_dbs`, ~2.6 TB) and `reduced_dbs` (~600 GB) are not downloaded prior to owner approval. For feasible end-to-end single-protein folding (such as GFP ~238 aa) on a 16 GB Mac mini:

1. **Official Pretrained Weights (~3.5 GB compressed, ~5.3 GB extracted)**:
   - Source: `https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar`
   - Required files under `<data_dir>/params/`: `params_model_1.npz` .. `params_model_5.npz` (or `params_model_*_ptm.npz`).
2. **Precomputed MSA + Template-Optional Execution**:
   - Place precomputed MSA file (`<output_dir>/<target>/msas/msa.a3m` or standard `uniref90_hits.sto`/`mgnify_hits.sto`/`small_bfd_hits.sto`) and run:
   ```bash
   <venv>/bin/python run_alphafold.py \
     --fasta_paths=<target.fasta> \
     --output_dir=<output_dir> \
     --data_dir=<params_parent_dir> \
     --model_preset=monomer_ptm \
     --models_to_run=model_3_ptm,model_4_ptm,model_5_ptm \
     --use_precomputed_msas=true \
     --use_templates=false \
     --sequential_model_loading=true \
     --subbatch_size=16 \
     --use_gpu_relax=false
   ```
   - `XLA_PYTHON_CLIENT_PREALLOCATE=false` is recommended so JAX releases intermediate buffers cleanly across sequential models within 16 GB unified memory.

## 5. Genuine Pretrained GFP (238 aa) Folding & 2-Model Parameterized Core ML GPU Acceleration

### 5.1 Genuine Pretrained GFP Folding (`model_3_ptm`, 341-seq ColabFold MSA, Template-Free)

Using official AlphaFold 2 pretrained weights (`alphafold_params_2022-12-06.tar`, SHA256 `36d4b0220f3c735f3296d301152b738c9776d16981d054845a68a1370b26cfe3`) and a 353-sequence (341 deduplicated) ColabFold MMseqs2 MSA on Apple M4 (16 GB unified memory):

- **Full 4-recycle (`num_recycle=3`) JAX CPU (`subbatch_size=16`, OpenMM CPU AMBER relaxation)**:
  - `predict_and_compile`: `653.126 s`, `relax`: `5.820 s` (`0` residue violations), peak RSS: `4,432.45 MiB` (~4.33 GiB).
  - Quality: mean pLDDT `95.403` (median `98.095`, core 6–229 mean `97.434`, `92.44% > 90`), exact **11-strand β-barrel** detected with chromophore `S65-Y66-G67` inside barrel interior (`2.898 Å` from barrel centroid vs `14.014 Å` mean barrel radius).
  - Experimental crystal reference comparisons:
    - `1GFL` (chain A, 230/238 aligned, `99.13%` identity, `96.64%` coverage): C-alpha RMSD **`0.4712 Å`** (core 6–229: `0.3850 Å`), TM-score **`0.9603`** (norm pred) / **`0.9935`** (norm ref).
    - `1W7S` (chain A, 227/238 aligned, `99.56%` identity, `95.38%` coverage): C-alpha RMSD **`0.4385 Å`** (core 6–229: `0.3349 Å`), TM-score **`0.9488`** / **`0.9946`**.
    - `1EMA` (chain A, 221/238 aligned, `99.55%` identity, `92.86%` coverage, cyclized `CRO` at 65–67): C-alpha RMSD **`0.3464 Å`** (core 6–229: `0.3167 Å`), TM-score **`0.9252`** / **`0.9962`**.

### 5.2 2-Model Parameterized Core ML GPU Fused Evoformer Hybrid (`--use_coreml=true`)

Replacing Cycle 2's 145 per-layer constant-weight Core ML models (which suffered `52.2 s` compile overhead and ANE E5 bundle cache thrashing) with **2 runtime-parameterized Core ML `mlprogram` models** (`evoformer_msa_opm_fused` + `evoformer_pair_stack_fused`, targeting `CPU_AND_GPU` with `mb.scaled_dot_product_attention`, shared across all 48 Evoformer blocks and 4 Extra-MSA Pair-Stack blocks, preserving exact Haiku weights and automatic JAX CPU fallback):

- **Isolated fresh-subprocess real GFP (`model_3_ptm`, `num_recycle=0`, `N_res=238`, 341-seq MSA)**:
  - JAX CPU baseline (`subbatch_size=4`): cold `209.880 s`, warm `205.334 s`, peak RSS `3,125.30 MiB`, pLDDT `92.225`, `1GFL` Cα RMSD `0.6884 Å`.
  - Optimized JAX CPU (`subbatch_size=16`): cold `180.251 s` (`1.16x`), warm `173.986 s` (`1.18x`), peak RSS `3,211.91 MiB`, pLDDT `92.225`, `1GFL` Cα RMSD `0.6884 Å`.
  - **2-Model Core ML GPU Hybrid (`subbatch_size=16`, `fp16`, `CPU_AND_GPU`)**: Core ML compile **`2.323 s`** (2 models), cold `38.522 s` (`40.844 s` incl. Core ML compile, **`5.14x`** over baseline), warm **`32.582 s`** (**`6.30x`** over baseline, **`5.34x`** over optimized JAX CPU), peak RSS `4,354.97 MiB` (4.25 GiB), `MLComputePlan` **100% `MLGPUComputeDevice`** (`236/236` pair ops, `163/163` MSA+OPM ops, `cost_share=1.0`, `0` fallbacks), pLDDT `92.225`, `1GFL` Cα RMSD `0.6883 Å`.
- **Full 4-recycle (`num_recycle=3`) real GFP (`model_3_ptm`, `subbatch_size=16`, `fp16`, `CPU_AND_GPU`)**:
  - Core ML compile **`2.355 s`** (2 models), cold `138.455 s` (`140.810 s` incl. compile, **`4.64x`** real end-to-end speedup over `653.126 s` JAX CPU), warm **`129.458 s`** (~2.16 min), peak RSS `4,811.06 MiB` (4.70 GiB), mean pLDDT **`95.404`**, pTM **`0.8954`**, 11 β-strands, `1GFL` Cα RMSD **`0.4600 Å`** / TM **`0.9606`** (`0.9938` ref), `1EMA` Cα RMSD **`0.3430 Å`** / TM **`0.9962`** (ref).
