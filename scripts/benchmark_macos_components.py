# Copyright 2026 AlphaFold macOS Apple Silicon Port
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Synthetic-input component benchmark, parity, and Core ML/ANE placement probe.

Evaluates AlphaFold 2 modules on Apple Silicon macOS using synthetic tensors
only (no real protein sequence or database download). Measures:
1. JAX CPU latency and peak RSS across subbatch_size settings (16 GB target).
2. Core ML MLProgram compilation, actual MLComputePlan device placement
   (ANE vs GPU vs CPU), latency across compute units, and numerical parity
   against reference JAX/Haiku outputs with identical weights.
3. Full EvoformerIteration and StructureModule synthetic forward passes.
4. OpenMM macOS platform selection (CPU vs OpenCL, no CUDA).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import resource
import sys
import time
from typing import Any, Callable, Dict, Tuple

import coremltools as ct
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import psutil

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from alphafold.common import residue_constants
from alphafold.model import all_atom
from alphafold.model import config as af_config
from alphafold.model import folding
from alphafold.model import macos_coreml
from alphafold.model import modules
from alphafold.relax import amber_minimize


def write_heartbeat(stage: str, extra: Dict[str, Any] | None = None) -> None:
  hb_path = os.environ.get("LOOP_TASK_HEARTBEAT_PATH")
  if not hb_path:
    return
  proc = psutil.Process()
  payload: Dict[str, Any] = {
      "run_id": os.environ.get("LOOP_TASK_HEARTBEAT_RUN_ID", ""),
      "cycle": int(os.environ.get("LOOP_TASK_HEARTBEAT_CYCLE", "1")),
      "attempt_id": os.environ.get("LOOP_TASK_HEARTBEAT_ATTEMPT_ID", ""),
      "timestamp": int(time.time()),
      "stage": stage,
      "rss_bytes": int(proc.memory_info().rss),
  }
  if extra:
    payload.update(extra)
  tmp = hb_path + ".tmp"
  with open(tmp, "w", encoding="utf-8") as f:
    json.dump(payload, f)
  os.replace(tmp, hb_path)


def rss_mb() -> Tuple[float, float]:
  """Returns (current_rss_mb, max_rss_mb) on macOS (ru_maxrss is in bytes)."""
  cur = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
  peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
  return round(cur, 2), round(peak, 2)


def time_fn(fn: Callable[[], Any], warmup: int = 2, iters: int = 5) -> Dict[str, float]:
  for _ in range(warmup):
    out = fn()
    if hasattr(out, "block_until_ready"):
      out.block_until_ready()
  times_ms = []
  for _ in range(iters):
    t0 = time.perf_counter()
    out = fn()
    if hasattr(out, "block_until_ready"):
      out.block_until_ready()
    times_ms.append((time.perf_counter() - t0) * 1000.0)
  times_ms.sort()
  return {
      "median_ms": round(float(np.median(times_ms)), 3),
      "min_ms": round(float(times_ms[0]), 3),
      "max_ms": round(float(times_ms[-1]), 3),
      "iters": iters,
  }


def parity_metrics(ref: np.ndarray, test: np.ndarray) -> Dict[str, float]:
  ref_f = np.asarray(ref, dtype=np.float64).ravel()
  test_f = np.asarray(test, dtype=np.float64).ravel()
  diff = np.abs(ref_f - test_f)
  ref_norm = float(np.linalg.norm(ref_f)) + 1e-12
  test_norm = float(np.linalg.norm(test_f)) + 1e-12
  cos_sim = float(np.dot(ref_f, test_f) / (ref_norm * test_norm))
  return {
      "max_abs_diff": float(np.max(diff)),
      "mean_abs_diff": float(np.mean(diff)),
      "rel_l2_err": float(np.linalg.norm(ref_f - test_f) / ref_norm),
      "cosine_similarity": cos_sim,
  }


def eval_coreml_variants(
    name: str,
    build_fn: Callable[[Any, ct.ComputeUnit], ct.models.MLModel],
    inputs_dict: Dict[str, np.ndarray],
    ref_out: np.ndarray,
    postprocess: Callable[[np.ndarray], np.ndarray],
    work_dir: pathlib.Path,
    iters: int = 5,
) -> Dict[str, Any]:
  results: Dict[str, Any] = {}
  variants = [
      ("fp16_ALL", ct.precision.FLOAT16, ct.ComputeUnit.ALL),
      ("fp16_CPU_AND_NE", ct.precision.FLOAT16, ct.ComputeUnit.CPU_AND_NE),
      ("fp16_CPU_AND_GPU", ct.precision.FLOAT16, ct.ComputeUnit.CPU_AND_GPU),
      ("fp16_CPU_ONLY", ct.precision.FLOAT16, ct.ComputeUnit.CPU_ONLY),
      ("fp32_ALL", ct.precision.FLOAT32, ct.ComputeUnit.ALL),
  ]
  for label, prec, cu in variants:
    write_heartbeat("compilation", {"component": f"{name}:{label}"})
    entry: Dict[str, Any] = {}
    try:
      t0 = time.perf_counter()
      mlmodel = build_fn(prec, cu)
      entry["convert_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
      plan = macos_coreml.inspect_compute_plan(
          mlmodel, work_dir=work_dir, name=f"{name}_{label}", compute_units=cu
      )
      entry["compute_plan"] = {
          "total_ops": plan["total_ops"],
          "device_op_counts": plan["device_op_counts"],
          "device_cost_share": plan["device_cost_share"],
      }
      write_heartbeat("inference", {"component": f"{name}:{label}"})
      timing = time_fn(lambda: mlmodel.predict(inputs_dict)["out"], warmup=2, iters=iters)
      out = postprocess(mlmodel.predict(inputs_dict)["out"])
      entry["latency"] = timing
      entry["parity"] = parity_metrics(ref_out, out)
      cur_mb, peak_mb = rss_mb()
      entry["rss_mb"] = {"current": cur_mb, "peak": peak_mb}
      entry["status"] = "PASS"
    except Exception as exc:
      entry["status"] = "FAIL"
      entry["error"] = repr(exc)
    results[label] = entry
  return results


def main() -> int:
  parser = argparse.ArgumentParser(description="AlphaFold 2 macOS synthetic component benchmark.")
  parser.add_argument("--num-res", type=int, default=64, help="Synthetic residue count.")
  parser.add_argument("--num-seq", type=int, default=32, help="Synthetic MSA sequence count.")
  parser.add_argument("--iters", type=int, default=5, help="Timed benchmark iterations.")
  parser.add_argument(
      "--output",
      default=str(REPO_ROOT / ".loop" / "runtime" / "macos_component_benchmark.json"),
      help="JSON output path.",
  )
  args = parser.parse_args()

  build_root = pathlib.Path(
      os.environ.get("LOOP_BUILD_ROOT", str(REPO_ROOT / ".loop" / "runtime"))
  )
  work_dir = build_root / "coreml_bench"
  work_dir.mkdir(parents=True, exist_ok=True)

  cfg = af_config.model_config("model_1")
  gc = cfg.model.global_config
  evo_cfg = cfg.model.embeddings_and_evoformer.evoformer

  n_res = args.num_res
  n_seq = args.num_seq
  c_m = cfg.model.embeddings_and_evoformer.msa_channel  # 256
  c_z = cfg.model.embeddings_and_evoformer.pair_channel  # 128
  c_s = cfg.model.embeddings_and_evoformer.seq_channel  # 384

  rng_np = np.random.default_rng(42)
  jax_key = jax.random.PRNGKey(0)

  report: Dict[str, Any] = {
      "host": {
          "platform": platform.platform(),
          "machine": platform.machine(),
          "python": sys.version,
          "jax": jax.__version__,
          "jax_devices": [str(d) for d in jax.devices()],
          "coremltools": ct.__version__,
          "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
          "synthetic_shapes": {
              "num_res": n_res,
              "num_seq": n_seq,
              "c_m": c_m,
              "c_z": c_z,
              "c_s": c_s,
          },
      },
      "components": {},
  }

  # 1. Pair Transition (Evoformer MLP)
  print("[1/5] Benchmarking Pair Transition (JAX CPU vs Core ML)...", flush=True)
  pair_act_np = rng_np.standard_normal((n_res, n_res, c_z)).astype(np.float32)
  pair_mask_np = np.ones((n_res, n_res), dtype=np.float32)

  def _pair_trans(x, m):
    mod = modules.Transition(evo_cfg.pair_transition, gc, name="pair_transition")
    return mod(x, m, is_training=False)

  pt_fn = hk.transform(_pair_trans)
  pt_params = pt_fn.init(jax_key, jnp.asarray(pair_act_np), jnp.asarray(pair_mask_np))
  pt_mut = hk.data_structures.to_mutable_dict(pt_params)
  for k in list(pt_mut.keys()):
    if "transition2" in k and "weights" in pt_mut[k]:
      w = pt_mut[k]["weights"]
      pt_mut[k]["weights"] = jnp.asarray(
          rng_np.standard_normal(w.shape).astype(np.float32) * 0.05
      )
  pt_params = hk.data_structures.to_immutable_dict(pt_mut)
  pt_apply = jax.jit(lambda x, m: pt_fn.apply(pt_params, jax_key, x, m))
  pt_ref = np.asarray(pt_apply(jnp.asarray(pair_act_np), jnp.asarray(pair_mask_np)))
  pt_jax_time = time_fn(lambda: pt_apply(jnp.asarray(pair_act_np), jnp.asarray(pair_mask_np)), iters=args.iters)

  pair_4d = np.ascontiguousarray(np.transpose(pair_act_np, (2, 0, 1))[None, ...])
  pt_cml = eval_coreml_variants(
      "pair_transition_4d",
      lambda prec, cu: macos_coreml.build_transition_coreml(
          pt_params, "pair_transition", (n_res, n_res), prec, cu, ane_4d_layout=True
      ),
      {"x": pair_4d},
      pt_ref,
      lambda y: np.transpose(y[0], (1, 2, 0)),
      work_dir,
      iters=args.iters,
  )
  report["components"]["pair_transition"] = {
      "jax_cpu": pt_jax_time,
      "coreml_4d": pt_cml,
  }

  # 2. TriangleMultiplication (Outgoing)
  print("[2/5] Benchmarking TriangleMultiplication Outgoing (JAX CPU vs Core ML)...", flush=True)
  tri_cfg = evo_cfg.triangle_multiplication_outgoing

  def _tri_out(x, m):
    mod = modules.TriangleMultiplication(tri_cfg, gc, name="triangle_multiplication_outgoing")
    return mod(x, m, is_training=False)

  tri_fn = hk.transform(_tri_out)
  tri_params = tri_fn.init(jax_key, jnp.asarray(pair_act_np), jnp.asarray(pair_mask_np))
  # Initialize zero_init output weights with small non-zero values so parity test is non-trivial.
  tri_params_mut = hk.data_structures.to_mutable_dict(tri_params)
  for k in list(tri_params_mut.keys()):
    if "output_projection" in k or "gating_linear" in k:
      for pname, pval in tri_params_mut[k].items():
        if pname == "weights":
          tri_params_mut[k][pname] = jnp.asarray(
              rng_np.standard_normal(pval.shape).astype(np.float32) * 0.05
          )
  tri_params = hk.data_structures.to_immutable_dict(tri_params_mut)

  tri_apply = jax.jit(lambda x, m: tri_fn.apply(tri_params, jax_key, x, m))
  tri_ref = np.asarray(tri_apply(jnp.asarray(pair_act_np), jnp.asarray(pair_mask_np)))
  tri_jax_time = time_fn(lambda: tri_apply(jnp.asarray(pair_act_np), jnp.asarray(pair_mask_np)), iters=args.iters)

  pair_mask_4d = pair_mask_np[None, None, :, :]
  tri_cml = eval_coreml_variants(
      "triangle_mult_outgoing",
      lambda prec, cu: macos_coreml.build_triangle_mult_coreml(
          tri_params, "triangle_multiplication_outgoing", n_res, tri_cfg.equation, prec, cu
      ),
      {"pair_act": pair_4d, "pair_mask": pair_mask_4d},
      tri_ref,
      lambda y: np.transpose(y[0], (1, 2, 0)),
      work_dir,
      iters=args.iters,
  )
  report["components"]["triangle_multiplication_outgoing"] = {
      "jax_cpu": tri_jax_time,
      "coreml_4d": tri_cml,
  }

  # 3. MSARowAttentionWithPairBias
  print("[3/5] Benchmarking MSARowAttentionWithPairBias (JAX CPU vs Core ML)...", flush=True)
  msa_act_np = rng_np.standard_normal((n_seq, n_res, c_m)).astype(np.float32)
  msa_mask_np = np.ones((n_seq, n_res), dtype=np.float32)

  def _msa_row(m_act, m_mask, p_act):
    mod = modules.MSARowAttentionWithPairBias(
        evo_cfg.msa_row_attention_with_pair_bias, gc, name="msa_row_attention_with_pair_bias"
    )
    return mod(m_act, m_mask, p_act, is_training=False)

  msa_fn = hk.transform(_msa_row)
  msa_params = msa_fn.init(
      jax_key, jnp.asarray(msa_act_np), jnp.asarray(msa_mask_np), jnp.asarray(pair_act_np)
  )
  msa_params_mut = hk.data_structures.to_mutable_dict(msa_params)
  for k in list(msa_params_mut.keys()):
    if "attention" in k and "output_w" in msa_params_mut[k]:
      w = msa_params_mut[k]["output_w"]
      msa_params_mut[k]["output_w"] = jnp.asarray(
          rng_np.standard_normal(w.shape).astype(np.float32) * 0.05
      )
  msa_params = hk.data_structures.to_immutable_dict(msa_params_mut)

  msa_apply = jax.jit(lambda a, m, p: msa_fn.apply(msa_params, jax_key, a, m, p))
  msa_ref = np.asarray(msa_apply(jnp.asarray(msa_act_np), jnp.asarray(msa_mask_np), jnp.asarray(pair_act_np)))
  msa_jax_time = time_fn(
      lambda: msa_apply(jnp.asarray(msa_act_np), jnp.asarray(msa_mask_np), jnp.asarray(pair_act_np)),
      iters=args.iters,
  )

  msa_cml = eval_coreml_variants(
      "msa_row_attention",
      lambda prec, cu: macos_coreml.build_msa_row_attention_coreml(
          msa_params, "msa_row_attention_with_pair_bias", n_seq, n_res, prec, cu
      ),
      {"msa_act": msa_act_np, "msa_mask": msa_mask_np, "pair_act": pair_act_np},
      msa_ref,
      lambda y: y,
      work_dir,
      iters=args.iters,
  )
  report["components"]["msa_row_attention_with_pair_bias"] = {
      "jax_cpu": msa_jax_time,
      "coreml": msa_cml,
  }

  # 4. Full EvoformerIteration subbatch_size sweep (memory vs latency on 16 GB Mac mini)
  print("[4/5] Sweeping EvoformerIteration subbatch_size on JAX CPU...", flush=True)
  evo_sweep = {}
  for sb in (4, 16, 32):
    write_heartbeat("inference", {"component": f"evoformer_subbatch_{sb}"})
    gc_sb = af_config.model_config("model_1").model.global_config
    gc_sb.subbatch_size = sb

    def _evo_block(acts, masks):
      mod = modules.EvoformerIteration(evo_cfg, gc_sb, is_extra_msa=False, name="evoformer_iteration")
      return mod(acts, masks, is_training=False)

    evo_fn = hk.transform(_evo_block)
    acts_in = {"msa": jnp.asarray(msa_act_np), "pair": jnp.asarray(pair_act_np)}
    masks_in = {"msa": jnp.asarray(msa_mask_np), "pair": jnp.asarray(pair_mask_np)}
    evo_params = evo_fn.init(jax_key, acts_in, masks_in)
    evo_apply = jax.jit(lambda a, m: evo_fn.apply(evo_params, jax_key, a, m))
    t_res = time_fn(lambda: evo_apply(acts_in, masks_in)["pair"], warmup=1, iters=3)
    cur_mb, peak_mb = rss_mb()
    evo_sweep[f"subbatch_{sb}"] = {
        "latency": t_res,
        "rss_mb": {"current": cur_mb, "peak": peak_mb},
    }
  report["components"]["evoformer_iteration_subbatch_sweep"] = evo_sweep

  # 5. StructureModule (8-layer IPA) + OpenMM platform check
  print("[5/5] Benchmarking StructureModule (IPA) & OpenMM platform selection...", flush=True)
  write_heartbeat("inference", {"component": "structure_module"})
  sm_cfg = cfg.model.heads.structure_module
  single_np = rng_np.standard_normal((n_res, c_s)).astype(np.float32)
  aatype_np = rng_np.integers(0, 20, size=(n_res,), dtype=np.int32)
  seq_mask_np = np.ones((n_res,), dtype=np.float32)

  def _struct_mod(reps, batch):
    mod = folding.StructureModule(sm_cfg, gc, compute_loss=False, name="structure_module")
    return mod(reps, batch, is_training=False)

  restype_atom37_to_atom14 = []
  restype_atom14_mask = []
  restype_atom37_mask = []
  for rt in residue_constants.restypes:
    atom_names = residue_constants.restype_name_to_atom14_names[
        residue_constants.restype_1to3[rt]
    ]
    atom_name_to_idx14 = {name: i for i, name in enumerate(atom_names) if name}
    restype_atom37_to_atom14.append([
        atom_name_to_idx14.get(name, 0) for name in residue_constants.atom_types
    ])
    restype_atom14_mask.append([1.0 if name else 0.0 for name in atom_names])
    restype_atom37_mask.append([
        1.0 if name in atom_name_to_idx14 else 0.0 for name in residue_constants.atom_types
    ])
  restype_atom37_to_atom14.append([0] * 37)
  restype_atom14_mask.append([0.0] * 14)
  restype_atom37_mask.append([0.0] * 37)

  sm_fn = hk.transform(_struct_mod)
  sm_reps = {"single": jnp.asarray(single_np), "pair": jnp.asarray(pair_act_np)}
  sm_batch = {
      "aatype": jnp.asarray(aatype_np),
      "seq_mask": jnp.asarray(seq_mask_np),
      "atom14_atom_exists": jnp.asarray(
          np.array(restype_atom14_mask, dtype=np.float32)[aatype_np]
      ),
      "residx_atom37_to_atom14": jnp.asarray(
          np.array(restype_atom37_to_atom14, dtype=np.int32)[aatype_np]
      ),
      "atom37_atom_exists": jnp.asarray(
          np.array(restype_atom37_mask, dtype=np.float32)[aatype_np]
      ),
  }
  sm_params = sm_fn.init(jax_key, sm_reps, sm_batch)
  sm_apply = jax.jit(lambda r, b: sm_fn.apply(sm_params, jax_key, r, b))
  sm_out = sm_apply(sm_reps, sm_batch)
  sm_time = time_fn(lambda: sm_apply(sm_reps, sm_batch)["final_atom_positions"], warmup=1, iters=3)
  cur_mb, peak_mb = rss_mb()
  report["components"]["structure_module"] = {
      "jax_cpu": sm_time,
      "final_atom_positions_shape": list(sm_out["final_atom_positions"].shape),
      "has_nan": bool(np.isnan(np.asarray(sm_out["final_atom_positions"])).any()),
      "rss_mb": {"current": cur_mb, "peak": peak_mb},
  }

  openmm_cpu = amber_minimize.select_openmm_platform(use_gpu=False).getName()
  openmm_gpu = amber_minimize.select_openmm_platform(use_gpu=True).getName()
  report["openmm_platform_selection"] = {
      "use_gpu_false": openmm_cpu,
      "use_gpu_true": openmm_gpu,
  }

  out_path = pathlib.Path(args.output)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
  print(f"\nSaved benchmark report to {out_path}", flush=True)
  write_heartbeat("testing", {"last_result": {"stage": "inference", "state": "PASS"}})
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
