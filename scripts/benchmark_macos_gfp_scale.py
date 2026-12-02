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

"""Isolated fresh-subprocess GFP-scale synthetic benchmark for Apple Silicon macOS.

Uses synthetic random features/weights ONLY (no real protein sequence, no GFP
sequence, no database download). Measures:
1. Extended Core ML / ANE / GPU subgraph evaluation (Pair Transition,
   TriangleMultiplication Outgoing & Incoming, 4D NCHW vs 3D
   MSARowAttentionWithPairBias, 4D NCHW TriangleAttention, StructureModule
   Transition MLP, IPA projections) with measured MLComputePlan placement,
   artifact paths, latency, and numerical parity.
2. Full 48-block AlphaFold 2 RunModel isolated fresh-subprocess benchmarks at
   GFP-representative scale (N_res=256, N_seq=128) comparing:
   - Unoptimized Mac baseline (upstream JAX CPU, subbatch_size=4)
   - Optimized Mac JAX CPU (subbatch_size=16)
   - Optimized Mac Core ML/ANE-GPU hybrid (subbatch_size=16, use_coreml=True)
   measuring isolated peak RSS (16 GB unified memory check), compile & inference
   latency, end-to-end numerical parity, MLComputePlan placement, actual temp
   Core ML artifact paths, and before/after free space on / and the workspace.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import resource
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import psutil

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))


def disk_free_snapshot() -> Dict[str, Any]:
  snap: Dict[str, Any] = {}
  workspace = pathlib.Path(os.environ.get("LOOP_BUILD_ROOT", str(REPO_ROOT)))
  if not workspace.exists(): workspace = REPO_ROOT
  for label, path in (("root", "/"), ("workspace", str(workspace.resolve()))):
    if os.path.exists(path):
      usage = shutil.disk_usage(path)
      snap[label] = {
          "path": path,
          "total_gib": round(usage.total / (1024**3), 3),
          "used_gib": round(usage.used / (1024**3), 3),
          "free_gib": round(usage.free / (1024**3), 3),
      }
  return snap


def rss_mb() -> Tuple[float, float]:
  cur = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
  peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
  return round(cur, 2), round(peak, 2)


def write_heartbeat(stage: str, extra: Optional[Dict[str, Any]] = None) -> None:
  hb_path = os.environ.get("LOOP_TASK_HEARTBEAT_PATH")
  if not hb_path:
    return
  proc = psutil.Process()
  payload: Dict[str, Any] = {
      "run_id": os.environ.get("LOOP_TASK_HEARTBEAT_RUN_ID", ""),
      "cycle": int(os.environ.get("LOOP_TASK_HEARTBEAT_CYCLE", "2")),
      "attempt_id": os.environ.get("LOOP_TASK_HEARTBEAT_ATTEMPT_ID", ""),
      "timestamp": int(time.time()),
      "stage": stage,
      "rss_bytes": int(proc.memory_info().rss),
  }
  if extra:
    payload.update(extra)
  from scripts.native_thermal import thermal_state
  measured_thermal_state = thermal_state()
  if measured_thermal_state is not None:
    payload['thermal_state'] = measured_thermal_state
  tmp = hb_path + ".tmp"
  with open(tmp, "w", encoding="utf-8") as f:
    json.dump(payload, f)
  os.replace(tmp, hb_path)


class HeartbeatTicker:
  def __init__(self, stage: str, interval_s: float = 30.0):
    self.stage = stage
    self.interval_s = interval_s
    self._stop = threading.Event()
    self._thread: Optional[threading.Thread] = None

  def start(self) -> None:
    write_heartbeat(self.stage)
    self._thread = threading.Thread(target=self._run, daemon=True)
    self._thread.start()

  def _run(self) -> None:
    while not self._stop.wait(self.interval_s):
      write_heartbeat(self.stage)

  def stop(self) -> None:
    self._stop.set()
    if self._thread is not None:
      self._thread.join(timeout=2.0)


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


def time_fn(fn: Callable[[], Any], warmup: int = 1, iters: int = 3) -> Dict[str, float]:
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


def _run_component_worker(args: argparse.Namespace) -> int:
  import coremltools as ct
  import haiku as hk
  import jax
  import jax.numpy as jnp
  from alphafold.model import config as af_config
  from alphafold.model import folding
  from alphafold.model import macos_coreml
  from alphafold.model import modules

  ticker = HeartbeatTicker("inference")
  ticker.start()
  try:
    n_res = args.num_res
    n_seq = args.num_seq
    iters = args.iters
    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    cfg = af_config.model_config("model_1")
    gc = cfg.model.global_config
    evo_cfg = cfg.model.embeddings_and_evoformer.evoformer
    sm_cfg = cfg.model.heads.structure_module
    c_m = cfg.model.embeddings_and_evoformer.msa_channel
    c_z = cfg.model.embeddings_and_evoformer.pair_channel
    c_s = cfg.model.embeddings_and_evoformer.seq_channel

    rng = np.random.default_rng(42)
    key = jax.random.PRNGKey(0)

    pair_np = rng.standard_normal((n_res, n_res, c_z)).astype(np.float32)
    pair_mask_np = np.ones((n_res, n_res), dtype=np.float32)
    msa_np = rng.standard_normal((n_seq, n_res, c_m)).astype(np.float32)
    msa_mask_np = np.ones((n_seq, n_res), dtype=np.float32)
    single_np = rng.standard_normal((n_res, c_s)).astype(np.float32)
    seq_mask_np = np.ones((n_res, 1), dtype=np.float32)
    affine_np = np.tile(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_res, 1))
    aatype_np = rng.integers(0, 20, size=(n_res,), dtype=np.int32)

    pair_4d = np.array(np.transpose(pair_np, (2, 0, 1))[None, ...], dtype=np.float32, copy=True, order="C")
    pair_m_4d = np.array(pair_mask_np[None, None, :, :], dtype=np.float32, copy=True, order="C")
    msa_4d = np.array(np.transpose(msa_np, (2, 0, 1))[None, ...], dtype=np.float32, copy=True, order="C")
    msa_m_4d = np.array(msa_mask_np[None, None, :, :], dtype=np.float32, copy=True, order="C")
    single_4d = np.array(single_np.T[None, :, None, :], dtype=np.float32, copy=True, order="C")

    variants = [
        ("fp16_ALL", ct.precision.FLOAT16, ct.ComputeUnit.ALL),
        ("fp16_CPU_AND_NE", ct.precision.FLOAT16, ct.ComputeUnit.CPU_AND_NE),
        ("fp16_CPU_AND_GPU", ct.precision.FLOAT16, ct.ComputeUnit.CPU_AND_GPU),
        ("fp16_CPU_ONLY", ct.precision.FLOAT16, ct.ComputeUnit.CPU_ONLY),
        ("fp32_ALL", ct.precision.FLOAT32, ct.ComputeUnit.ALL),
    ]

    def eval_variants(
        name: str,
        build_fn: Callable[[Any, ct.ComputeUnit], ct.models.MLModel],
        inputs_dict: Dict[str, np.ndarray],
        ref_out: np.ndarray,
        extract_fn: Callable[[Dict[str, np.ndarray]], np.ndarray],
    ) -> Dict[str, Any]:
      res: Dict[str, Any] = {}
      for label, prec, cu in variants:
        entry: Dict[str, Any] = {}
        try:
          t0 = time.perf_counter()
          mlm = build_fn(prec, cu)
          entry["convert_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
          plan = macos_coreml.inspect_compute_plan(
              mlm, work_dir=work_dir, name=f"{name}_{label}_n{n_res}", compute_units=cu
          )
          entry["compute_plan"] = {
              "total_ops": plan["total_ops"],
              "device_op_counts": plan["device_op_counts"],
              "device_cost_share": plan["device_cost_share"],
              "mlpackage_path": plan["mlpackage_path"],
              "compiled_path": plan["compiled_path"],
          }
          entry["latency"] = time_fn(lambda: mlm.predict(inputs_dict), warmup=1, iters=iters)
          out = extract_fn(mlm.predict(inputs_dict))
          entry["parity"] = parity_metrics(ref_out, out)
          cur, pk = rss_mb()
          entry["rss_mb"] = {"current": cur, "peak": pk}
          entry["status"] = "PASS"
        except Exception as exc:
          entry["status"] = "FAIL"
          entry["error"] = repr(exc)
        res[label] = entry
      return res

    out_report: Dict[str, Any] = {
        "shapes": {"num_res": n_res, "num_seq": n_seq, "c_m": c_m, "c_z": c_z, "c_s": c_s},
        "disk_before": disk_free_snapshot(),
        "subgraphs": {},
    }

    # 1. Pair Transition
    def _pt(x, m):
      return modules.Transition(evo_cfg.pair_transition, gc, name="pair_transition")(x, m, is_training=False)
    pt_fn = hk.transform(_pt)
    pt_p = hk.data_structures.to_mutable_dict(pt_fn.init(key, jnp.asarray(pair_np), jnp.asarray(pair_mask_np)))
    pt_p["pair_transition/transition2"]["weights"] = jnp.asarray(
        rng.standard_normal(pt_p["pair_transition/transition2"]["weights"].shape).astype(np.float32) * 0.05
    )
    pt_p = hk.data_structures.to_immutable_dict(pt_p)
    pt_apply = jax.jit(lambda x, m: pt_fn.apply(pt_p, key, x, m))
    pt_ref = np.asarray(pt_apply(jnp.asarray(pair_np), jnp.asarray(pair_mask_np)))
    out_report["subgraphs"]["pair_transition"] = {
        "jax_cpu": time_fn(lambda: pt_apply(jnp.asarray(pair_np), jnp.asarray(pair_mask_np)), warmup=1, iters=iters),
        "coreml_4d": eval_variants(
            "pair_transition",
            lambda prec, cu: macos_coreml.build_transition_coreml(pt_p, "pair_transition", (n_res, n_res), prec, cu, True),
            {"x": pair_4d},
            pt_ref,
            lambda d: np.transpose(d["out"][0], (1, 2, 0)),
        ),
    }

    # 2 & 3. TriangleMultiplication Outgoing & Incoming
    for tri_name, tri_cfg in (
        ("triangle_multiplication_outgoing", evo_cfg.triangle_multiplication_outgoing),
        ("triangle_multiplication_incoming", evo_cfg.triangle_multiplication_incoming),
    ):
      def _tri(x, m, _c=tri_cfg, _n=tri_name):
        return modules.TriangleMultiplication(_c, gc, name=_n)(x, m, is_training=False)
      tri_fn = hk.transform(_tri)
      tri_p = hk.data_structures.to_mutable_dict(tri_fn.init(key, jnp.asarray(pair_np), jnp.asarray(pair_mask_np)))
      for k in tri_p:
        if ("output_projection" in k or "gating_linear" in k) and "weights" in tri_p[k]:
          tri_p[k]["weights"] = jnp.asarray(
              rng.standard_normal(tri_p[k]["weights"].shape).astype(np.float32) * 0.05
          )
      tri_p = hk.data_structures.to_immutable_dict(tri_p)
      tri_apply = jax.jit(lambda x, m, _fn=tri_fn, _p=tri_p: _fn.apply(_p, key, x, m))
      tri_ref = np.asarray(tri_apply(jnp.asarray(pair_np), jnp.asarray(pair_mask_np)))
      out_report["subgraphs"][tri_name] = {
          "equation": tri_cfg.equation,
          "jax_cpu": time_fn(lambda _a=tri_apply: _a(jnp.asarray(pair_np), jnp.asarray(pair_mask_np)), warmup=1, iters=iters),
          "coreml_4d": eval_variants(
              tri_name,
              lambda prec, cu, _p=tri_p, _n=tri_name, _eq=tri_cfg.equation: macos_coreml.build_triangle_mult_coreml(
                  _p, _n, n_res, _eq, prec, cu
              ),
              {"pair_act": pair_4d, "pair_mask": pair_m_4d},
              tri_ref,
              lambda d: np.transpose(d["out"][0], (1, 2, 0)),
          ),
      }

    # 4. MSARowAttentionWithPairBias (4D NCHW)
    def _msa(a, m, p):
      return modules.MSARowAttentionWithPairBias(
          evo_cfg.msa_row_attention_with_pair_bias, gc, name="msa_row_attention_with_pair_bias"
      )(a, m, p, is_training=False)
    msa_fn = hk.transform(_msa)
    msa_p = hk.data_structures.to_mutable_dict(
        msa_fn.init(key, jnp.asarray(msa_np), jnp.asarray(msa_mask_np), jnp.asarray(pair_np))
    )
    msa_p["msa_row_attention_with_pair_bias/attention"]["output_w"] = jnp.asarray(
        rng.standard_normal(msa_p["msa_row_attention_with_pair_bias/attention"]["output_w"].shape).astype(np.float32) * 0.05
    )
    msa_p = hk.data_structures.to_immutable_dict(msa_p)
    msa_apply = jax.jit(lambda a, m, p: msa_fn.apply(msa_p, key, a, m, p))
    msa_ref = np.asarray(msa_apply(jnp.asarray(msa_np), jnp.asarray(msa_mask_np), jnp.asarray(pair_np)))
    out_report["subgraphs"]["msa_row_attention_with_pair_bias_4d"] = {
        "jax_cpu": time_fn(
            lambda: msa_apply(jnp.asarray(msa_np), jnp.asarray(msa_mask_np), jnp.asarray(pair_np)),
            warmup=1,
            iters=iters,
        ),
        "coreml_4d": eval_variants(
            "msa_row_attn_4d",
            lambda prec, cu: macos_coreml.build_msa_row_attention_coreml(
                msa_p, "msa_row_attention_with_pair_bias", n_seq, n_res, prec, cu, ane_4d_layout=True
            ),
            {"msa_act": msa_4d, "msa_mask": msa_m_4d, "pair_act": pair_4d},
            msa_ref,
            lambda d: np.transpose(d["out"][0], (1, 2, 0)),
        ),
    }

    # 5. TriangleAttention Starting Node (4D NCHW)
    ta_cfg = evo_cfg.triangle_attention_starting_node
    def _ta(p, m):
      return modules.TriangleAttention(ta_cfg, gc, name="triangle_attention_starting_node")(p, m, is_training=False)
    ta_fn = hk.transform(_ta)
    ta_p = hk.data_structures.to_mutable_dict(ta_fn.init(key, jnp.asarray(pair_np), jnp.asarray(pair_mask_np)))
    ta_p["triangle_attention_starting_node/attention"]["output_w"] = jnp.asarray(
        rng.standard_normal(ta_p["triangle_attention_starting_node/attention"]["output_w"].shape).astype(np.float32) * 0.05
    )
    ta_p = hk.data_structures.to_immutable_dict(ta_p)
    ta_apply = jax.jit(lambda p, m: ta_fn.apply(ta_p, key, p, m))
    ta_ref = np.asarray(ta_apply(jnp.asarray(pair_np), jnp.asarray(pair_mask_np)))
    out_report["subgraphs"]["triangle_attention_starting_node_4d"] = {
        "jax_cpu": time_fn(lambda: ta_apply(jnp.asarray(pair_np), jnp.asarray(pair_mask_np)), warmup=1, iters=iters),
        "coreml_4d": eval_variants(
            "triangle_attn_start_4d",
            lambda prec, cu: macos_coreml.build_triangle_attention_coreml(
                ta_p, "triangle_attention_starting_node", n_res, ta_cfg.orientation, prec, cu
            ),
            {"pair_act": pair_4d, "pair_mask": pair_m_4d},
            ta_ref,
            lambda d: np.transpose(d["out"][0], (1, 2, 0)),
        ),
    }

    # 6 & 7. StructureModule Transition MLP & IPA Projections
    def _fi(act, pair, mask, aff, aa):
      return folding.FoldIteration(sm_cfg, gc, name="fold_iteration")(
          activations={"act": act, "affine": aff},
          sequence_mask=mask,
          update_affine=True,
          is_training=False,
          initial_act=act,
          static_feat_2d=pair,
          aatype=aa,
      )
    fi_fn = hk.transform(_fi)
    fi_p = hk.data_structures.to_mutable_dict(
        fi_fn.init(
            key,
            jnp.asarray(single_np),
            jnp.asarray(pair_np),
            jnp.asarray(seq_mask_np),
            jnp.asarray(affine_np),
            jnp.asarray(aatype_np),
        )
    )
    fi_p["fold_iteration/transition_2"]["weights"] = jnp.asarray(
        rng.standard_normal(fi_p["fold_iteration/transition_2"]["weights"].shape).astype(np.float32) * 0.05
    )
    fi_p = hk.data_structures.to_immutable_dict(fi_p)

    def _sm_trans_jax(x):
      h = x
      for lname in ("transition", "transition_1", "transition_2"):
        h = h @ fi_p[f"fold_iteration/{lname}"]["weights"] + fi_p[f"fold_iteration/{lname}"]["bias"]
        if lname != "transition_2":
          h = jax.nn.relu(h)
      h = h + x
      ln = fi_p["fold_iteration/transition_layer_norm"]
      mean = jnp.mean(h, axis=-1, keepdims=True)
      var = jnp.mean(jnp.square(h - mean), axis=-1, keepdims=True)
      return (h - mean) * jax.lax.rsqrt(var + 1e-5) * ln["scale"] + ln["offset"]

    sm_t_apply = jax.jit(_sm_trans_jax)
    sm_t_ref = np.asarray(sm_t_apply(jnp.asarray(single_np)))
    out_report["subgraphs"]["structure_module_transition_4d"] = {
        "jax_cpu": time_fn(lambda: sm_t_apply(jnp.asarray(single_np)), warmup=1, iters=iters),
        "coreml_4d": eval_variants(
            "structure_transition_4d",
            lambda prec, cu: macos_coreml.build_structure_transition_coreml(
                fi_p, "fold_iteration", n_res, sm_cfg.num_layer_in_transition, prec, cu
            ),
            {"x": single_4d},
            sm_t_ref,
            lambda d: d["out"][0, :, 0, :].T,
        ),
    }

    ipa_prefix = "fold_iteration/invariant_point_attention"
    def _ipa_proj_jax(x1d, x2d):
      p1 = jnp.concatenate(
          [
              x1d @ fi_p[f"{ipa_prefix}/{k}"]["weights"] + fi_p[f"{ipa_prefix}/{k}"]["bias"]
              for k in ("q_scalar", "kv_scalar", "q_point_local", "kv_point_local")
          ],
          axis=-1,
      )
      p2 = x2d @ fi_p[f"{ipa_prefix}/attention_2d"]["weights"] + fi_p[f"{ipa_prefix}/attention_2d"]["bias"]
      return p1, p2

    ipa_apply = jax.jit(_ipa_proj_jax)
    ipa_ref_1d, _ = ipa_apply(jnp.asarray(single_np), jnp.asarray(pair_np))
    out_report["subgraphs"]["structure_module_ipa_projections_4d"] = {
        "jax_cpu": time_fn(lambda: ipa_apply(jnp.asarray(single_np), jnp.asarray(pair_np))[0], warmup=1, iters=iters),
        "coreml_4d": eval_variants(
            "ipa_projections_4d",
            lambda prec, cu: macos_coreml.build_ipa_projections_coreml(
                fi_p, ipa_prefix, n_res, prec, cu
            ),
            {"inputs_1d": single_4d, "inputs_2d": pair_4d},
            np.asarray(ipa_ref_1d),
            lambda d: d["proj_1d"][0, :, 0, :].T,
        ),
    }

    out_report["disk_after"] = disk_free_snapshot()
    cur, pk = rss_mb()
    out_report["worker_rss_mb"] = {"current": cur, "peak": pk}
    pathlib.Path(args.output).write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    return 0
  finally:
    ticker.stop()


def _run_model_isolated_worker(args: argparse.Namespace) -> int:
  import haiku as hk
  import jax
  import jax.numpy as jnp
  from alphafold.data import parsers
  from alphafold.data import pipeline as af_pipeline
  from alphafold.model import config as af_config
  from alphafold.model import model as af_model

  ticker = HeartbeatTicker("inference")
  ticker.start()
  try:
    n_res = args.num_res
    n_seq = args.num_seq
    disk_before = disk_free_snapshot()

    # Pure synthetic alphabet-repeating sequence (NOT GFP or any real protein).
    aa_cycle = "ACDEFGHIKLMNPQRSTVWY"
    synth_seq = "".join(aa_cycle[i % len(aa_cycle)] for i in range(n_res))
    rng = np.random.default_rng(12345)
    msa_seqs = [synth_seq]
    for _ in range(max(1, n_seq - 1)):
      chars = list(synth_seq)
      mut_idx = rng.integers(0, n_res, size=max(1, n_res // 10))
      for idx in mut_idx:
        chars[int(idx)] = aa_cycle[int(rng.integers(0, len(aa_cycle)))]
      msa_seqs.append("".join(chars))

    seq_feats = af_pipeline.make_sequence_features(synth_seq, "synthetic_gfp_scale", n_res)
    msa_feats = af_pipeline.make_msa_features([
        parsers.Msa(
            sequences=msa_seqs,
            deletion_matrix=[[0] * n_res for _ in msa_seqs],
            descriptions=[f"s{i}" for i in range(len(msa_seqs))],
        )
    ])
    raw_feat = {**seq_feats, **msa_feats}

    cfg = af_config.model_config("model_3")
    cfg.data.common.num_recycle = args.num_recycle
    cfg.model.num_recycle = args.num_recycle
    cfg.data.eval.max_msa_clusters = n_seq
    cfg.data.common.max_extra_msa = n_seq
    cfg.model.embeddings_and_evoformer.evoformer_num_block = args.evoformer_blocks

    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    runner = af_model.RunModel(
        cfg,
        subbatch_size=args.subbatch_size,
        use_coreml=args.use_coreml,
        coreml_precision=args.coreml_precision,
        coreml_compute_units=args.coreml_compute_units,
        coreml_work_dir=str(work_dir),
    )
    t_feat0 = time.perf_counter()
    proc_feat = runner.process_features(raw_feat, random_seed=0)
    feat_s = round(time.perf_counter() - t_feat0, 3)

    t_init0 = time.perf_counter()
    runner.init_params(proc_feat, random_seed=0)
    # Deterministic small non-zero output weights so parity across runs is meaningful.
    w_rng = np.random.default_rng(2026)
    mut_params = hk.data_structures.to_mutable_dict(runner.params)
    for k in sorted(mut_params.keys()):
      sub = mut_params[k]
      if any(tag in k for tag in ("transition2", "output_projection", "transition_2")) and "weights" in sub:
        mut_params[k]["weights"] = jnp.asarray(
            w_rng.standard_normal(sub["weights"].shape).astype(np.float32) * 0.02
        )
    runner.params = hk.data_structures.to_immutable_dict(mut_params)
    init_s = round(time.perf_counter() - t_init0, 3)

    t_p0 = time.perf_counter()
    out = runner.predict(proc_feat, random_seed=0)
    predict_and_compile_s = round(time.perf_counter() - t_p0, 3)

    t_w0 = time.perf_counter()
    out_warm = runner.predict(proc_feat, random_seed=0)
    predict_warm_s = round(time.perf_counter() - t_w0, 3)

    plddt = np.asarray(out_warm["plddt"], dtype=np.float32)
    atom_pos = np.asarray(out_warm["structure_module"]["final_atom_positions"], dtype=np.float32)

    if args.save_npz:
      np.savez(args.save_npz, plddt=plddt, final_atom_positions=atom_pos)

    coreml_info: Dict[str, Any] = {}
    if runner._coreml_runtime is not None:
      rt = runner._coreml_runtime
      coreml_info = {
          "compile_stats": rt.compile_stats,
          "call_counts": rt.call_counts,
          "compute_plans": {
              k: {
                  "total_ops": v["total_ops"],
                  "device_op_counts": v["device_op_counts"],
                  "device_cost_share": v["device_cost_share"],
                  "mlpackage_path": v["mlpackage_path"],
                  "compiled_path": v["compiled_path"],
              }
              for k, v in rt.compute_plans.items()
          },
      }

    cur_mb, peak_mb = rss_mb()
    disk_after = disk_free_snapshot()
    runner.close()

    result = {
        "label": args.label,
        "shapes": {
            "num_res": n_res,
            "num_seq": n_seq,
            "evoformer_blocks": args.evoformer_blocks,
            "num_recycle": args.num_recycle,
        },
        "config": {
            "subbatch_size": args.subbatch_size,
            "use_coreml": args.use_coreml,
            "coreml_precision": args.coreml_precision if args.use_coreml else None,
            "coreml_compute_units": args.coreml_compute_units if args.use_coreml else None,
        },
        "timings_s": {
            "process_features_s": feat_s,
            "init_params_s": init_s,
            "predict_and_compile_s": predict_and_compile_s,
            "predict_warm_s": predict_warm_s,
        },
        "isolated_rss_mb": {
            "current": cur_mb,
            "peak": peak_mb,
            "within_16gb_budget": peak_mb < 16384.0,
        },
        "output_summary": {
            "plddt_shape": list(plddt.shape),
            "plddt_mean": round(float(np.mean(plddt)), 4),
            "final_atom_positions_shape": list(atom_pos.shape),
            "has_nan": bool(np.isnan(atom_pos).any() or np.isnan(plddt).any()),
        },
        "coreml": coreml_info,
        "disk_before": disk_before,
        "disk_after": disk_after,
    }
    pathlib.Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0
  finally:
    ticker.stop()


def main() -> int:
  parser = argparse.ArgumentParser(description="Isolated GFP-scale synthetic macOS benchmark.")
  parser.add_argument("--worker-mode", choices=["component_coreml", "run_model_isolated"], default=None)
  parser.add_argument("--label", default="")
  parser.add_argument("--num-res", type=int, default=256)
  parser.add_argument("--num-seq", type=int, default=128)
  parser.add_argument("--evoformer-blocks", type=int, default=48)
  parser.add_argument("--num-recycle", type=int, default=0)
  parser.add_argument("--iters", type=int, default=3)
  parser.add_argument("--subbatch-size", type=int, default=4)
  parser.add_argument("--use-coreml", action="store_true")
  parser.add_argument("--coreml-precision", default="fp16")
  parser.add_argument("--coreml-compute-units", default="ALL")
  parser.add_argument("--work-dir", default="")
  parser.add_argument("--save-npz", default="")
  parser.add_argument(
      "--output",
      default=str(REPO_ROOT / ".loop" / "runtime" / "macos_gfp_scale_benchmark.json"),
  )
  args = parser.parse_args()

  if args.worker_mode == "component_coreml":
    return _run_component_worker(args)
  if args.worker_mode == "run_model_isolated":
    return _run_model_isolated_worker(args)

  # Orchestrator mode: spawn isolated fresh subprocesses so ru_maxrss is clean per run.
  build_root = pathlib.Path(
      os.environ.get("LOOP_BUILD_ROOT", str(REPO_ROOT / ".loop" / "runtime"))
  )
  bench_dir = build_root / "gfp_scale_bench"
  bench_dir.mkdir(parents=True, exist_ok=True)

  overall_disk_before = disk_free_snapshot()
  report: Dict[str, Any] = {
      "host": {
          "platform": platform.platform(),
          "machine": platform.machine(),
          "python": sys.version,
          "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
          "tmpdir": os.environ.get("TMPDIR", ""),
          "loop_build_root": str(build_root),
          "bench_work_dir": str(bench_dir),
      },
      "disk_before_all": overall_disk_before,
      "component_benchmarks": {},
      "isolated_run_model_benchmarks": {},
      "run_model_parity_vs_baseline": {},
  }

  # 1. Component Core ML / ANE / GPU evaluation at N_res=64, N_seq=32 and N_res=256, N_seq=128
  for tag, nr, ns in (("n64_s32", 64, 32), ("n256_s128", args.num_res, args.num_seq)):
    out_json = bench_dir / f"components_{tag}.json"
    cmd = [
        sys.executable,
        str(pathlib.Path(__file__).resolve()),
        "--worker-mode", "component_coreml",
        "--num-res", str(nr),
        "--num-seq", str(ns),
        "--iters", str(args.iters),
        "--work-dir", str(bench_dir / f"coreml_comp_{tag}"),
        "--output", str(out_json),
    ]
    print(f"[Orchestrator] Running isolated component benchmark {tag} (N_res={nr}, N_seq={ns})...", flush=True)
    subprocess.run(cmd, check=True)
    report["component_benchmarks"][tag] = json.loads(out_json.read_text(encoding="utf-8"))

  # 2. Isolated fresh-subprocess full RunModel benchmarks at GFP-representative scale
  run_configs = [
      ("baseline_jax_cpu_sb4", 4, False, "fp16", "ALL"),
      ("optimized_jax_cpu_sb16", 16, False, "fp16", "ALL"),
      ("optimized_coreml_hybrid_sb16_fp16", 16, True, "fp16", "ALL"),
  ]
  npz_paths: Dict[str, pathlib.Path] = {}
  for label, sb, use_cml, prec, cu in run_configs:
    out_json = bench_dir / f"run_model_{label}.json"
    npz_path = bench_dir / f"run_model_{label}.npz"
    npz_paths[label] = npz_path
    cmd = [
        sys.executable,
        str(pathlib.Path(__file__).resolve()),
        "--worker-mode", "run_model_isolated",
        "--label", label,
        "--num-res", str(args.num_res),
        "--num-seq", str(args.num_seq),
        "--evoformer-blocks", str(args.evoformer_blocks),
        "--num-recycle", str(args.num_recycle),
        "--subbatch-size", str(sb),
        "--coreml-precision", prec,
        "--coreml-compute-units", cu,
        "--work-dir", str(bench_dir / f"coreml_rm_{label}"),
        "--save-npz", str(npz_path),
        "--output", str(out_json),
    ]
    if use_cml:
      cmd.append("--use-coreml")
    print(
        f"[Orchestrator] Running isolated RunModel {label} "
        f"(N_res={args.num_res}, N_seq={args.num_seq}, blocks={args.evoformer_blocks})...",
        flush=True,
    )
    subprocess.run(cmd, check=True)
    report["isolated_run_model_benchmarks"][label] = json.loads(out_json.read_text(encoding="utf-8"))

  # Compute end-to-end parity against baseline_jax_cpu_sb4
  base_npz = np.load(npz_paths["baseline_jax_cpu_sb4"])
  for label in ("optimized_jax_cpu_sb16", "optimized_coreml_hybrid_sb16_fp16"):
    test_npz = np.load(npz_paths[label])
    report["run_model_parity_vs_baseline"][label] = {
        "plddt": parity_metrics(base_npz["plddt"], test_npz["plddt"]),
        "final_atom_positions": parity_metrics(
            base_npz["final_atom_positions"], test_npz["final_atom_positions"]
        ),
    }

  report["disk_after_all"] = disk_free_snapshot()
  out_path = pathlib.Path(args.output)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
  print(f"[Orchestrator] Saved GFP-scale benchmark report to {out_path}", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

# 2026-12-01 change: disk snapshots use the actual checkout/build volume,
# not a fixed external volume name. No prediction computation was changed.
