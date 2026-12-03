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

"""Unit tests for native macOS port and Core ML subgraph parity."""

import os
import pathlib
import sys
import ctypes
import gc
import time
import weakref
from unittest import mock

from absl.testing import absltest
from alphafold.model import config as af_config
from alphafold.model import folding
from alphafold.model import model as af_model
from alphafold.model import modules
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

if sys.platform == "darwin":
  import coremltools as ct
  from alphafold.model import macos_coreml


def _test_coreml_work_dir(subdir: str) -> pathlib.Path:
  base = os.environ.get("LOOP_BUILD_ROOT")
  if not base:
    base = str(pathlib.Path(__file__).resolve().parents[2] / ".loop" / "runtime")
  p = pathlib.Path(base) / "coreml_test_artifacts" / subdir
  p.mkdir(parents=True, exist_ok=True)
  return p


class MacOSPortTest(absltest.TestCase):

  def test_coreml_input_owner_eventually_released_with_gil(self):
    if sys.platform != 'darwin':
      self.skipTest('Core ML owner lifetime requires macOS.')
    # Regression for apple/coremltools#2829: input MLFeatureValues may linger
    # after predict returns, then release their NumPy owners on a native queue.
    # The full process exit is also checked by the enclosing validation run.
    mb = macos_coreml.mb
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 4), dtype=macos_coreml.types.fp32)],
                opset_version=ct.target.macOS15)
    def prog(x):
      return mb.add(x=x, y=np.float32(1))
    mlmodel = ct.convert(prog, convert_to='mlprogram',
                         minimum_deployment_target=ct.target.macOS15,
                         compute_units=ct.ComputeUnit.CPU_ONLY)
    released = []
    array = np.ones((1, 4), np.float32)
    finalizer = weakref.finalize(array, lambda: released.append(
        ctypes.pythonapi.PyGILState_Check()))
    output = mlmodel.predict({'x': array})
    np.testing.assert_array_equal(next(iter(output.values())), array + 1)
    del array
    deadline = time.monotonic() + 5
    while not released and time.monotonic() < deadline:
      gc.collect()
      time.sleep(0.05)
    self.assertEqual(released, [1], 'Input owner must be released with GIL, without leaking')
    self.assertFalse(finalizer.alive)

  def test_prepare_cache_tracks_parameter_contents_and_all_preparation_inputs(self):
    if sys.platform != 'darwin':
      self.skipTest('Core ML runtime requires macOS.')
    # A constant-weight model exposes the stale-weight bug directly without
    # making compilation timing or native compiler availability the assertion.
    params = {'evo/pair_transition/input_layer_norm': {
        'scale': np.ones((2, 3), np.float32)}}
    rt = macos_coreml.CoreMLHybridRuntime(
        enabled_subgraphs=('pair_transition',), inspect_first_layer_plan=False,
        work_dir=_test_coreml_work_dir('prepare_identity'))
    self.addCleanup(rt.close)
    def build(p, prefix, *args, **kwargs):
      value = p[prefix + '/input_layer_norm']['scale'].copy()
      return mock.Mock(predict=lambda feed: {'out': feed['x'] + value[0]})
    settings = dict(num_res=2, num_seq=3, num_extra_seq=4,
                    evoformer_prefix='evo', extra_msa_prefix='extra',
                    structure_prefix='structure', num_evoformer_blocks=2,
                    extra_msa_chunk_seq=2, extra_msa_chunk_res=1)
    with mock.patch.object(macos_coreml, 'build_transition_coreml', side_effect=build) as builder:
      rt.prepare(params, **settings)
      self.assertEqual(builder.call_count, 2)
      rt.prepare(params, **settings)
      self.assertEqual(builder.call_count, 2)
      replacement = jax.tree_util.tree_map(lambda x: x.copy(), params)
      replacement['evo/pair_transition/input_layer_norm']['scale'] *= 7
      rt.prepare(replacement, **settings)
      self.assertEqual(builder.call_count, 4)
      self.assertEqual(rt._models[('evo/pair_transition', 0)].predict({'x': 0})['out'], 7)
      # In-place updates must invalidate too.
      replacement['evo/pair_transition/input_layer_norm']['scale'] *= 2
      rt.prepare(replacement, **settings)
      self.assertEqual(builder.call_count, 6)
      for key, value in (('num_evoformer_blocks', 1), ('extra_msa_prefix', 'new_extra'),
                         ('structure_prefix', 'new_structure'), ('extra_msa_chunk_seq', 1),
                         ('extra_msa_chunk_res', 2), ('num_res', 3), ('num_seq', 4),
                         ('num_extra_seq', 5)):
        settings[key] = value
        generation = rt.preparation_generation
        rt.prepare(replacement, **settings)
        self.assertEqual(rt.preparation_generation, generation + 1, key)
      renamed = {k.replace('evo/', 'other/'): v for k, v in replacement.items()}
      settings['evoformer_prefix'] = 'other'
      rt.prepare(renamed, **settings)
      self.assertNotIn(('evo/pair_transition', 0), rt._models)
      self.assertIn(('other/pair_transition', 0), rt._models)
      # Preserve failed preparation evidence and allow an unchanged retry.
      rt.close()
      builder.side_effect = RuntimeError('transient preparation failure')
      failed = rt.prepare(renamed, **settings)
      self.assertTrue(failed['failed_subgraphs'])
      builder.side_effect = build
      recovered = rt.prepare(renamed, **settings)
      self.assertFalse(recovered['failed_subgraphs'])
      self.assertTrue(failed['failed_subgraphs'])
      self.assertIn(('other/pair_transition', 0), rt._models)

  def test_openmm_platform_selection_no_cuda_crash(self):
    try:
      from alphafold.relax import amber_minimize
    except ModuleNotFoundError as exc:
      self.skipTest(f"OpenMM relaxation dependency unavailable: {exc}")
    cpu_plat = amber_minimize.select_openmm_platform(use_gpu=False)
    self.assertEqual(cpu_plat.getName(), "CPU")
    gpu_plat = amber_minimize.select_openmm_platform(use_gpu=True)
    self.assertIn(gpu_plat.getName(), ("CUDA", "Metal", "OpenCL", "CPU"))

  def test_coreml_transition_and_triangle_outgoing_incoming_parity(self):
    if sys.platform != "darwin":
      self.skipTest("Core ML parity tests require macOS.")

    cfg = af_config.model_config("model_1")
    gc = cfg.model.global_config
    evo_cfg = cfg.model.embeddings_and_evoformer.evoformer
    rng = np.random.default_rng(123)
    key = jax.random.PRNGKey(0)
    n_res, c_z = 16, 32

    pair_np = rng.standard_normal((n_res, n_res, c_z)).astype(np.float32)
    mask_np = np.ones((n_res, n_res), dtype=np.float32)
    x_4d = np.ascontiguousarray(np.transpose(pair_np, (2, 0, 1))[None, ...])
    m_4d = mask_np[None, None, :, :]
    work_dir = _test_coreml_work_dir("tri_and_trans")

    # 1. Pair Transition parity (fp32) + MLComputePlan check (fp16)
    def _pt(x, m):
      return modules.Transition(evo_cfg.pair_transition, gc, name="pair_transition")(
          x, m, is_training=False
      )

    pt_fn = hk.transform(_pt)
    pt_params = pt_fn.init(key, jnp.asarray(pair_np), jnp.asarray(mask_np))
    pt_mut = hk.data_structures.to_mutable_dict(pt_params)
    pt_mut["pair_transition/transition2"]["weights"] = jnp.asarray(
        rng.standard_normal(pt_mut["pair_transition/transition2"]["weights"].shape).astype(np.float32) * 0.1
    )
    pt_params = hk.data_structures.to_immutable_dict(pt_mut)
    ref_pt = np.asarray(pt_fn.apply(pt_params, key, jnp.asarray(pair_np), jnp.asarray(mask_np)))

    ml_pt = macos_coreml.build_transition_coreml(
        pt_params,
        "pair_transition",
        (n_res, n_res),
        compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.CPU_ONLY,
        ane_4d_layout=True,
    )
    out_pt = np.transpose(ml_pt.predict({"x": x_4d})["out"][0], (1, 2, 0))
    np.testing.assert_allclose(out_pt, ref_pt, rtol=1e-3, atol=1e-4)

    ml_pt_fp16 = macos_coreml.build_transition_coreml(
        pt_params,
        "pair_transition",
        (n_res, n_res),
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        ane_4d_layout=True,
    )
    plan_pt = macos_coreml.inspect_compute_plan(
        ml_pt_fp16, work_dir, "pair_transition_fp16", ct.ComputeUnit.ALL
    )
    self.assertGreater(plan_pt["total_ops"], 0)
    self.assertTrue(plan_pt["device_op_counts"])

    # 2. TriangleMultiplication Outgoing (ikc,jkc->ijc) & Incoming (kjc,kic->ijc) parity
    for tri_name, tri_cfg in (
        ("tri_out", evo_cfg.triangle_multiplication_outgoing),
        ("tri_in", evo_cfg.triangle_multiplication_incoming),
    ):
      def _tri(x, m, _cfg=tri_cfg, _name=tri_name):
        return modules.TriangleMultiplication(_cfg, gc, name=_name)(
            x, m, is_training=False
        )

      tri_fn = hk.transform(_tri)
      tri_params = tri_fn.init(key, jnp.asarray(pair_np), jnp.asarray(mask_np))
      tri_mut = hk.data_structures.to_mutable_dict(tri_params)
      for k in tri_mut:
        if "output_projection" in k or "gating_linear" in k:
          tri_mut[k]["weights"] = jnp.asarray(
              rng.standard_normal(tri_mut[k]["weights"].shape).astype(np.float32) * 0.1
          )
      tri_params = hk.data_structures.to_immutable_dict(tri_mut)
      ref_tri = np.asarray(tri_fn.apply(tri_params, key, jnp.asarray(pair_np), jnp.asarray(mask_np)))

      ml_tri = macos_coreml.build_triangle_mult_coreml(
          tri_params,
          tri_name,
          n_res,
          equation=tri_cfg.equation,
          compute_precision=ct.precision.FLOAT32,
          compute_units=ct.ComputeUnit.CPU_ONLY,
      )
      out_tri = np.transpose(
          ml_tri.predict({"pair_act": x_4d, "pair_mask": m_4d})["out"][0],
          (1, 2, 0),
      )
      np.testing.assert_allclose(out_tri, ref_tri, rtol=1e-3, atol=1e-4)

      ml_tri_fp16 = macos_coreml.build_triangle_mult_coreml(
          tri_params,
          tri_name,
          n_res,
          equation=tri_cfg.equation,
          compute_precision=ct.precision.FLOAT16,
          compute_units=ct.ComputeUnit.ALL,
      )
      plan_tri = macos_coreml.inspect_compute_plan(
          ml_tri_fp16, work_dir, f"{tri_name}_fp16", ct.ComputeUnit.ALL
      )
      self.assertGreater(plan_tri["total_ops"], 0)
      self.assertTrue(plan_tri["device_op_counts"])

  def test_coreml_4d_attention_parity_and_compute_plan(self):
    if sys.platform != "darwin":
      self.skipTest("Core ML parity tests require macOS.")

    cfg = af_config.model_config("model_1")
    gc = cfg.model.global_config
    evo_cfg = cfg.model.embeddings_and_evoformer.evoformer
    rng = np.random.default_rng(456)
    key = jax.random.PRNGKey(1)
    n_seq, n_res, c_m, c_z = 8, 16, 64, 32

    msa_np = rng.standard_normal((n_seq, n_res, c_m)).astype(np.float32)
    msa_mask_np = np.ones((n_seq, n_res), dtype=np.float32)
    pair_np = rng.standard_normal((n_res, n_res, c_z)).astype(np.float32)
    pair_mask_np = np.ones((n_res, n_res), dtype=np.float32)
    work_dir = _test_coreml_work_dir("attention_4d")

    # 1. MSARowAttentionWithPairBias (4D NCHW)
    def _msa_row(a, m, p):
      return modules.MSARowAttentionWithPairBias(
          evo_cfg.msa_row_attention_with_pair_bias, gc, name="msa_row_attn"
      )(a, m, p, is_training=False)

    msa_fn = hk.transform(_msa_row)
    msa_params = msa_fn.init(
        key, jnp.asarray(msa_np), jnp.asarray(msa_mask_np), jnp.asarray(pair_np)
    )
    msa_mut = hk.data_structures.to_mutable_dict(msa_params)
    msa_mut["msa_row_attn/attention"]["output_w"] = jnp.asarray(
        rng.standard_normal(msa_mut["msa_row_attn/attention"]["output_w"].shape).astype(np.float32) * 0.1
    )
    msa_params = hk.data_structures.to_immutable_dict(msa_mut)
    ref_msa = np.asarray(
        msa_fn.apply(msa_params, key, jnp.asarray(msa_np), jnp.asarray(msa_mask_np), jnp.asarray(pair_np))
    )

    ml_msa = macos_coreml.build_msa_row_attention_coreml(
        msa_params,
        "msa_row_attn",
        n_seq,
        n_res,
        compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.CPU_ONLY,
        ane_4d_layout=True,
    )
    msa_4d = np.ascontiguousarray(np.transpose(msa_np, (2, 0, 1))[None, ...])
    msa_m_4d = np.ascontiguousarray(msa_mask_np[None, None, :, :])
    pair_4d = np.ascontiguousarray(np.transpose(pair_np, (2, 0, 1))[None, ...])
    out_msa = np.transpose(
        ml_msa.predict({"msa_act": msa_4d, "msa_mask": msa_m_4d, "pair_act": pair_4d})["out"][0],
        (1, 2, 0),
    )
    np.testing.assert_allclose(out_msa, ref_msa, rtol=1e-3, atol=1e-4)

    ml_msa_fp16 = macos_coreml.build_msa_row_attention_coreml(
        msa_params,
        "msa_row_attn",
        n_seq,
        n_res,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        ane_4d_layout=True,
    )
    plan_msa = macos_coreml.inspect_compute_plan(
        ml_msa_fp16, work_dir, "msa_row_attn_4d_fp16", ct.ComputeUnit.ALL
    )
    self.assertGreater(plan_msa["total_ops"], 0)
    self.assertTrue(plan_msa["device_op_counts"])

    # 2. TriangleAttention (starting_node per_row & ending_node per_column)
    pair_m_4d = np.ascontiguousarray(pair_mask_np[None, None, :, :])
    for ta_name, ta_cfg in (
        ("tri_attn_start", evo_cfg.triangle_attention_starting_node),
        ("tri_attn_end", evo_cfg.triangle_attention_ending_node),
    ):
      def _ta(p, m, _cfg=ta_cfg, _name=ta_name):
        return modules.TriangleAttention(_cfg, gc, name=_name)(p, m, is_training=False)

      ta_fn = hk.transform(_ta)
      ta_params = ta_fn.init(key, jnp.asarray(pair_np), jnp.asarray(pair_mask_np))
      ta_mut = hk.data_structures.to_mutable_dict(ta_params)
      ta_mut[f"{ta_name}/attention"]["output_w"] = jnp.asarray(
          rng.standard_normal(ta_mut[f"{ta_name}/attention"]["output_w"].shape).astype(np.float32) * 0.1
      )
      ta_params = hk.data_structures.to_immutable_dict(ta_mut)
      ref_ta = np.asarray(ta_fn.apply(ta_params, key, jnp.asarray(pair_np), jnp.asarray(pair_mask_np)))

      ml_ta = macos_coreml.build_triangle_attention_coreml(
          ta_params,
          ta_name,
          n_res,
          orientation=ta_cfg.orientation,
          compute_precision=ct.precision.FLOAT32,
          compute_units=ct.ComputeUnit.CPU_ONLY,
      )
      out_ta = np.transpose(
          ml_ta.predict({"pair_act": pair_4d, "pair_mask": pair_m_4d})["out"][0],
          (1, 2, 0),
      )
      np.testing.assert_allclose(out_ta, ref_ta, rtol=1e-3, atol=1e-4)

      ml_ta_fp16 = macos_coreml.build_triangle_attention_coreml(
          ta_params,
          ta_name,
          n_res,
          orientation=ta_cfg.orientation,
          compute_precision=ct.precision.FLOAT16,
          compute_units=ct.ComputeUnit.ALL,
      )
      plan_ta = macos_coreml.inspect_compute_plan(
          ml_ta_fp16, work_dir, f"{ta_name}_4d_fp16", ct.ComputeUnit.ALL
      )
      self.assertGreater(plan_ta["total_ops"], 0)
      self.assertTrue(plan_ta["device_op_counts"])

  def test_coreml_structure_module_subgraphs_parity_and_compute_plan(self):
    if sys.platform != "darwin":
      self.skipTest("Core ML parity tests require macOS.")

    cfg = af_config.model_config("model_1")
    gc = cfg.model.global_config
    sm_cfg = cfg.model.heads.structure_module
    rng = np.random.default_rng(789)
    key = jax.random.PRNGKey(2)
    n_res, c_s, c_z = 24, sm_cfg.num_channel, 128

    single_np = rng.standard_normal((n_res, c_s)).astype(np.float32)
    pair_np = rng.standard_normal((n_res, n_res, c_z)).astype(np.float32)
    seq_mask_np = np.ones((n_res, 1), dtype=np.float32)
    affine_np = np.tile(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_res, 1))
    aatype_np = rng.integers(0, 20, size=(n_res,), dtype=np.int32)
    work_dir = _test_coreml_work_dir("structure_subgraphs")

    # Initialize a real FoldIteration to obtain exact Haiku parameter names/shapes.
    def _fold_iter(act, pair, mask, affine, aatype):
      mod = folding.FoldIteration(sm_cfg, gc, name="fold_iteration")
      return mod(
          activations={"act": act, "affine": affine},
          sequence_mask=mask,
          update_affine=True,
          is_training=False,
          initial_act=act,
          static_feat_2d=pair,
          aatype=aatype,
      )

    fi_fn = hk.transform(_fold_iter)
    fi_params = fi_fn.init(
        key,
        jnp.asarray(single_np),
        jnp.asarray(pair_np),
        jnp.asarray(seq_mask_np),
        jnp.asarray(affine_np),
        jnp.asarray(aatype_np),
    )
    fi_mut = hk.data_structures.to_mutable_dict(fi_params)
    # Give zero-initialized final transition layer non-zero weights for parity test.
    fi_mut["fold_iteration/transition_2"]["weights"] = jnp.asarray(
        rng.standard_normal(fi_mut["fold_iteration/transition_2"]["weights"].shape).astype(np.float32) * 0.05
    )
    fi_params = hk.data_structures.to_immutable_dict(fi_mut)

    # 1. StructureModule Transition MLP reference in JAX vs Core ML
    def _ref_sm_transition(x):
      p = fi_params
      h = x
      for lname in ("transition", "transition_1", "transition_2"):
        w = p[f"fold_iteration/{lname}"]["weights"]
        b = p[f"fold_iteration/{lname}"]["bias"]
        h = h @ w + b
        if lname != "transition_2":
          h = jax.nn.relu(h)
      h = h + x
      ln = p["fold_iteration/transition_layer_norm"]
      mean = jnp.mean(h, axis=-1, keepdims=True)
      var = jnp.mean(jnp.square(h - mean), axis=-1, keepdims=True)
      return (h - mean) * jax.lax.rsqrt(var + 1e-5) * ln["scale"] + ln["offset"]

    ref_sm_trans = np.asarray(_ref_sm_transition(jnp.asarray(single_np)))
    ml_sm_trans = macos_coreml.build_structure_transition_coreml(
        fi_params,
        "fold_iteration",
        n_res,
        num_layers=sm_cfg.num_layer_in_transition,
        compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    s_4d = np.ascontiguousarray(single_np.T[None, :, None, :])
    out_sm_trans = ml_sm_trans.predict({"x": s_4d})["out"][0, :, 0, :].T
    np.testing.assert_allclose(out_sm_trans, ref_sm_trans, rtol=1e-3, atol=1e-4)

    ml_sm_trans_fp16 = macos_coreml.build_structure_transition_coreml(
        fi_params,
        "fold_iteration",
        n_res,
        num_layers=sm_cfg.num_layer_in_transition,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
    )
    plan_sm = macos_coreml.inspect_compute_plan(
        ml_sm_trans_fp16, work_dir, "structure_transition_fp16", ct.ComputeUnit.ALL
    )
    self.assertGreater(plan_sm["total_ops"], 0)
    self.assertTrue(plan_sm["device_op_counts"])

    # 2. IPA projections reference vs Core ML
    ipa_prefix = "fold_iteration/invariant_point_attention"
    ref_1d = np.concatenate(
        [
            single_np @ np.asarray(fi_params[f"{ipa_prefix}/{k}"]["weights"])
            + np.asarray(fi_params[f"{ipa_prefix}/{k}"]["bias"])
            for k in ("q_scalar", "kv_scalar", "q_point_local", "kv_point_local")
        ],
        axis=-1,
    )
    ref_2d = (
        pair_np @ np.asarray(fi_params[f"{ipa_prefix}/attention_2d"]["weights"])
        + np.asarray(fi_params[f"{ipa_prefix}/attention_2d"]["bias"])
    )

    ml_ipa = macos_coreml.build_ipa_projections_coreml(
        fi_params,
        ipa_prefix,
        n_res,
        compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    pair_4d = np.ascontiguousarray(np.transpose(pair_np, (2, 0, 1))[None, ...])
    ipa_out = ml_ipa.predict({"inputs_1d": s_4d, "inputs_2d": pair_4d})
    out_1d = ipa_out["proj_1d"][0, :, 0, :].T
    out_2d = np.transpose(ipa_out["attn_2d"][0], (1, 2, 0))
    np.testing.assert_allclose(out_1d, ref_1d, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(out_2d, ref_2d, rtol=1e-3, atol=1e-4)

    ml_ipa_fp16 = macos_coreml.build_ipa_projections_coreml(
        fi_params,
        ipa_prefix,
        n_res,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
    )
    plan_ipa = macos_coreml.inspect_compute_plan(
        ml_ipa_fp16, work_dir, "ipa_projections_fp16", ct.ComputeUnit.ALL
    )
    self.assertGreater(plan_ipa["total_ops"], 0)
    self.assertTrue(plan_ipa["device_op_counts"])

  def test_run_model_end_to_end_coreml_hybrid_parity(self):
    if sys.platform != "darwin":
      self.skipTest("Core ML RunModel hybrid test requires macOS.")

    from alphafold.data import pipeline as af_pipeline

    cfg = af_config.model_config("model_3")
    cfg.data.common.num_recycle = 0
    cfg.model.num_recycle = 0
    cfg.data.eval.max_msa_clusters = 8
    cfg.data.common.max_extra_msa = 8
    cfg.model.embeddings_and_evoformer.evoformer_num_block = 2
    cfg.model.embeddings_and_evoformer.extra_msa_stack_num_block = 1

    n_res = 16
    seq = "ACDEFGHIKLMNPQRS"  # Pure synthetic 16-aa alphabet string
    seq_feats = af_pipeline.make_sequence_features(seq, "synthetic_test", n_res)
    from alphafold.data import parsers
    msa_feats = af_pipeline.make_msa_features([
        parsers.Msa(sequences=[seq], deletion_matrix=[[0] * n_res], descriptions=["q"])
    ])
    raw_feat = {**seq_feats, **msa_feats}

    jax_runner = af_model.RunModel(cfg, subbatch_size=4, use_coreml=False)
    proc_feat = jax_runner.process_features(raw_feat, random_seed=0)
    jax_runner.init_params(proc_feat, random_seed=0)

    # Give zero-init final projections small non-zero weights so parity is non-trivial.
    rng = np.random.default_rng(2026)
    mut_params = hk.data_structures.to_mutable_dict(jax_runner.params)
    for k, sub in mut_params.items():
      if any(
          tag in k
          for tag in ("transition2", "output_projection", "transition_2")
      ) and "weights" in sub:
        mut_params[k]["weights"] = jnp.asarray(
            rng.standard_normal(sub["weights"].shape).astype(np.float32) * 0.02
        )
    shared_params = hk.data_structures.to_immutable_dict(mut_params)
    jax_runner.params = shared_params

    ref_out = jax_runner.predict(proc_feat, random_seed=0)

    work_dir = _test_coreml_work_dir("run_model_hybrid_fused")
    cml_fused_runner = af_model.RunModel(
        cfg,
        params=shared_params,
        subbatch_size=16,
        use_coreml=True,
        coreml_precision="fp32",
        coreml_compute_units="CPU_ONLY",
        coreml_work_dir=str(work_dir),
    )
    fused_out = cml_fused_runner.predict(proc_feat, random_seed=0)

    # Confirm default fused Core ML Evoformer + Extra-MSA Stack were invoked.
    self.assertIsNotNone(cml_fused_runner._coreml_runtime)
    fused_calls = cml_fused_runner._coreml_runtime.call_counts
    # Two shared Main models and four Extra models, including the separate
    # streaming OPM tile projection.
    self.assertEqual(
        cml_fused_runner._coreml_runtime.compile_stats.get("compiled_models"),
        6,
    )
    self.assertEmpty(cml_fused_runner._coreml_runtime.compile_stats["failed_subgraphs"])
    self.assertGreater(
        fused_calls.get("alphafold/alphafold_iteration/evoformer/evoformer_iteration/fused_block", 0),
        0,
    )
    self.assertGreater(
        fused_calls.get("alphafold/alphafold_iteration/evoformer/extra_msa_stack/fused_extra_block", 0),
        0,
    )
    np.testing.assert_allclose(
        np.asarray(fused_out["plddt"]),
        np.asarray(ref_out["plddt"]),
        rtol=1e-3,
        atol=1e-2,
    )
    np.testing.assert_allclose(
        np.asarray(fused_out["structure_module"]["final_atom_positions"]),
        np.asarray(ref_out["structure_module"]["final_atom_positions"]),
        rtol=1e-3,
        atol=1e-2,
    )
    cml_fused_runner.close()

    # Also verify legacy per-op subgraph mode remains functional.
    legacy_work_dir = _test_coreml_work_dir("run_model_hybrid_legacy")
    cml_runner = af_model.RunModel(
        cfg,
        params=shared_params,
        subbatch_size=16,
        use_coreml=True,
        coreml_precision="fp32",
        coreml_compute_units="CPU_ONLY",
        coreml_subgraphs=macos_coreml.CoreMLHybridRuntime.LEGACY_PER_OP_SUBGRAPHS,
        coreml_work_dir=str(legacy_work_dir),
    )
    hybrid_out = cml_runner.predict(proc_feat, random_seed=0)

    self.assertIsNotNone(cml_runner._coreml_runtime)
    calls = cml_runner._coreml_runtime.call_counts
    self.assertGreater(
        calls.get("alphafold/alphafold_iteration/evoformer/evoformer_iteration/pair_transition", 0),
        0,
    )
    self.assertGreater(
        calls.get("alphafold/alphafold_iteration/evoformer/evoformer_iteration/triangle_multiplication_outgoing", 0),
        0,
    )
    self.assertGreater(
        calls.get("alphafold/alphafold_iteration/evoformer/evoformer_iteration/triangle_multiplication_incoming", 0),
        0,
    )
    self.assertGreater(
        calls.get("alphafold/alphafold_iteration/structure_module/fold_iteration/transition", 0),
        0,
    )

    np.testing.assert_allclose(
        np.asarray(hybrid_out["plddt"]),
        np.asarray(ref_out["plddt"]),
        rtol=1e-3,
        atol=1e-2,
    )
    np.testing.assert_allclose(
        np.asarray(hybrid_out["structure_module"]["final_atom_positions"]),
        np.asarray(ref_out["structure_module"]["final_atom_positions"]),
        rtol=1e-3,
        atol=1e-2,
    )
    cml_runner.close()

  def test_run_model_coreml_runtime_fallback_to_jax_cpu(self):
    if sys.platform != "darwin":
      self.skipTest("Core ML fallback test requires macOS.")

    from alphafold.data import parsers
    from alphafold.data import pipeline as af_pipeline

    cfg = af_config.model_config("model_3")
    cfg.data.common.num_recycle = 0
    cfg.model.num_recycle = 0
    cfg.data.eval.max_msa_clusters = 8
    cfg.data.common.max_extra_msa = 8
    cfg.model.embeddings_and_evoformer.evoformer_num_block = 2
    cfg.model.embeddings_and_evoformer.extra_msa_stack_num_block = 1

    n_res = 16
    seq = "ACDEFGHIKLMNPQRS"
    seq_feats = af_pipeline.make_sequence_features(seq, "fallback_test", n_res)
    msa_feats = af_pipeline.make_msa_features([
        parsers.Msa(sequences=[seq], deletion_matrix=[[0] * n_res], descriptions=["q"])
    ])
    raw_feat = {**seq_feats, **msa_feats}

    jax_runner = af_model.RunModel(cfg, subbatch_size=4, use_coreml=False)
    proc_feat = jax_runner.process_features(raw_feat, random_seed=0)
    jax_runner.init_params(proc_feat, random_seed=0)
    ref_out = jax_runner.predict(proc_feat, random_seed=0)

    work_dir = _test_coreml_work_dir("run_model_fallback")
    cml_runner = af_model.RunModel(
        cfg,
        params=jax_runner.params,
        subbatch_size=16,
        use_coreml=True,
        coreml_precision="fp32",
        coreml_compute_units="CPU_ONLY",
        coreml_work_dir=str(work_dir),
    )
    self.addCleanup(cml_runner.close)

    def _boom(*args, **kwargs):
      raise RuntimeError("injected Core ML pure_callback failure")

    original_call = cml_runner._coreml_runtime.run_evoformer_block_fused
    # Populate the compiled executable, then fail from that same callback on
    # repeated prediction. Recovery must not reuse stale dispatch decisions.
    print('fallback regression: initial hybrid prediction', flush=True)
    first_out = cml_runner.predict(proc_feat, random_seed=0)
    before = dict(cml_runner._coreml_runtime.call_counts)
    cml_runner._coreml_runtime.run_evoformer_block_fused = _boom
    print('fallback regression: injecting callback failure', flush=True)
    fallback_out = cml_runner.predict(proc_feat, random_seed=0)

    self.assertEqual(
        cml_runner._coreml_runtime.fallback_counts.get("predict_runtime_fallback", 0),
        1,
    )
    np.testing.assert_allclose(
        np.asarray(fallback_out["plddt"]),
        np.asarray(ref_out["plddt"]),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(fallback_out["structure_module"]["final_atom_positions"]),
        np.asarray(ref_out["structure_module"]["final_atom_positions"]),
        rtol=1e-5,
        atol=1e-5,
    )
    cml_runner._coreml_runtime.run_evoformer_block_fused = original_call
    for _ in range(2):
      print('fallback regression: recovered hybrid prediction', flush=True)
      recovered = cml_runner.predict(proc_feat, random_seed=0)
      np.testing.assert_allclose(recovered['plddt'], first_out['plddt'], rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(
          recovered['structure_module']['final_atom_positions'],
          first_out['structure_module']['final_atom_positions'], rtol=1e-5, atol=1e-5)
    self.assertEqual(cml_runner._coreml_runtime.fallback_counts['predict_runtime_fallback'], 1)
    self.assertGreater(sum(cml_runner._coreml_runtime.call_counts.values()), sum(before.values()))
    # A new feature shape forces JAX retracing while using the same weights.
    cml_runner.config.data.eval.max_msa_clusters = 6
    retraced_feat = cml_runner.process_features(raw_feat, random_seed=0)
    print('fallback regression: changed-shape hybrid prediction', flush=True)
    retraced = cml_runner.predict(retraced_feat, random_seed=0)
    print('fallback regression: changed-shape JAX reference', flush=True)
    jax_retraced = jax_runner.predict(retraced_feat, random_seed=0)
    np.testing.assert_allclose(retraced['plddt'], jax_retraced['plddt'], rtol=1e-3, atol=1e-2)
    np.testing.assert_allclose(
        retraced['structure_module']['final_atom_positions'],
        jax_retraced['structure_module']['final_atom_positions'], rtol=1e-3, atol=1e-2)
    self.assertEqual(cml_runner._coreml_runtime.fallback_counts['predict_runtime_fallback'], 1)
    cml_runner.close()

  def test_run_model_template_enabled_coreml_parity(self):
    if sys.platform != "darwin":
      self.skipTest("Core ML template parity test requires macOS.")

    from alphafold.data import parsers
    from alphafold.data import pipeline as af_pipeline

    cfg = af_config.model_config("model_1")
    cfg.data.common.num_recycle = 0
    cfg.model.num_recycle = 0
    cfg.data.eval.max_msa_clusters = 8
    cfg.data.common.max_extra_msa = 8
    cfg.model.embeddings_and_evoformer.evoformer_num_block = 2
    cfg.model.embeddings_and_evoformer.extra_msa_stack_num_block = 1

    n_res = 16
    n_templ = 2
    seq = "ACDEFGHIKLMNPQRS"
    seq_feats = af_pipeline.make_sequence_features(seq, "template_test", n_res)
    msa_feats = af_pipeline.make_msa_features([
        parsers.Msa(sequences=[seq], deletion_matrix=[[0] * n_res], descriptions=["q"])
    ])
    templ_feats = {
        "template_aatype": np.zeros((n_templ, n_res, 22), dtype=np.float32),
        "template_all_atom_masks": np.ones((n_templ, n_res, 37), dtype=np.float32),
        "template_all_atom_positions": np.zeros((n_templ, n_res, 37, 3), dtype=np.float32),
        "template_domain_names": np.array([b"t0", b"t1"], dtype=object),
        "template_sequence": np.array([seq.encode(), seq.encode()], dtype=object),
        "template_sum_probs": np.array([[1.0], [0.5]], dtype=np.float32),
    }
    templ_feats["template_aatype"][:, :, 0] = 1.0
    raw_feat = {**seq_feats, **msa_feats, **templ_feats}

    jax_runner = af_model.RunModel(cfg, subbatch_size=4, use_coreml=False)
    proc_feat = jax_runner.process_features(raw_feat, random_seed=0)
    jax_runner.init_params(proc_feat, random_seed=0)

    rng = np.random.default_rng(314)
    mut_params = hk.data_structures.to_mutable_dict(jax_runner.params)
    for k, sub in mut_params.items():
      if any(tag in k for tag in ("transition2", "output_projection", "transition_2")) and "weights" in sub:
        mut_params[k]["weights"] = jnp.asarray(
            rng.standard_normal(sub["weights"].shape).astype(np.float32) * 0.02
        )
    shared_params = hk.data_structures.to_immutable_dict(mut_params)
    jax_runner.params = shared_params
    ref_out = jax_runner.predict(proc_feat, random_seed=0)

    work_dir = _test_coreml_work_dir("run_model_template_fused")
    cml_runner = af_model.RunModel(
        cfg,
        params=shared_params,
        subbatch_size=16,
        use_coreml=True,
        coreml_precision="fp32",
        coreml_compute_units="CPU_ONLY",
        coreml_work_dir=str(work_dir),
    )
    self.addCleanup(cml_runner.close)
    cml_out = cml_runner.predict(proc_feat, random_seed=0)

    rt = cml_runner._coreml_runtime
    self.assertIsNotNone(rt)
    expected_num_seq = int(proc_feat["msa_feat"].shape[-3]) + int(
        proc_feat["template_aatype"].shape[-2]
    )
    self.assertEqual(rt.compile_stats.get("num_seq"), expected_num_seq)
    self.assertGreater(
        rt.call_counts.get("alphafold/alphafold_iteration/evoformer/evoformer_iteration/fused_block", 0),
        0,
    )
    self.assertGreater(
        rt.call_counts.get("alphafold/alphafold_iteration/evoformer/extra_msa_stack/fused_extra_block", 0),
        0,
    )
    # Verify shape-mismatch guard rejects mismatched shapes cleanly.
    self.assertFalse(
        rt.has_fused_evoformer_block(
            "alphafold/alphafold_iteration/evoformer/evoformer_iteration",
            msa_shape=(999, n_res, 256),
            pair_shape=(n_res, n_res, 128),
        )
    )
    np.testing.assert_allclose(
        np.asarray(cml_out["plddt"]),
        np.asarray(ref_out["plddt"]),
        rtol=1e-3,
        atol=1e-2,
    )
    np.testing.assert_allclose(
        np.asarray(cml_out["structure_module"]["final_atom_positions"]),
        np.asarray(ref_out["structure_module"]["final_atom_positions"]),
        rtol=1e-3,
        atol=1e-2,
    )
    cml_runner.close()

  def test_extra_msa_stack_coreml_parity_and_gpu_compute_plan(self):
    if sys.platform != "darwin":
      self.skipTest("Core ML extra_msa_stack test requires macOS.")

    cfg = af_config.model_config("model_3")
    gc = cfg.model.global_config
    evo_cfg = cfg.model.embeddings_and_evoformer.evoformer
    rng = np.random.default_rng(2027)
    key = jax.random.PRNGKey(7)

    # Non-divisible S_extra=20 (chunk_seq=8) and N_res=16 (chunk_res=6) to test chunking + padding.
    s_extra, n_res, c_m, c_z = 20, 16, 64, 128
    msa_np = rng.standard_normal((s_extra, n_res, c_m)).astype(np.float32) * 0.5
    msa_mask_np = np.ones((s_extra, n_res), dtype=np.float32)
    msa_mask_np[-3:, :] = 0.0
    # An entirely masked residue column exercises GlobalAttention's uniform
    # all-masked softmax. Masked rows still carry nonzero activations and biases.
    msa_mask_np[:, -1] = 0.0
    pair_np = rng.standard_normal((n_res, n_res, c_z)).astype(np.float32) * 0.5
    pair_mask_np = np.ones((n_res, n_res), dtype=np.float32)

    prefix = "alphafold/alphafold_iteration/evoformer/extra_msa_stack"

    def _extra_block(msa, msa_m, pair, pair_m):
      mod = modules.EvoformerIteration(evo_cfg, gc, is_extra_msa=True, name="extra_msa_stack")
      return mod(
          activations={"msa": msa, "pair": pair},
          masks={"msa": msa_m, "pair": pair_m},
          is_training=False,
      )

    fn = hk.transform(_extra_block)
    raw_params = fn.init(
        key,
        jnp.asarray(msa_np),
        jnp.asarray(msa_mask_np),
        jnp.asarray(pair_np),
        jnp.asarray(pair_mask_np),
    )
    mut = hk.data_structures.to_mutable_dict(raw_params)
    for k, sub in mut.items():
      for p_name in ("weights", "output_w"):
        if p_name in sub and np.all(np.asarray(sub[p_name]) == 0):
          mut[k][p_name] = jnp.asarray(
              rng.standard_normal(sub[p_name].shape).astype(np.float32) * 0.05
          )
    block_params = hk.data_structures.to_immutable_dict(mut)
    ref_out = fn.apply(
        block_params,
        key,
        jnp.asarray(msa_np),
        jnp.asarray(msa_mask_np),
        jnp.asarray(pair_np),
        jnp.asarray(pair_mask_np),
    )

    # Stack params along axis 0 to match layer_stack Haiku layout.
    stacked_params = {}
    for k, sub in block_params.items():
      full_k = f"alphafold/alphafold_iteration/evoformer/{k}"
      stacked_params[full_k] = {
          pn: np.asarray(pv)[None, ...] for pn, pv in sub.items()
      }
      # Also populate evoformer_iteration keys so prepare() can compile the shared pair model.
      evo_k = full_k.replace("/extra_msa_stack", "/evoformer_iteration")
      stacked_params[evo_k] = {
          pn: np.asarray(pv)[None, ...] for pn, pv in sub.items()
      }

    work_dir = _test_coreml_work_dir("extra_msa_parity_fp32")
    rt_fp32 = macos_coreml.CoreMLHybridRuntime(
        precision="fp32",
        compute_units="CPU_ONLY",
        enabled_subgraphs=("extra_msa_block_fused",),
        work_dir=work_dir,
        inspect_first_layer_plan=False,
    )
    self.addCleanup(rt_fp32.close)
    rt_fp32.prepare(
        stacked_params,
        num_res=n_res,
        num_seq=0,
        num_extra_seq=s_extra,
        num_evoformer_blocks=1,
        extra_msa_chunk_seq=8,
        extra_msa_chunk_res=6,
    )
    self.assertTrue(
        rt_fp32.has_fused_extra_msa_block(
            prefix, msa_shape=msa_np.shape, pair_shape=pair_np.shape
        )
    )
    out_msa, out_pair = rt_fp32.run_extra_msa_block_fused(
        prefix, 0, msa_np, msa_mask_np, pair_np, pair_mask_np
    )
    # Masked representations matter for all-masked attention and must agree too.
    np.testing.assert_allclose(
        out_msa, np.asarray(ref_out["msa"]), rtol=1e-3, atol=1e-4
    )
    np.testing.assert_allclose(out_pair, np.asarray(ref_out["pair"]), rtol=1e-3, atol=1e-4)
    rt_fp32.close()

    # Verify MLComputePlan GPU placement under fp16 + CPU_AND_GPU at realistic workload dimensions.
    work_dir_gpu = _test_coreml_work_dir("extra_msa_plan_gpu")
    rt_gpu = macos_coreml.CoreMLHybridRuntime(
        precision="fp16",
        compute_units="CPU_AND_GPU",
        enabled_subgraphs=("extra_msa_block_fused",),
        work_dir=work_dir_gpu,
        inspect_first_layer_plan=True,
    )
    self.addCleanup(rt_gpu.close)
    rt_gpu.prepare(
        stacked_params,
        num_res=128,
        num_seq=0,
        num_extra_seq=512,
        num_evoformer_blocks=1,
        extra_msa_chunk_seq=256,
        extra_msa_chunk_res=64,
    )
    for plan_key in (
        "extra_msa_row_attn_fused",
        "extra_msa_col_global_attn_fused",
        "extra_msa_trans_lr_fused",
        "extra_msa_opm_tile_fused",
    ):
      self.assertIn(plan_key, rt_gpu.compute_plans)
      plan = rt_gpu.compute_plans[plan_key]
      self.assertGreater(plan["total_ops"], 0)
      self.assertIn("MLGPUComputeDevice", plan["device_op_counts"])
    rt_gpu.close()

  def test_run_extra_msa_block_fused_streaming_opm_flushes_masks_and_immutability(self):
    if sys.platform != "darwin":
      self.skipTest("Core ML runtime requires macOS.")

    cfg = af_config.model_config("model_3")
    gc = cfg.model.global_config
    evo_cfg = cfg.model.embeddings_and_evoformer.evoformer
    rng = np.random.default_rng(2029)
    key = jax.random.PRNGKey(19)

    # Non-divisible S_extra=20 (chunk_seq=6 -> 6,6,6,2; s_contract=7 -> multiple flushes)
    # and N_res=13 (chunk_res=5 -> 5,5,3; opm_tile_i=5 -> 5,5,3 partial residue tiles).
    s_extra, n_res, c_m, c_z = 20, 13, 64, 128
    msa_np = rng.standard_normal((s_extra, n_res, c_m)).astype(np.float32) * 0.4
    msa_mask_np = np.ones((s_extra, n_res), dtype=np.float32)
    # Interleaved completely inactive rows (nonzero activations in msa_np) plus partial residue masks
    # to exercise active-row skipping, original mask denominator, and all-masked column attention.
    msa_mask_np[2, :] = 0.0
    msa_mask_np[9, :] = 0.0
    msa_mask_np[18, :] = 0.0
    msa_mask_np[0, 3] = 0.0
    msa_mask_np[5, 7:10] = 0.0
    msa_mask_np[:, -1] = 0.0
    pair_np = rng.standard_normal((n_res, n_res, c_z)).astype(np.float32) * 0.4
    pair_mask_np = np.ones((n_res, n_res), dtype=np.float32)
    pair_mask_np[-1, :] = 0.0
    pair_mask_np[:, -1] = 0.0

    prefix = "alphafold/alphafold_iteration/evoformer/extra_msa_stack"

    def _extra_block(msa, msa_m, pair, pair_m):
      mod = modules.EvoformerIteration(evo_cfg, gc, is_extra_msa=True, name="extra_msa_stack")
      return mod(
          activations={"msa": msa, "pair": pair},
          masks={"msa": msa_m, "pair": pair_m},
          is_training=False,
      )

    fn = hk.transform(_extra_block)
    raw_params = fn.init(
        key,
        jnp.asarray(msa_np),
        jnp.asarray(msa_mask_np),
        jnp.asarray(pair_np),
        jnp.asarray(pair_mask_np),
    )
    mut = hk.data_structures.to_mutable_dict(raw_params)
    for k, sub in mut.items():
      for p_name in ("weights", "output_w"):
        if p_name in sub and np.all(np.asarray(sub[p_name]) == 0):
          mut[k][p_name] = jnp.asarray(
              rng.standard_normal(sub[p_name].shape).astype(np.float32) * 0.05
          )
      # Explicit nonzero OPM output bias so adding bias more than once across flushes fails loudly.
      if k.endswith("outer_product_mean") and "output_b" in sub:
        mut[k]["output_b"] = jnp.asarray(
            rng.standard_normal(sub["output_b"].shape).astype(np.float32) * 0.25 + 0.15
        )
    block_params = hk.data_structures.to_immutable_dict(mut)

    ref_active = fn.apply(
        block_params,
        key,
        jnp.asarray(msa_np),
        jnp.asarray(msa_mask_np),
        jnp.asarray(pair_np),
        jnp.asarray(pair_mask_np),
    )
    msa_mask_empty = np.zeros((s_extra, n_res), dtype=np.float32)
    ref_empty = fn.apply(
        block_params,
        key,
        jnp.asarray(msa_np),
        jnp.asarray(msa_mask_empty),
        jnp.asarray(pair_np),
        jnp.asarray(pair_mask_np),
    )

    stacked_params = {}
    for k, sub in block_params.items():
      full_k = f"alphafold/alphafold_iteration/evoformer/{k}"
      stacked_params[full_k] = {
          pn: np.asarray(pv)[None, ...] for pn, pv in sub.items()
      }
      evo_k = full_k.replace("/extra_msa_stack", "/evoformer_iteration")
      stacked_params[evo_k] = {
          pn: np.asarray(pv)[None, ...] for pn, pv in sub.items()
      }

    work_dir = _test_coreml_work_dir("extra_msa_streaming_edge_fp32")
    rt = macos_coreml.CoreMLHybridRuntime(
        precision="fp32",
        compute_units="CPU_ONLY",
        enabled_subgraphs=("extra_msa_block_fused",),
        work_dir=work_dir,
        inspect_first_layer_plan=False,
    )
    self.addCleanup(rt.close)
    with mock.patch.object(macos_coreml, "default_opm_tile_size", return_value=5):
      rt.prepare(
          stacked_params,
          num_res=n_res,
          num_seq=0,
          num_extra_seq=s_extra,
          num_evoformer_blocks=1,
          extra_msa_chunk_seq=6,
          extra_msa_chunk_res=5,
      )
    self.assertEqual(rt._extra_opm_tile_i, 5)
    # Recompile the OPM tile model with s_contract=7 (< 17 active rows) to force 3 flushes (7, 7, 3).
    c_outer = int(rt._extra_msa_weights[(prefix, 0)]["trans_opm"]["op_lp_w"].shape[-1])
    rt._fused_extra_opm_tile_model = macos_coreml.build_parameterized_opm_tile_proj_coreml(
        s_contract=7,
        tile_i=5,
        num_res=n_res,
        c_outer=c_outer,
        c_z=c_z,
        compute_precision=rt.compute_precision,
        compute_units=rt.compute_units,
    )
    rt._extra_opm_s_contract = 7

    msa_orig = msa_np.copy()
    msa_mask_orig = msa_mask_np.copy()
    pair_orig = pair_np.copy()
    pair_mask_orig = pair_mask_np.copy()

    tile_calls = []
    real_tile_predict = rt._fused_extra_opm_tile_model.predict
    def _counting_predict(feed):
      tile_calls.append(feed["left_mat"].shape)
      return real_tile_predict(feed)

    with mock.patch.object(rt._fused_extra_opm_tile_model, "predict", side_effect=_counting_predict):
      out_msa, out_pair = rt.run_extra_msa_block_fused(
          prefix, 0, msa_np, msa_mask_np, pair_np, pair_mask_np
      )

    # 17 active rows / s_contract=7 -> 3 flushes (7, 7, 3); n_res=13 / tile_i=5 -> 3 tiles -> 9 calls.
    self.assertEqual(len(tile_calls), 9)
    np.testing.assert_allclose(out_msa, np.asarray(ref_active["msa"]), rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(out_pair, np.asarray(ref_active["pair"]), rtol=1e-3, atol=1e-4)
    np.testing.assert_array_equal(msa_np, msa_orig)
    np.testing.assert_array_equal(msa_mask_np, msa_mask_orig)
    np.testing.assert_array_equal(pair_np, pair_orig)
    np.testing.assert_array_equal(pair_mask_np, pair_mask_orig)

    # Empty MSA mask: zero active rows -> 0 OPM tile calls, bias added once, divided by 1e-3.
    empty_calls = []
    def _counting_empty(feed):
      empty_calls.append(feed["left_mat"].shape)
      return real_tile_predict(feed)

    msa_mask_empty_orig = msa_mask_empty.copy()
    with mock.patch.object(rt._fused_extra_opm_tile_model, "predict", side_effect=_counting_empty):
      out_msa_e, out_pair_e = rt.run_extra_msa_block_fused(
          prefix, 0, msa_np, msa_mask_empty, pair_np, pair_mask_np
      )
    self.assertEqual(len(empty_calls), 0)
    np.testing.assert_allclose(out_msa_e, np.asarray(ref_empty["msa"]), rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(out_pair_e, np.asarray(ref_empty["pair"]), rtol=1e-3, atol=1e-4)
    np.testing.assert_array_equal(msa_np, msa_orig)
    np.testing.assert_array_equal(msa_mask_empty, msa_mask_empty_orig)
    np.testing.assert_array_equal(pair_np, pair_orig)
    np.testing.assert_array_equal(pair_mask_np, pair_mask_orig)
    rt.close()


if __name__ == "__main__":
  absltest.main()
